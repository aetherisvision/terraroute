"""Rung 4 of the model ladder, a small CNN on the coarse source field (Phase 3).

Rungs 2 and 3 see a config's source field only through the scalar features of
``frame.inputs``. This rung also reads the field itself, the ``coarse``
variable of the config's pair file, which the user holds before any plan
runs. No other variable of a pair file is read. The network is the September
one (``terraroute.tierb_cnn``), imported and unchanged, with September's
optimiser settings. It takes the field as a standardised image with a mask of
its finite cells, the numeric inputs that vary on the rows it is trained on,
and a one-hot of ``method``. The routing names the method with the lowest
prediction among a config's rows.

The model is fitted on train rows only. Training stops on the absolute error
of whole train families held out by :func:`held_out_for_stopping`, a fixed
function of the family name, so no validation or calibration row chooses the
weights and no family is on both sides. The weights are never refitted on the
held-out families. Those families choose the epoch, so a score taken on them
is optimistic and is no gate.

A fitted model is written by :meth:`CnnModel.save` and read back by
:meth:`CnnModel.load`, which takes the pair files of the configs to predict,
so a frozen model scores configs its fit never saw.

Every fit and prediction runs under the OpenMP thread cap of
``terraroute.compute_threads``, which torch's CPU kernels obey. A fit is
repeatable for a fixed seed and thread count. The model clears the gate when
its routing has a strictly lower mean regret than the baseline of
:func:`~terraroute.study.baselines.physics_rule.select_baseline` on the
complete configs of the validation rows.

Run it on the exports of one estate::

    python -m terraroute.study.baselines.cnn EXPORT [EXPORT ...]

Rubric element: Model Training.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import math
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from torch import nn

from terraroute.compute_threads import fit_threads
from terraroute.study.baselines.additive import compare_with_baseline
from terraroute.study.baselines.physics_rule import (
    complete_configs,
    pool_frames,
    score_choice,
)
from terraroute.study.features.frame import (
    LADDER_NUMERIC_INPUTS,
    LadderFrame,
    load_ladder_frame,
)

# The network and its helpers are private names of the September module. Importing them
# keeps the architecture one definition, and that module is not edited for this rung.
from terraroute.tierb_cnn import (
    _ENCODER_LR_SCALE,
    _NUMERIC_SCALE_FLOOR,
    _forward_grouped,
    _method_onehot,
    _standardize_image,
    _TierBCNNNet,
)


@contextmanager
def _torch_fit_threads(n_rows: int) -> Iterator[int]:
    """:func:`fit_threads` for torch, which also sets torch's own count.

    torch initialises its OpenMP pool lazily, on its first call in a thread, and
    that initialisation sets the OpenMP limit back to ``OMP_NUM_THREADS`` (or
    torch's default), undoing a ``threadpool_limits`` already in force. Setting
    the count through torch after that first call keeps the cap; the previous
    torch count is restored on exit, and ``fit_threads`` restores the OpenMP limit.
    """
    with fit_threads(n_rows) as threads:
        previous = torch.get_num_threads()
        torch.set_num_threads(threads)
        try:
            yield threads
        finally:
            torch.set_num_threads(previous)


RUNG_NAME = "cnn"
# Changing the salt or the share moves families between the fit and its stopping rule.
STOPPING_SALT = "terraroute-cnn-stopping-v1"
STOPPING_SHARE = 0.20
_RELATIVE_SPREAD = 1e-9
# The activations of one pass grow with rows times cells, so scoring is done in pieces.
_ROWS_PER_PASS = 256
# With 30 epochs the stopping loss was still falling on Tier A, MRMS and IMERG, and the epoch
# kept sat in the last quarter of the budget in 35 of 36 fits. With 60 the regret on the
# stopping families fell on all three (measured 2026-11-17, three seeds each).
MAX_EPOCHS = 60
SEEDS = (0, 1, 2)
_SAVE_FORMAT = 1


def held_out_for_stopping(family: str) -> bool:
    """Whether a train family is kept out of the weights and read by the stopping rule."""
    digest = hashlib.sha256(f"{STOPPING_SALT}:{family}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < STOPPING_SHARE


def _complete_inputs(frame: LadderFrame) -> pd.DataFrame:
    """The numeric inputs and the method, refused when any value is missing."""
    used = frame.inputs[[*LADDER_NUMERIC_INPUTS, "method"]]
    missing = used.columns[used.isna().any()].tolist()
    if missing:
        raise ValueError(f"input(s) {missing} are missing on some rows")
    return used


def read_coarse(path: Path) -> np.ndarray:
    """The ``coarse`` variable of one pair file, with its fill value as NaN.

    The file is read through h5py, which takes about 2 ms a file where opening
    it as an xarray dataset takes about 100 ms. A packed variable is refused,
    since nothing here unpacks it.
    """
    with h5py.File(path, "r") as pair:
        stored = pair["coarse"]
        if "scale_factor" in stored.attrs or "add_offset" in stored.attrs:
            raise ValueError(f"the coarse field of {path} is packed and is not read here")
        values = stored[()].astype(float)
        fill = stored.attrs.get("_FillValue")
    if fill is not None:
        values[values == np.asarray(fill).item()] = np.nan
    return values


def _images(fields: Mapping[str, Path], configs: pd.Series) -> list[torch.Tensor]:
    """The standardised coarse field of every row's config, each pair file opened once."""
    unnamed = sorted(set(configs) - set(fields))
    if unnamed:
        raise ValueError(
            f"no pair file is named for {len(unnamed)} config(s), the first being {unnamed[0]}"
        )
    by_path = {}
    for path in dict.fromkeys(fields[config] for config in configs.unique()):
        by_path[path] = torch.from_numpy(_standardize_image(read_coarse(path)))
    return [by_path[fields[config]] for config in configs]


def _standardised(
    used: pd.DataFrame, numeric: tuple[str, ...], center: pd.Series, scale: pd.Series
) -> torch.Tensor:
    values = (used[list(numeric)].astype(float) - center) / scale
    return torch.tensor(values.to_numpy(dtype=np.float32))


def _forward(
    net: nn.Module,
    images: list[torch.Tensor],
    numeric: torch.Tensor,
    onehot: torch.Tensor,
    rows: np.ndarray,
) -> torch.Tensor:
    """The network's output on the rows at the positions ``rows``, a bounded number at a time."""
    parts = []
    for start in range(0, len(rows), _ROWS_PER_PASS):
        piece = rows[start : start + _ROWS_PER_PASS]
        parts.append(
            _forward_grouped(net, [images[row] for row in piece], numeric[piece], onehot[piece])
        )
    return torch.cat(parts)


@dataclass(frozen=True)
class CnnModel:
    """The fitted network, where it reads fields from, what it reads and how its fit ran.

    ``history`` holds the stopping rule's absolute error after each epoch run and
    ``best_epoch`` is the position in it of the weights kept.
    """

    net: nn.Module
    fields: Mapping[str, Path]
    numeric: tuple[str, ...]
    center: pd.Series
    scale: pd.Series
    methods: tuple[str, ...]
    outcome: str
    threads: int
    fit_seconds: float
    stopping_families: tuple[str, ...]
    best_epoch: int
    history: tuple[float, ...]

    @property
    def n_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.net.parameters())

    @classmethod
    def fit(
        cls,
        train: LadderFrame,
        fields: Mapping[str, Path],
        *,
        outcome: str = "rmse",
        seed: int = 0,
        max_epochs: int = MAX_EPOCHS,
        patience: int = 20,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
    ) -> CnnModel:
        """Fit on a frame of train rows only. Any other row, or a missing input, is refused.

        ``fields`` names the pair file of every config the model will fit or predict.
        """
        started = time.perf_counter()
        if train.keys.empty:
            raise ValueError("the training frame is empty")
        other = sorted(set(train.keys["split"]) - {"train"})
        if other:
            raise ValueError(f"the model is fitted on train rows only, got rows of {other}")
        used = _complete_inputs(train)
        if train.outcomes[outcome].isna().any():
            raise ValueError(f"{outcome} is not a number on some training rows")
        held_out = train.keys["family"].map(held_out_for_stopping).to_numpy(dtype=bool)
        if held_out.all() or not held_out.any():
            raise ValueError(
                "the stopping rule needs train families on both of its sides, and "
                f"{int(held_out.sum())} of {len(held_out)} rows are held out for stopping"
            )
        fit_rows, stop_rows = np.flatnonzero(~held_out), np.flatnonzero(held_out)

        values = used.loc[~held_out, list(LADDER_NUMERIC_INPUTS)].astype(float)
        varying = values.max() - values.min() > _RELATIVE_SPREAD * values.abs().max()
        numeric = tuple(varying.index[varying])
        center = values[list(numeric)].median()
        quartiles = values[list(numeric)].quantile([0.25, 0.75])
        scale = (quartiles.loc[0.75] - quartiles.loc[0.25]).clip(lower=_NUMERIC_SCALE_FLOOR)
        methods = tuple(sorted(used.loc[~held_out, "method"].astype(str).unique()))
        unfitted = sorted(set(used.loc[held_out, "method"].astype(str)) - set(methods))
        if unfitted:
            raise ValueError(
                f"method(s) {unfitted} occur only in families held out for stopping, "
                "so no weight would be fitted for them"
            )

        fields = dict(fields)
        images = _images(fields, train.keys["config_id"])
        inputs = (_standardised(used, numeric, center, scale), _method_onehot(used, methods))
        inputs = (inputs[0], torch.from_numpy(inputs[1]))
        target = torch.from_numpy(train.outcomes[outcome].to_numpy(dtype=np.float32))

        with _torch_fit_threads(len(used)) as threads:
            torch.manual_seed(seed)
            shuffler = np.random.default_rng(seed)
            net = _TierBCNNNet(n_numeric=len(numeric), n_method=len(methods))
            # The output starts at the mean target, as in September, so the softplus is not
            # left to find it from zero.
            start = max(float(target[fit_rows].mean()), 1e-3)
            with torch.no_grad():
                net.head[-2].bias.fill_(math.log(math.expm1(start)))
            optimizer = torch.optim.AdamW(
                [
                    {"params": net.encoder.parameters(), "lr": learning_rate * _ENCODER_LR_SCALE},
                    {"params": net.head.parameters(), "lr": learning_rate},
                ],
                weight_decay=weight_decay,
            )
            loss = nn.L1Loss()
            best_state, best, best_epoch, stale = copy.deepcopy(net.state_dict()), math.inf, 0, 0
            history: list[float] = []
            for epoch in range(max_epochs):
                shuffler.shuffle(fit_rows)
                for first in range(0, len(fit_rows), batch_size):
                    batch = fit_rows[first : first + batch_size]
                    optimizer.zero_grad()
                    loss(_forward(net, images, *inputs, batch), target[batch]).backward()
                    optimizer.step()
                with torch.no_grad():
                    stopping = loss(_forward(net, images, *inputs, stop_rows), target[stop_rows])
                history.append(float(stopping))
                if history[-1] < best - 1e-9:
                    best, best_epoch, stale = history[-1], epoch, 0
                    best_state = copy.deepcopy(net.state_dict())
                else:
                    stale += 1
                    if stale >= patience:
                        break
            net.load_state_dict(best_state)

        return cls(
            net=net,
            fields=fields,
            numeric=numeric,
            center=center,
            scale=scale,
            methods=methods,
            outcome=outcome,
            threads=threads,
            fit_seconds=time.perf_counter() - started,
            stopping_families=tuple(sorted(train.keys.loc[held_out, "family"].unique())),
            best_epoch=best_epoch,
            history=tuple(history),
        )

    def predict(self, frame: LadderFrame) -> pd.Series:
        """The predicted outcome of every row.

        A missing input, an unseen method or a config with no pair file raises.
        """
        used = _complete_inputs(frame)
        # The one-hot refuses a method the fit did not see, so it is built before a file is read.
        onehot = torch.from_numpy(_method_onehot(used, self.methods))
        images = _images(self.fields, frame.keys["config_id"])
        numeric = _standardised(used, self.numeric, self.center, self.scale)
        with _torch_fit_threads(len(used)), torch.no_grad():
            predicted = _forward(self.net, images, numeric, onehot, np.arange(len(used)))
        return pd.Series(
            predicted.numpy().astype(float),
            index=frame.inputs.index,
            name=f"predicted_{self.outcome}",
        )

    def save(self, path: Path) -> None:
        """Write the weights and what a prediction needs, as tensors, lists and numbers.

        The pair files are not written. They are named again at :meth:`load`.
        """
        torch.save(
            {
                "format": _SAVE_FORMAT,
                "state": self.net.state_dict(),
                "numeric": list(self.numeric),
                "center": torch.tensor(self.center.to_numpy(dtype=float)),
                "scale": torch.tensor(self.scale.to_numpy(dtype=float)),
                "methods": list(self.methods),
                "outcome": self.outcome,
                "threads": self.threads,
                "fit_seconds": self.fit_seconds,
                "stopping_families": list(self.stopping_families),
                "best_epoch": self.best_epoch,
                "history": list(self.history),
            },
            path,
        )

    @classmethod
    def load(cls, path: Path, fields: Mapping[str, Path]) -> CnnModel:
        """Read a saved model. ``fields`` names the pair file of every config it will predict.

        A file of another format, or one that reads an input the ladder does not have, is
        refused.
        """
        saved = torch.load(path, weights_only=True)
        if saved.get("format") != _SAVE_FORMAT:
            raise ValueError(f"{path} is not a rung 4 model of format {_SAVE_FORMAT}")
        numeric = tuple(saved["numeric"])
        unknown = sorted(set(numeric) - set(LADDER_NUMERIC_INPUTS))
        if unknown:
            raise ValueError(f"{path} reads input(s) {unknown}, which the ladder does not have")
        net = _TierBCNNNet(n_numeric=len(numeric), n_method=len(saved["methods"]))
        net.load_state_dict(saved["state"])
        return cls(
            net=net,
            fields=dict(fields),
            numeric=numeric,
            center=pd.Series(saved["center"].numpy(), index=list(numeric)),
            scale=pd.Series(saved["scale"].numpy(), index=list(numeric)),
            methods=tuple(saved["methods"]),
            outcome=saved["outcome"],
            threads=saved["threads"],
            fit_seconds=saved["fit_seconds"],
            stopping_families=tuple(saved["stopping_families"]),
            best_epoch=saved["best_epoch"],
            history=tuple(saved["history"]),
        )

    def route(self, frame: LadderFrame) -> pd.Series:
        """Per config, the method with the lowest prediction among the config's rows.

        On tied predictions the config's first row wins.
        """
        lowest = self.predict(frame).groupby(frame.keys["config_id"]).idxmin()
        return frame.inputs["method"].loc[lowest].set_axis(lowest.index)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fit the CNN on the train rows of one estate's exports, once per seed, "
        "and compare each routing with the baseline chosen on validation."
    )
    parser.add_argument("exports", nargs="+", type=Path, help="export directories of one estate")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--save", type=Path, help="directory to write one model file per seed")
    args = parser.parse_args(argv)

    frames, fields = [], {}
    for export in args.exports:
        frame = load_ladder_frame(export)
        frames.append(frame)
        for config in frame.keys["config_id"].unique():
            fields[config] = export / "pairs" / f"{config}.nc"
    pooled = pool_frames(frames)
    train, validation = pooled.rows("train"), pooled.rows("validation")
    complete_train = complete_configs(train)

    rows, comparison, cleared = [], None, 0
    for seed in args.seeds:
        model = CnnModel.fit(train, fields, seed=seed, max_epochs=args.max_epochs)
        if args.save:
            args.save.mkdir(parents=True, exist_ok=True)
            model.save(args.save / f"cnn-seed-{seed}.pt")
        comparison = compare_with_baseline(model, validation)
        cleared += comparison.clears_gate
        # The train score is a check on overfitting. It does not enter the gate.
        train_score = score_choice(complete_train, model.route(complete_train), outcome="rmse")
        rows.append(("train", f"{RUNG_NAME} seed {seed}", train_score))
        rows.append(("validation", f"{RUNG_NAME} seed {seed}", comparison.model_score))
        print(
            f"seed {seed}: {len(model.history)} of {args.max_epochs} epochs run, epoch "
            f"{model.best_epoch} kept, {model.fit_seconds:.1f} s on {model.threads} OpenMP "
            f"thread(s), {model.n_parameters} parameters",
            flush=True,
        )
    rows.append(("validation", comparison.baseline, comparison.baseline_score))

    columns = list(comparison.model_score)
    print(f"{'split':<12}{'candidate':<20}" + "".join(f"{column:>30}" for column in columns))
    for split, name, score in rows:
        values = "".join(f"{score[column]:>30.10g}" for column in columns)
        print(f"{split:<12}{name:<20}{values}")
    mean_regret = np.mean(
        [score["mean_regret"] for split, _, score in rows[:-1] if split != "train"]
    )
    print(f"mean validation regret over {len(args.seeds)} seed(s): {mean_regret:.10g}")
    print(f"baseline chosen on validation: {comparison.baseline}")
    print(
        "rung 4 clears the gate, a strictly lower mean regret on validation: "
        f"{cleared} of {len(args.seeds)} seed(s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
