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
from types import MappingProxyType
from typing import Literal

import h5py
import numpy as np
import pandas as pd
import torch
from torch import nn

from terraroute.compute_threads import fit_threads
from terraroute.study.baselines.additive import compare_with_baseline
from terraroute.study.baselines.physics_rule import (
    PhysicalConstraints,
    admissible_row_mask,
    complete_configs,
    pool_frames,
    score_choice,
)
from terraroute.study.features.frame import (
    LADDER_NUMERIC_INPUTS,
    SCHEMA_08_NUMERIC_INPUTS,
    LadderFrame,
    load_ladder_frame,
)

# The network and its helpers are private names of the September module. Importing them
# keeps the architecture one definition, and that module is not edited for this rung.
from terraroute.tierb_cnn import (
    _EMBED_DIM,
    _ENCODER_LR_SCALE,
    _HIDDEN_DIM,
    _IMAGE_STD_FLOOR,
    _NUMERIC_SCALE_FLOOR,
    _method_onehot,
    _standardize_image,
    _TierBCNNNet,
)

InputMode = Literal["scalar_mask", "scalar_metric", "vector_mask"]
LrSchedule = Literal["constant", "cosine"]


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
WAVE1_EPOCH_RANGE: tuple[int, int] = (120, 150)
WAVE1_MAX_EPOCHS = 150
WAVE1_MIN_LR_RATIO = 0.01
SEEDS = (0, 1, 2)
_SAVE_FORMAT = 1
_SAVE_FORMAT_MULTICHANNEL = 2
_ALLOWED_SAVE_FORMATS = (_SAVE_FORMAT, _SAVE_FORMAT_MULTICHANNEL)
INPUT_MODES: tuple[InputMode, ...] = ("scalar_mask", "scalar_metric", "vector_mask")
INPUT_MODE_CHANNELS = MappingProxyType(
    {"scalar_mask": 2, "scalar_metric": 4, "vector_mask": 3}
)


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Resolve ``cuda`` when available (falling back gracefully to ``cpu`` in CI).

    * ``None`` or ``"auto"`` selects ``cuda`` if ``torch.cuda.is_available()`` else ``cpu``.
    * Explicit ``"cuda"`` / ``"cuda:<idx>"`` fails closed with ``RuntimeError`` when no CUDA
      device is available.
    * Explicit ``"cpu"`` forces CPU execution even on GPU hosts.
    """
    if device is None or (isinstance(device, str) and device.strip().lower() == "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA device {str(resolved)!r} requested, but torch.cuda.is_available() is False"
        )
    return resolved


class _MultiChannelConvEncoder(nn.Module):
    """Multi-channel Conv3x3-ReLU encoder preserving tiny spatial grids via no pooling."""

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.block1 = nn.Sequential(nn.Conv2d(in_channels, 16, kernel_size=3, padding=1), nn.ReLU())
        self.block2 = nn.Sequential(nn.Conv2d(16, _EMBED_DIM, kernel_size=3, padding=1), nn.ReLU())
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.block1(images)
        x = self.block2(x)
        x = self.pool(x)
        return torch.flatten(x, start_dim=1)


class _MultiChannelCNNNet(nn.Module):
    """Wave-1 multi-channel CNN-plus-metadata network for 3- or 4-channel inputs."""

    def __init__(self, *, in_channels: int, n_numeric: int, n_method: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.encoder = _MultiChannelConvEncoder(in_channels)
        head_in = _EMBED_DIM + n_numeric + n_method
        self.head = nn.Sequential(
            nn.Linear(head_in, _HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(_HIDDEN_DIM, 1),
            nn.Softplus(),
        )

    def forward(
        self, images: torch.Tensor, numeric: torch.Tensor, onehot: torch.Tensor
    ) -> torch.Tensor:
        embed = self.encoder(images)
        fused = torch.cat([embed, numeric, onehot], dim=1)
        return self.head(fused).squeeze(-1)


def _build_network(*, in_channels: int, n_numeric: int, n_method: int) -> nn.Module:
    if in_channels == 2:
        return _TierBCNNNet(n_numeric=n_numeric, n_method=n_method)
    return _MultiChannelCNNNet(in_channels=in_channels, n_numeric=n_numeric, n_method=n_method)


def held_out_for_stopping(family: str) -> bool:
    """Whether a train family is kept out of the weights and read by the stopping rule."""
    digest = hashlib.sha256(f"{STOPPING_SALT}:{family}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < STOPPING_SHARE


def _complete_inputs(
    frame: LadderFrame, *, numeric_cols: tuple[str, ...] = LADDER_NUMERIC_INPUTS
) -> pd.DataFrame:
    """The numeric inputs and the method, refused when any value is missing."""
    used = frame.inputs[[*numeric_cols, "method"]]
    missing = used.columns[used.isna().any()].tolist()
    if missing:
        raise ValueError(f"input(s) {missing} are missing on some rows")
    return used


def _read_h5_array(pair: h5py.File, name: str, path: Path) -> np.ndarray:
    stored = pair[name]
    if "scale_factor" in stored.attrs or "add_offset" in stored.attrs:
        raise ValueError(f"the {name} field of {path} is packed and is not read here")
    values = stored[()].astype(float)
    fill = stored.attrs.get("_FillValue")
    if fill is not None:
        values[values == np.asarray(fill).item()] = np.nan
    return values


def read_coarse(path: Path) -> np.ndarray:
    """The ``coarse`` variable of one pair file, with its fill value as NaN.

    The file is read through h5py, which takes about 2 ms a file where opening
    it as an xarray dataset takes about 100 ms. A packed variable is refused,
    since nothing here unpacks it.
    """
    with h5py.File(path, "r") as pair:
        return _read_h5_array(pair, "coarse", path)


def read_vector_coarse(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read two-component coarse vector fields ``(u_coarse, v_coarse)`` from a pair file."""
    with h5py.File(path, "r") as pair:
        if "u_coarse" in pair and "v_coarse" in pair:
            u = _read_h5_array(pair, "u_coarse", path)
            v = _read_h5_array(pair, "v_coarse", path)
        elif "u" in pair and "v" in pair:
            u = _read_h5_array(pair, "u", path)
            v = _read_h5_array(pair, "v", path)
        else:
            raise ValueError(
                f"{path} lacks vector coarse variables ('u_coarse'/'v_coarse' or 'u'/'v')"
            )
    if u.ndim != 2 or v.ndim != 2 or u.shape != v.shape:
        raise ValueError(
            f"{path} vector components must be matching 2-D arrays, got {u.shape}, {v.shape}"
        )
    return u, v


def _metric_channel(
    spacing: np.ndarray | float, shape: tuple[int, int], name: str
) -> np.ndarray:
    arr = np.asarray(spacing, dtype=np.float32)
    if arr.ndim == 0:
        val = float(arr.item())
        if not np.isfinite(val) or val < 0.0:
            raise ValueError(f"{name} must be finite and non-negative, got {val}")
        return np.full(shape, math.log1p(val), dtype=np.float32)
    if arr.shape != shape:
        raise ValueError(f"{name} shape {arr.shape} does not match coarse shape {shape}")
    if not np.isfinite(arr).all() or (arr < 0.0).any():
        raise ValueError(f"{name} contains non-finite or negative cell spacings")
    return np.log1p(arr).astype(np.float32)


def build_scalar_metric_image(
    coarse: np.ndarray, *, dx_km: np.ndarray | float, dy_km: np.ndarray | float
) -> np.ndarray:
    """Build a 4-channel ``[field, mask, dx_km, dy_km]`` tensor for a scalar coarse grid.

    Channels 0 and 1 match :func:`_standardize_image` exactly; channels 2 and 3
    carry ``log1p(dx_km)`` and ``log1p(dy_km)`` in kilometres so the encoder
    observes local anisotropic metric spacing directly on projected or variable
    grids.
    """
    base = _standardize_image(coarse)
    shape = (base.shape[1], base.shape[2])
    dx_ch = _metric_channel(dx_km, shape, "dx_km")
    dy_ch = _metric_channel(dy_km, shape, "dy_km")
    return np.concatenate([base, dx_ch[None, :, :], dy_ch[None, :, :]], axis=0)


def build_vector_mask_image(u_coarse: np.ndarray, v_coarse: np.ndarray) -> np.ndarray:
    """Build a 3-channel ``[u, v, mask]`` tensor using joint isotropic speed scaling.

    Joint vector dispersion ``sqrt(mean((u - u_bar)^2 + (v - v_bar)^2))``
    preserves wind direction and relative component ratios across ``u`` and
    ``v`` while normalizing magnitude across regimes.
    """
    u = np.asarray(u_coarse, dtype=np.float32)
    v = np.asarray(v_coarse, dtype=np.float32)
    if u.ndim != 2 or v.ndim != 2 or u.shape != v.shape:
        raise ValueError(
            f"u_coarse and v_coarse must be matching 2-D arrays, got {u.shape}, {v.shape}"
        )
    finite = np.isfinite(u) & np.isfinite(v)
    if finite.any():
        u_mean = float(u[finite].mean())
        v_mean = float(v[finite].mean())
        disp = float(np.sqrt(np.mean((u[finite] - u_mean) ** 2 + (v[finite] - v_mean) ** 2)))
    else:
        u_mean, v_mean, disp = 0.0, 0.0, 0.0
    scale = max(disp, _IMAGE_STD_FLOOR)
    u_std = np.where(finite, (u - u_mean) / scale, 0.0).astype(np.float32)
    v_std = np.where(finite, (v - v_mean) / scale, 0.0).astype(np.float32)
    mask = finite.astype(np.float32)
    return np.stack([u_std, v_std, mask], axis=0)


def _read_optional_metric_spacings(
    path: Path, *, fallback_dx_km: float, fallback_dy_km: float
) -> tuple[np.ndarray | float, np.ndarray | float]:
    with h5py.File(path, "r") as pair:
        dx = _read_h5_array(pair, "dx_km", path) if "dx_km" in pair else fallback_dx_km
        dy = _read_h5_array(pair, "dy_km", path) if "dy_km" in pair else fallback_dy_km
    return dx, dy


def _images(
    fields: Mapping[str, Path],
    configs: pd.Series,
    *,
    input_mode: InputMode = "scalar_mask",
    inputs_table: pd.DataFrame | None = None,
) -> list[torch.Tensor]:
    """The standardised coarse image tensor of every row's config, each pair file opened once."""
    if input_mode not in INPUT_MODE_CHANNELS:
        raise ValueError(f"unknown input_mode {input_mode!r}; expected one of {INPUT_MODES}")
    unnamed = sorted(set(configs) - set(fields))
    if unnamed:
        raise ValueError(
            f"no pair file is named for {len(unnamed)} config(s), the first being {unnamed[0]}"
        )
    by_config: dict[str, torch.Tensor] = {}
    if input_mode == "scalar_mask":
        by_path: dict[Path, torch.Tensor] = {}
        for path in dict.fromkeys(fields[config] for config in configs.unique()):
            by_path[path] = torch.from_numpy(_standardize_image(read_coarse(path)))
        return [by_path[fields[config]] for config in configs]

    if input_mode == "vector_mask":
        by_path = {}
        for path in dict.fromkeys(fields[config] for config in configs.unique()):
            u_coarse, v_coarse = read_vector_coarse(path)
            by_path[path] = torch.from_numpy(build_vector_mask_image(u_coarse, v_coarse))
        return [by_path[fields[config]] for config in configs]

    # input_mode == "scalar_metric": [field, mask, dx_km, dy_km]
    if inputs_table is None:
        raise ValueError("input_mode='scalar_metric' requires inputs_table for fallback dx/dy_km")
    for config in configs.unique():
        path = fields[config]
        first_pos = int(np.flatnonzero((configs == config).to_numpy())[0])
        dx_fallback = float(inputs_table["src_dx_km"].iloc[first_pos])
        dy_fallback = float(inputs_table["src_dy_km"].iloc[first_pos])
        dx_km, dy_km = _read_optional_metric_spacings(
            path, fallback_dx_km=dx_fallback, fallback_dy_km=dy_fallback
        )
        coarse = read_coarse(path)
        by_config[str(config)] = torch.from_numpy(
            build_scalar_metric_image(coarse, dx_km=dx_km, dy_km=dy_km)
        )
    return [by_config[str(config)] for config in configs]


def _standardised(
    used: pd.DataFrame, numeric: tuple[str, ...], center: pd.Series, scale: pd.Series
) -> torch.Tensor:
    values = (used[list(numeric)].astype(float) - center) / scale
    return torch.tensor(values.to_numpy(dtype=np.float32))


def _forward_grouped_device(
    net: nn.Module,
    images: list[torch.Tensor],
    numeric: torch.Tensor,
    onehot: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Device-aware grouped forward pass supporting variable ``(H, W)`` shapes on CPU or CUDA."""
    shape_groups: dict[tuple[int, int], list[int]] = {}
    for row, image in enumerate(images):
        shape_groups.setdefault(tuple(image.shape[-2:]), []).append(row)

    order: list[int] = []
    parts: list[torch.Tensor] = []
    for rows in shape_groups.values():
        idx = torch.tensor(rows, dtype=torch.long, device=numeric.device)
        batch_images = torch.stack([images[r] for r in rows]).to(device)
        parts.append(net(batch_images, numeric[idx].to(device), onehot[idx].to(device)))
        order.extend(rows)

    stacked = torch.cat(parts, dim=0)
    inverse = torch.empty(len(images), dtype=torch.long, device=stacked.device)
    inverse[torch.tensor(order, dtype=torch.long, device=stacked.device)] = torch.arange(
        len(images), device=stacked.device
    )
    return stacked[inverse]


def _forward(
    net: nn.Module,
    images: list[torch.Tensor],
    numeric: torch.Tensor,
    onehot: torch.Tensor,
    rows: np.ndarray,
) -> torch.Tensor:
    """The network's output on the rows at the positions ``rows``, a bounded number at a time."""
    device = next(net.parameters()).device
    parts = []
    for start in range(0, len(rows), _ROWS_PER_PASS):
        piece = rows[start : start + _ROWS_PER_PASS]
        piece_idx = torch.as_tensor(piece, dtype=torch.long, device=numeric.device)
        parts.append(
            _forward_grouped_device(
                net,
                [images[row] for row in piece],
                numeric[piece_idx],
                onehot[piece_idx],
                device,
            )
        )
    return torch.cat(parts)


@dataclass(frozen=True)
class FamilyBootstrapCI:
    """Whole-family cluster bootstrap confidence interval for routing regret or skill."""

    estimate: float
    ci_lower: float
    ci_upper: float
    n_families: int
    n_configs: int
    n_resamples: int
    alpha: float
    seed: int
    unit: str = "family"


def _per_config_regret(
    frame: LadderFrame,
    chosen: pd.Series,
    *,
    outcome: str,
    constraints: PhysicalConstraints | None,
    infeasible_penalty: float | None,
) -> pd.Series:
    config = frame.keys["config_id"]
    if frame.outcomes[outcome].isna().any():
        raise ValueError(f"{outcome} is not a number on some rows")
    missing = sorted(set(config) - set(chosen.index))
    if missing:
        raise ValueError(f"the routing names no method for {len(missing)} config(s): {missing[:3]}")
    picked = frame.inputs["method"] == config.map(chosen)
    if not picked.groupby(config).any().all():
        raise ValueError("the routing names a method with no row on some config(s)")
    chosen_outcomes = frame.outcomes.loc[picked, outcome].set_axis(config[picked])

    if constraints is None:
        oracle = frame.outcomes[outcome].groupby(config).min()
        return (chosen_outcomes - oracle).rename("regret")

    feasible = admissible_row_mask(frame, constraints=constraints, include_outcome_budgets=True)
    feasible_by_cfg = feasible.groupby(config).any()
    if not feasible_by_cfg.any():
        raise ValueError("no config has any physically and budget-admissible candidate row")
    eval_cfgs = feasible_by_cfg.index[feasible_by_cfg]
    oracle = frame.outcomes.loc[feasible, outcome].groupby(config.loc[feasible]).min()
    worst = frame.outcomes[outcome].groupby(config).max()
    chosen_feas = feasible.loc[picked].set_axis(config[picked])

    regrets = {}
    for cfg in eval_cfgs:
        opt = float(oracle.loc[cfg])
        if bool(chosen_feas.loc[cfg]):
            regrets[cfg] = float(chosen_outcomes.loc[cfg]) - opt
        elif infeasible_penalty is not None:
            regrets[cfg] = float(infeasible_penalty)
        else:
            regrets[cfg] = max(float(worst.loc[cfg]) - opt, opt, 1.0)
    return pd.Series(regrets, dtype=float, name="regret")


def family_cluster_bootstrap_ci(
    frame: LadderFrame,
    chosen: pd.Series,
    *,
    comparator: pd.Series | None = None,
    outcome: str = "rmse",
    constraints: PhysicalConstraints | None = None,
    infeasible_penalty: float | None = None,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> FamilyBootstrapCI:
    """Compute a whole-family cluster bootstrap CI for mean regret or paired skill gain.

    When ``comparator`` is ``None``, estimates mean regret of ``chosen``. When
    ``comparator`` is supplied, estimates paired excess skill
    ``mean(regret(comparator) - regret(chosen))`` (positive favors ``chosen``).
    Resampling is strictly over whole ``family`` clusters, never individual
    rows or configs.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1); got {alpha}")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1; got {n_resamples}")

    regret_chosen = _per_config_regret(
        frame,
        chosen,
        outcome=outcome,
        constraints=constraints,
        infeasible_penalty=infeasible_penalty,
    )
    if comparator is not None:
        regret_comp = _per_config_regret(
            frame,
            comparator,
            outcome=outcome,
            constraints=constraints,
            infeasible_penalty=infeasible_penalty,
        )
        per_config = (regret_comp.loc[regret_chosen.index] - regret_chosen).rename("skill_gain")
    else:
        per_config = regret_chosen

    cfg_family = frame.keys.drop_duplicates("config_id").set_index("config_id")["family"]
    aligned_family = cfg_family.loc[per_config.index]
    fam_names = sorted(aligned_family.unique())
    k_families = len(fam_names)
    if k_families < 2:
        raise ValueError(f"family-cluster bootstrap requires at least 2 families, got {k_families}")

    fam_sums = per_config.groupby(aligned_family).sum().reindex(fam_names).to_numpy(dtype=float)
    fam_counts = per_config.groupby(aligned_family).size().reindex(fam_names).to_numpy(dtype=float)

    estimate = float(fam_sums.sum() / fam_counts.sum())
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, k_families, size=(n_resamples, k_families))
    # Count family multiplicities per resample row without Python loops over resamples.
    boot_stats = np.empty(n_resamples, dtype=float)
    for b in range(n_resamples):
        weights = np.bincount(draws[b], minlength=k_families).astype(float)
        boot_stats[b] = float((weights @ fam_sums) / (weights @ fam_counts))

    lower, upper = np.percentile(
        boot_stats, [100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)], method="linear"
    )
    return FamilyBootstrapCI(
        estimate=estimate,
        ci_lower=float(lower),
        ci_upper=float(upper),
        n_families=k_families,
        n_configs=int(len(per_config)),
        n_resamples=n_resamples,
        alpha=alpha,
        seed=seed,
    )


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
    device: str = "cpu"
    lr_schedule: LrSchedule = "constant"
    input_mode: InputMode = "scalar_mask"
    in_channels: int = 2
    lr_history: tuple[float, ...] = ()
    numeric_inputs: tuple[str, ...] = LADDER_NUMERIC_INPUTS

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
        device: str | torch.device | None = None,
        lr_schedule: LrSchedule = "constant",
        min_lr_ratio: float = WAVE1_MIN_LR_RATIO,
        input_mode: InputMode = "scalar_mask",
        include_schema_08: bool = False,
    ) -> CnnModel:
        """Fit on a frame of train rows only. Any other row, or a missing input, is refused.

        ``fields`` names the pair file of every config the model will fit or predict.
        ``device=None`` (or ``"auto"``) places tensors/models on CUDA when available
        and falls back cleanly to CPU in CI.
        """
        started = time.perf_counter()
        if lr_schedule not in ("constant", "cosine"):
            raise ValueError(
                f"unknown lr_schedule {lr_schedule!r}; expected 'constant' or 'cosine'"
            )
        if not (0.0 <= min_lr_ratio <= 1.0):
            raise ValueError(f"min_lr_ratio must lie in [0, 1]; got {min_lr_ratio}")
        if input_mode not in INPUT_MODE_CHANNELS:
            raise ValueError(f"unknown input_mode {input_mode!r}; expected one of {INPUT_MODES}")

        if train.keys.empty:
            raise ValueError("the training frame is empty")
        other = sorted(set(train.keys["split"]) - {"train"})
        if other:
            raise ValueError(f"the model is fitted on train rows only, got rows of {other}")
        numeric_cols = SCHEMA_08_NUMERIC_INPUTS if include_schema_08 else LADDER_NUMERIC_INPUTS
        used = _complete_inputs(train, numeric_cols=numeric_cols)
        if train.outcomes[outcome].isna().any():
            raise ValueError(f"{outcome} is not a number on some training rows")
        held_out = train.keys["family"].map(held_out_for_stopping).to_numpy(dtype=bool)
        if held_out.all() or not held_out.any():
            raise ValueError(
                "the stopping rule needs train families on both of its sides, and "
                f"{int(held_out.sum())} of {len(held_out)} rows are held out for stopping"
            )
        fit_rows, stop_rows = np.flatnonzero(~held_out), np.flatnonzero(held_out)

        values = used.loc[~held_out, list(numeric_cols)].astype(float)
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

        resolved_device = resolve_device(device)
        in_channels = INPUT_MODE_CHANNELS[input_mode]
        fields = dict(fields)
        images = _images(
            fields,
            train.keys["config_id"],
            input_mode=input_mode,
            inputs_table=train.inputs,
        )
        numeric_tensor = _standardised(used, numeric, center, scale).to(resolved_device)
        onehot_tensor = torch.from_numpy(_method_onehot(used, methods)).to(resolved_device)
        target = torch.from_numpy(train.outcomes[outcome].to_numpy(dtype=np.float32)).to(
            resolved_device
        )

        with _torch_fit_threads(len(used)) as threads:
            torch.manual_seed(seed)
            if resolved_device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
            shuffler = np.random.default_rng(seed)
            net = _build_network(
                in_channels=in_channels, n_numeric=len(numeric), n_method=len(methods)
            ).to(resolved_device)
            # The output starts at the mean target, as in September, so the softplus is not
            # left to find it from zero.
            start = max(float(target[fit_rows].mean().item()), 1e-3)
            with torch.no_grad():
                net.head[-2].bias.fill_(math.log(math.expm1(start)))
            optimizer = torch.optim.AdamW(
                [
                    {"params": net.encoder.parameters(), "lr": learning_rate * _ENCODER_LR_SCALE},
                    {"params": net.head.parameters(), "lr": learning_rate},
                ],
                weight_decay=weight_decay,
            )
            scheduler = (
                torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=max(max_epochs, 1),
                    eta_min=learning_rate * min_lr_ratio,
                )
                if lr_schedule == "cosine"
                else None
            )
            loss = nn.L1Loss()
            best_state, best, best_epoch, stale = copy.deepcopy(net.state_dict()), math.inf, 0, 0
            history: list[float] = []
            lr_history: list[float] = []
            for epoch in range(max_epochs):
                lr_history.append(float(optimizer.param_groups[1]["lr"]))
                shuffler.shuffle(fit_rows)
                for first in range(0, len(fit_rows), batch_size):
                    batch = fit_rows[first : first + batch_size]
                    batch_idx = torch.as_tensor(batch, dtype=torch.long, device=resolved_device)
                    optimizer.zero_grad()
                    preds = _forward(net, images, numeric_tensor, onehot_tensor, batch)
                    loss(preds, target[batch_idx]).backward()
                    optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                with torch.no_grad():
                    stop_idx = torch.as_tensor(stop_rows, dtype=torch.long, device=resolved_device)
                    stopping = loss(
                        _forward(net, images, numeric_tensor, onehot_tensor, stop_rows),
                        target[stop_idx],
                    )
                history.append(float(stopping.item()))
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
            device=str(resolved_device),
            lr_schedule=lr_schedule,
            input_mode=input_mode,
            in_channels=in_channels,
            lr_history=tuple(lr_history),
            numeric_inputs=numeric_cols,
        )

    @classmethod
    def fit_wave1(
        cls,
        train: LadderFrame,
        fields: Mapping[str, Path],
        *,
        outcome: str = "rmse",
        seed: int = 0,
        max_epochs: int = WAVE1_MAX_EPOCHS,
        patience: int = 30,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        device: str | torch.device | None = "auto",
        min_lr_ratio: float = WAVE1_MIN_LR_RATIO,
        input_mode: InputMode = "scalar_metric",
        include_schema_08: bool = False,
    ) -> CnnModel:
        """Wave-1 preset: CUDA-ready ``120-150`` epoch cosine LR CNN with multi-channel inputs."""
        return cls.fit(
            train,
            fields,
            outcome=outcome,
            seed=seed,
            max_epochs=max_epochs,
            patience=patience,
            batch_size=batch_size,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            device=device,
            lr_schedule="cosine",
            min_lr_ratio=min_lr_ratio,
            input_mode=input_mode,
            include_schema_08=include_schema_08,
        )

    def predict(self, frame: LadderFrame) -> pd.Series:
        """The predicted outcome of every row.

        A missing input, an unseen method or a config with no pair file raises.
        """
        used = _complete_inputs(frame, numeric_cols=self.numeric_inputs)
        # The one-hot refuses a method the fit did not see, so it is built before a file is read.
        target_device = next(self.net.parameters()).device
        onehot = torch.from_numpy(_method_onehot(used, self.methods)).to(target_device)
        images = _images(
            self.fields,
            frame.keys["config_id"],
            input_mode=self.input_mode,
            inputs_table=frame.inputs,
        )
        numeric = _standardised(used, self.numeric, self.center, self.scale).to(target_device)
        with _torch_fit_threads(len(used)), torch.no_grad():
            predicted = _forward(self.net, images, numeric, onehot, np.arange(len(used)))
        return pd.Series(
            predicted.detach().cpu().numpy().astype(float),
            index=frame.inputs.index,
            name=f"predicted_{self.outcome}",
        )

    def save(self, path: Path) -> None:
        """Write the weights and what a prediction needs, as tensors, lists and numbers.

        Weights are moved to CPU before serialization so GPU-trained models load
        portably on CPU CI runners. The pair files are not written; they are named
        again at :meth:`load`.
        """
        fmt = _SAVE_FORMAT if self.input_mode == "scalar_mask" else _SAVE_FORMAT_MULTICHANNEL
        cpu_state = {k: v.detach().cpu() for k, v in self.net.state_dict().items()}
        payload: dict[str, object] = {
            "format": fmt,
            "state": cpu_state,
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
        }
        if fmt == _SAVE_FORMAT_MULTICHANNEL or self.lr_schedule != "constant":
            payload.update(
                {
                    "input_mode": self.input_mode,
                    "in_channels": self.in_channels,
                    "lr_schedule": self.lr_schedule,
                    "lr_history": list(self.lr_history),
                    "numeric_inputs": list(self.numeric_inputs),
                }
            )
        torch.save(payload, path)

    @classmethod
    def load(
        cls,
        path: Path,
        fields: Mapping[str, Path],
        *,
        device: str | torch.device | None = None,
    ) -> CnnModel:
        """Read a saved model. ``fields`` names the pair file of every config it will predict.

        A file of another format, or one that reads an input the ladder does not have, is
        refused.
        """
        resolved_device = resolve_device(device)
        saved = torch.load(path, map_location=resolved_device, weights_only=True)
        fmt = saved.get("format")
        if fmt not in _ALLOWED_SAVE_FORMATS:
            raise ValueError(
                f"{path} is not a rung 4 model of format {_SAVE_FORMAT} or "
                f"{_SAVE_FORMAT_MULTICHANNEL}"
            )
        numeric = tuple(saved["numeric"])
        allowed_inputs = set(SCHEMA_08_NUMERIC_INPUTS)
        unknown = sorted(set(numeric) - allowed_inputs)
        if unknown:
            raise ValueError(f"{path} reads input(s) {unknown}, which the ladder does not have")
        input_mode: InputMode = saved.get("input_mode", "scalar_mask")
        in_channels = int(saved.get("in_channels", INPUT_MODE_CHANNELS[input_mode]))
        numeric_inputs = tuple(saved.get("numeric_inputs", LADDER_NUMERIC_INPUTS))
        net = _build_network(
            in_channels=in_channels,
            n_numeric=len(numeric),
            n_method=len(saved["methods"]),
        ).to(resolved_device)
        net.load_state_dict(saved["state"])
        return cls(
            net=net,
            fields=dict(fields),
            numeric=numeric,
            center=pd.Series(saved["center"].detach().cpu().numpy(), index=list(numeric)),
            scale=pd.Series(saved["scale"].detach().cpu().numpy(), index=list(numeric)),
            methods=tuple(saved["methods"]),
            outcome=saved["outcome"],
            threads=saved["threads"],
            fit_seconds=saved["fit_seconds"],
            stopping_families=tuple(saved["stopping_families"]),
            best_epoch=saved["best_epoch"],
            history=tuple(saved["history"]),
            device=str(resolved_device),
            lr_schedule=saved.get("lr_schedule", "constant"),
            input_mode=input_mode,
            in_channels=in_channels,
            lr_history=tuple(saved.get("lr_history", ())),
            numeric_inputs=numeric_inputs,
        )

    def route(
        self, frame: LadderFrame, *, constraints: PhysicalConstraints | None = None
    ) -> pd.Series:
        """Per config, the method with the lowest prediction among the config's rows.

        On tied predictions the config's first row wins. When ``constraints``
        is supplied, inadmissible rows are masked before selection.
        """
        predicted = self.predict(frame)
        if constraints is not None:
            admissible = admissible_row_mask(
                frame, constraints=constraints, include_outcome_budgets=False
            )
            has_adm = admissible.groupby(frame.keys["config_id"]).any()
            if not has_adm.all():
                none_left = sorted(has_adm.index[~has_adm])
                raise ValueError(
                    f"{len(none_left)} config(s) have no physically admissible candidate: "
                    f"{none_left[:3]}"
                )
            predicted = predicted.where(admissible, np.inf)
        lowest = predicted.groupby(frame.keys["config_id"]).idxmin()
        return frame.inputs["method"].loc[lowest].set_axis(lowest.index)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fit the CNN on the train rows of one estate's exports, once per seed, "
        "and compare each routing with the baseline chosen on validation."
    )
    parser.add_argument("exports", nargs="+", type=Path, help="export directories of one estate")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument(
        "--device",
        default="auto",
        help="execution device: 'auto' (cuda if available else cpu), 'cuda', or 'cpu'",
    )
    parser.add_argument(
        "--lr-schedule",
        choices=("constant", "cosine"),
        default="constant",
        help="learning-rate schedule (Wave 1 uses 'cosine' over 120-150 epochs)",
    )
    parser.add_argument(
        "--input-mode",
        choices=INPUT_MODES,
        default="scalar_mask",
        help="image channel mode: 'scalar_mask', 'scalar_metric', or 'vector_mask'",
    )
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
        model = CnnModel.fit(
            train,
            fields,
            seed=seed,
            max_epochs=args.max_epochs,
            device=args.device,
            lr_schedule=args.lr_schedule,
            input_mode=args.input_mode,
        )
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
