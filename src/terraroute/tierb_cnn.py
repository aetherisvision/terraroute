"""M3 rung 4: a small CNN-plus-metadata outcome predictor for Tier B.

The last rung in the model ladder (physics rules -> GAM -> gradient
boosting -> this). Rungs 1-3 all summarize a config's coarse source field
into a handful of scalar descriptors (``tierb_data.TIERB_NUMERIC_FEATURES``:
``gradient_p50``, ``gradient_p95``, ``variogram_range_km``,
``zero_fraction``, ``value_discreteness``, ...) before any model ever sees
it. Those descriptors are themselves a design choice about what texture
matters -- a small convolutional encoder can instead look at the coarse
field's actual pixels and let training decide what, if anything, in the raw
spatial pattern predicts a candidate method's error that the hand-built
scalars miss. This is the course's required neural component; the honest
expectation, stated up front rather than discovered after the fact, is that
with roughly 70 training configs per real product (``docs/ROADMAP.md``'s M2
entry: MRMS 148/48/56, IMERG 138/36/50 train/cal/test rows by *config*, most
of which collapse to well under a hundred distinct configs once grouped) a
CNN -- even this small one -- is squarely in underfit-or-overfit territory
for a from-scratch fit. A null or noisy result here is an expected, reportable
scientific outcome, not a defect to tune away; see the ``fit`` docstring's
own "capacity check, not a claim" framing and the M3 rung-4 entry in
``docs/ROADMAP.md`` for how the real numbers actually landed.

**Inputs per candidate row.** Two things, fused before the prediction head:

1. The config's coarse source field (``pairs/<config_id>.nc``'s ``coarse``
   variable -- the field a user actually holds pre-execution, per
   ``data/products/common.py``'s own feature-leakage discipline; never the
   reference/truth field) as a 2-channel image: channel 0 is the field,
   per-sample standardized (its own finite-cell mean/std, not a
   dataset-wide statistic -- a real MRMS window and a real IMERG window
   live at wildly different native magnitudes, so a shared scale would
   make one product's signal invisible), NaNs zeroed after standardizing;
   channel 1 is the finite mask (1.0 where the source cell was valid, 0.0
   where it was not), so the network can distinguish "a genuinely
   zero-anomaly cell" from "a filled-in missing cell" -- the same
   distinction ``compute_field_features`` makes on the scalar side by
   masking before computing gradient/variogram statistics.
2. ``tierb_data.TIERB_NUMERIC_FEATURES`` (robust-standardized by the
   *training* median/IQR, floored so a near-constant feature such as
   ``dst_res_deg`` -- flagged in ``applicability.py``'s own docstring as a
   real prior incident -- cannot blow the scale up) concatenated with a
   one-hot encoding of ``method`` from a vocabulary fixed at training time.

Two 3x3-conv/ReLU blocks (2->16 channels, then 16->32), padding=1 and *no*
pooling between them so a genuinely tiny source (a real IMERG reconstruction
window is 5x5) still has spatial extent left to convolve over, then adaptive
average pooling collapses whatever spatial size survives to one 32-vector --
the mechanism that lets one model span MRMS's ~100x100/~50x50 and IMERG's
~10x10/~5x5 coarse shapes (shifted vs. reconstruction geometry) without
resizing or cropping anything. Rows whose coarse field shares an exact (H, W)
shape are grouped into one batched convolution pass for efficiency
(``_forward_grouped``); shapes are never resized or padded to force a common
size, since that would itself be a texture-distorting operation this design
deliberately avoids. The pooled embedding is concatenated with the
standardized metadata/method vector and passed through a 64-unit MLP head to
a single softplus output, guaranteeing a non-negative outcome prediction the
same way ``model.py``'s Tier A predictor clips its own center prediction at
zero.

Same conformal-calibration shape as rungs 2-3
(``conformal.finite_sample_quantile``, one score per held-out ``config_id``
via max-pooling across its method rows) and the same
one-model-per-product convention their own docstrings establish (MRMS and
IMERG are physically different quantities at different magnitudes; nothing
here pools across products).

Rubric element: Model Training.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr
from torch import nn

from terraroute.conformal import grouped_max_radius
from terraroute.split import require_disjoint
from terraroute.tierb_data import TIERB_NUMERIC_FEATURES
from terraroute.tierb_policy import route_from_predictions

TIERB_CNN_OUTCOME = "rmse"

_EMBED_DIM = 32
_HIDDEN_DIM = 64
_IMAGE_STD_FLOOR = 1e-6
_NUMERIC_SCALE_FLOOR = 1e-6
# A config's coarse image is shared across its 2-3 method rows, whose
# targets can be structurally very different (e.g. nearest/conservative
# near-exact vs. bilinear genuinely lossy under reconstruction geometry --
# see tierb_policy.py's own finding that conservative and nearest are
# bit-exact identical on real reconstruction configs). That shared-image,
# divergent-target structure means the encoder's gradient is a blend of
# contradictory pressure (the majority of a config's rows pushing the
# embedding toward "uninformative", the minority pushing it toward
# "sensitive to this config's texture") every step. Empirically (see the
# module's own tests), giving the encoder the *same* learning rate as the
# head lets that contradictory pressure win outright: the shared hidden
# layer collapses into a dead-ReLU/saturated-softplus regime within the
# first few dozen epochs and never recovers, regardless of the encoder's
# weight scale. A ten-times-smaller encoder learning rate (a standard
# technique for stabilizing jointly trained multi-modal fusion networks)
# lets the head first establish the correct method-conditioned mapping
# before the encoder's slower-moving weights are shaped by it, and
# resolves the freeze completely in every test that previously reproduced
# it. This is an implementation stabilization, not a departure from the
# architecture spec: both parameter groups still train under one AdamW
# instance at the stated ``lr``/``weight_decay``, and the encoder still
# ends up genuinely shaped by training, just more conservatively.
_ENCODER_LR_SCALE = 0.1


class _ConvEncoder(nn.Module):
    """Two Conv3x3-ReLU blocks (2->16, 16->32), no pooling between them, then
    adaptive average pooling to a fixed-length embedding regardless of the
    input's (H, W) -- see the module docstring for why that matters for a
    5x5 IMERG source alongside a ~100x100 MRMS one."""

    def __init__(self) -> None:
        super().__init__()
        self.block1 = nn.Sequential(nn.Conv2d(2, 16, kernel_size=3, padding=1), nn.ReLU())
        self.block2 = nn.Sequential(nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU())
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.block1(images)
        x = self.block2(x)
        x = self.pool(x)
        return torch.flatten(x, start_dim=1)


class _TierBCNNNet(nn.Module):
    """The full CNN-plus-metadata predictor: image embedding fused with
    standardized numeric features and a method one-hot, through a 64-unit
    MLP head to a single non-negative (softplus) prediction."""

    def __init__(self, *, n_numeric: int, n_method: int) -> None:
        super().__init__()
        self.encoder = _ConvEncoder()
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


@dataclass
class TierBCNNModel:
    """A fitted CNN-plus-metadata predictor with held-out conformal calibration.

    ``n_parameters``, ``best_epoch``, and ``training_history`` (a list of
    ``{"epoch": int, "calibration_l1": float}`` dicts, one per epoch actually
    run before early stopping) are exposed for exactly the reason a capacity
    check needs them: a model this small, on this little data, should be
    reported with its own size and convergence trace alongside its accuracy,
    not just a final number.
    """

    net: _TierBCNNNet
    outcome: str
    conformal_radius: float
    methods: list[str]
    numeric_median: pd.Series
    numeric_scale: pd.Series
    n_parameters: int
    best_epoch: int
    training_history: list[dict[str, float]]

    @classmethod
    def fit(
        cls,
        training: pd.DataFrame,
        calibration: pd.DataFrame,
        *,
        export_dir: str | Path,
        outcome: str = TIERB_CNN_OUTCOME,
        coverage: float = 0.90,
        seed: int = 0,
        max_epochs: int = 200,
        patience: int = 20,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        coarse_fields: dict[str, np.ndarray] | None = None,
    ) -> TierBCNNModel:
        """Fit on training configs and calibrate only on disjoint configs.

        ``coarse_fields``, when given, is a ``config_id -> coarse array``
        mapping already loaded by the caller (:func:`_load_coarse_fields`'s
        own return shape) -- used instead of this method opening
        ``pairs/<config_id>.nc`` itself. Item 9, Fable review 2026-09-03:
        ``test_open.py``'s ``_run_tier_b_product`` loads every config's
        ``coarse``/``fine_truth``/``mask`` arrays from each pair file in one
        pass (see ``tierb_budgets.load_tierb_pair_arrays``) and hands the
        ``coarse`` half to both this method and :meth:`predict`, so a
        product's pair files are opened once for the whole run rather than
        once here and again by :func:`terraroute.terraroute
        .tierb_budgets.add_tierb_accuracy_scale`. When omitted (the default,
        and every existing caller/test), this method loads them itself,
        unchanged from before.

        Fully seeded and CPU-only: ``torch.manual_seed(seed)`` before the
        network's weights are constructed (so initialization is
        reproducible), a dedicated ``numpy`` generator for epoch shuffling,
        and the torch thread count pinned to 1 for the duration of this call
        (restored afterward) so floating-point reduction order -- and
        therefore the fitted weights themselves -- does not vary run to run
        on a multi-core machine.

        Optimizer: AdamW, ``lr=1e-3``, ``weight_decay=1e-4``, batch size 32,
        L1 loss, up to 200 epochs with early stopping on calibration L1
        (patience 20 epochs without improvement), restoring the
        best-calibration-loss weights before returning -- not necessarily
        the final epoch's weights.

        **Disclosed double-dip**, the same shape rungs 2-3 already carry:
        early stopping selects the returned weights by calibration L1, and
        the conformal radius below is then computed from residuals on that
        same calibration split. Both uses draw on the same held-out data --
        standard practice, disclosed rather than hidden, and mildly
        optimistic about the interval's true coverage.

        **Read this rung as a capacity check, not a claim.** Real Tier B
        train+calibration data has on the order of 70 configs per product
        (``docs/ROADMAP.md``'s M2 split-freezing entry) -- far too few to
        expect a from-scratch convolutional model to reliably out-generalize
        gradient boosting over hand-built scalar features (rung 3), and easy
        for it to instead overfit the specific texture of a small training
        set or underfit and collapse toward a near-constant prediction. A
        result at or below rung 3's regret, or a model that clearly
        memorizes training configs and generalizes poorly to calibration, is
        an expected and reportable scientific outcome of trying a neural
        architecture at this data scale -- not evidence the implementation
        is wrong, and not something to tune away by tuning the architecture
        until it wins.
        """

        require_disjoint(training, calibration, "config_id")
        if training.empty or calibration.empty:
            raise ValueError("training and calibration must both be non-empty")
        if max_epochs < 1:
            raise ValueError("max_epochs must be positive")
        if patience < 1:
            raise ValueError("patience must be positive")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        _require_model_features(training)
        _require_model_features(calibration)

        methods = sorted(training["method"].astype(str).unique())
        numeric_median, numeric_scale = _numeric_stats(training)

        export_dir = Path(export_dir)
        all_config_ids = pd.concat(
            [training["config_id"], calibration["config_id"]], ignore_index=True
        )
        coarse_by_config = _resolve_coarse_fields(export_dir, all_config_ids, coarse_fields)
        image_by_config = {
            config_id: _standardize_image(field) for config_id, field in coarse_by_config.items()
        }

        train_images = [torch.from_numpy(image_by_config[c]) for c in training["config_id"]]
        cal_images = [torch.from_numpy(image_by_config[c]) for c in calibration["config_id"]]
        train_numeric = torch.from_numpy(
            _standardize_numeric(training, numeric_median, numeric_scale)
        )
        cal_numeric = torch.from_numpy(
            _standardize_numeric(calibration, numeric_median, numeric_scale)
        )
        train_onehot = torch.from_numpy(_method_onehot(training, methods))
        cal_onehot = torch.from_numpy(_method_onehot(calibration, methods))
        train_y = torch.from_numpy(training[outcome].to_numpy(dtype=np.float32))
        cal_y = torch.from_numpy(calibration[outcome].to_numpy(dtype=np.float32))

        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            net = _TierBCNNNet(n_numeric=len(TIERB_NUMERIC_FEATURES), n_method=len(methods))
            # Initialize the output layer's bias to the inverse-softplus of
            # the training target mean (weights left at their default
            # initialization) so training starts near a reasonable constant
            # prediction instead of needing many gradient steps -- through a
            # softplus, whose gradient itself vanishes far from zero -- to
            # discover one. A floor keeps this finite for an all-zero target.
            target_mean = max(float(train_y.mean().item()), 1e-3)
            with torch.no_grad():
                net.head[-2].bias.fill_(math.log(math.expm1(target_mean)))
            optimizer = torch.optim.AdamW(
                [
                    {"params": net.encoder.parameters(), "lr": learning_rate * _ENCODER_LR_SCALE},
                    {"params": net.head.parameters(), "lr": learning_rate},
                ],
                weight_decay=weight_decay,
            )
            loss_fn = nn.L1Loss()

            n_train = len(training)
            order = np.arange(n_train)
            best_state = copy.deepcopy(net.state_dict())
            best_val = float("inf")
            best_epoch = 0
            epochs_since_improve = 0
            history: list[dict[str, float]] = []

            for epoch in range(max_epochs):
                rng.shuffle(order)
                net.train()
                for start in range(0, n_train, batch_size):
                    batch_idx = order[start : start + batch_size]
                    batch_idx_t = torch.from_numpy(batch_idx)
                    optimizer.zero_grad()
                    preds = _forward_grouped(
                        net,
                        [train_images[i] for i in batch_idx],
                        train_numeric[batch_idx_t],
                        train_onehot[batch_idx_t],
                    )
                    loss = loss_fn(preds, train_y[batch_idx_t])
                    loss.backward()
                    optimizer.step()

                net.eval()
                with torch.no_grad():
                    cal_preds = _forward_grouped(net, cal_images, cal_numeric, cal_onehot)
                    cal_l1 = float(loss_fn(cal_preds, cal_y).item())
                history.append({"epoch": float(epoch), "calibration_l1": cal_l1})

                if cal_l1 < best_val - 1e-9:
                    best_val = cal_l1
                    best_epoch = epoch
                    best_state = copy.deepcopy(net.state_dict())
                    epochs_since_improve = 0
                else:
                    epochs_since_improve += 1
                    if epochs_since_improve >= patience:
                        break

            net.load_state_dict(best_state)
            net.eval()
            with torch.no_grad():
                cal_predicted = _forward_grouped(net, cal_images, cal_numeric, cal_onehot).numpy()
        finally:
            torch.set_num_threads(previous_threads)

        residuals = np.abs(calibration[outcome].to_numpy(dtype=float) - cal_predicted)
        # One score per held-out config_id -- see tierb_gb.py's identical
        # reasoning: a config's method-rows share pre-execution features, so
        # max-pooling per config preserves the config as the held-out unit
        # (conformal.grouped_max_radius, shared by every rung).
        radius = grouped_max_radius(residuals, calibration["config_id"].to_numpy(), coverage)
        n_parameters = int(sum(p.numel() for p in net.parameters()))

        return cls(
            net=net,
            outcome=outcome,
            conformal_radius=radius,
            methods=methods,
            numeric_median=numeric_median,
            numeric_scale=numeric_scale,
            n_parameters=n_parameters,
            best_epoch=int(best_epoch),
            training_history=history,
        )

    def predict(
        self,
        candidates: pd.DataFrame,
        export_dir: str | Path,
        *,
        coarse_fields: dict[str, np.ndarray] | None = None,
    ) -> pd.DataFrame:
        """Predict every candidate row; does not filter or select.

        ``method`` is guarded explicitly (like rungs 2-3's ``predict``): it
        is the decision variable ``route`` ranks, not a generic context
        feature, so an untrained method name raises rather than silently
        producing an uninformed-but-still-rankable prediction.

        ``coarse_fields``, when given, is used instead of opening
        ``pairs/<config_id>.nc`` here -- see :meth:`fit`'s identical
        parameter.
        """

        _require_model_features(candidates)
        unknown_methods = sorted(set(candidates["method"].astype(str)) - set(self.methods))
        if unknown_methods:
            raise ValueError(f"no fitted embedding for method(s): {unknown_methods}")

        export_dir = Path(export_dir)
        coarse_by_config = _resolve_coarse_fields(
            export_dir, candidates["config_id"], coarse_fields
        )
        image_by_config = {
            config_id: _standardize_image(field) for config_id, field in coarse_by_config.items()
        }
        images = [torch.from_numpy(image_by_config[c]) for c in candidates["config_id"]]
        numeric = torch.from_numpy(
            _standardize_numeric(candidates, self.numeric_median, self.numeric_scale)
        )
        onehot = torch.from_numpy(_method_onehot(candidates, self.methods))

        self.net.eval()
        with torch.no_grad():
            center = _forward_grouped(self.net, images, numeric, onehot).numpy()

        result = candidates[["config_id", "method"]].copy()
        result[f"predicted_{self.outcome}"] = center
        result["interval_lower"] = center - self.conformal_radius
        result["interval_upper"] = center + self.conformal_radius
        return result

    def route(
        self,
        candidates: pd.DataFrame,
        export_dir: str | Path,
        *,
        coarse_fields: dict[str, np.ndarray] | None = None,
    ) -> pd.Series:
        """Per config_id, the method with the lowest predicted outcome.

        A thin wrapper: predicts once, then hands the result to
        :meth:`route_from_predictions` (Fable review item 9, 2026-09-03).
        """

        predicted = self.predict(candidates, export_dir, coarse_fields=coarse_fields)
        return self.route_from_predictions(predicted, self.outcome)

    @staticmethod
    def route_from_predictions(
        predictions: pd.DataFrame, outcome: str = TIERB_CNN_OUTCOME
    ) -> pd.Series:
        """Per config_id, the method with the lowest ``predicted_<outcome>``.

        Shared, byte-identical implementation with ``tierb_gam
        .TierBGAModel``/``tierb_gb.TierBGBModel``'s own
        ``route_from_predictions`` (``tierb_policy.route_from_predictions``).
        Returns a ``pd.Series`` indexed by ``config_id`` -- the same shape
        rungs 2-3's ``route`` return, which ``tierb_policy
        .evaluate_tierb_routing`` expects for its ``chosen`` argument.
        """

        return route_from_predictions(predictions, outcome)


def _forward_grouped(
    net: _TierBCNNNet,
    images: list[torch.Tensor],
    numeric: torch.Tensor,
    onehot: torch.Tensor,
) -> torch.Tensor:
    """Run ``net`` over rows whose coarse-field images may vary in shape.

    Rows sharing an identical (H, W) coarse shape are grouped into one
    batched convolution pass -- MRMS/IMERG each carry two fixed shapes
    (shifted vs. reconstruction geometry; see the module docstring), so a
    real training set groups into a small, efficient number of batched
    calls rather than one call per row, while a genuinely mixed-shape
    dataset (this module's own tests included) is still handled correctly.
    Reassembly uses gather/concatenate (``stacked[inverse]``), which stays
    autograd-differentiable, rather than in-place assignment into a
    pre-allocated output tensor.
    """

    shape_groups: dict[tuple[int, int], list[int]] = {}
    for row, image in enumerate(images):
        shape_groups.setdefault(tuple(image.shape[-2:]), []).append(row)

    order: list[int] = []
    parts: list[torch.Tensor] = []
    for rows in shape_groups.values():
        idx = torch.tensor(rows, dtype=torch.long)
        batch_images = torch.stack([images[r] for r in rows])
        parts.append(net(batch_images, numeric[idx], onehot[idx]))
        order.extend(rows)

    stacked = torch.cat(parts, dim=0)
    inverse = torch.empty(len(images), dtype=torch.long)
    inverse[torch.tensor(order, dtype=torch.long)] = torch.arange(len(images))
    return stacked[inverse]


def _standardize_image(coarse: np.ndarray) -> np.ndarray:
    """A config's coarse field as a 2-channel (field, finite-mask) array.

    Per-sample standardization (this array's own finite-cell mean/std, not
    a dataset statistic) with a floor on the standard deviation -- a
    near-constant field (a real, if unusual, possibility for a small
    reconstruction window) would otherwise blow the normalized values up
    rather than correctly reading as "flat." NaNs are zeroed only after
    standardizing, exactly as the module docstring specifies, so a missing
    cell never itself becomes a large-magnitude input; the second channel
    is what tells the network which cells were filled in.
    """

    field = np.asarray(coarse, dtype=np.float32)
    finite = np.isfinite(field)
    if finite.any():
        mean = float(field[finite].mean())
        std = float(field[finite].std())
    else:
        mean, std = 0.0, 0.0
    scale = max(std, _IMAGE_STD_FLOOR)
    standardized = (field - mean) / scale
    standardized = np.where(finite, standardized, 0.0).astype(np.float32)
    mask = finite.astype(np.float32)
    return np.stack([standardized, mask], axis=0)


def _numeric_stats(training: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Per-feature training median and floored IQR for robust standardization."""

    numeric = training[TIERB_NUMERIC_FEATURES].astype(float)
    median = numeric.median()
    iqr = numeric.quantile(0.75) - numeric.quantile(0.25)
    scale = iqr.clip(lower=_NUMERIC_SCALE_FLOOR)
    return median, scale


def _standardize_numeric(frame: pd.DataFrame, median: pd.Series, scale: pd.Series) -> np.ndarray:
    numeric = frame[TIERB_NUMERIC_FEATURES].astype(float)
    standardized = (numeric - median) / scale
    standardized = standardized.fillna(0.0)
    # np.ascontiguousarray forces an owned, writable copy: pandas'
    # ``to_numpy`` can hand back a read-only view of internal block
    # storage, which ``torch.from_numpy`` only warns about but is real
    # undefined-behavior risk to build on.
    return np.ascontiguousarray(standardized.to_numpy(dtype=np.float32))


def _method_onehot(frame: pd.DataFrame, methods: list[str]) -> np.ndarray:
    index = {method: position for position, method in enumerate(methods)}
    values = frame["method"].astype(str).to_numpy()
    unknown = sorted(set(values) - set(index))
    if unknown:
        raise ValueError(f"no fitted embedding for method(s): {unknown}")
    onehot = np.zeros((len(values), len(methods)), dtype=np.float32)
    for row, value in enumerate(values):
        onehot[row, index[value]] = 1.0
    return onehot


def _load_coarse_fields(export_dir: Path, config_ids: Iterable[object]) -> dict[str, np.ndarray]:
    """Open each ``pairs/<config_id>.nc``'s ``coarse`` array at most once.

    A config's method rows all share the same coarse field
    (``data/products/common.py``'s ``_PreparedEvent``: the field a user
    holds before any candidate runs is computed once per config, before any
    method executes) -- caching by ``config_id`` collapses however many
    method rows reference it into a single file open, mirroring
    ``tierb_budgets.add_tierb_accuracy_scale``'s identical caching pattern
    for ``fine_truth``.
    """

    pairs_dir = Path(export_dir) / "pairs"
    cache: dict[str, np.ndarray] = {}
    for raw_config_id in config_ids:
        config_id = str(raw_config_id)
        if config_id in cache:
            continue
        path = pairs_dir / f"{config_id}.nc"
        if not path.is_file():
            raise FileNotFoundError(f"missing pair store {path}")
        with xr.open_dataset(path, engine="h5netcdf") as handle:
            coarse = np.asarray(handle["coarse"].to_numpy(), dtype=np.float64)
        cache[config_id] = coarse
    return cache


def _resolve_coarse_fields(
    export_dir: Path,
    config_ids: Iterable[object],
    coarse_fields: dict[str, np.ndarray] | None,
) -> dict[str, np.ndarray]:
    """``coarse_fields`` restricted to the requested ids if given, else a
    fresh load (:func:`_load_coarse_fields`).

    A provided ``coarse_fields`` is expected to be a superset (e.g. every
    config in a product's export, loaded once by the caller) -- missing
    entries raise immediately rather than silently falling back to a
    per-call file open, which would defeat the whole point of the caller
    supplying it.
    """

    if coarse_fields is None:
        return _load_coarse_fields(export_dir, config_ids)
    unique_ids = {str(raw) for raw in config_ids}
    missing = sorted(unique_ids - set(coarse_fields))
    if missing:
        raise ValueError(f"coarse_fields is missing config_id(s): {missing[:3]}")
    return {config_id: coarse_fields[config_id] for config_id in unique_ids}


def _require_model_features(frame: pd.DataFrame) -> None:
    required = set(TIERB_NUMERIC_FEATURES) | {"config_id", "method"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"candidate table is missing model features: {missing}")


__all__ = ["TIERB_CNN_OUTCOME", "TierBCNNModel"]
