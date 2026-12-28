"""Phase 4: one-sided conformalized quantile regression on the log error (Section 4.6).

The primary score of Section 4.6 (Romano et al., 2019, Theorem 2). With
``y = log(E + epsilon)`` and ``q`` the upper quantile fitted on train rows
(``upper_quantile``), each calibration row scores ``y - q``, each unit of
exchangeability keeps the maximum over its rows, and the correction is the
finite-sample quantile of those unit maxima. ``conformal.grouped_max_radius``
computes both steps, so this score, the locally weighted score and the
constant radius share one pooling and one rank rule. The bound at a new row
is ``exp(q + correction) - epsilon`` in error units. For a new unit
exchangeable with the calibration units, every one of its rows has an error
at or below its bound with probability at least the coverage.

For Wave 1 (AMS *AIES*), this module enforces **strictly one-sided upper
conformity scores** everywhere:

* :func:`conformity_scores` computes the signed log-quantile excess
  ``log(E + epsilon) - q`` (never ``|log(E + epsilon) - q|``).
* :func:`one_sided_residual_scores` and :class:`OneSidedResidualBound` compute
  strictly signed upper residual scores ``E - y_hat`` (or
  ``(E - y_hat) / spread``), eliminating Study 1's unsigned absolute-vs-signed
  calibration mismatch on skewed precipitation fields.
* :class:`SplitFamilyCqr` enforces strictly held-out family-grouped split CQR
  on coarse physical strata (``K_g >= 30`` families per stratum, failing closed
  or coarsening cleanly by ancillary counts), refusing any overlap between
  training and calibration families and never pooling calibration or test rows
  into base model training (and never using K-fold CV+ cross-fitting).

The correction is negative when the fitted quantile or point model already
over-covers. It is ``+inf`` when too few units or families remain, and the
bound is then ``+inf`` at every row, which means validate first. The bound is
not clipped at zero.

The caller supplies every fitted quantile in :func:`conformity_scores` and
:meth:`CqrUpperBound.calibrate`. Nothing there fits one, because nothing that
enters a calibration score may be fitted on the calibration events. Inputs are
paired by position, so Series must share one index.

The boundary refuses with ``ValueError``, as ``locally_weighted`` does, an
error that is negative or not finite, a missing unit id, arrays of different
lengths or of more than one dimension, and Series whose indexes differ. It
also refuses a fitted quantile that is not finite, an epsilon that is not
positive and finite, and a correction that is NaN or ``-inf`` on direct
construction.

Rubric element: Model Training.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from terraroute.conformal import grouped_max_radius
from terraroute.study.calibration.hierarchical import (
    GLOBAL_STRATUM,
    MIN_STRATUM_FAMILIES,
    StratifiedFamilyQuantile,
    UndersizedPolicy,
    family_quantile,
    stratified_family_quantile,
)
from terraroute.study.calibration.locally_weighted import (
    _as_one_dimensional,
    _as_spreads,
    _require_one_index,
)
from terraroute.study.calibration.upper_quantile import UpperQuantile, log_error
from terraroute.study.features.frame import LadderFrame


def conformity_scores(
    *,
    errors: np.ndarray | pd.Series,
    quantiles: np.ndarray | pd.Series,
    unit_ids: np.ndarray | pd.Series,
    epsilon: float,
) -> np.ndarray:
    """Strictly one-sided signed ``log(E + epsilon) - q`` per row, in log units.

    ``unit_ids`` are checked here and not used, so that every caller pools
    scores whose rows all have a unit.
    """
    _require_one_index(errors, quantiles, unit_ids)
    log_errors = log_error(_as_one_dimensional(errors, "errors", dtype=float), epsilon)
    fitted = _as_finite_quantiles(quantiles)
    unit_ids = _as_one_dimensional(unit_ids, "unit_ids")
    if not len(log_errors) == len(fitted) == len(unit_ids):
        raise ValueError("errors, quantiles and unit_ids must be the same length")
    if pd.isna(unit_ids).any():
        raise ValueError("unit_ids must not be missing, since grouping would drop those rows")
    return log_errors - fitted


def one_sided_residual_scores(
    *,
    errors: np.ndarray | pd.Series,
    predictions: np.ndarray | pd.Series,
    unit_ids: np.ndarray | pd.Series,
    spreads: np.ndarray | pd.Series | None = None,
) -> np.ndarray:
    """Strictly one-sided signed upper excess ``E - y_hat`` (or ``(E - y_hat) / spread``).

    Never takes ``abs(E - y_hat)``: negative scores are preserved when the
    point prediction over-predicts the realized error, fixing Study 1's
    unsigned-calibration vs. signed-evaluation mismatch.
    """
    index_inputs: list[np.ndarray | pd.Series] = [errors, predictions, unit_ids]
    if spreads is not None:
        index_inputs.append(spreads)
    _require_one_index(*index_inputs)

    err = _as_one_dimensional(errors, "errors", dtype=float)
    if not (np.isfinite(err) & (err >= 0.0)).all():
        raise ValueError("errors must be finite and never negative")
    pred = _as_one_dimensional(predictions, "predictions", dtype=float)
    if not np.isfinite(pred).all():
        raise ValueError("predictions must be finite")
    units = _as_one_dimensional(unit_ids, "unit_ids")
    if not len(err) == len(pred) == len(units):
        raise ValueError("errors, predictions and unit_ids must be the same length")
    if pd.isna(units).any():
        raise ValueError("unit_ids must not be missing, since grouping would drop those rows")

    signed_excess = err - pred
    if spreads is None:
        return signed_excess
    scale = _as_spreads(spreads)
    if len(scale) != len(err):
        raise ValueError("errors, predictions, spreads and unit_ids must be the same length")
    return signed_excess / scale


@dataclass(frozen=True)
class CqrUpperBound:
    """The calibrated correction of the one-sided score and the epsilon of its log scale.

    ``correction`` is in log units and ``+inf`` when calibration had too few
    units. ``epsilon`` is in error units. One object holds one epsilon, so
    the scores and the bound are on the same scale. Build one with
    :meth:`calibrate`, :meth:`calibrate_family`, or directly from a
    family-level value of ``hierarchical.family_quantile``.
    """

    correction: float
    epsilon: float

    def __post_init__(self) -> None:
        if math.isnan(self.correction) or self.correction == -math.inf:
            raise ValueError("the correction must be a number or +inf")
        if not (math.isfinite(self.epsilon) and self.epsilon > 0.0):
            raise ValueError("epsilon must be positive and finite")

    @classmethod
    def calibrate(
        cls,
        *,
        errors: np.ndarray | pd.Series,
        quantiles: np.ndarray | pd.Series,
        unit_ids: np.ndarray | pd.Series,
        coverage: float,
        epsilon: float,
    ) -> CqrUpperBound:
        """Calibrate the correction on calibration rows, pooled per unit.

        ``errors`` are the measured outcomes in error units, ``quantiles``
        the fitted upper quantiles of their log for the same rows and
        ``unit_ids`` each row's unit of exchangeability. Raises
        ``ValueError`` for the inputs the module docstring refuses, for no
        rows, and for a coverage outside ``(0, 1)``.
        """
        scores = conformity_scores(
            errors=errors, quantiles=quantiles, unit_ids=unit_ids, epsilon=epsilon
        )
        return cls(grouped_max_radius(scores, np.asarray(unit_ids), coverage), epsilon)

    @classmethod
    def calibrate_family(
        cls,
        *,
        errors: np.ndarray | pd.Series,
        quantiles: np.ndarray | pd.Series,
        unit_ids: np.ndarray | pd.Series,
        family_ids: np.ndarray | pd.Series,
        coverage: float,
        epsilon: float,
        min_families: int = MIN_STRATUM_FAMILIES,
    ) -> CqrUpperBound:
        """Calibrate the strictly one-sided correction with equal weight per family.

        Fails closed to ``+inf`` whenever fewer than ``min_families`` distinct
        calibration families are present or ``coverage > K / (K + 1)``.
        """
        if isinstance(min_families, bool) or not isinstance(min_families, int) or min_families < 1:
            raise ValueError("min_families must be a positive integer")
        scores = conformity_scores(
            errors=errors, quantiles=quantiles, unit_ids=unit_ids, epsilon=epsilon
        )
        fq = family_quantile(
            scores=scores,
            unit_ids=np.asarray(unit_ids),
            family_ids=np.asarray(family_ids),
            coverage=coverage,
        )
        if fq.families < min_families:
            return cls(math.inf, epsilon)
        return cls(fq.value, epsilon)

    def bound(self, quantiles: np.ndarray | pd.Series) -> np.ndarray:
        """The upper bound on the error at each new row, in error units.

        ``quantiles`` come from the model that gave the calibration
        quantiles. The bound is ``+inf`` at every row when the correction
        is, and never NaN. A row is inside its bound when
        ``log(E + epsilon) <= q + correction``. Compared in error units, the
        row that set the correction can miss its own bound by round-off.
        """
        return np.exp(_as_finite_quantiles(quantiles) + self.correction) - self.epsilon

    def covers(
        self,
        *,
        errors: np.ndarray | pd.Series,
        quantiles: np.ndarray | pd.Series,
        unit_ids: np.ndarray | pd.Series,
    ) -> np.ndarray:
        """Boolean per row: ``log(E + epsilon) - q <= correction`` (no exp round-off)."""
        scores = conformity_scores(
            errors=errors, quantiles=quantiles, unit_ids=unit_ids, epsilon=self.epsilon
        )
        return scores <= self.correction


@dataclass(frozen=True)
class OneSidedResidualBound:
    """Strictly one-sided calibrated upper bound for signed point-model residuals.

    Unlike :class:`~terraroute.study.calibration.locally_weighted.LocallyWeightedQuantile`,
    which calibrates symmetric unsigned ``|E - y_hat| / spread``, this bound
    calibrates signed ``(E - y_hat)`` (or ``(E - y_hat) / spread``). The
    correction may be negative when the point model systematically
    over-predicts, and is ``+inf`` when too few units or families remain.
    """

    correction: float
    scaled: bool = False

    def __post_init__(self) -> None:
        if math.isnan(self.correction) or self.correction == -math.inf:
            raise ValueError("the correction must be a number or +inf")

    @classmethod
    def calibrate(
        cls,
        *,
        errors: np.ndarray | pd.Series,
        predictions: np.ndarray | pd.Series,
        unit_ids: np.ndarray | pd.Series,
        coverage: float,
        spreads: np.ndarray | pd.Series | None = None,
    ) -> OneSidedResidualBound:
        """Calibrate strictly one-sided signed residual scores pooled per unit."""
        scores = one_sided_residual_scores(
            errors=errors, predictions=predictions, unit_ids=unit_ids, spreads=spreads
        )
        return cls(
            grouped_max_radius(scores, np.asarray(unit_ids), coverage),
            scaled=spreads is not None,
        )

    @classmethod
    def calibrate_family(
        cls,
        *,
        errors: np.ndarray | pd.Series,
        predictions: np.ndarray | pd.Series,
        unit_ids: np.ndarray | pd.Series,
        family_ids: np.ndarray | pd.Series,
        coverage: float,
        spreads: np.ndarray | pd.Series | None = None,
        min_families: int = MIN_STRATUM_FAMILIES,
    ) -> OneSidedResidualBound:
        """Calibrate strictly one-sided signed residual scores with equal family weight."""
        if isinstance(min_families, bool) or not isinstance(min_families, int) or min_families < 1:
            raise ValueError("min_families must be a positive integer")
        scores = one_sided_residual_scores(
            errors=errors, predictions=predictions, unit_ids=unit_ids, spreads=spreads
        )
        fq = family_quantile(
            scores=scores,
            unit_ids=np.asarray(unit_ids),
            family_ids=np.asarray(family_ids),
            coverage=coverage,
        )
        if fq.families < min_families:
            return cls(math.inf, scaled=spreads is not None)
        return cls(fq.value, scaled=spreads is not None)

    def bound(
        self,
        predictions: np.ndarray | pd.Series,
        *,
        spreads: np.ndarray | pd.Series | None = None,
    ) -> np.ndarray:
        """Upper bound ``y_hat + correction`` (or ``y_hat + correction * spread``)."""
        pred = _as_one_dimensional(predictions, "predictions", dtype=float)
        if not np.isfinite(pred).all():
            raise ValueError("predictions must be finite")
        if self.scaled:
            if spreads is None:
                raise ValueError("spreads are required for a scaled OneSidedResidualBound")
            _require_one_index(predictions, spreads)
            scale = _as_spreads(spreads)
            if len(scale) != len(pred):
                raise ValueError("predictions and spreads must be the same length")
            return pred + self.correction * scale
        if spreads is not None:
            raise ValueError("spreads must not be passed to an unscaled OneSidedResidualBound")
        return pred + self.correction

    def covers(
        self,
        *,
        errors: np.ndarray | pd.Series,
        predictions: np.ndarray | pd.Series,
        unit_ids: np.ndarray | pd.Series,
        spreads: np.ndarray | pd.Series | None = None,
    ) -> np.ndarray:
        """Boolean per row checking signed score ``<= correction`` without round-off."""
        if self.scaled and spreads is None:
            raise ValueError("spreads are required for a scaled OneSidedResidualBound")
        if not self.scaled and spreads is not None:
            raise ValueError("spreads must not be passed to an unscaled OneSidedResidualBound")
        scores = one_sided_residual_scores(
            errors=errors, predictions=predictions, unit_ids=unit_ids, spreads=spreads
        )
        return scores <= self.correction


def _extract_column(frame: LadderFrame, column: str) -> pd.Series:
    if column in frame.inputs.columns:
        return frame.inputs[column]
    if column in frame.keys.columns:
        return frame.keys[column]
    raise ValueError(f"column {column!r} is absent from both frame.inputs and frame.keys")


@dataclass(frozen=True)
class SplitFamilyCqr:
    """Strictly held-out family-grouped split CQR over coarse physical strata.

    Base upper-quantile training reads ``split == 'train'`` exclusively;
    conformal calibration reads ``split == 'calibration'`` exclusively from a
    strictly disjoint set of families. Never pools calibration or test rows
    into base model training and never uses K-fold CV+ cross-fitting.
    """

    model: UpperQuantile
    stratified: StratifiedFamilyQuantile
    stratum_col: str | None
    train_families: frozenset[str]
    calibration_families: frozenset[str]

    @property
    def outcome(self) -> str:
        return self.model.outcome

    @property
    def alpha(self) -> float:
        return self.model.alpha

    @property
    def epsilon(self) -> float:
        return self.model.epsilon

    @classmethod
    def fit_and_calibrate(
        cls,
        train: LadderFrame,
        calibration: LadderFrame,
        *,
        outcome: str,
        alpha: float,
        unit_col: str = "config_id",
        family_col: str = "family",
        stratum_col: str | None = None,
        coarsen_col: str | None = None,
        min_families: int = MIN_STRATUM_FAMILIES,
        on_undersized: UndersizedPolicy = "fail_closed",
        epsilon: float | None = None,
        epsilons: Mapping[str, float] | None = None,
        unit: str | None = None,
        **fit_settings,
    ) -> SplitFamilyCqr:
        """Fit on train families only and calibrate strictly one-sided CQR on held-out families."""
        if train.keys.empty:
            raise ValueError("train frame is empty")
        if calibration.keys.empty:
            raise ValueError("calibration frame is empty")
        bad_train = sorted(set(train.keys["split"]) - {"train"})
        if bad_train:
            raise ValueError(
                f"split CQR base training accepts train rows only, got splits {bad_train}"
            )
        cal_splits = sorted(set(calibration.keys["split"]))
        if "train" in cal_splits:
            raise ValueError("split CQR calibration refuses train rows")
        if len(cal_splits) != 1:
            raise ValueError(
                f"split CQR calibration requires a single held-out split, got {cal_splits}"
            )
        train_fams = frozenset(train.keys[family_col].astype(str))
        cal_fams = frozenset(calibration.keys[family_col].astype(str))
        overlap = sorted(train_fams & cal_fams)
        if overlap:
            raise ValueError(
                f"train and calibration families must be strictly disjoint; overlap: {overlap[:5]}"
            )
        if outcome not in calibration.outcomes.columns:
            raise ValueError(f"outcome {outcome!r} is absent from calibration outcomes")

        model = UpperQuantile.fit(
            train,
            outcome=outcome,
            alpha=alpha,
            epsilon=epsilon,
            epsilons=epsilons,
            unit=unit,
            **fit_settings,
        )
        cal_quantiles = model.predict(calibration)
        scores = conformity_scores(
            errors=calibration.outcomes[outcome],
            quantiles=cal_quantiles,
            unit_ids=calibration.keys[unit_col],
            epsilon=model.epsilon,
        )
        if stratum_col is None:
            strata: np.ndarray | pd.Series = pd.Series(
                GLOBAL_STRATUM, index=calibration.keys.index
            )
        else:
            strata = _extract_column(calibration, stratum_col)
        coarsen_to = (
            None if coarsen_col is None else _extract_column(calibration, coarsen_col)
        )
        stratified = stratified_family_quantile(
            scores=pd.Series(scores, index=calibration.keys.index),
            unit_ids=calibration.keys[unit_col],
            family_ids=calibration.keys[family_col],
            strata=strata,
            coverage=1.0 - alpha,
            min_families=min_families,
            coarsen_to=coarsen_to,
            on_undersized=on_undersized,
        )
        return cls(
            model=model,
            stratified=stratified,
            stratum_col=stratum_col,
            train_families=train_fams,
            calibration_families=cal_fams,
        )

    def _corrections_for(self, frame: LadderFrame) -> np.ndarray:
        if self.stratum_col is None:
            return np.full(
                len(frame.keys), self.stratified.quantile_for(GLOBAL_STRATUM), dtype=float
            )
        return self.stratified.quantiles_for(_extract_column(frame, self.stratum_col))

    def bound(self, frame: LadderFrame) -> np.ndarray:
        """One-sided upper bound ``exp(q(x) + c_g) - epsilon`` per row (``+inf`` if fail-closed)."""
        quantiles = self.model.predict(frame).to_numpy(dtype=float)
        corrections = self._corrections_for(frame)
        return np.exp(quantiles + corrections) - self.epsilon

    def covers(self, frame: LadderFrame, *, unit_col: str = "config_id") -> np.ndarray:
        """Boolean per row checking ``log(E + epsilon) - q(x) <= c_g`` without exp round-off."""
        quantiles = self.model.predict(frame)
        scores = conformity_scores(
            errors=frame.outcomes[self.outcome],
            quantiles=quantiles,
            unit_ids=frame.keys[unit_col],
            epsilon=self.epsilon,
        )
        return scores <= self._corrections_for(frame)


def _as_finite_quantiles(quantiles: np.ndarray | pd.Series) -> np.ndarray:
    values = _as_one_dimensional(quantiles, "quantiles", dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("fitted quantiles must be finite")
    return values


__all__ = [
    "CqrUpperBound",
    "OneSidedResidualBound",
    "SplitFamilyCqr",
    "conformity_scores",
    "one_sided_residual_scores",
]
