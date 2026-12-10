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

The correction is negative when the fitted quantile already over-covers. It
is ``+inf`` when too few units remain, and the bound is then ``+inf`` at
every row, which means validate first. The bound is not clipped at zero.

The caller supplies every fitted quantile. Nothing here fits one, because
nothing that enters a calibration score may be fitted on the calibration
events. Inputs are paired by position, so Series must share one index.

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
from dataclasses import dataclass

import numpy as np
import pandas as pd

from terraroute.conformal import grouped_max_radius
from terraroute.study.calibration.locally_weighted import (
    _as_one_dimensional,
    _require_one_index,
)
from terraroute.study.calibration.upper_quantile import log_error


def conformity_scores(
    *,
    errors: np.ndarray | pd.Series,
    quantiles: np.ndarray | pd.Series,
    unit_ids: np.ndarray | pd.Series,
    epsilon: float,
) -> np.ndarray:
    """``log(E + epsilon) - q`` per row, in log units, after the boundary checks.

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


@dataclass(frozen=True)
class CqrUpperBound:
    """The calibrated correction of the one-sided score and the epsilon of its log scale.

    ``correction`` is in log units and ``+inf`` when calibration had too few
    units. ``epsilon`` is in error units. One object holds one epsilon, so
    the scores and the bound are on the same scale. Build one with
    :meth:`calibrate`, or directly from a family-level value of
    ``hierarchical.family_quantile``.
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

    def bound(self, quantiles: np.ndarray | pd.Series) -> np.ndarray:
        """The upper bound on the error at each new row, in error units.

        ``quantiles`` come from the model that gave the calibration
        quantiles. The bound is ``+inf`` at every row when the correction
        is, and never NaN. A row is inside its bound when
        ``log(E + epsilon) <= q + correction``. Compared in error units, the
        row that set the correction can miss its own bound by round-off.
        """
        return np.exp(_as_finite_quantiles(quantiles) + self.correction) - self.epsilon


def _as_finite_quantiles(quantiles: np.ndarray | pd.Series) -> np.ndarray:
    values = _as_one_dimensional(quantiles, "quantiles", dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("fitted quantiles must be finite")
    return values


__all__ = ["CqrUpperBound", "conformity_scores"]
