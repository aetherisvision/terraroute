"""Phase 4: the locally weighted conformal score (publication plan, Section 4.6).

The September constant radius is one half-width in error units for every
row, so a family whose errors run a hundred times larger than another's is
under-covered while the other is over-covered (defect 3). This is the
secondary score of Section 4.6 (Lei et al., 2018). Each calibration row
scores ``residual / spread`` with a spread in the same error units, each
unit of exchangeability (``event_id`` for Tier A, ``config_id`` for Tier B)
keeps the maximum over its rows, and the multiplier is the finite-sample
quantile of those unit maxima. ``conformal.grouped_max_radius`` computes
both steps on the scaled scores, so this score and the constant radius
share one pooling and one rank rule. The radius at a new row is the
multiplier times the row's own spread.

The caller supplies every spread, from a model fitted on training residuals
or from the geostatistical expected error frozen in the preregistration.
Nothing here estimates one, because nothing that enters a calibration score
may be fitted on the calibration events (defect 8). Inputs are paired by
position, so Series must share one index.

The boundary refuses, with ``ValueError``:

* a spread that is not positive and finite, at calibration and at
  prediction (a zero gives an infinite score, a NaN vanishes inside the
  pandas group maximum, an infinite spread hides its row at score zero,
  and ``inf * 0`` is NaN rather than "validate first");
* a residual that is negative or not finite (callers pass absolute
  errors, as every September fit site does);
* a missing unit id (pandas drops its row from the grouping without
  notice);
* arrays of different lengths or of more than one dimension, and Series
  whose indexes differ;
* a multiplier that is NaN or negative on direct construction.

Rubric element: Model Training.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from terraroute.conformal import grouped_max_radius


@dataclass(frozen=True)
class LocallyWeightedQuantile:
    """The calibrated multiplier of the locally weighted score.

    ``multiplier`` is dimensionless and non-negative, and ``+inf`` when
    calibration had too few units (validate first). The type has no
    arithmetic, so a predict site written for the constant radius raises
    ``TypeError`` when handed this object; a caller who unwraps
    ``multiplier`` takes on its units. :meth:`radius` returns the half-width
    in error units. Build one with :meth:`calibrate`.
    """

    multiplier: float

    def __post_init__(self) -> None:
        if math.isnan(self.multiplier) or self.multiplier < 0.0:
            raise ValueError("the multiplier must be non-negative or +inf, not negative or NaN")

    @classmethod
    def calibrate(
        cls,
        *,
        residuals: np.ndarray | pd.Series,
        spreads: np.ndarray | pd.Series,
        unit_ids: np.ndarray | pd.Series,
        coverage: float,
    ) -> LocallyWeightedQuantile:
        """Calibrate the multiplier on calibration residuals scaled by their spreads.

        ``residuals`` are the absolute errors of a point prediction, one per
        calibration row. ``spreads`` are the caller's spreads for the same
        rows in the same units, and ``unit_ids`` name each row's unit of
        exchangeability. Each unit's score is the maximum of
        ``residual / spread`` over its rows. The multiplier is
        :func:`conformal.finite_sample_quantile` of the unit scores at
        ``coverage``, ``+inf`` when too few units remain. Raises
        ``ValueError`` for the inputs the module docstring refuses, for no
        rows, and for a coverage outside ``(0, 1)``.
        """

        _require_one_index(residuals, spreads, unit_ids)
        residuals = _as_one_dimensional(residuals, "residuals", dtype=float)
        if not (np.isfinite(residuals) & (residuals >= 0.0)).all():
            raise ValueError("residuals must be finite absolute errors, so none may be negative")
        spreads = _as_spreads(spreads)
        unit_ids = _as_one_dimensional(unit_ids, "unit_ids")
        if not len(residuals) == len(spreads) == len(unit_ids):
            raise ValueError("residuals, spreads and unit_ids must be the same length")
        if pd.isna(unit_ids).any():
            raise ValueError("unit_ids must not be missing, since grouping would drop those rows")
        return cls(grouped_max_radius(residuals / spreads, unit_ids, coverage))

    def radius(self, spreads: np.ndarray | pd.Series) -> np.ndarray:
        """The half-width at each new row, in the spreads' error units.

        ``spreads`` come from the same source as the calibration spreads,
        one per row to bound. The radius is ``multiplier * spread``, so it
        is ``+inf`` at every row when the multiplier is, and never NaN. The
        interval is ``center - radius`` to ``center + radius``, and any
        clipping stays with the caller. Raises ``ValueError`` for spreads
        that are not one-dimensional, finite and positive.
        """

        return self.multiplier * _as_spreads(spreads)


def _require_one_index(*inputs: np.ndarray | pd.Series) -> None:
    indexes = [values.index for values in inputs if isinstance(values, pd.Series)]
    if any(not index.equals(indexes[0]) for index in indexes[1:]):
        raise ValueError("Series inputs are paired by position and must share one index")


def _as_one_dimensional(
    values: np.ndarray | pd.Series, name: str, dtype: type | None = None
) -> np.ndarray:
    array = np.asarray(values, dtype=dtype)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, one per row")
    return array


def _as_spreads(spreads: np.ndarray | pd.Series) -> np.ndarray:
    values = _as_one_dimensional(spreads, "spreads", dtype=float)
    if not (np.isfinite(values) & (values > 0.0)).all():
        raise ValueError(
            "spreads must be finite and positive, since a zero, negative, missing or "
            "infinite spread has no locally weighted score"
        )
    return values
