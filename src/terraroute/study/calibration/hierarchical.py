"""Phase 4: family-level calibration, the family as the exchangeable unit (Section 4.6).

A correction pooled per event covers a new event drawn like the calibration
events. It says nothing about a family absent from calibration. This module
calibrates the same scores for that statement with hierarchical conformal
prediction (Lee et al., 2026, equation 6). Each unit keeps the maximum score
over its rows, as in ``conformal.grouped_max_radius``. With ``K`` families,
a unit of a family holding ``N`` units has mass ``1 / ((K + 1) N)``, so every
family weighs the same however many units it holds, and ``+inf`` has mass
``1 / (K + 1)``. The value is the ``coverage`` quantile of that distribution.
A unit drawn from a new family scores at or below it with probability at
least ``coverage``, when families are exchangeable and units are exchangeable
within a family.

The finite mass is ``K / (K + 1)``, which is the highest coverage ``K``
families can certify. Above it the value is ``+inf`` (validate first), so a
90 percent statement needs nine families. The subsampling method of Dunn et
al. (2023) is not built. It keeps one unit per family in each draw, and
its repeated form certifies ``1 - 2 * alpha``.

Masses are summed exactly in units of ``1 / (K + 1)`` and compared with
``(K + 1) * coverage``, the float product ``conformal.finite_sample_quantile``
takes its rank from. With one unit per family the value is therefore that
function's order statistic. When that product rounds up, the value is one
unit score above equation 6 at the exact level, and it is never below it.

The value replaces a correction or multiplier pooled per event. For scores of
``cqr.conformity_scores`` it goes into ``CqrUpperBound(value, epsilon)`` with
the epsilon those scores were built with, and for scaled residuals into
``LocallyWeightedQuantile(value)``. The boundary refuses, with ``ValueError``, a score that
is not finite, a missing unit or family id, a unit with rows in two families,
arrays of different lengths or of more than one dimension, Series whose
indexes differ, no rows, and a coverage outside ``(0, 1)``.

Rubric element: Model Training.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import pandas as pd

from terraroute.study.calibration.locally_weighted import (
    _as_one_dimensional,
    _require_one_index,
)


@dataclass(frozen=True)
class FamilyQuantile:
    """The family-level value of a score and the number of families behind it."""

    value: float
    families: int

    @property
    def certifiable_coverage(self) -> float:
        """The highest coverage these families can certify, ``K / (K + 1)``."""
        return self.families / (self.families + 1)


def family_quantile(
    *,
    scores: np.ndarray | pd.Series,
    unit_ids: np.ndarray | pd.Series,
    family_ids: np.ndarray | pd.Series,
    coverage: float,
) -> FamilyQuantile:
    """The ``coverage`` quantile of unit scores with every family weighted equally.

    ``scores`` are one conformity score per calibration row, ``unit_ids``
    each row's unit and ``family_ids`` each row's family. The value is in
    the scores' units, and ``+inf`` when ``coverage`` is above
    ``K / (K + 1)``.
    """
    if not 0.0 < coverage < 1.0:
        raise ValueError("coverage must be strictly between zero and one")
    _require_one_index(scores, unit_ids, family_ids)
    rows = pd.DataFrame(
        {
            "score": _as_one_dimensional(scores, "scores", dtype=float),
            "unit": _as_one_dimensional(unit_ids, "unit_ids"),
            "family": _as_one_dimensional(family_ids, "family_ids"),
        }
    )
    if rows.empty:
        raise ValueError("family-level calibration requires at least one row")
    if not np.isfinite(rows["score"]).all():
        raise ValueError("scores must be finite")
    if rows[["unit", "family"]].isna().any(axis=None):
        raise ValueError("unit_ids and family_ids must not be missing")
    by_unit = rows.groupby("unit")
    if (by_unit["family"].nunique() > 1).any():
        raise ValueError("a unit has rows in two families")
    units = by_unit.agg(score=("score", "max"), family=("family", "first")).sort_values("score")
    units_in_family = units["family"].map(units["family"].value_counts()).tolist()
    families = units["family"].nunique()

    # A unit of a family of N units has mass 1 / N in units of 1 / (K + 1). Over the
    # common denominator every mass and the mass needed are whole numbers.
    denominator = math.lcm(*units_in_family)
    needed = math.ceil(Fraction((families + 1) * coverage) * denominator)
    mass = 0
    for score, count in zip(units["score"], units_in_family, strict=True):
        mass += denominator // count
        if mass >= needed:
            return FamilyQuantile(float(score), families)
    return FamilyQuantile(math.inf, families)


__all__ = ["FamilyQuantile", "family_quantile"]
