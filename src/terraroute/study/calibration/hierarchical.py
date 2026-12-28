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

For Wave 1 (AMS *AIES*), :func:`stratified_family_quantile` extends
hierarchical conformal prediction across coarse physical strata while
enforcing a minimum of ``MIN_STRATUM_FAMILIES = 30`` exchangeable families
per stratum (``K_g >= 30``). Undersized strata never produce narrow slivers:
they either fail closed to ``+inf`` (validate first) or coarsen strictly by
ancillary stratum family counts (never by observed conformity scores) to a
parent physical stratum or the pooled global calibration set.

Masses are summed exactly in units of ``1 / (K + 1)`` and compared with
``(K + 1) * coverage``, the float product ``conformal.finite_sample_quantile``
takes its rank from. With one unit per family the value is therefore that
function's order statistic. When that product rounds up, the value is one
unit score above equation 6 at the exact level, and it is never below it.

The value replaces a correction or multiplier pooled per event. For scores of
``cqr.conformity_scores`` it goes into ``CqrUpperBound(value, epsilon)`` with
the epsilon those scores were built with, and for scaled residuals into
``LocallyWeightedQuantile(value)`` or ``OneSidedResidualBound(value, scaled=True)``.
The boundary refuses, with ``ValueError``, a score that is not finite, a missing
unit or family id, a unit with rows in two families, arrays of different lengths
or of more than one dimension, Series whose indexes differ, no rows, and a
coverage outside ``(0, 1)``.

Rubric element: Model Training.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import Literal

import numpy as np
import pandas as pd

from terraroute.study.calibration.locally_weighted import (
    _as_one_dimensional,
    _require_one_index,
)

MIN_STRATUM_FAMILIES = 30
GLOBAL_STRATUM = "__global__"
UndersizedPolicy = Literal["fail_closed", "coarsen"]


@dataclass(frozen=True)
class FamilyQuantile:
    """The family-level value of a score and the number of families behind it."""

    value: float
    families: int

    @property
    def certifiable_coverage(self) -> float:
        """The highest coverage these families can certify, ``K / (K + 1)``."""
        return self.families / (self.families + 1)


@dataclass(frozen=True)
class StratumFamilyQuantile:
    """Calibrated family-level quantile for one coarse physical stratum."""

    stratum: str
    value: float
    families: int
    effective_families: int
    coarsened_to: str | None = None
    fail_closed: bool = False

    @property
    def certifiable_coverage(self) -> float:
        """The highest coverage certified by ``effective_families``."""
        return self.effective_families / (self.effective_families + 1)


@dataclass(frozen=True)
class StratifiedFamilyQuantile:
    """Family-level split conformal quantiles over coarse physical strata."""

    strata: Mapping[str, StratumFamilyQuantile]
    global_quantile: FamilyQuantile
    coverage: float
    min_families: int
    on_undersized: UndersizedPolicy

    def quantile_for(self, stratum: str) -> float:
        """Return the calibrated quantile for ``stratum``, or ``+inf`` if unseen."""
        entry = self.strata.get(str(stratum))
        if entry is None:
            return math.inf
        return entry.value

    def quantiles_for(self, strata: np.ndarray | pd.Series) -> np.ndarray:
        """Return one calibrated quantile per row; unseen strata fail closed to ``+inf``."""
        labels = _as_one_dimensional(strata, "strata")
        if pd.isna(labels).any():
            raise ValueError("strata must not be missing")
        return np.array([self.quantile_for(str(label)) for label in labels], dtype=float)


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
    denominator = math.lcm(*set(units_in_family))
    needed = math.ceil(Fraction((families + 1) * coverage) * denominator)
    mass = 0
    for score, count in zip(units["score"], units_in_family, strict=True):
        mass += denominator // count
        if mass >= needed:
            return FamilyQuantile(float(score), families)
    return FamilyQuantile(math.inf, families)


def stratified_family_quantile(
    *,
    scores: np.ndarray | pd.Series,
    unit_ids: np.ndarray | pd.Series,
    family_ids: np.ndarray | pd.Series,
    strata: np.ndarray | pd.Series,
    coverage: float,
    min_families: int = MIN_STRATUM_FAMILIES,
    coarsen_to: np.ndarray | pd.Series | None = None,
    on_undersized: UndersizedPolicy = "fail_closed",
) -> StratifiedFamilyQuantile:
    """Calibrate family-level quantiles per coarse physical stratum with ``K_g >= min_families``.

    Every stratum with at least ``min_families`` distinct calibration families
    is calibrated independently by :func:`family_quantile`. When a stratum has
    fewer than ``min_families`` families:

    * ``on_undersized="fail_closed"`` (default): assigns ``+inf`` (validate first).
    * ``on_undersized="coarsen"``: coarsens using ancillary family counts only
      (never observed conformity scores) first to ``coarsen_to`` (if supplied
      and that parent stratum has ``>= min_families`` families), else to the
      pooled global calibration set (if total families ``>= min_families``),
      else fails closed to ``+inf``.
    """
    if not 0.0 < coverage < 1.0:
        raise ValueError("coverage must be strictly between zero and one")
    if isinstance(min_families, bool) or not isinstance(min_families, int) or min_families < 1:
        raise ValueError("min_families must be a positive integer")
    if on_undersized not in ("fail_closed", "coarsen"):
        raise ValueError("on_undersized must be 'fail_closed' or 'coarsen'")

    index_inputs: list[np.ndarray | pd.Series] = [scores, unit_ids, family_ids, strata]
    if coarsen_to is not None:
        index_inputs.append(coarsen_to)
    _require_one_index(*index_inputs)

    score_arr = _as_one_dimensional(scores, "scores", dtype=float)
    unit_arr = _as_one_dimensional(unit_ids, "unit_ids")
    family_arr = _as_one_dimensional(family_ids, "family_ids")
    stratum_arr = _as_one_dimensional(strata, "strata")
    if not (len(score_arr) == len(unit_arr) == len(family_arr) == len(stratum_arr)):
        raise ValueError("scores, unit_ids, family_ids and strata must be the same length")
    if len(score_arr) == 0:
        raise ValueError("stratified family calibration requires at least one row")
    if not np.isfinite(score_arr).all():
        raise ValueError("scores must be finite")
    if pd.isna(unit_arr).any() or pd.isna(family_arr).any() or pd.isna(stratum_arr).any():
        raise ValueError("unit_ids, family_ids and strata must not be missing")

    data: dict[str, np.ndarray] = {
        "score": score_arr,
        "unit": unit_arr,
        "family": family_arr,
        "stratum": np.asarray([str(s) for s in stratum_arr], dtype=object),
    }
    if coarsen_to is not None:
        parent_arr = _as_one_dimensional(coarsen_to, "coarsen_to")
        if len(parent_arr) != len(score_arr):
            raise ValueError("coarsen_to must match the length of scores")
        if pd.isna(parent_arr).any():
            raise ValueError("coarsen_to must not be missing")
        data["parent"] = np.asarray([str(p) for p in parent_arr], dtype=object)

    frame = pd.DataFrame(data)
    by_unit = frame.groupby("unit")
    if (by_unit["family"].nunique() > 1).any():
        raise ValueError("a unit has rows in two families")
    if (by_unit["stratum"].nunique() > 1).any():
        raise ValueError("a unit has rows in two strata")
    if "parent" in frame and (frame.groupby("stratum")["parent"].nunique() > 1).any():
        raise ValueError("a stratum maps to more than one parent in coarsen_to")

    global_q = family_quantile(
        scores=frame["score"].to_numpy(),
        unit_ids=frame["unit"].to_numpy(),
        family_ids=frame["family"].to_numpy(),
        coverage=coverage,
    )

    parent_cache: dict[str, FamilyQuantile] = {}
    results: dict[str, StratumFamilyQuantile] = {}

    for label in sorted(frame["stratum"].unique()):
        sub = frame[frame["stratum"] == label]
        k_g = int(sub["family"].nunique())
        if k_g >= min_families:
            q = family_quantile(
                scores=sub["score"].to_numpy(),
                unit_ids=sub["unit"].to_numpy(),
                family_ids=sub["family"].to_numpy(),
                coverage=coverage,
            )
            results[label] = StratumFamilyQuantile(
                stratum=label,
                value=q.value,
                families=k_g,
                effective_families=q.families,
                coarsened_to=None,
                fail_closed=not math.isfinite(q.value),
            )
            continue

        if on_undersized == "fail_closed":
            results[label] = StratumFamilyQuantile(
                stratum=label,
                value=math.inf,
                families=k_g,
                effective_families=k_g,
                coarsened_to=None,
                fail_closed=True,
            )
            continue

        # on_undersized == "coarsen": use ancillary family counts only.
        resolved: StratumFamilyQuantile | None = None
        if "parent" in frame:
            parent_label = str(sub["parent"].iloc[0])
            parent_sub = frame[frame["parent"] == parent_label]
            k_parent = int(parent_sub["family"].nunique())
            if k_parent >= min_families:
                if parent_label not in parent_cache:
                    parent_cache[parent_label] = family_quantile(
                        scores=parent_sub["score"].to_numpy(),
                        unit_ids=parent_sub["unit"].to_numpy(),
                        family_ids=parent_sub["family"].to_numpy(),
                        coverage=coverage,
                    )
                pq = parent_cache[parent_label]
                resolved = StratumFamilyQuantile(
                    stratum=label,
                    value=pq.value,
                    families=k_g,
                    effective_families=pq.families,
                    coarsened_to=parent_label,
                    fail_closed=not math.isfinite(pq.value),
                )

        if resolved is None and global_q.families >= min_families:
            resolved = StratumFamilyQuantile(
                stratum=label,
                value=global_q.value,
                families=k_g,
                effective_families=global_q.families,
                coarsened_to=GLOBAL_STRATUM,
                fail_closed=not math.isfinite(global_q.value),
            )

        if resolved is None:
            resolved = StratumFamilyQuantile(
                stratum=label,
                value=math.inf,
                families=k_g,
                effective_families=k_g,
                coarsened_to=None,
                fail_closed=True,
            )
        results[label] = resolved

    return StratifiedFamilyQuantile(
        strata=MappingProxyType(results),
        global_quantile=global_q,
        coverage=coverage,
        min_families=min_families,
        on_undersized=on_undersized,
    )


__all__ = [
    "GLOBAL_STRATUM",
    "MIN_STRATUM_FAMILIES",
    "FamilyQuantile",
    "StratifiedFamilyQuantile",
    "StratumFamilyQuantile",
    "UndersizedPolicy",
    "family_quantile",
    "stratified_family_quantile",
]
