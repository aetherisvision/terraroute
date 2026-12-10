"""Phase 4: conformal risk control on the execute-or-validate margin (Section 4.6).

The advisor executes the cheapest supported plan of an event and validates
first when no plan is supported. A plan is supported at margin ``lambda``
when ``q + lambda < log(tolerance + epsilon)`` for every applicable
tolerance, with ``q`` the upper quantile of the log error fitted on train
rows (``upper_quantile``). The conformal correction of ``cqr`` is set on the
same calibration events and does not enter here. A larger margin is more
cautious.

The loss of an event is 1 when a plan was executed and broke a tolerance,
and 0 otherwise. A more cautious margin can change which plan is the
cheapest supported one, so the raw loss can rise. It is made monotone per
event as the running maximum from the cautious side (Angelopoulos et al.,
2024, Corollary 1). The margin is the least cautious one on the grid whose
corrected risk ``(n * risk + 1) / (n + 1)`` is at most ``alpha``, and
``+inf`` (validate everything) when none is.

Guaranteed, for a new event exchangeable with the calibration events and in
expectation over both draws, is that the event is executed and breaks a
tolerance with probability at most ``alpha``. That is one statement per
tolerance level, each with its own margin. The rate of broken tolerances
among executed events is not controlled, and neither are all levels at once.

The tolerances, ``alpha``, the grid and the cost order are arguments, because
the preregistration fixes them. A cost is any number known before a plan
runs, and equal costs go to the first row. A tolerance level is one mapping
of outcome to tolerance, and the caller sets one margin per level. The
boundary refuses with ``ValueError`` a missing or non-finite value, a
negative error, a tolerance or epsilon that is absent or not positive, an
applicability table that is not boolean or not on the table's index, a
missing event id, breaks that are not boolean, arrays of different lengths
or of more than one dimension, Series whose indexes differ, a grid that is
empty, not finite or not strictly increasing, and an ``alpha`` outside
``(0, 1)``.

Rubric element: Model Optimization.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from terraroute.study.calibration.locally_weighted import _require_one_index


@dataclass(frozen=True)
class Margin:
    """The margin in log units, its corrected risk and the number of calibration events."""

    value: float
    corrected_risk: float
    events: int


def _applicable(
    table: pd.DataFrame, tolerances: Mapping[str, float], applicable: pd.DataFrame | None
) -> np.ndarray:
    unknown = sorted(set(table.columns) - set(tolerances))
    if unknown:
        raise ValueError(f"no tolerance is given for {unknown}")
    if any(not (math.isfinite(tolerances[m]) and tolerances[m] > 0.0) for m in table.columns):
        raise ValueError("every tolerance must be positive and finite")
    if applicable is None:
        mask = np.ones(table.shape, dtype=bool)
    else:
        if not applicable.index.equals(table.index) or set(table.columns) - set(applicable):
            raise ValueError("applicable must share the table's index and hold its columns")
        if any(dtype != np.dtype(bool) for dtype in applicable.dtypes):
            raise ValueError("applicable must be boolean")
        mask = applicable[table.columns].to_numpy()
    if not mask.any(axis=1).all():
        raise ValueError("a row has no applicable tolerance")
    if not np.isfinite(table.to_numpy(dtype=float)[mask]).all():
        raise ValueError("a value is missing or not finite where its tolerance applies")
    return mask


def headroom(
    *,
    quantiles: pd.DataFrame,
    tolerances: Mapping[str, float],
    epsilons: Mapping[str, float],
    applicable: pd.DataFrame | None = None,
) -> np.ndarray:
    """Per row, the smallest ``log(tolerance + epsilon) - q`` over the applicable outcomes.

    ``quantiles`` has one column of fitted upper quantiles per outcome. A
    plan is supported at a margin strictly below its headroom.
    """
    mask = _applicable(quantiles, tolerances, applicable)
    floors = [epsilons.get(m, math.nan) for m in quantiles.columns]
    if any(not (math.isfinite(floor) and floor > 0.0) for floor in floors):
        raise ValueError("every outcome needs an epsilon that is positive and finite")
    limits = np.log(
        [tolerances[m] + floor for m, floor in zip(quantiles.columns, floors, strict=True)]
    )
    return np.where(mask, limits - quantiles.to_numpy(dtype=float), np.inf).min(axis=1)


def breaks_tolerance(
    *,
    errors: pd.DataFrame,
    tolerances: Mapping[str, float],
    applicable: pd.DataFrame | None = None,
) -> np.ndarray:
    """Per row, whether any applicable measured error is above its tolerance."""
    mask = _applicable(errors, tolerances, applicable)
    values = errors.to_numpy(dtype=float)
    if (values[mask] < 0.0).any():
        raise ValueError("an error is negative where its tolerance applies")
    limits = np.array([tolerances[m] for m in errors.columns])
    return (mask & (values > limits)).any(axis=1)


def raw_event_losses(
    *,
    headroom: np.ndarray | pd.Series,
    breaks: np.ndarray | pd.Series,
    cost: np.ndarray | pd.Series,
    event_ids: np.ndarray | pd.Series,
    margins: np.ndarray,
) -> np.ndarray:
    """The raw loss of each event at each margin, events in order of first appearance.

    The rows are the candidate plans of the calibration events. The raw loss
    can rise with the margin. It is for inspection, and :func:`event_losses`
    is the loss the margin is set on.
    """
    _require_one_index(headroom, breaks, cost, event_ids)
    rows = {"headroom": headroom, "breaks": breaks, "cost": cost, "event_ids": event_ids}
    rows = {name: np.asarray(values) for name, values in rows.items()}
    margins = np.asarray(margins, dtype=float)
    if margins.ndim != 1 or len(margins) == 0 or not np.isfinite(margins).all():
        raise ValueError("margins must be a finite one-dimensional grid")
    if (np.diff(margins) <= 0.0).any():
        raise ValueError("margins must be strictly increasing")
    for name, values in rows.items():
        if values.ndim != 1 or len(values) != len(rows["event_ids"]):
            raise ValueError(f"{name} must be one-dimensional, one value per plan row")
    if len(rows["event_ids"]) == 0:
        raise ValueError("risk control requires at least one row")
    if rows["breaks"].dtype != bool:
        raise ValueError("breaks must be boolean")
    for name in ("headroom", "cost"):
        if not np.isfinite(rows[name].astype(float)).all():
            raise ValueError(f"{name} must be finite")
    if pd.isna(rows["event_ids"]).any():
        raise ValueError("event_ids must not be missing")

    event, _ = pd.factorize(rows["event_ids"])
    # A stable sort by event then cost, so equal costs keep their row order.
    order = np.lexsort((rows["cost"].astype(float), event))
    starts = np.flatnonzero(np.diff(event[order], prepend=-1))
    position = np.arange(len(order)) - np.repeat(starts, np.diff(np.append(starts, len(order))))
    supported = rows["headroom"].astype(float)[order][:, None] > margins[None, :]
    none = len(order)
    cheapest = np.minimum.reduceat(np.where(supported, position[:, None], none), starts, axis=0)
    executed = cheapest < none
    broke = rows["breaks"][order][starts[:, None] + np.where(executed, cheapest, 0)]
    return (executed & broke).astype(float)


def event_losses(
    *,
    headroom: np.ndarray | pd.Series,
    breaks: np.ndarray | pd.Series,
    cost: np.ndarray | pd.Series,
    event_ids: np.ndarray | pd.Series,
    margins: np.ndarray,
) -> np.ndarray:
    """The monotone loss, the running maximum of the raw loss from the cautious side."""
    raw = raw_event_losses(
        headroom=headroom, breaks=breaks, cost=cost, event_ids=event_ids, margins=margins
    )
    return np.maximum.accumulate(raw[:, ::-1], axis=1)[:, ::-1]


def corrected_risk(losses: np.ndarray) -> np.ndarray:
    """``(n * mean loss + 1) / (n + 1)`` per margin, for losses bounded by 1."""
    return (losses.sum(axis=0) + 1.0) / (len(losses) + 1.0)


def select_margin(
    *,
    headroom: np.ndarray | pd.Series,
    breaks: np.ndarray | pd.Series,
    cost: np.ndarray | pd.Series,
    event_ids: np.ndarray | pd.Series,
    margins: np.ndarray,
    alpha: float,
) -> Margin:
    """The least cautious margin whose corrected risk of the monotone loss is at most ``alpha``.

    The value is ``+inf`` when no margin on the grid qualifies. Nothing is
    then executed, the loss is 0 for every event and the corrected risk is
    ``1 / (n + 1)``.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be strictly between zero and one")
    losses = event_losses(
        headroom=headroom, breaks=breaks, cost=cost, event_ids=event_ids, margins=margins
    )
    risk = corrected_risk(losses)
    qualifying = np.flatnonzero(risk <= alpha)
    if len(qualifying) == 0:
        return Margin(math.inf, 1.0 / (len(losses) + 1.0), len(losses))
    return Margin(float(margins[qualifying[0]]), float(risk[qualifying[0]]), len(losses))


__all__ = [
    "Margin",
    "breaks_tolerance",
    "corrected_risk",
    "event_losses",
    "headroom",
    "raw_event_losses",
    "select_margin",
]
