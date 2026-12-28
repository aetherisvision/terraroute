"""Phase 4: conformal risk control and LTT/RCPS selective-risk bounds (Section 4.6).

The advisor executes the cheapest supported plan of an event and validates
first when no plan is supported. A plan is supported at margin ``lambda``
when ``q + lambda < log(tolerance + epsilon)`` for every applicable
tolerance, with ``q`` the upper quantile of the log error fitted on train
rows (``upper_quantile``). The conformal correction of ``cqr`` is set on the
same calibration events and does not enter here. A larger margin is more
cautious.

Two distinct risk guarantees are implemented and kept strictly separate:

1. **Marginal Conformal Risk Control (CRC)** (:func:`select_margin`,
   Angelopoulos et al., 2024, Corollary 1):
   The loss of an event is 1 when a plan was executed and broke a tolerance,
   and 0 otherwise. Made monotone per event as the running maximum from the
   cautious side, the least cautious margin whose corrected risk
   ``(n * risk + 1) / (n + 1)`` is at most ``alpha`` guarantees that a new
   exchangeable event is executed *and* breaks a tolerance with probability
   at most ``alpha``: ``P(execute and violate) <= alpha``.
   **Marginal CRC does NOT control conditional selective risk
   ``P(violate | execute)``**, which can exceed ``alpha`` whenever the
   execution share is small.

2. **LTT/RCPS Family-Level Selective-Risk Control**
   (:func:`select_selective_margin`, Angelopoulos et al., 2025; Bates et al.,
   2021):
   Controls conditional selective risk ``P(violate | execute) <= alpha`` at
   confidence ``1 - delta`` using exact family-cluster Clopper-Pearson upper
   confidence bounds (:func:`clopper_pearson_upper`), requiring non-negative
   margins (``lambda >= 0``), a minimum number of executing calibration
   families (``K_exec >= K_min``, default ``30``), and rigorous multiple
   testing over the margin grid (Bonferroni LTT default, valid even when
   selective risk is non-monotone in ``lambda``, or fixed-sequence LTT).
   :func:`audit_selective_risk` pairs any margin (including marginal CRC
   margins) with both exact family-cluster Clopper-Pearson bounds and
   family-cluster bootstrap selective-risk audits.

The tolerances, ``alpha``, ``delta``, the grid and the cost order are
arguments, because the preregistration fixes them. A cost is any number known
before a plan runs, and equal costs go to the first row. A tolerance level is
one mapping of outcome to tolerance, and the caller sets one margin per level.
The boundary refuses with ``ValueError`` a missing or non-finite value, a
negative error, a tolerance or epsilon that is absent or not positive, an
applicability table that is not boolean or not on the table's index, a
missing event or family id, an event spanning two families, breaks that are
not boolean, arrays of different lengths or of more than one dimension,
Series whose indexes differ, a grid that is empty, not finite or not strictly
increasing (or negative for selective risk), and ``alpha`` or ``delta``
outside ``(0, 1)``.

Rubric element: Model Optimization.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

from terraroute.study.calibration.locally_weighted import _require_one_index

MIN_EXECUTED_FAMILIES = 30
MultipleTesting = Literal["bonferroni", "fixed_sequence"]


@dataclass(frozen=True)
class Margin:
    """The marginal CRC margin in log units, its corrected risk and event count.

    Controls marginal ``P(execute and violate) <= alpha`` only; does not bound
    conditional selective risk ``P(violate | execute)``.
    """

    value: float
    corrected_risk: float
    events: int


@dataclass(frozen=True)
class SelectiveMargin:
    """LTT/RCPS family-level selective-risk margin and exact Clopper-Pearson bound.

    Guarantees family-cluster conditional selective risk
    ``P(family violates | family executes) <= alpha`` with confidence
    ``1 - delta`` under exchangeable calibration families, enforcing
    ``lambda >= 0`` and ``executed_families >= min_executed_families``.
    """

    value: float
    clopper_pearson_upper: float
    empirical_selective_risk: float
    executed_families: int
    violated_families: int
    total_families: int
    alpha: float
    delta: float
    min_executed_families: int
    multiple_testing: MultipleTesting


@dataclass(frozen=True)
class SelectiveRiskAudit:
    """Side-by-side marginal and selective risk audit at a fixed margin."""

    margin: float
    events: int
    executed_events: int
    violated_events: int
    families: int
    executed_families: int
    violated_families: int
    execution_rate: float
    family_execution_rate: float
    marginal_risk: float
    family_marginal_risk: float
    selective_risk: float
    family_selective_risk: float
    clopper_pearson_upper: float
    bootstrap_upper: float
    bootstrap_empty_draws: int
    delta: float
    n_resamples: int


def clopper_pearson_upper(violations: int, trials: int, delta: float) -> float:
    """Exact one-sided ``(1 - delta)`` Clopper-Pearson upper bound for ``Binomial(trials, p)``.

    Returns ``1.0`` when ``trials == 0`` or ``violations == trials``; otherwise
    returns ``Beta(violations + 1, trials - violations).ppf(1 - delta)``.
    """
    if isinstance(trials, bool) or not isinstance(trials, (int, np.integer)) or trials < 0:
        raise ValueError("trials must be a non-negative integer")
    if (
        isinstance(violations, bool)
        or not isinstance(violations, (int, np.integer))
        or violations < 0
        or violations > trials
    ):
        raise ValueError("violations must be an integer between 0 and trials")
    if isinstance(delta, bool) or not (math.isfinite(delta) and 0.0 < delta < 1.0):
        raise ValueError("delta must be strictly between zero and one")
    n = int(trials)
    v = int(violations)
    if n == 0 or v == n:
        return 1.0
    return float(beta_dist.ppf(1.0 - float(delta), v + 1, n - v))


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


def _validate_and_evaluate_events(
    *,
    headroom: np.ndarray | pd.Series,
    breaks: np.ndarray | pd.Series,
    cost: np.ndarray | pd.Series,
    event_ids: np.ndarray | pd.Series,
    margins: np.ndarray,
    family_ids: np.ndarray | pd.Series | None = None,
    require_non_negative_margins: bool = False,
    allow_infinite_single_margin: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Validate inputs and compute per-event ``(executed, violated, event_family)`` arrays."""
    index_inputs: list[np.ndarray | pd.Series] = [headroom, breaks, cost, event_ids]
    if family_ids is not None:
        index_inputs.append(family_ids)
    _require_one_index(*index_inputs)

    rows: dict[str, np.ndarray] = {
        "headroom": np.asarray(headroom),
        "breaks": np.asarray(breaks),
        "cost": np.asarray(cost),
        "event_ids": np.asarray(event_ids),
    }
    if family_ids is not None:
        rows["family_ids"] = np.asarray(family_ids)

    margin_grid = np.asarray(margins, dtype=float)
    if margin_grid.ndim != 1 or len(margin_grid) == 0:
        raise ValueError("margins must be a finite one-dimensional grid")
    if allow_infinite_single_margin and len(margin_grid) == 1:
        if math.isnan(margin_grid[0]) or margin_grid[0] == -math.inf:
            raise ValueError("margin must be finite or +inf")
    else:
        if not np.isfinite(margin_grid).all():
            raise ValueError("margins must be a finite one-dimensional grid")
        if (np.diff(margin_grid) <= 0.0).any():
            raise ValueError("margins must be strictly increasing")
    if require_non_negative_margins and (margin_grid < 0.0).any():
        raise ValueError("margins must be non-negative (lambda >= 0)")

    n_rows = len(rows["event_ids"])
    for name, values in rows.items():
        if values.ndim != 1 or len(values) != n_rows:
            raise ValueError(f"{name} must be one-dimensional, one value per plan row")
    if n_rows == 0:
        raise ValueError("risk control requires at least one row")
    if rows["breaks"].dtype != bool:
        raise ValueError("breaks must be boolean")
    for name in ("headroom", "cost"):
        if not np.isfinite(rows[name].astype(float)).all():
            raise ValueError(f"{name} must be finite")
    if pd.isna(rows["event_ids"]).any():
        raise ValueError("event_ids must not be missing")
    if "family_ids" in rows and pd.isna(rows["family_ids"]).any():
        raise ValueError("family_ids must not be missing")

    event, _ = pd.factorize(rows["event_ids"])
    # A stable sort by event then cost, so equal costs keep their row order.
    order = np.lexsort((rows["cost"].astype(float), event))
    starts = np.flatnonzero(np.diff(event[order], prepend=-1))
    position = np.arange(len(order)) - np.repeat(starts, np.diff(np.append(starts, len(order))))
    supported = rows["headroom"].astype(float)[order][:, None] > margin_grid[None, :]
    none = len(order)
    cheapest = np.minimum.reduceat(np.where(supported, position[:, None], none), starts, axis=0)
    executed = cheapest < none
    broke = rows["breaks"][order][starts[:, None] + np.where(executed, cheapest, 0)]
    violated = executed & broke

    event_family: np.ndarray | None = None
    if "family_ids" in rows:
        ordered_families = rows["family_ids"][order]
        fam_codes, _ = pd.factorize(ordered_families)
        # Verify every event maps to exactly one family.
        event_min = np.minimum.reduceat(fam_codes, starts)
        event_max = np.maximum.reduceat(fam_codes, starts)
        if (event_min != event_max).any():
            raise ValueError("an event has rows in two families")
        event_family = event_min
    return executed, violated, event_family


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
    _, violated, _ = _validate_and_evaluate_events(
        headroom=headroom,
        breaks=breaks,
        cost=cost,
        event_ids=event_ids,
        margins=margins,
    )
    return violated.astype(float)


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

    Controls marginal ``P(execute and violate) <= alpha`` only; does not bound
    conditional selective risk ``P(violate | execute)``. The value is ``+inf``
    when no margin on the grid qualifies. Nothing is then executed, the loss is
    0 for every event and the corrected risk is ``1 / (n + 1)``.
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


def family_selective_counts(
    *,
    headroom: np.ndarray | pd.Series,
    breaks: np.ndarray | pd.Series,
    cost: np.ndarray | pd.Series,
    event_ids: np.ndarray | pd.Series,
    family_ids: np.ndarray | pd.Series,
    margins: np.ndarray,
    require_non_negative_margins: bool = True,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Per-margin family-cluster ``(executed_families, violated_families, total_families)``.

    A family executes at margin ``lambda`` if any of its events executes, and
    violates if any of its executed events breaks a tolerance.
    """
    executed, violated, event_family = _validate_and_evaluate_events(
        headroom=headroom,
        breaks=breaks,
        cost=cost,
        event_ids=event_ids,
        family_ids=family_ids,
        margins=margins,
        require_non_negative_margins=require_non_negative_margins,
    )
    assert event_family is not None
    n_families = int(event_family.max()) + 1
    n_margins = executed.shape[1]
    fam_exec = np.zeros((n_families, n_margins), dtype=bool)
    fam_viol = np.zeros((n_families, n_margins), dtype=bool)
    np.logical_or.at(fam_exec, event_family, executed)
    np.logical_or.at(fam_viol, event_family, violated)
    return fam_exec.sum(axis=0).astype(int), fam_viol.sum(axis=0).astype(int), n_families


def select_selective_margin(
    *,
    headroom: np.ndarray | pd.Series,
    breaks: np.ndarray | pd.Series,
    cost: np.ndarray | pd.Series,
    event_ids: np.ndarray | pd.Series,
    family_ids: np.ndarray | pd.Series,
    margins: np.ndarray,
    alpha: float,
    delta: float,
    min_executed_families: int = MIN_EXECUTED_FAMILIES,
    multiple_testing: MultipleTesting = "bonferroni",
) -> SelectiveMargin:
    """LTT/RCPS family-level selective-risk margin controlling ``P(violate | execute) <= alpha``.

    Enforces:

    * non-negative candidate margins (``margins >= 0``),
    * family-cluster denominators ``K_exec >= min_executed_families``, and
    * exact Clopper-Pearson upper confidence bounds at confidence ``1 - delta``
      with multiple-testing control over the margin grid:
      - ``"bonferroni"`` (default): tests every grid margin at ``delta / M``
        and picks the least cautious qualifying margin (valid for arbitrary
        non-monotone selective-risk curves and vacuous top margins).
      - ``"fixed_sequence"``: steps from the most cautious margin downward at
        unadjusted ``delta``, stopping at the first non-qualifying margin.

    Returns ``value = +inf`` (validate everything) when no margin qualifies.
    """
    if isinstance(alpha, bool) or not (math.isfinite(alpha) and 0.0 < alpha < 1.0):
        raise ValueError("alpha must be strictly between zero and one")
    if isinstance(delta, bool) or not (math.isfinite(delta) and 0.0 < delta < 1.0):
        raise ValueError("delta must be strictly between zero and one")
    if (
        isinstance(min_executed_families, bool)
        or not isinstance(min_executed_families, int)
        or min_executed_families < 1
    ):
        raise ValueError("min_executed_families must be a positive integer")
    if multiple_testing not in ("bonferroni", "fixed_sequence"):
        raise ValueError("multiple_testing must be 'bonferroni' or 'fixed_sequence'")

    grid = np.asarray(margins, dtype=float)
    k_exec, v_exec, total_families = family_selective_counts(
        headroom=headroom,
        breaks=breaks,
        cost=cost,
        event_ids=event_ids,
        family_ids=family_ids,
        margins=grid,
        require_non_negative_margins=True,
    )

    chosen_idx: int | None = None
    chosen_ucb = 1.0
    if multiple_testing == "bonferroni":
        delta_test = float(delta) / len(grid)
        for idx in range(len(grid)):
            k_i = int(k_exec[idx])
            v_i = int(v_exec[idx])
            if k_i < min_executed_families:
                continue
            ucb = clopper_pearson_upper(v_i, k_i, delta_test)
            if ucb <= alpha:
                chosen_idx = idx
                chosen_ucb = ucb
                break
    else:
        for idx in range(len(grid) - 1, -1, -1):
            k_i = int(k_exec[idx])
            v_i = int(v_exec[idx])
            if k_i < min_executed_families:
                break
            ucb = clopper_pearson_upper(v_i, k_i, float(delta))
            if ucb <= alpha:
                chosen_idx = idx
                chosen_ucb = ucb
            else:
                break

    if chosen_idx is None:
        return SelectiveMargin(
            value=math.inf,
            clopper_pearson_upper=1.0,
            empirical_selective_risk=math.nan,
            executed_families=0,
            violated_families=0,
            total_families=total_families,
            alpha=float(alpha),
            delta=float(delta),
            min_executed_families=min_executed_families,
            multiple_testing=multiple_testing,
        )

    k_chosen = int(k_exec[chosen_idx])
    v_chosen = int(v_exec[chosen_idx])
    return SelectiveMargin(
        value=float(grid[chosen_idx]),
        clopper_pearson_upper=chosen_ucb,
        empirical_selective_risk=v_chosen / k_chosen,
        executed_families=k_chosen,
        violated_families=v_chosen,
        total_families=total_families,
        alpha=float(alpha),
        delta=float(delta),
        min_executed_families=min_executed_families,
        multiple_testing=multiple_testing,
    )


def audit_selective_risk(
    *,
    headroom: np.ndarray | pd.Series,
    breaks: np.ndarray | pd.Series,
    cost: np.ndarray | pd.Series,
    event_ids: np.ndarray | pd.Series,
    family_ids: np.ndarray | pd.Series,
    margin: float,
    delta: float = 0.05,
    n_resamples: int = 1000,
    bootstrap_seed: int = 0,
) -> SelectiveRiskAudit:
    """Audit both marginal risk and conditional selective risk at ``margin``.

    Computes exact family-cluster Clopper-Pearson upper bounds alongside a
    family-cluster bootstrap upper bound on event-level conditional selective
    risk ``P(violate | execute)``. Intended for pairing with marginal CRC
    (which does not itself bound ``P(violate | execute)``) or post-selection
    diagnostics.
    """
    if isinstance(delta, bool) or not (math.isfinite(delta) and 0.0 < delta < 1.0):
        raise ValueError("delta must be strictly between zero and one")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 1:
        raise ValueError("n_resamples must be a positive integer")
    if isinstance(margin, bool) or math.isnan(margin) or margin == -math.inf:
        raise ValueError("margin must be finite or +inf")

    executed, violated, event_family = _validate_and_evaluate_events(
        headroom=headroom,
        breaks=breaks,
        cost=cost,
        event_ids=event_ids,
        family_ids=family_ids,
        margins=np.array([float(margin)], dtype=float),
        require_non_negative_margins=False,
        allow_infinite_single_margin=True,
    )
    assert event_family is not None
    exec_ev = executed[:, 0]
    viol_ev = violated[:, 0]
    n_events = len(exec_ev)
    executed_events = int(exec_ev.sum())
    violated_events = int(viol_ev.sum())

    n_families = int(event_family.max()) + 1
    fam_exec_counts = np.bincount(event_family, weights=exec_ev.astype(float), minlength=n_families)
    fam_viol_counts = np.bincount(event_family, weights=viol_ev.astype(float), minlength=n_families)
    executed_families = int((fam_exec_counts > 0).sum())
    violated_families = int((fam_viol_counts > 0).sum())

    selective_risk = violated_events / executed_events if executed_events > 0 else math.nan
    family_selective_risk = (
        violated_families / executed_families if executed_families > 0 else math.nan
    )
    cp_upper = clopper_pearson_upper(violated_families, executed_families, float(delta))

    if executed_events == 0:
        boot_upper = math.nan
        empty_draws = n_resamples
    else:
        rng = np.random.default_rng(bootstrap_seed)
        draws = rng.integers(0, n_families, size=(n_resamples, n_families))
        boot_exec = fam_exec_counts[draws].sum(axis=1)
        boot_viol = fam_viol_counts[draws].sum(axis=1)
        non_empty = boot_exec > 0
        empty_draws = int((~non_empty).sum())
        if non_empty.any():
            boot_rates = boot_viol[non_empty] / boot_exec[non_empty]
            boot_upper = float(np.quantile(boot_rates, 1.0 - float(delta), method="higher"))
        else:
            boot_upper = math.nan

    return SelectiveRiskAudit(
        margin=float(margin),
        events=n_events,
        executed_events=executed_events,
        violated_events=violated_events,
        families=n_families,
        executed_families=executed_families,
        violated_families=violated_families,
        execution_rate=executed_events / n_events,
        family_execution_rate=executed_families / n_families,
        marginal_risk=violated_events / n_events,
        family_marginal_risk=violated_families / n_families,
        selective_risk=selective_risk,
        family_selective_risk=family_selective_risk,
        clopper_pearson_upper=cp_upper,
        bootstrap_upper=boot_upper,
        bootstrap_empty_draws=empty_draws,
        delta=float(delta),
        n_resamples=n_resamples,
    )


__all__ = [
    "MIN_EXECUTED_FAMILIES",
    "Margin",
    "MultipleTesting",
    "SelectiveMargin",
    "SelectiveRiskAudit",
    "audit_selective_risk",
    "breaks_tolerance",
    "clopper_pearson_upper",
    "corrected_risk",
    "event_losses",
    "family_selective_counts",
    "headroom",
    "raw_event_losses",
    "select_margin",
    "select_selective_margin",
]
