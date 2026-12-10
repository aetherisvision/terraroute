"""Evaluation of routing decisions against measured outcomes.

Rubric element: Model/Pipeline Analysis and Discussion.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Literal, NamedTuple

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from terraroute.budgets import add_joint_pass
from terraroute.manufactured import DOMAIN_SIZE_KM
from terraroute.policy import (
    APPLICABILITY_LOW_REASON,
    deterministic_incumbent,
    fit_single_best_method,
    select_plan,
    virtual_best,
)
from terraroute.split import require_disjoint

_LOOKUP_KEY_LEVELS: tuple[tuple[str, ...], ...] = (
    ("method", "source_family", "n_source_bucket", "resolution_band"),
    ("method", "source_family", "n_source_bucket"),
    ("method", "source_family"),
    ("method",),
)
_LOOKUP_MIN_GROUP_SIZE = 3

BASELINE_SELECTION = "lowest_validation_mae; selection not repeated within bootstrap"


class StrongestBaseline(NamedTuple):
    """The comparator H1 is scored against: chosen on validation, scored on test."""

    name: Literal["lookup", "training_mean"]
    validation_mae: dict[str, float]
    test_absolute_errors: dict[str, np.ndarray]

    @property
    def absolute_error(self) -> np.ndarray:
        return self.test_absolute_errors[self.name]


def select_strongest_baseline(
    comparator_absolute_errors: Callable[[pd.DataFrame], dict[str, np.ndarray]],
    *,
    training: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    key: str,
) -> StrongestBaseline:
    """Choose the H1 comparator on ``validation`` and return its errors on ``test``.

    ``comparator_absolute_errors(frame)`` returns each comparator's absolute
    error on ``frame`` keyed ``"training_mean"`` and ``"lookup"``. Each tier
    supplies its own (Tier A keys its lookup on source family and geometry,
    Tier B on region and geometry) and shares everything else here:
    ``validation`` must be non-empty and disjoint on ``key`` from both
    ``training`` and ``test`` (the frozen test rows must never steer the
    choice; publication-plan defect 5, 2026-10-23), both validation MAEs
    must be finite, and the lower validation MAE wins, the lookup on a tie.
    """
    if validation.empty:
        raise ValueError("validation must be non-empty")
    require_disjoint(training, validation, key, label_a="training", label_b="validation")
    require_disjoint(validation, test, key, label_a="validation", label_b="test")
    validation_mae = {
        name: float(np.mean(errors))
        for name, errors in comparator_absolute_errors(validation).items()
    }
    if not all(np.isfinite(mae) for mae in validation_mae.values()):
        raise ValueError(f"every comparator's validation MAE must be finite, got {validation_mae}")
    name: Literal["lookup", "training_mean"] = (
        "lookup" if validation_mae["lookup"] <= validation_mae["training_mean"] else "training_mean"
    )
    return StrongestBaseline(name, validation_mae, comparator_absolute_errors(test))


def event_interval_coverage(covered: pd.Series, group_ids: pd.Series | np.ndarray) -> float:
    """Event/config-level (calibrated-unit) interval coverage.

    ``covered.groupby(group_ids).all().mean()`` -- an event (or Tier B
    config) counts as "covered" only when *every* one of its own rows is,
    not on a per-row average. This is the unit the conformal radius is
    actually calibrated at (every rung's ``fit`` reduces calibration
    residuals to one max score per held-out event/config before computing
    the radius -- see ``conformal.grouped_max_radius``), so it is also the
    unit the frozen H2 coverage bands (``frozen.FROZEN.h2_overall_coverage``/
    ``h2_group_coverage``) are stated against (Fable review item 1,
    2026-09-03: prior reports evaluated coverage per candidate row instead,
    a real unit mismatch between the calibrated quantity and the reported
    one -- see ``test_open.py``'s H2 reporting, which now reports both this
    and the plain per-row figure under ``interval_coverage_event``/
    ``interval_coverage_row``).
    """
    covered_arr = np.asarray(covered, dtype=bool)
    group_arr = np.asarray(group_ids)
    if len(covered_arr) != len(group_arr):
        raise ValueError("covered and group_ids must be the same length")
    if len(covered_arr) == 0:
        raise ValueError("event_interval_coverage requires at least one row")
    frame = pd.DataFrame({"covered": covered_arr, "group": group_arr})
    return float(frame.groupby("group")["covered"].all().mean())


def hierarchical_lookup(
    training: pd.DataFrame,
    candidates: pd.DataFrame,
    outcome: str,
    key_levels: tuple[tuple[str, ...], ...],
    min_group_size: int,
    *,
    key_builder: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
) -> np.ndarray:
    """Shared cascade: the finest-to-coarsest hierarchical shrinkage lookup
    both Tier A's :func:`lookup_baseline_predictions` and Tier B's own
    ``test_open._tierb_lookup_baseline`` reduce to (Fable review item 3,
    2026-09-03 -- previously two independently hand-copied loops that could
    silently drift apart).

    For each row of ``candidates``, tries ``key_levels`` in order (finest
    first); at each level, groups ``training`` by that key and takes the
    group mean of ``outcome`` wherever the group has at least
    ``min_group_size`` training rows, matching any as-yet-unresolved
    candidate row on those key columns. A row still unresolved after every
    level falls back to the unconditional training mean of ``outcome`` --
    this only happens if even the coarsest key (conventionally
    ``("method",)``) has fewer than ``min_group_size`` rows, not expected in
    practice but guarded rather than left to raise or return NaN.

    ``key_builder``, when given, is applied to both ``training`` and
    ``candidates`` before grouping/matching -- for computing derived key
    columns (e.g. Tier A's ``n_source_bucket``/``resolution_band`` bucketing,
    see :func:`_lookup_keys`) fresh on each frame rather than trusting them
    to already exist as columns. When omitted, ``key_levels`` must already
    name columns present on both frames.
    """
    training_keyed = key_builder(training) if key_builder is not None else training
    candidate_keyed = key_builder(candidates) if key_builder is not None else candidates
    global_mean = float(training_keyed[outcome].mean())

    predictions = np.full(len(candidate_keyed), np.nan, dtype=float)
    resolved = np.zeros(len(candidate_keyed), dtype=bool)
    for keys in key_levels:
        remaining = np.flatnonzero(~resolved)
        if remaining.size == 0:
            break
        stats = training_keyed.groupby(list(keys))[outcome].agg(["mean", "count"])
        valid_means = stats.loc[stats["count"] >= min_group_size, "mean"]
        matched = candidate_keyed.iloc[remaining][list(keys)].merge(
            valid_means.rename("value").reset_index(), on=list(keys), how="left"
        )
        values = matched["value"].to_numpy(dtype=float)
        found = ~np.isnan(values)
        predictions[remaining[found]] = values[found]
        resolved[remaining[found]] = True
    predictions[~resolved] = global_mean
    return predictions


def evaluate_routing(
    predictions: pd.DataFrame,
    observed: pd.DataFrame,
    probability_threshold: float = 0.80,
) -> tuple[dict, list[dict]]:
    """Score execution, abstention, risk, cost, and calibration."""
    observed = add_joint_pass(observed)
    truth = observed.set_index(["event_id", "plan_id"])
    if not truth.index.is_unique:
        raise ValueError("observed (event_id, plan_id) pairs must be unique")
    decisions: list[dict] = []
    automatic_violations: list[bool] = []
    resolved_violations: list[bool] = []
    executions: list[int] = []
    selected_latencies: list[float] = []
    oracle_gaps: list[float] = []

    for event_id, candidate_predictions in predictions.groupby("event_id", sort=True):
        candidate_observations = observed.loc[observed["event_id"] == event_id]
        decision = select_plan(candidate_predictions, probability_threshold)
        oracle_plan = virtual_best(candidate_observations)
        record = decision.model_dump()
        record["oracle_plan_id"] = oracle_plan
        if decision.action == "execute":
            selected = truth.loc[(event_id, decision.selected_plan_id)]
            violation = not bool(selected["joint_pass"])
            automatic_violations.append(violation)
            resolved_violations.append(violation)
            executions.append(1)
            selected_latencies.append(float(selected["cold_latency_s"]))
            if oracle_plan is not None:
                oracle_latency = float(truth.loc[(event_id, oracle_plan), "cold_latency_s"])
                oracle_gaps.append(float(selected["cold_latency_s"]) - oracle_latency)
            record["selected_joint_pass"] = bool(selected["joint_pass"])
        else:
            # "Validate first" means measure all eligible candidates, then use the oracle choice.
            executions.append(int(candidate_observations["eligible"].astype(bool).sum()))
            no_valid_plan = oracle_plan is None
            resolved_violations.append(no_valid_plan)
            record["selected_joint_pass"] = None
            if oracle_plan is not None:
                selected_latencies.append(
                    float(truth.loc[(event_id, oracle_plan), "cold_latency_s"])
                )
        decisions.append(record)

    merged = predictions.merge(
        observed[["event_id", "plan_id", "joint_pass", "accuracy_error"]],
        on=["event_id", "plan_id"],
        validate="one_to_one",
    )
    eligible = merged.loc[merged["eligible"].astype(bool)]
    interval_covered = (eligible["accuracy_error"] >= eligible["accuracy_interval_lower"]) & (
        eligible["accuracy_error"] <= eligible["accuracy_interval_upper"]
    )
    n_events = len(decisions)
    n_automatic = len(automatic_violations)
    applicability_low_events = sum(
        1 for record in decisions if record["reason"] == APPLICABILITY_LOW_REASON
    )
    summary = {
        "n_events": n_events,
        "automatic_events": n_automatic,
        "abstained_events": n_events - n_automatic,
        "applicability_low_events": applicability_low_events,
        "coverage": n_automatic / n_events if n_events else np.nan,
        "automatic_violation_rate": (
            float(np.mean(automatic_violations)) if automatic_violations else None
        ),
        "resolved_violation_rate": float(np.mean(resolved_violations)),
        "mean_executions": float(np.mean(executions)),
        "mean_selected_latency_s": float(np.mean(selected_latencies)),
        "mean_oracle_latency_gap_s": float(np.mean(oracle_gaps)) if oracle_gaps else None,
        "candidate_brier_raw": float(
            brier_score_loss(eligible["joint_pass"], eligible["raw_joint_pass_probability"])
        ),
        "candidate_brier_calibrated": float(
            brier_score_loss(eligible["joint_pass"], eligible["joint_pass_probability"])
        ),
        # Row-level coverage, kept for continuity with existing callers.
        # H2's frozen band is stated against the calibrated (event) unit --
        # see interval_coverage_event/interval_coverage_row below, and
        # event_interval_coverage's own docstring (Fable review item 1,
        # 2026-09-03).
        "accuracy_interval_coverage": float(interval_covered.mean()),
        "interval_coverage_row": float(interval_covered.mean()),
        "interval_coverage_event": event_interval_coverage(interval_covered, eligible["event_id"]),
    }
    return summary, decisions


def evaluate_baselines(training: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Score the deterministic, fixed-method, and virtual-best comparators."""
    training = add_joint_pass(training)
    test = add_joint_pass(test)
    single_best_method = fit_single_best_method(training)
    incumbent_ids: list[str | None] = []
    single_best_ids: list[str | None] = []
    oracle_ids: list[str | None] = []
    for _, candidates in test.groupby("event_id", sort=True):
        incumbent_ids.append(deterministic_incumbent(candidates))
        match = candidates.loc[
            (candidates["method"] == single_best_method) & candidates["eligible"].astype(bool)
        ]
        single_best_ids.append(None if match.empty else str(match.iloc[0]["plan_id"]))
        oracle_ids.append(virtual_best(candidates))
    return {
        "deterministic_incumbent": _score_plan_ids(test, incumbent_ids),
        "single_best": {
            "method": single_best_method,
            **_score_plan_ids(test, single_best_ids),
        },
        "virtual_best_oracle": _score_plan_ids(test, oracle_ids),
    }


def lookup_baseline_predictions(
    training: pd.DataFrame, candidates: pd.DataFrame, outcome: str
) -> np.ndarray:
    """Hierarchical shrinkage-lookup baseline for one outcome.

    For each row of ``candidates``, returns the mean of ``outcome`` over
    ``training`` rows sharing the finest key (from
    ``(method, source_family, n_source, resolution_band)`` down to
    ``(method,)``, see ``_LOOKUP_KEY_LEVELS``) that has at least
    ``_LOOKUP_MIN_GROUP_SIZE`` training rows -- a stronger, context-aware
    comparator than a flat per-method training mean, used because an earlier
    review found the per-method mean alone too weak a bar for the H1 claim.

    ``n_source`` is derived as ``round(DOMAIN_SIZE_KM / src_resolution_km)``
    and ``resolution_band`` as ``round(resolution_ratio, 1)``, both computed
    fresh on each frame rather than trusted as existing columns. If even the
    coarsest ``(method,)`` key has fewer than the minimum rows in
    ``training`` for some row (not expected given how the manufactured
    benchmark is generated, but guarded rather than left to raise or return
    NaN), that row falls back to the unconditional training mean of
    ``outcome``.

    A thin wrapper over the shared :func:`hierarchical_lookup` cascade
    (Fable review item 3, 2026-09-03): the cascade loop itself now lives
    there, factored out so Tier B's own lookup baseline
    (``test_open._tierb_lookup_baseline``) is built on the same tested
    implementation instead of a second hand-copied loop.
    """
    return hierarchical_lookup(
        training,
        candidates,
        outcome,
        _LOOKUP_KEY_LEVELS,
        _LOOKUP_MIN_GROUP_SIZE,
        key_builder=_lookup_keys,
    )


def _lookup_keys(frame: pd.DataFrame) -> pd.DataFrame:
    keyed = frame.copy()
    keyed["n_source_bucket"] = (DOMAIN_SIZE_KM / keyed["src_resolution_km"]).round().astype(int)
    keyed["resolution_band"] = keyed["resolution_ratio"].round(1)
    return keyed


def evaluate_outcome_predictions(
    training: pd.DataFrame,
    predictions: pd.DataFrame,
    observed: pd.DataFrame,
    *,
    validation: pd.DataFrame,
    bootstrap_replicates: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 0,
) -> dict:
    """Score error forecasts against two training-derived comparators.

    The training-only per-method mean is kept for continuity, but the
    reported H1 comparator is now the *stronger* of that mean and the
    hierarchical shrinkage lookup (``lookup_baseline_predictions``) -- an
    earlier review found the per-method mean alone too weak a bar. Each
    outcome's report keeps every existing key plus the lookup baseline's MAE,
    the identified strongest baseline, model skill and a bootstrap
    improvement interval against that strongest baseline, and a per-family
    breakdown. The comparators are fit on training rows and the strongest
    one is chosen by its MAE on ``validation`` rows. ``validation`` must
    carry the same outcome and lookup-key columns as ``observed`` and is
    refused if it shares an ``event_id`` with ``training`` or ``observed``.
    Each outcome's report records both comparators' validation MAE under
    ``validation_mae`` and the chosen comparator's MAE on ``observed`` as
    ``strongest_baseline_mae``. The bootstrap holds that selection fixed, so
    its interval does not account for baseline-selection uncertainty and is
    descriptive rather than selection-adjusted.
    """
    from terraroute.model import OUTCOMES

    if bootstrap_replicates < 100:
        raise ValueError("bootstrap_replicates must be at least 100")
    lookup_key_columns = ["source_family", "src_resolution_km", "resolution_ratio"]
    merged = predictions.merge(
        observed[["event_id", "plan_id", *lookup_key_columns, *OUTCOMES]],
        on=["event_id", "plan_id"],
        validate="one_to_one",
    )
    training_means = training.groupby("method")[OUTCOMES].mean()

    def comparator_absolute_errors(frame: pd.DataFrame, *, outcome: str) -> dict[str, np.ndarray]:
        measured = frame[outcome].to_numpy(dtype=float)
        per_method_mean = np.asarray(
            [training_means.loc[method, outcome] for method in frame["method"]], dtype=float
        )
        lookup = lookup_baseline_predictions(training, frame, outcome)
        return {
            "training_mean": np.abs(per_method_mean - measured),
            "lookup": np.abs(lookup - measured),
        }

    reports: dict[str, dict] = {}
    rng = np.random.default_rng(seed)
    alpha = (1.0 - confidence_level) / 2.0
    for outcome in OUTCOMES:
        predicted = merged[f"predicted_{outcome}"].to_numpy(dtype=float)
        measured = merged[outcome].to_numpy(dtype=float)
        model_absolute_error = np.abs(predicted - measured)
        strongest = select_strongest_baseline(
            partial(comparator_absolute_errors, outcome=outcome),
            training=training,
            validation=validation,
            test=merged,
            key="event_id",
        )
        training_mean_absolute_error = strongest.test_absolute_errors["training_mean"]
        lookup_absolute_error = strongest.test_absolute_errors["lookup"]
        strongest_absolute_error = strongest.absolute_error

        model_mae = float(model_absolute_error.mean())
        training_mean_mae = float(training_mean_absolute_error.mean())
        lookup_mae = float(lookup_absolute_error.mean())
        strongest_baseline_mae = float(strongest_absolute_error.mean())

        improvement_interval = _event_block_bootstrap_interval(
            merged["event_id"],
            training_mean_absolute_error,
            model_absolute_error,
            bootstrap_replicates,
            alpha,
            rng,
        )
        improvement_interval_vs_strongest = _event_block_bootstrap_interval(
            merged["event_id"],
            strongest_absolute_error,
            model_absolute_error,
            bootstrap_replicates,
            alpha,
            rng,
        )

        reports[outcome] = {
            "model_mae": model_mae,
            "training_mean_baseline_mae": training_mean_mae,
            "mae_skill_score": (
                1.0 - model_mae / training_mean_mae if training_mean_mae > 0 else None
            ),
            "mean_absolute_error_improvement": training_mean_mae - model_mae,
            "improvement_interval": {
                "lower": improvement_interval[0],
                "upper": improvement_interval[1],
                "confidence_level": confidence_level,
            },
            "lookup_baseline_mae": lookup_mae,
            "validation_mae": strongest.validation_mae,
            "strongest_baseline": strongest.name,
            "strongest_baseline_mae": strongest_baseline_mae,
            "mae_skill_vs_strongest": (
                1.0 - model_mae / strongest_baseline_mae if strongest_baseline_mae > 0 else None
            ),
            "improvement_interval_vs_strongest": {
                "lower": improvement_interval_vs_strongest[0],
                "upper": improvement_interval_vs_strongest[1],
                "confidence_level": confidence_level,
            },
            "by_family": _family_breakdown(
                merged["source_family"],
                merged["event_id"],
                model_absolute_error,
                strongest_absolute_error,
                bootstrap_replicates=bootstrap_replicates,
                confidence_level=confidence_level,
                seed=seed,
            ),
        }
    interval_width = merged["accuracy_interval_upper"] - merged["accuracy_interval_lower"]
    return {
        "baseline": (
            "training-only per-method mean, and a hierarchical shrinkage lookup "
            "keyed on method x source_family x n_source x resolution_band with "
            "fallback to coarser keys (see lookup_baseline_predictions)"
        ),
        "h1_comparator": "strongest registered baseline",
        "baseline_selection": BASELINE_SELECTION,
        "event_block_bootstrap": True,
        "n_validation_events": int(validation["event_id"].nunique()),
        "outcomes": reports,
        "accuracy_interval_mean_width": float(interval_width.mean()),
    }


def event_block_bootstrap_interval(
    event_ids: pd.Series,
    baseline_absolute_error: np.ndarray,
    model_absolute_error: np.ndarray,
    bootstrap_replicates: int,
    alpha: float,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Percentile bootstrap over per-event mean (baseline_abs_err - model_abs_err).

    Public (Fable review item 10, 2026-09-03): this is the same event-block
    (config-block for Tier B) bootstrap every H1 improvement interval in the
    codebase already used privately -- ``verdicts.py``'s shared H1/H4
    pass/fail helper and the per-family interval in :func:`_family_breakdown`
    below both call it directly rather than duplicating the resampling loop.
    """
    per_event = (
        pd.DataFrame(
            {
                "event_id": event_ids.to_numpy(),
                "mae_improvement": baseline_absolute_error - model_absolute_error,
            }
        )
        .groupby("event_id")["mae_improvement"]
        .mean()
        .to_numpy(dtype=float)
    )
    indices = rng.integers(0, len(per_event), size=(bootstrap_replicates, len(per_event)))
    bootstrap = per_event[indices].mean(axis=1)
    return float(np.quantile(bootstrap, alpha)), float(np.quantile(bootstrap, 1.0 - alpha))


# Retained as a private alias: existing call sites (this module, test_open.py)
# imported the underscore-prefixed name before it was made public.
_event_block_bootstrap_interval = event_block_bootstrap_interval


def _family_breakdown(
    source_family: pd.Series,
    event_ids: pd.Series,
    model_absolute_error: np.ndarray,
    strongest_absolute_error: np.ndarray,
    *,
    bootstrap_replicates: int | None = None,
    confidence_level: float = 0.95,
    seed: int = 0,
) -> dict:
    """Per-``source_family`` MAE/skill, plus (Fable review item 6, 2026-09-03)
    a per-family event-block bootstrap improvement interval when
    ``bootstrap_replicates`` is given -- the same interval H1's pooled skill
    already carries (``event_block_bootstrap_interval``), computed
    separately within each family so a per-family H1 verdict
    (``verdicts.py``) has its own interval rather than only a point skill
    estimate. Omitted (``None``, the default) keeps this cheap for callers
    that only want the point estimates, e.g. Tier B's per-family-analog
    breakdown reuse.
    """
    frame = pd.DataFrame(
        {
            "source_family": source_family.to_numpy(),
            "event_id": event_ids.to_numpy(),
            "model_abs_err": model_absolute_error,
            "strongest_abs_err": strongest_absolute_error,
        }
    )
    alpha = (1.0 - confidence_level) / 2.0
    rng = np.random.default_rng(seed)
    breakdown: dict[str, dict] = {}
    for family, group in frame.groupby("source_family", sort=True):
        model_mae = float(group["model_abs_err"].mean())
        strongest_mae = float(group["strongest_abs_err"].mean())
        entry = {
            "model_mae": model_mae,
            "strongest_baseline_mae": strongest_mae,
            "skill": (1.0 - model_mae / strongest_mae if strongest_mae > 0 else None),
            "n_events": int(group["event_id"].nunique()),
        }
        if bootstrap_replicates is not None:
            lower, upper = event_block_bootstrap_interval(
                group["event_id"],
                group["strongest_abs_err"].to_numpy(dtype=float),
                group["model_abs_err"].to_numpy(dtype=float),
                bootstrap_replicates,
                alpha,
                rng,
            )
            entry["improvement_interval"] = {
                "lower": lower,
                "upper": upper,
                "confidence_level": confidence_level,
            }
        breakdown[str(family)] = entry
    return breakdown


def expected_calibration_error(
    probabilities: np.ndarray, labels: np.ndarray, *, n_bins: int = 10
) -> float:
    """Expected calibration error (Guo et al. 2017) over ``n_bins`` equal-width bins.

    Partitions ``[0, 1]`` into ``n_bins`` equal-width bins by
    ``floor(probability * n_bins)`` (a probability of exactly ``1.0`` is
    clamped into the last bin rather than spilling into a phantom
    ``n_bins``-th one). For each non-empty bin, takes the absolute gap
    between the bin's mean predicted probability and its observed positive
    rate (mean of ``labels``), weighted by the bin's share of all rows. An
    empty bin contributes zero, not NaN, so a probability distribution that
    never lands in some bin does not make ECE undefined.

    Used for H2's calibration bound (``docs/VERIFICATION_MAP.md`` item 3 /
    ``terraroute/frozen.py``'s ``h2_ece_max``), applied to Tier A's
    calibrated joint-pass probability only -- see that module's docstring
    for why Tier B has no equivalent.
    """
    probabilities = np.asarray(probabilities, dtype=float)
    labels = np.asarray(labels, dtype=float)
    if len(probabilities) != len(labels):
        raise ValueError("probabilities and labels must be the same length")
    if len(probabilities) == 0:
        raise ValueError("expected_calibration_error requires at least one row")
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    if np.any((probabilities < 0.0) | (probabilities > 1.0)):
        raise ValueError("probabilities must lie in [0, 1]")

    bin_index = np.minimum((probabilities * n_bins).astype(int), n_bins - 1)
    total = len(probabilities)
    ece = 0.0
    for bin_number in range(n_bins):
        mask = bin_index == bin_number
        count = int(mask.sum())
        if count == 0:
            continue
        mean_probability = float(probabilities[mask].mean())
        observed_rate = float(labels[mask].mean())
        ece += (count / total) * abs(mean_probability - observed_rate)
    return float(ece)


def gap_closed_score(sbs_metric: float, router_metric: float, vbs_metric: float) -> float | None:
    """Standard algorithm-selection "gap closed" score for a lower-is-better
    metric: (mSBS - ms) / (mSBS - mVBS), per Bischl et al. (2016, ASlib) and
    Kerschke et al. (2019).

    0.0 means the router performs exactly like the single-best-solver (SBS)
    baseline; 1.0 means it matches the virtual-best-solver (VBS) oracle.
    Values outside [0, 1] are legitimate and returned as-is: negative means
    the router underperforms SBS, and above 1 means it beats the observed
    oracle on this particular finite sample. Returns None when SBS already
    equals VBS (no gap exists to close), rather than dividing by zero.
    """
    denominator = sbs_metric - vbs_metric
    if denominator == 0:
        return None
    return (sbs_metric - router_metric) / denominator


def sbs_vbs_gap_closed(routing_summary: dict, baselines: dict) -> dict:
    """Gap-closed score for the router against the SBS/VBS baselines already
    computed by evaluate_baselines, on both the joint-budget violation rate
    (H3/H4's primary outcome) and mean latency (the secondary cost
    outcome).

    Only defined when both baselines have full coverage (a valid selection
    on every event): evaluate_baselines's _score_plan_ids silently excludes
    events where a baseline had no valid plan from its own
    violation_rate/mean_latency_s, while the router's
    resolved_violation_rate counts every event unconditionally (an
    unresolvable event counts as a violation). Comparing the two under
    partial coverage would score the router against an easier population
    than the router itself faced, biasing the score in the router's favor.
    Returns None for both metrics when that comparability condition fails,
    with the coverage figures attached so the reason is visible rather than
    silent.
    """
    sbs = baselines["single_best"]
    vbs = baselines["virtual_best_oracle"]
    comparable = sbs["coverage"] == 1.0 and vbs["coverage"] == 1.0
    result: dict[str, float | bool | None] = {
        "single_best_coverage": sbs["coverage"],
        "virtual_best_coverage": vbs["coverage"],
        "comparable": comparable,
    }
    router_values = {
        "violation_rate": routing_summary.get("resolved_violation_rate"),
        "mean_latency_s": routing_summary.get("mean_selected_latency_s"),
    }
    for metric in ("violation_rate", "mean_latency_s"):
        if not comparable:
            result[metric] = None
            continue
        sbs_value, router_value, vbs_value = sbs[metric], router_values[metric], vbs[metric]
        if any(pd.isna(value) for value in (sbs_value, router_value, vbs_value)):
            result[metric] = None
        else:
            result[metric] = gap_closed_score(sbs_value, router_value, vbs_value)
    return result


def _score_plan_ids(observed: pd.DataFrame, plan_ids: list[str | None]) -> dict:
    indexed = observed.set_index("plan_id")
    selected = [indexed.loc[plan_id] for plan_id in plan_ids if plan_id is not None]
    n_events = len(plan_ids)
    if not selected:
        return {
            "coverage": 0.0,
            "violation_rate": None,
            "mean_latency_s": None,
        }
    violations = [not bool(row["joint_pass"]) for row in selected]
    latencies = [float(row["cold_latency_s"]) for row in selected]
    return {
        "coverage": len(selected) / n_events,
        "violation_rate": float(np.mean(violations)),
        "mean_latency_s": float(np.mean(latencies)),
    }
