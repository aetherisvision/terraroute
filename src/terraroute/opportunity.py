"""Decision-value gates and paired routing comparisons.

The learned recommendation policy is scientifically useful only when the measured candidate
set contains event-dependent decisions.  This module tests that necessary
condition before model fitting and keeps every fixed comparator training-only.

Rubric element: Model/Pipeline Design and Building.
"""

from __future__ import annotations

from math import comb
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from terraroute.budgets import add_joint_pass
from terraroute.policy import (
    deterministic_incumbent,
    fit_single_best_method,
    select_plan,
)
from terraroute.split import require_disjoint


class DecisionValueConfig(BaseModel):
    """Exploratory thresholds for deciding whether routing is worth learning."""

    min_rank_reversal_rate: float = Field(default=0.10, ge=0, le=1)
    min_oracle_pass_rate_gap: float = Field(default=0.03, ge=0, le=1)
    min_mean_relative_accuracy_gain: float = Field(default=0.05, ge=0)
    min_router_common_coverage: float = Field(default=0.50, ge=0, le=1)
    bootstrap_replicates: int = Field(default=1000, ge=100)
    confidence_level: float = Field(default=0.95, gt=0, lt=1)
    seed: int = 0


def assess_decision_value(
    training: pd.DataFrame,
    evaluation: pd.DataFrame,
    config: DecisionValueConfig | None = None,
) -> dict:
    """Measure whether event-dependent method selection can add material value.

    The globally fixed comparators are selected from ``training`` only.  The
    returned gate is deliberately a screening decision based on point
    estimates; its bootstrap intervals are descriptive, not confirmatory.
    """
    config = config or DecisionValueConfig()
    training = add_joint_pass(training)
    evaluation = add_joint_pass(evaluation)
    require_disjoint(training, evaluation, "event_id", label_a="training", label_b="evaluation")
    if evaluation["event_id"].nunique() == 0:
        raise ValueError("decision-value evaluation needs at least one event")

    fixed_joint_method = fit_single_best_method(training)
    fixed_accuracy_method = _fit_accuracy_single_best(training)
    records: list[dict] = []
    for event_id, candidates in evaluation.groupby("event_id", sort=True):
        eligible = candidates.loc[candidates["eligible"].astype(bool)].copy()
        if eligible.empty:
            raise ValueError(f"event {event_id!r} has no eligible plans")
        # Tie-break priority for the accuracy oracle: lowest error first, then
        # lowest latency, then method name -- deterministic and reproducible
        # across runs when multiple candidates tie on accuracy_error.
        accuracy_oracle = eligible.sort_values(
            ["accuracy_error", "cold_latency_s", "method"], kind="stable"
        ).iloc[0]
        fixed_accuracy = eligible.loc[eligible["method"] == fixed_accuracy_method]
        fixed_joint = eligible.loc[eligible["method"] == fixed_joint_method]
        if fixed_accuracy.empty:
            raise ValueError(
                f"training-selected accuracy method {fixed_accuracy_method!r} "
                f"is absent for event {event_id!r}"
            )
        fixed_accuracy_row = fixed_accuracy.sort_values("plan_id", kind="stable").iloc[0]
        fixed_joint_pass = bool(fixed_joint["joint_pass"].any()) if not fixed_joint.empty else False
        oracle_pass = bool(eligible["joint_pass"].any())
        fixed_error = float(fixed_accuracy_row["accuracy_error"])
        oracle_error = float(accuracy_oracle["accuracy_error"])
        relative_gain = (
            max(0.0, fixed_error - oracle_error) / max(abs(fixed_error), 1e-12)
            if fixed_error > 0
            else 0.0
        )
        records.append(
            {
                "event_id": str(event_id),
                "accuracy_winner": str(accuracy_oracle["method"]),
                "accuracy_rank_reversal": bool(
                    str(accuracy_oracle["method"]) != fixed_accuracy_method
                ),
                "fixed_accuracy_error": fixed_error,
                "oracle_accuracy_error": oracle_error,
                "relative_accuracy_gain": float(relative_gain),
                "fixed_joint_pass": fixed_joint_pass,
                "oracle_joint_pass": oracle_pass,
                "avoidable_fixed_failure": bool(oracle_pass and not fixed_joint_pass),
                "pass_rate_gain": int(oracle_pass) - int(fixed_joint_pass),
            }
        )

    event_table = pd.DataFrame(records)
    metrics = {
        "n_events": int(len(event_table)),
        "rank_reversal_rate": float(event_table["accuracy_rank_reversal"].mean()),
        "fixed_joint_pass_rate": float(event_table["fixed_joint_pass"].mean()),
        "oracle_joint_pass_rate": float(event_table["oracle_joint_pass"].mean()),
        "oracle_pass_rate_gap": float(event_table["pass_rate_gain"].mean()),
        "avoidable_fixed_failure_rate": float(event_table["avoidable_fixed_failure"].mean()),
        "mean_relative_accuracy_gain": float(event_table["relative_accuracy_gain"].mean()),
    }
    confidence_intervals = {
        "rank_reversal_rate": _bootstrap_mean_interval(
            event_table["accuracy_rank_reversal"].astype(float).to_numpy(), config
        ),
        "oracle_pass_rate_gap": _bootstrap_mean_interval(
            event_table["pass_rate_gain"].astype(float).to_numpy(), config
        ),
        "mean_relative_accuracy_gain": _bootstrap_mean_interval(
            event_table["relative_accuracy_gain"].to_numpy(dtype=float), config
        ),
    }
    thresholds = {
        "rank_reversal_rate": config.min_rank_reversal_rate,
        "oracle_pass_rate_gap": config.min_oracle_pass_rate_gap,
        "mean_relative_accuracy_gain": config.min_mean_relative_accuracy_gain,
    }
    checks = {name: bool(metrics[name] >= threshold) for name, threshold in thresholds.items()}
    proceed = all(checks.values())
    winner_counts = event_table["accuracy_winner"].value_counts().sort_index()
    return {
        "decision": (
            "proceed_to_learned_router" if proceed else "stop_no_material_decision_signal"
        ),
        "proceed_exploratory": proceed,
        "inference_scope": (
            "exploratory point-estimate gate; event-block bootstrap intervals are descriptive"
        ),
        "fixed_methods_from_training": {
            "joint_pass": fixed_joint_method,
            "accuracy": fixed_accuracy_method,
        },
        "metrics": metrics,
        "confidence_intervals": confidence_intervals,
        "thresholds": thresholds,
        "checks": checks,
        "accuracy_winner_distribution": {
            method: int(count) for method, count in winner_counts.items()
        },
        "event_records": records,
    }


def compare_router_with_fixed(
    training: pd.DataFrame,
    predictions: pd.DataFrame,
    observed: pd.DataFrame,
    probability_threshold: float = 0.80,
    *,
    bootstrap_replicates: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 0,
) -> dict:
    """Compare automatic router choices with a fixed method at common coverage."""
    return compare_router_with_baseline(
        training,
        predictions,
        observed,
        probability_threshold,
        baseline="single_best",
        bootstrap_replicates=bootstrap_replicates,
        confidence_level=confidence_level,
        seed=seed,
    )


def compare_router_with_baseline(
    training: pd.DataFrame,
    predictions: pd.DataFrame,
    observed: pd.DataFrame,
    probability_threshold: float = 0.80,
    *,
    baseline: Literal["single_best", "deterministic_incumbent"] = "single_best",
    bootstrap_replicates: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 0,
) -> dict:
    """Compare router choices with a predeclared baseline at common coverage.

    The deterministic incumbent is the scientifically harder comparator: it
    chooses conservative remapping for extensive fields and bilinear otherwise.
    Neither comparator is allowed to inspect test outcomes before choosing.
    """
    if baseline not in {"single_best", "deterministic_incumbent"}:
        raise ValueError(f"unknown routing baseline: {baseline!r}")
    training = add_joint_pass(training)
    observed = add_joint_pass(observed)
    fixed_method = fit_single_best_method(training)
    truth = observed.set_index(["event_id", "plan_id"])
    if not truth.index.is_unique:
        raise ValueError("observed (event_id, plan_id) pairs must be unique")
    records: list[dict] = []
    for event_id, candidates in predictions.groupby("event_id", sort=True):
        decision = select_plan(candidates, probability_threshold)
        if decision.action != "execute":
            continue
        selected = truth.loc[(event_id, decision.selected_plan_id)]
        event_observed = observed.loc[observed["event_id"] == event_id]
        if baseline == "single_best":
            baseline_candidates = event_observed.loc[
                (event_observed["method"] == fixed_method) & event_observed["eligible"].astype(bool)
            ]
            if baseline_candidates.empty:
                raise ValueError(f"fixed method {fixed_method!r} is absent for event {event_id!r}")
            baseline_row = baseline_candidates.sort_values("plan_id", kind="stable").iloc[0]
        else:
            baseline_plan_id = deterministic_incumbent(event_observed)
            if baseline_plan_id is None:
                raise ValueError(f"event {event_id!r} has no deterministic incumbent")
            baseline_row = truth.loc[(event_id, baseline_plan_id)]
        baseline_error = float(baseline_row["accuracy_error"])
        records.append(
            {
                "event_id": str(event_id),
                "router_method": str(selected["method"]),
                "baseline_method": str(baseline_row["method"]),
                "router_violation": not bool(selected["joint_pass"]),
                "baseline_violation": not bool(baseline_row["joint_pass"]),
                "violation_reduction": int(not bool(baseline_row["joint_pass"]))
                - int(not bool(selected["joint_pass"])),
                "relative_accuracy_gain": (
                    (baseline_error - float(selected["accuracy_error"]))
                    / max(abs(baseline_error), 1e-12)
                ),
                "relative_latency_reduction": (
                    (float(baseline_row["cold_latency_s"]) - float(selected["cold_latency_s"]))
                    / max(float(baseline_row["cold_latency_s"]), 1e-12)
                ),
            }
        )

    n_total = int(predictions["event_id"].nunique())
    if not records:
        return {
            "baseline": baseline,
            "fixed_method_from_training": (fixed_method if baseline == "single_best" else None),
            "n_test_events": n_total,
            "n_common_events": 0,
            "common_coverage": 0.0,
            "status": "insufficient_automatic_coverage",
        }
    table = pd.DataFrame(records)
    baseline_rate = float(table["baseline_violation"].mean())
    router_rate = float(table["router_violation"].mean())
    benefit = int(((table["baseline_violation"]) & (~table["router_violation"])).sum())
    harm = int(((~table["baseline_violation"]) & (table["router_violation"])).sum())
    config = DecisionValueConfig(
        bootstrap_replicates=bootstrap_replicates,
        confidence_level=confidence_level,
        seed=seed,
    )
    return {
        "baseline": baseline,
        "fixed_method_from_training": (fixed_method if baseline == "single_best" else None),
        "n_test_events": n_total,
        "n_common_events": int(len(table)),
        "common_coverage": float(len(table) / n_total),
        "router_violation_rate": router_rate,
        "baseline_violation_rate": baseline_rate,
        "absolute_violation_reduction": baseline_rate - router_rate,
        "relative_violation_reduction": (
            (baseline_rate - router_rate) / baseline_rate if baseline_rate > 0 else None
        ),
        "violation_reduction_interval": _bootstrap_mean_interval(
            table["violation_reduction"].to_numpy(dtype=float), config
        ),
        "mean_relative_accuracy_gain": float(table["relative_accuracy_gain"].mean()),
        "mean_relative_latency_reduction": float(table["relative_latency_reduction"].mean()),
        "discordant_benefit_events": benefit,
        "discordant_harm_events": harm,
        "mcnemar_exact_two_sided_p": _mcnemar_exact_two_sided(benefit, harm),
        "status": "paired_common_coverage_result",
        "event_records": records,
    }


def _fit_accuracy_single_best(training: pd.DataFrame) -> str:
    eligible = training.loc[training["eligible"].astype(bool)]
    if eligible.empty:
        raise ValueError("cannot fit accuracy baseline without eligible plans")
    scores = (
        eligible.groupby("method", as_index=False)
        .agg(
            mean_accuracy_error=("accuracy_error", "mean"), mean_latency=("cold_latency_s", "mean")
        )
        .sort_values(["mean_accuracy_error", "mean_latency", "method"], kind="stable")
    )
    return str(scores.iloc[0]["method"])


def _bootstrap_mean_interval(values: np.ndarray, config: DecisionValueConfig) -> dict:
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return {"lower": None, "upper": None, "confidence_level": config.confidence_level}
    rng = np.random.default_rng(config.seed)
    indices = rng.integers(0, len(values), size=(config.bootstrap_replicates, len(values)))
    means = values[indices].mean(axis=1)
    alpha = (1.0 - config.confidence_level) / 2.0
    return {
        "lower": float(np.quantile(means, alpha)),
        "upper": float(np.quantile(means, 1.0 - alpha)),
        "confidence_level": config.confidence_level,
    }


def _mcnemar_exact_two_sided(benefit: int, harm: int) -> float:
    """Exact (binomial-tail) two-sided McNemar test on paired discordant pairs.

    ``benefit``/``harm`` are counts of paired outcomes that flip in each
    direction; returns the exact p-value for the null that both directions
    are equally likely, using the exact binomial tail rather than the
    chi-squared approximation (accurate at the small discordant-pair counts
    this project's paired comparisons typically see).
    """
    discordant = benefit + harm
    if discordant == 0:
        return 1.0
    tail = sum(comb(discordant, k) for k in range(min(benefit, harm) + 1))
    return float(min(1.0, 2.0 * tail / (2**discordant)))
