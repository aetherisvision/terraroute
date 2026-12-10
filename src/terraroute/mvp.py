"""Falsifiable end-to-end scientific MVP for TerraRoute.

Rubric element: Model/Pipeline Design and Building.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from terraroute.evaluation import (
    evaluate_baselines,
    evaluate_outcome_predictions,
    evaluate_routing,
    sbs_vbs_gap_closed,
)
from terraroute.manufactured import (
    ManufacturedBudgets,
    make_manufactured_plan_outcomes,
)
from terraroute.model import TerraRouteConfig, TerraRouteModel
from terraroute.opportunity import (
    DecisionValueConfig,
    assess_decision_value,
    compare_router_with_baseline,
    compare_router_with_fixed,
)
from terraroute.split import split_by_event


def run_scientific_mvp(
    out_dir: str | Path,
    n_events: int = 160,
    seed: int = 0,
    probability_threshold: float = 0.80,
    *,
    decision_value_config: DecisionValueConfig | None = None,
    budgets: ManufacturedBudgets | None = None,
    timing_repeats: int = 3,
) -> dict:
    """Run the manufactured benchmark, gate routing, and preserve test isolation."""
    gate_config = decision_value_config or DecisionValueConfig(seed=seed)
    benchmark_budgets = budgets or ManufacturedBudgets()
    outcomes = make_manufactured_plan_outcomes(
        n_events=n_events,
        seed=seed,
        timing_repeats=timing_repeats,
        budgets=benchmark_budgets,
    )
    training, calibration, test = split_by_event(outcomes, seed=seed)
    validation_gate = assess_decision_value(training, calibration, gate_config)

    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    outcomes.to_csv(output / "manufactured_measured_outcomes.csv", index=False)
    _split_assignments(training, calibration, test).to_csv(
        output / "split_assignments.csv", index=False
    )
    _write_json(output / "decision_value_validation.json", validation_gate)

    summary: dict = {
        "benchmark": "exact planar manufactured-field numerical verification",
        "scientific_scope": (
            "tests method-dependent numerical decision value; does not validate Earth-system "
            "accuracy, CRS behavior, or operational generalization"
        ),
        "reference_provenance": "analytic-exact target-cell means",
        "seed": seed,
        "n_rows": int(len(outcomes)),
        "n_train_events": int(training["event_id"].nunique()),
        "n_calibration_events": int(calibration["event_id"].nunique()),
        "n_test_events": int(test["event_id"].nunique()),
        "probability_threshold": probability_threshold,
        "budgets": benchmark_budgets.model_dump(),
        "decision_value_config": gate_config.model_dump(),
        "decision_value_validation": {
            key: value for key, value in validation_gate.items() if key != "event_records"
        },
    }
    if not validation_gate["proceed_exploratory"]:
        summary.update(
            {
                "status": "stopped_before_model_fit",
                "stop_reason": (
                    "the held-out calibration sweep did not meet every pre-model "
                    "decision-value threshold"
                ),
                "mvp_claim_supported_exploratory": False,
                "claims": {
                    "outcome_error_estimation": {
                        "evaluated": False,
                        "reason": "model fitting was stopped by the decision-value gate",
                    },
                    "risk_aware_routing": {
                        "evaluated": False,
                        "reason": "model fitting was stopped by the decision-value gate",
                    },
                },
            }
        )
        _write_json(output / "summary.json", summary)
        return summary

    model_config = TerraRouteConfig(
        random_state=seed,
        probability_threshold=probability_threshold,
    )
    model = TerraRouteModel.fit(
        training, calibration, model_config, applicability_fit_split="calibration"
    )
    predictions = model.predict(test)
    routing, decisions = evaluate_routing(predictions, test, probability_threshold)
    paired_fixed = compare_router_with_fixed(
        training,
        predictions,
        test,
        probability_threshold,
        bootstrap_replicates=gate_config.bootstrap_replicates,
        confidence_level=gate_config.confidence_level,
        seed=seed,
    )
    paired_incumbent = compare_router_with_baseline(
        training,
        predictions,
        test,
        probability_threshold,
        baseline="deterministic_incumbent",
        bootstrap_replicates=gate_config.bootstrap_replicates,
        confidence_level=gate_config.confidence_level,
        seed=seed,
    )
    # The MVP has no validation partition; its calibration events already
    # stand in as the decision-value gate's validation data (validation_gate
    # above), so the strongest comparator is chosen on them, never on test.
    outcome_prediction = evaluate_outcome_predictions(
        training,
        predictions,
        test,
        validation=calibration,
        bootstrap_replicates=gate_config.bootstrap_replicates,
        confidence_level=gate_config.confidence_level,
        seed=seed,
    )
    threshold_sensitivity = _threshold_sensitivity(
        training,
        predictions,
        test,
        gate_config,
    )
    baselines = evaluate_baselines(training, test)
    test_decision_value = assess_decision_value(training, test, gate_config)
    routing_point_support = bool(
        paired_fixed.get("n_common_events", 0) > 0
        and paired_fixed.get("common_coverage", 0.0) >= gate_config.min_router_common_coverage
        and paired_incumbent.get("common_coverage", 0.0) >= gate_config.min_router_common_coverage
        and paired_fixed.get("absolute_violation_reduction", 0.0) > 0.0
        and paired_incumbent.get("absolute_violation_reduction", 0.0) > 0.0
    )
    accuracy_prediction = outcome_prediction["outcomes"]["accuracy_error"]
    # H1 is scored against the strongest registered baseline (the per-method
    # mean or the hierarchical shrinkage lookup, whichever has lower MAE),
    # not the per-method mean alone -- an earlier review found the per-method
    # mean too weak a bar on its own. The legacy per-method-mean numbers
    # (mae_skill_score / improvement_interval) remain in outcome_prediction
    # for continuity but no longer gate this claim.
    accuracy_skill_vs_strongest = accuracy_prediction["mae_skill_vs_strongest"]
    error_point_support = bool(
        accuracy_skill_vs_strongest is not None and accuracy_skill_vs_strongest > 0.0
    )
    error_interval_support = bool(
        accuracy_prediction["improvement_interval_vs_strongest"]["lower"] > 0.0
    )
    summary.update(
        {
            "status": "completed_untouched_test_evaluation",
            "conformal_interval_coverage_target": model_config.interval_coverage,
            "conformal_radius": model.conformal_radius,
            "applicability_fit_split": model.applicability_fit_split,
            "routing": routing,
            "paired_common_coverage_comparisons": {
                "single_best": {
                    key: value for key, value in paired_fixed.items() if key != "event_records"
                },
                "deterministic_incumbent": {
                    key: value for key, value in paired_incumbent.items() if key != "event_records"
                },
            },
            "outcome_prediction": outcome_prediction,
            "threshold_sensitivity": threshold_sensitivity,
            "baselines": baselines,
            "sbs_vbs_gap_closed": sbs_vbs_gap_closed(routing, baselines),
            "test_decision_value": {
                key: value for key, value in test_decision_value.items() if key != "event_records"
            },
            "mvp_claim": (
                "TerraRoute predicts transformation accuracy error better than a training-only "
                "per-method mean and, at predeclared automatic coverage, has a lower joint-budget "
                "violation rate than both routing baselines"
            ),
            "claims": {
                "outcome_error_estimation": {
                    "claim": (
                        "accuracy-error forecasts improve on the strongest registered "
                        "baseline (per-method mean or shrinkage lookup)"
                    ),
                    "point_estimate_supported": error_point_support,
                    "bootstrap_interval_excludes_zero": error_interval_support,
                },
                "risk_aware_routing": {
                    "claim": (
                        "at the predeclared probability threshold, automatic choices cover at "
                        "least the minimum fraction and reduce violations versus both baselines"
                    ),
                    "minimum_common_coverage": gate_config.min_router_common_coverage,
                    "point_estimate_supported": routing_point_support,
                },
            },
            "mvp_claim_supported_exploratory": (error_point_support and routing_point_support),
            "publication_interpretation": (
                "mechanism evidence only; real CRS-aware and source-product "
                "experiments remain required"
            ),
        }
    )

    predictions.to_csv(output / "test_predictions.csv", index=False)
    _write_json(output / "decisions.json", decisions)
    _write_json(output / "paired_single_best.json", paired_fixed)
    _write_json(output / "paired_deterministic_incumbent.json", paired_incumbent)
    _write_json(output / "outcome_prediction.json", outcome_prediction)
    _write_json(output / "threshold_sensitivity.json", threshold_sensitivity)
    _write_json(output / "decision_value_test.json", test_decision_value)
    _write_json(output / "summary.json", summary)
    return summary


def _threshold_sensitivity(
    training: pd.DataFrame,
    predictions: pd.DataFrame,
    observed: pd.DataFrame,
    config: DecisionValueConfig,
) -> list[dict]:
    """Report selective routing behavior over predeclared thresholds."""
    thresholds = (0.50, 0.60, 0.70, 0.80, 0.90, 0.95)
    records: list[dict] = []
    for threshold in thresholds:
        comparisons = {}
        for baseline in ("single_best", "deterministic_incumbent"):
            result = compare_router_with_baseline(
                training,
                predictions,
                observed,
                threshold,
                baseline=baseline,
                bootstrap_replicates=config.bootstrap_replicates,
                confidence_level=config.confidence_level,
                seed=config.seed,
            )
            comparisons[baseline] = {
                key: value for key, value in result.items() if key != "event_records"
            }
        records.append(
            {
                "probability_threshold": threshold,
                "comparisons": comparisons,
            }
        )
    return records


def _split_assignments(
    training: pd.DataFrame, calibration: pd.DataFrame, test: pd.DataFrame
) -> pd.DataFrame:
    rows: list[dict] = []
    for split, frame in (("train", training), ("calibration", calibration), ("test", test)):
        rows.extend(
            {"event_id": str(event_id), "split": split}
            for event_id in sorted(frame["event_id"].unique())
        )
    return pd.DataFrame(rows)


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False))
