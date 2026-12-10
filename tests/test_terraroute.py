"""TerraRoute routing, calibration, baseline, and end-to-end contracts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from terraroute.budgets import add_joint_pass
from terraroute.compute_threads import available_cpus
from terraroute.evaluation import (
    evaluate_routing,
    event_interval_coverage,
    expected_calibration_error,
    gap_closed_score,
    sbs_vbs_gap_closed,
)
from terraroute.manufactured import make_manufactured_plan_outcomes
from terraroute.model import (
    APPLICABILITY_CATEGORICAL_FEATURES,
    CATEGORICAL_FEATURES,
    TerraRouteConfig,
    TerraRouteModel,
)
from terraroute.policy import (
    APPLICABILITY_LOW_REASON,
    deterministic_incumbent,
    select_plan,
    virtual_best,
)
from terraroute.split import split_by_event, subdivide_train_events


def _outcome_rows() -> pd.DataFrame:
    common = {
        "event_id": "event-1",
        "eligible": True,
        "accuracy_budget": 1.0,
        "bias_budget": 1.0,
        "conservation_budget": np.nan,
        "spectrum_budget": 1.0,
        "latency_budget": 1.0,
        "accuracy_error": 0.5,
        "abs_bias": 0.5,
        "conservation_defect_rel": 999.0,
        "spectrum_deviation": 0.5,
        "cold_latency_s": 0.5,
        "peak_mem_mb": 100.0,
    }
    rows = []
    for plan_id in ("pass", "bad-spectrum", "ineligible"):
        row = {**common, "plan_id": plan_id}
        rows.append(row)
    rows[1]["spectrum_deviation"] = 1.01
    rows[2]["eligible"] = False
    return pd.DataFrame(rows)


def _prediction_rows() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "event_id": "event-1",
                "plan_id": "fast",
                "method": "nearest",
                "semantics": "intensive",
                "valid_bounds": False,
                "eligible": True,
                "joint_pass_probability": 0.90,
                "predicted_cold_latency_s": 1.00,
                "predicted_peak_mem_mb": 200.0,
            },
            {
                "event_id": "event-1",
                "plan_id": "tie-low-memory",
                "method": "bilinear",
                "semantics": "intensive",
                "valid_bounds": False,
                "eligible": True,
                "joint_pass_probability": 0.85,
                "predicted_cold_latency_s": 1.04,
                "predicted_peak_mem_mb": 100.0,
            },
            {
                "event_id": "event-1",
                "plan_id": "unsupported",
                "method": "conservative",
                "semantics": "intensive",
                "valid_bounds": False,
                "eligible": False,
                "joint_pass_probability": 0.99,
                "predicted_cold_latency_s": 0.10,
                "predicted_peak_mem_mb": 20.0,
            },
        ]
    )


def test_joint_pass_is_direct_all_budget_label():
    labeled = add_joint_pass(_outcome_rows())
    assert labeled.set_index("plan_id")["joint_pass"].to_dict() == {
        "pass": True,
        "bad-spectrum": False,
        "ineligible": False,
    }
    # Conservation is deliberately ignored where its budget is not applicable.
    assert bool(labeled.loc[labeled["plan_id"] == "pass", "joint_pass"].iloc[0])


def test_joint_pass_rejects_duplicate_plan_identity():
    duplicate = pd.concat([_outcome_rows(), _outcome_rows().iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="must be unique"):
        add_joint_pass(duplicate)


def test_policy_applies_probability_eligibility_and_cost_tie_break():
    decision = select_plan(_prediction_rows(), probability_threshold=0.80)
    assert decision.action == "execute"
    # 1.04 seconds is within five percent of 1.00, so memory breaks the tie.
    assert decision.selected_plan_id == "tie-low-memory"
    assert decision.eligible_candidates == 2
    assert decision.supported_candidates == 2


def test_policy_abstains_when_no_plan_clears_threshold():
    predictions = _prediction_rows()
    predictions.loc[predictions["eligible"], "joint_pass_probability"] = 0.79
    decision = select_plan(predictions, probability_threshold=0.80)
    assert decision.action == "validate_first"
    assert decision.selected_plan_id is None


def test_policy_abstains_on_low_applicability_even_above_probability_threshold():
    predictions = _prediction_rows()
    predictions["applicability"] = "high"
    # "fast" is otherwise the winning, probability-supported plan.
    predictions.loc[predictions["plan_id"] == "fast", "applicability"] = "low"

    decision = select_plan(predictions, probability_threshold=0.80)

    assert decision.action == "validate_first"
    assert decision.reason == APPLICABILITY_LOW_REASON
    assert decision.selected_plan_id is None
    assert decision.supported_candidates == 0
    assert decision.eligible_candidates == 2


def test_policy_ignores_applicability_column_when_all_high():
    predictions = _prediction_rows()
    predictions["applicability"] = "high"

    decision = select_plan(predictions, probability_threshold=0.80)

    assert decision.action == "execute"
    assert decision.selected_plan_id == "tie-low-memory"


def test_deterministic_incumbent_respects_semantics_and_eligibility():
    candidates = _prediction_rows()
    candidates["semantics"] = "extensive"
    candidates["valid_bounds"] = True
    candidates.loc[candidates["method"] == "conservative", "eligible"] = True
    assert deterministic_incumbent(candidates) == "unsupported"
    candidates.loc[candidates["method"] == "conservative", "eligible"] = False
    assert deterministic_incumbent(candidates) == "fast"


def test_virtual_best_uses_measured_pass_and_cost():
    rows = _outcome_rows()
    rows.loc[rows["plan_id"] == "bad-spectrum", "spectrum_deviation"] = 0.5
    rows.loc[rows["plan_id"] == "bad-spectrum", "cold_latency_s"] = 0.52
    rows.loc[rows["plan_id"] == "bad-spectrum", "peak_mem_mb"] = 50.0
    labeled = add_joint_pass(rows)
    assert virtual_best(labeled) == "bad-spectrum"


def test_gap_closed_score_anchors_at_sbs_and_vbs():
    # Router matching SBS exactly closes none of the gap; matching VBS
    # exactly closes all of it.
    assert gap_closed_score(sbs_metric=0.20, router_metric=0.20, vbs_metric=0.05) == 0.0
    assert gap_closed_score(sbs_metric=0.20, router_metric=0.05, vbs_metric=0.05) == 1.0


def test_gap_closed_score_allows_values_outside_zero_to_one():
    # Worse than SBS is a legitimate negative score, not an error.
    assert gap_closed_score(sbs_metric=0.20, router_metric=0.30, vbs_metric=0.05) == pytest.approx(
        -2 / 3
    )
    # Beating the observed oracle on a finite sample is a legitimate score above 1.
    assert gap_closed_score(sbs_metric=0.20, router_metric=0.00, vbs_metric=0.05) == pytest.approx(
        4 / 3
    )


def test_gap_closed_score_returns_none_when_sbs_already_equals_vbs():
    # No gap exists to close -- must not divide by zero.
    assert gap_closed_score(sbs_metric=0.10, router_metric=0.10, vbs_metric=0.10) is None


def test_sbs_vbs_gap_closed_reads_both_metrics_from_routing_and_baselines():
    routing_summary = {"resolved_violation_rate": 0.10, "mean_selected_latency_s": 0.6}
    baselines = {
        "single_best": {"coverage": 1.0, "violation_rate": 0.20, "mean_latency_s": 1.0},
        "virtual_best_oracle": {"coverage": 1.0, "violation_rate": 0.00, "mean_latency_s": 0.5},
    }
    result = sbs_vbs_gap_closed(routing_summary, baselines)
    assert result["comparable"] is True
    assert result["violation_rate"] == pytest.approx(0.5)
    assert result["mean_latency_s"] == pytest.approx(0.8)


def test_sbs_vbs_gap_closed_propagates_missing_baseline_metrics_as_none():
    routing_summary = {"resolved_violation_rate": 0.10, "mean_selected_latency_s": 0.6}
    baselines = {
        "single_best": {"coverage": 1.0, "violation_rate": None, "mean_latency_s": 1.0},
        "virtual_best_oracle": {"coverage": 1.0, "violation_rate": 0.00, "mean_latency_s": 0.5},
    }
    result = sbs_vbs_gap_closed(routing_summary, baselines)
    assert result["violation_rate"] is None
    assert result["mean_latency_s"] == pytest.approx(0.8)


def test_sbs_vbs_gap_closed_is_undefined_under_partial_coverage():
    # A router scored on every event (including unresolvable ones) must not
    # be compared against a baseline whose own violation_rate silently
    # excluded the events it couldn't resolve -- that would score the
    # router against an easier population than it actually faced.
    routing_summary = {"resolved_violation_rate": 0.10, "mean_selected_latency_s": 0.6}
    baselines = {
        "single_best": {"coverage": 1.0, "violation_rate": 0.20, "mean_latency_s": 1.0},
        "virtual_best_oracle": {"coverage": 0.90, "violation_rate": 0.00, "mean_latency_s": 0.5},
    }
    result = sbs_vbs_gap_closed(routing_summary, baselines)
    assert result["comparable"] is False
    assert result["violation_rate"] is None
    assert result["mean_latency_s"] is None
    assert result["single_best_coverage"] == 1.0
    assert result["virtual_best_coverage"] == 0.90


def test_event_split_has_no_leakage():
    outcomes = make_manufactured_plan_outcomes(n_events=40, seed=3)
    train, calibration, test = split_by_event(outcomes, seed=7)
    event_sets = [set(part["event_id"]) for part in (train, calibration, test)]
    assert event_sets[0].isdisjoint(event_sets[1])
    assert event_sets[0].isdisjoint(event_sets[2])
    assert event_sets[1].isdisjoint(event_sets[2])
    assert set.union(*event_sets) == set(outcomes["event_id"])


def _routing_outcome_row(event_id: str, plan_id: str, *, cold_latency_s: float) -> dict:
    return {
        "event_id": event_id,
        "plan_id": plan_id,
        "eligible": True,
        "accuracy_budget": 1.0,
        "bias_budget": 1.0,
        "conservation_budget": np.nan,
        "spectrum_budget": 1.0,
        "latency_budget": 1.0,
        "accuracy_error": 0.01,
        "abs_bias": 0.01,
        "conservation_defect_rel": 0.0,
        "spectrum_deviation": 0.01,
        "cold_latency_s": cold_latency_s,
        "peak_mem_mb": 100.0,
    }


def _routing_prediction_row(
    event_id: str,
    plan_id: str,
    method: str,
    *,
    applicability: str,
    joint_pass_probability: float,
    predicted_cold_latency_s: float,
) -> dict:
    return {
        "event_id": event_id,
        "plan_id": plan_id,
        "method": method,
        "semantics": "intensive",
        "valid_bounds": False,
        "eligible": True,
        "applicability": applicability,
        "raw_joint_pass_probability": joint_pass_probability,
        "joint_pass_probability": joint_pass_probability,
        "predicted_cold_latency_s": predicted_cold_latency_s,
        "predicted_peak_mem_mb": 100.0,
        "predicted_accuracy_error": 0.01,
        "accuracy_interval_lower": 0.0,
        "accuracy_interval_upper": 0.05,
    }


def test_evaluate_routing_reports_applicability_low_events():
    observed = pd.DataFrame(
        [
            _routing_outcome_row("ev-normal", "ev-normal:fast", cold_latency_s=0.5),
            _routing_outcome_row("ev-normal", "ev-normal:slow", cold_latency_s=0.8),
            _routing_outcome_row("ev-low", "ev-low:fast", cold_latency_s=0.5),
            _routing_outcome_row("ev-low", "ev-low:slow", cold_latency_s=0.8),
        ]
    )
    predictions = pd.DataFrame(
        [
            _routing_prediction_row(
                "ev-normal",
                "ev-normal:fast",
                "nearest",
                applicability="high",
                joint_pass_probability=0.95,
                predicted_cold_latency_s=0.5,
            ),
            _routing_prediction_row(
                "ev-normal",
                "ev-normal:slow",
                "bilinear",
                applicability="high",
                joint_pass_probability=0.10,
                predicted_cold_latency_s=0.8,
            ),
            _routing_prediction_row(
                "ev-low",
                "ev-low:fast",
                "nearest",
                applicability="low",
                joint_pass_probability=0.95,
                predicted_cold_latency_s=0.5,
            ),
            _routing_prediction_row(
                "ev-low",
                "ev-low:slow",
                "bilinear",
                applicability="low",
                joint_pass_probability=0.95,
                predicted_cold_latency_s=0.8,
            ),
        ]
    )

    summary, decisions = evaluate_routing(predictions, observed, probability_threshold=0.80)

    assert summary["n_events"] == 2
    assert summary["applicability_low_events"] == 1
    low_decision = next(record for record in decisions if record["event_id"] == "ev-low")
    assert low_decision["action"] == "validate_first"
    assert low_decision["reason"] == APPLICABILITY_LOW_REASON
    normal_decision = next(record for record in decisions if record["event_id"] == "ev-normal")
    assert normal_decision["action"] == "execute"


def test_model_calibration_and_conformal_outputs():
    outcomes = make_manufactured_plan_outcomes(n_events=140, seed=4)
    train, calibration, test = split_by_event(outcomes, seed=4)
    reduced_train, validation = subdivide_train_events(train, seed=4)
    model = TerraRouteModel.fit(
        reduced_train,
        calibration,
        TerraRouteConfig(random_state=4, max_iter=60, min_samples_leaf=5),
        applicability_fit_split="validation",
        validation=validation,
    )
    predictions = model.predict(test)
    assert model.conformal_radius >= 0
    assert model.fit_threads is not None and 1 <= model.fit_threads <= available_cpus()
    assert predictions["joint_pass_probability"].between(0, 1).all()
    assert (predictions["accuracy_interval_lower"] >= 0).all()
    assert (predictions["accuracy_interval_upper"] >= predictions["accuracy_interval_lower"]).all()
    assert predictions[["event_id", "plan_id"]].duplicated().sum() == 0


def _halves_by_event(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    events = sorted(frame["event_id"].unique())
    first = frame["event_id"].isin(events[::2])
    return frame.loc[first].copy(), frame.loc[~first].copy()


def test_envelope_and_probability_map_fit_on_validation_not_on_calibration():
    outcomes = make_manufactured_plan_outcomes(n_events=320, seed=12, timing_repeats=1)
    train, calibration, test = split_by_event(outcomes, seed=12)
    reduced_train, validation = subdivide_train_events(train, seed=12)
    calibration_a, calibration_b = _halves_by_event(calibration)
    config = TerraRouteConfig(random_state=12, max_iter=20)

    model_a = TerraRouteModel.fit(
        reduced_train,
        calibration_a,
        config,
        applicability_fit_split="validation",
        validation=validation,
    )
    model_b = TerraRouteModel.fit(
        reduced_train,
        calibration_b,
        config,
        applicability_fit_split="validation",
        validation=validation,
    )

    assert model_a.applicability_fit_split == "validation"
    threshold = model_a.applicability_model.to_dict()["threshold"]
    assert np.isfinite(threshold)
    assert model_b.applicability_model.to_dict()["threshold"] == threshold
    calibration_events = calibration_a.drop_duplicates(subset="event_id")
    pd.testing.assert_frame_equal(
        model_a.applicability_model.score(calibration_events),
        model_b.applicability_model.score(calibration_events),
    )
    validation_fitted = ["applicability", "knn_distance", "joint_pass_probability"]
    pd.testing.assert_frame_equal(
        model_a.predict(test)[validation_fitted], model_b.predict(test)[validation_fitted]
    )
    assert model_a.conformal_radius != model_b.conformal_radius


def test_conformal_radius_does_not_depend_on_the_validation_frame():
    outcomes = make_manufactured_plan_outcomes(n_events=320, seed=12, timing_repeats=1)
    train, calibration, test = split_by_event(outcomes, seed=12)
    reduced_train, validation = subdivide_train_events(train, seed=12)
    validation_a, validation_b = _halves_by_event(validation)
    config = TerraRouteConfig(random_state=12, max_iter=20)

    model_a = TerraRouteModel.fit(
        reduced_train,
        calibration,
        config,
        applicability_fit_split="validation",
        validation=validation_a,
    )
    model_b = TerraRouteModel.fit(
        reduced_train,
        calibration,
        config,
        applicability_fit_split="validation",
        validation=validation_b,
    )

    threshold_a = model_a.applicability_model.to_dict()["threshold"]
    threshold_b = model_b.applicability_model.to_dict()["threshold"]
    assert np.isfinite(threshold_a) and np.isfinite(threshold_b)
    assert threshold_a != threshold_b
    predictions_a = model_a.predict(test)
    predictions_b = model_b.predict(test)
    pd.testing.assert_series_equal(
        predictions_a["raw_joint_pass_probability"], predictions_b["raw_joint_pass_probability"]
    )
    calibrated_a = predictions_a["joint_pass_probability"]
    assert not calibrated_a.equals(predictions_b["joint_pass_probability"])
    assert model_a.conformal_radius == model_b.conformal_radius
    interval = ["accuracy_interval_lower", "accuracy_interval_upper"]
    pd.testing.assert_frame_equal(predictions_a[interval], predictions_b[interval])


def test_fit_records_the_declared_split_and_refuses_a_frame_that_contradicts_it():
    outcomes = make_manufactured_plan_outcomes(n_events=100, seed=4, timing_repeats=1)
    train, calibration, _test = split_by_event(outcomes, seed=4)
    reduced_train, validation = subdivide_train_events(train, seed=4)
    config = TerraRouteConfig(random_state=4, max_iter=20)

    september = TerraRouteModel.fit(
        reduced_train, calibration, config, applicability_fit_split="calibration"
    )
    assert september.applicability_fit_split == "calibration"
    current = TerraRouteModel.fit(
        reduced_train,
        calibration,
        config,
        applicability_fit_split="validation",
        validation=validation,
    )
    assert current.applicability_fit_split == "validation"

    with pytest.raises(ValueError, match="needs a validation frame"):
        TerraRouteModel.fit(
            reduced_train, calibration, config, applicability_fit_split="validation"
        )
    with pytest.raises(ValueError, match="takes no validation frame"):
        TerraRouteModel.fit(
            reduced_train,
            calibration,
            config,
            applicability_fit_split="calibration",
            validation=validation,
        )
    with pytest.raises(ValueError, match="unknown applicability_fit_split"):
        TerraRouteModel.fit(reduced_train, calibration, config, applicability_fit_split="test")
    for overlapping in (train, _halves_by_event(calibration)[0]):
        with pytest.raises(ValueError, match="overlap"):
            TerraRouteModel.fit(
                reduced_train,
                calibration,
                config,
                applicability_fit_split="validation",
                validation=overlapping,
            )


def test_predictions_do_not_depend_on_the_family_label():
    outcomes = make_manufactured_plan_outcomes(n_events=140, seed=4, timing_repeats=1)
    train, calibration, test = split_by_event(outcomes, seed=4)
    reduced_train, validation = subdivide_train_events(train, seed=4)
    model = TerraRouteModel.fit(
        reduced_train,
        calibration,
        TerraRouteConfig(random_state=4, max_iter=60, min_samples_leaf=5),
        applicability_fit_split="validation",
        validation=validation,
    )
    relabeled = test.copy()
    for column in ("source_family", "field_family"):
        relabeled[column] = "a_family_never_seen_in_training"

    pd.testing.assert_frame_equal(model.predict(test), model.predict(relabeled))


def test_family_label_columns_are_not_model_or_envelope_features():
    label_columns = {"source_family", "field_family"}
    assert not label_columns & set(CATEGORICAL_FEATURES)
    assert not label_columns & set(APPLICABILITY_CATEGORICAL_FEATURES)


def test_held_out_family_is_judged_by_its_measured_features_not_its_label():
    outcomes = make_manufactured_plan_outcomes(n_events=240, seed=11, timing_repeats=1)
    train, calibration, test = split_by_event(outcomes, seed=11)
    reduced_train, validation = subdivide_train_events(train, seed=11)
    held_out = "analytic_affine"
    model = TerraRouteModel.fit(
        reduced_train.loc[reduced_train["source_family"] != held_out],
        calibration.loc[calibration["source_family"] != held_out],
        TerraRouteConfig(random_state=11, max_iter=20),
        applicability_fit_split="validation",
        validation=validation.loc[validation["source_family"] != held_out],
    )
    held_out_events = test.loc[test["source_family"] == held_out].drop_duplicates(subset="event_id")

    scored = model.applicability_model.score(held_out_events)
    assert np.isfinite(model.applicability_model.threshold)
    assert (scored["unseen_categories"] == 0).all()
    assert (scored["off_constant_features"] == 0).all()


def test_expected_calibration_error_is_zero_for_perfect_calibration():
    # Each bin's mean predicted probability exactly equals its observed rate:
    # bin [0.7, 0.8) has p=0.75 x4, 3/4 positive; bin [0.2, 0.3) has p=0.25 x4, 1/4 positive.
    probabilities = np.array([0.75, 0.75, 0.75, 0.75, 0.25, 0.25, 0.25, 0.25])
    labels = np.array([1, 1, 1, 0, 1, 0, 0, 0])
    ece = expected_calibration_error(probabilities, labels, n_bins=10)
    assert ece == pytest.approx(0.0, abs=1e-9)


def test_expected_calibration_error_matches_hand_computed_single_bin_case():
    # n_bins=1 collapses to |mean(p) - mean(labels)| over everything.
    probabilities = np.array([0.1, 0.2, 0.9])
    labels = np.array([0, 0, 1])
    expected = abs(probabilities.mean() - labels.mean())
    assert expected_calibration_error(probabilities, labels, n_bins=1) == pytest.approx(expected)


def test_expected_calibration_error_weights_bins_by_population_share():
    # A confident-and-wrong bin with more rows should dominate the average.
    probabilities = np.array([0.95, 0.95, 0.95, 0.95, 0.05])
    labels = np.array([0, 0, 0, 0, 0])
    # bin [0.9, 1.0): mean_p=0.95, observed_rate=0.0, weight 4/5
    # bin [0.0, 0.1): mean_p=0.05, observed_rate=0.0, weight 1/5
    expected = (4 / 5) * 0.95 + (1 / 5) * 0.05
    assert expected_calibration_error(probabilities, labels, n_bins=10) == pytest.approx(expected)


def test_expected_calibration_error_handles_a_probability_of_exactly_one():
    # Must not spill into a phantom n_bins-th bin.
    probabilities = np.array([1.0, 1.0])
    labels = np.array([1, 0])
    ece = expected_calibration_error(probabilities, labels, n_bins=10)
    assert ece == pytest.approx(0.5)


def test_expected_calibration_error_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        expected_calibration_error(np.array([0.1, 0.2]), np.array([0]))


def test_expected_calibration_error_rejects_empty_input():
    with pytest.raises(ValueError, match="at least one row"):
        expected_calibration_error(np.array([]), np.array([]))


def test_expected_calibration_error_rejects_out_of_range_probabilities():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        expected_calibration_error(np.array([1.5]), np.array([1]))


# ---------------------------------------------------------------------------
# event_interval_coverage (Fable review item 1, 2026-09-03): the conformal
# radius is calibrated per event (max residual over the event's own rows),
# so the H2 coverage band applies at that unit, not per row -- this must
# differ from a naive row-level mean whenever a single event has mixed
# covered/uncovered rows.
# ---------------------------------------------------------------------------


def test_event_interval_coverage_requires_every_row_of_an_event_covered():
    # event A: both rows covered -> counts as covered.
    # event B: one covered, one not -> the whole event counts as NOT covered,
    # even though row-level coverage across all four rows is 3/4.
    covered = pd.Series([True, True, True, False])
    group_ids = pd.Series(["A", "A", "B", "B"])
    assert covered.mean() == pytest.approx(0.75)
    assert event_interval_coverage(covered, group_ids) == pytest.approx(0.5)


def test_event_interval_coverage_matches_row_level_when_no_event_is_mixed():
    covered = pd.Series([True, True, False, False])
    group_ids = pd.Series(["A", "A", "B", "B"])
    assert event_interval_coverage(covered, group_ids) == pytest.approx(0.5)
    assert event_interval_coverage(covered, group_ids) == pytest.approx(float(covered.mean()))


def test_event_interval_coverage_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        event_interval_coverage(pd.Series([True, False]), pd.Series(["A"]))


def test_event_interval_coverage_rejects_empty_input():
    with pytest.raises(ValueError, match="at least one row"):
        event_interval_coverage(pd.Series([], dtype=bool), pd.Series([], dtype=object))


def test_evaluate_routing_reports_both_event_and_row_interval_coverage():
    # event "mixed": two eligible candidate rows, only one interval-covered
    # -> row coverage 0.5, event coverage 0.0 (not every row of the event
    # was covered).
    observed = pd.DataFrame(
        [
            _routing_outcome_row("mixed", "mixed:fast", cold_latency_s=0.5),
            _routing_outcome_row("mixed", "mixed:slow", cold_latency_s=0.8),
        ]
    )
    observed.loc[observed["plan_id"] == "mixed:slow", "accuracy_error"] = 999.0
    predictions = pd.DataFrame(
        [
            _routing_prediction_row(
                "mixed",
                "mixed:fast",
                "nearest",
                applicability="high",
                joint_pass_probability=0.95,
                predicted_cold_latency_s=0.5,
            ),
            _routing_prediction_row(
                "mixed",
                "mixed:slow",
                "bilinear",
                applicability="high",
                joint_pass_probability=0.10,
                predicted_cold_latency_s=0.8,
            ),
        ]
    )

    summary, _decisions = evaluate_routing(predictions, observed, probability_threshold=0.80)

    assert summary["interval_coverage_row"] == pytest.approx(0.5)
    assert summary["interval_coverage_event"] == pytest.approx(0.0)
    assert summary["accuracy_interval_coverage"] == pytest.approx(summary["interval_coverage_row"])
