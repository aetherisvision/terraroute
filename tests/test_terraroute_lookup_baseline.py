"""Contracts for the Tier A manufactured-benchmark defect fixes.

DEFECT 1 (feature leak): ``feature_scale_km`` must be a measurement off the
source cell means, never a read of the closed-form generator's own
parameters.

DEFECT 2 (weak comparator): H1 must be scored against the stronger of the
training-only per-method mean and a hierarchical shrinkage lookup baseline,
not the per-method mean alone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from terraroute.evaluation import (
    evaluate_outcome_predictions,
    hierarchical_lookup,
    lookup_baseline_predictions,
    select_strongest_baseline,
)
from terraroute.manufactured import (
    DOMAIN_SIZE_KM,
    ManufacturedField,
    RectilinearGrid,
    make_manufactured_plan_outcomes,
    manufactured_field_features,
    measured_field_features,
)
from terraroute.model import CATEGORICAL_FEATURES, NUMERIC_FEATURES, OUTCOMES
from terraroute.split import split_by_event, subdivide_train_events

# ---------------------------------------------------------------------------
# DEFECT 1: feature_scale_km must be measured, not read off the generator.
# ---------------------------------------------------------------------------


def test_wave_feature_scale_km_decreases_monotonically_with_x_frequency():
    grid = RectilinearGrid.unit_square(32)
    scales = []
    for p1 in (1, 2, 4):
        field = ManufacturedField(
            family="wave", base=2.5, amplitude=1.0, p1=float(p1), p2=1.0, p3=0.3, p4=0.7
        )
        means = field.cell_means(grid)
        scales.append(measured_field_features(means, grid)["feature_scale_km"])
    assert scales[0] > scales[1] > scales[2]


def test_affine_field_feature_scale_km_is_the_clamped_upper_bound():
    n_source = 32
    grid = RectilinearGrid.unit_square(n_source)
    # A constant field (zero slope) has no decay for the autocorrelation
    # search to find in either direction, so both axes clamp at the
    # half-window bound -- see _autocorrelation_efold_km's docstring for why
    # a constant field is treated the same as "no crossing found" rather
    # than returning zero.
    field = ManufacturedField(family="affine", base=1.0, amplitude=0.0, p1=0.0, p2=0.0)
    means = field.cell_means(grid)
    features = measured_field_features(means, grid)
    expected_clamp = (n_source // 2) * (DOMAIN_SIZE_KM / n_source)
    assert features["feature_scale_km"] == pytest.approx(expected_clamp)


def test_measured_field_features_takes_no_generator_object():
    import inspect

    parameters = list(inspect.signature(measured_field_features).parameters)
    assert parameters == ["source_means", "source"]


def test_audit_generator_feature_scale_km_excluded_from_model_but_present_for_audit():
    assert "audit_generator_feature_scale_km" not in NUMERIC_FEATURES
    assert "audit_generator_feature_scale_km" not in CATEGORICAL_FEATURES

    grid = RectilinearGrid.unit_square(32)
    field = ManufacturedField(
        family="wave", base=2.5, amplitude=1.0, p1=2.0, p2=1.0, p3=0.3, p4=0.7
    )
    means = field.cell_means(grid)
    features = manufactured_field_features(means, grid, field)
    assert "audit_generator_feature_scale_km" in features
    assert "feature_scale_km" in features
    # The generator's own fraction-derived value and the measured
    # autocorrelation length are computed by different means and need not
    # agree -- confirmed different here for a field where they don't.
    assert features["audit_generator_feature_scale_km"] != pytest.approx(
        features["feature_scale_km"]
    )


def test_manufactured_plan_outcomes_carry_the_audit_column_only():
    outcomes = make_manufactured_plan_outcomes(n_events=12, seed=1, timing_repeats=1)
    assert "audit_generator_feature_scale_km" in outcomes.columns
    assert "feature_scale_km" in outcomes.columns
    assert "audit_generator_feature_scale_km" not in NUMERIC_FEATURES
    assert "audit_generator_feature_scale_km" not in CATEGORICAL_FEATURES


# ---------------------------------------------------------------------------
# DEFECT 2: the strong hierarchical shrinkage lookup baseline.
# ---------------------------------------------------------------------------


def test_lookup_baseline_beats_training_mean_on_manufactured_split():
    outcomes = make_manufactured_plan_outcomes(n_events=120, seed=3, timing_repeats=1)
    training, _, test = split_by_event(outcomes, seed=3)
    outcome = "accuracy_error"

    lookup = lookup_baseline_predictions(training, test, outcome)
    training_means = training.groupby("method")[outcome].mean()
    per_method_mean = training_means.loc[test["method"]].to_numpy()
    measured = test[outcome].to_numpy()

    lookup_mae = float(np.mean(np.abs(lookup - measured)))
    per_method_mae = float(np.mean(np.abs(per_method_mean - measured)))
    assert lookup_mae < per_method_mae


def test_lookup_baseline_falls_back_through_coarser_keys_when_unseen():
    training = pd.DataFrame(
        [
            {
                "method": "A",
                "source_family": "fam1",
                "src_resolution_km": 100.0,
                "resolution_ratio": 1.5,
                "accuracy_error": 10.0,
            },
            {
                "method": "A",
                "source_family": "fam1",
                "src_resolution_km": 100.0,
                "resolution_ratio": 2.0,
                "accuracy_error": 20.0,
            },
            {
                "method": "A",
                "source_family": "fam1",
                "src_resolution_km": 100.0,
                "resolution_ratio": 2.5,
                "accuracy_error": 30.0,
            },
            {
                "method": "A",
                "source_family": "fam2",
                "src_resolution_km": 50.0,
                "resolution_ratio": 1.2,
                "accuracy_error": 1.0,
            },
            {
                "method": "A",
                "source_family": "fam2",
                "src_resolution_km": 50.0,
                "resolution_ratio": 1.3,
                "accuracy_error": 2.0,
            },
            {
                "method": "A",
                "source_family": "fam2",
                "src_resolution_km": 50.0,
                "resolution_ratio": 1.4,
                "accuracy_error": 3.0,
            },
            {
                "method": "B",
                "source_family": "fam1",
                "src_resolution_km": 100.0,
                "resolution_ratio": 1.5,
                "accuracy_error": 100.0,
            },
            {
                "method": "B",
                "source_family": "fam1",
                "src_resolution_km": 100.0,
                "resolution_ratio": 1.5,
                "accuracy_error": 200.0,
            },
            {
                "method": "B",
                "source_family": "fam1",
                "src_resolution_km": 100.0,
                "resolution_ratio": 1.5,
                "accuracy_error": 300.0,
            },
        ]
    )
    candidates = pd.DataFrame(
        [
            # Unseen resolution_band at (A, fam1, n_source=10): falls back to
            # the (method, source_family, n_source) mean of 10, 20, 30.
            {
                "method": "A",
                "source_family": "fam1",
                "src_resolution_km": 100.0,
                "resolution_ratio": 99.9,
            },
            # Exact match at the finest key: mean of 100, 200, 300.
            {
                "method": "B",
                "source_family": "fam1",
                "src_resolution_km": 100.0,
                "resolution_ratio": 1.5,
            },
            # Unseen source_family and resolution entirely for method A:
            # falls all the way back to the (method,) mean of all six A rows.
            {
                "method": "A",
                "source_family": "fam_unseen",
                "src_resolution_km": 999.0,
                "resolution_ratio": 7.0,
            },
        ]
    )
    predicted = lookup_baseline_predictions(training, candidates, "accuracy_error")
    np.testing.assert_allclose(predicted, [20.0, 200.0, 11.0])


# ---------------------------------------------------------------------------
# hierarchical_lookup (Fable review item 3, 2026-09-03): the shared cascade
# lookup_baseline_predictions and Tier B's own lookup baseline both build on.
# ---------------------------------------------------------------------------


def test_hierarchical_lookup_matches_lookup_baseline_predictions_via_default_wiring():
    # lookup_baseline_predictions is now a thin wrapper over
    # hierarchical_lookup with Tier A's own key levels/key builder -- calling
    # the generic function directly with the same arguments must reproduce
    # its result exactly.
    outcomes = make_manufactured_plan_outcomes(n_events=48, seed=6, timing_repeats=1)
    training, _, test = split_by_event(outcomes, seed=6)

    from terraroute.evaluation import (
        _LOOKUP_KEY_LEVELS,
        _LOOKUP_MIN_GROUP_SIZE,
        _lookup_keys,
    )

    direct = lookup_baseline_predictions(training, test, "accuracy_error")
    generic = hierarchical_lookup(
        training,
        test,
        "accuracy_error",
        _LOOKUP_KEY_LEVELS,
        _LOOKUP_MIN_GROUP_SIZE,
        key_builder=_lookup_keys,
    )
    np.testing.assert_allclose(direct, generic)


def test_hierarchical_lookup_falls_back_through_arbitrary_key_levels_without_a_key_builder():
    # A generic two-level cascade over columns already present on both
    # frames (no key_builder needed) -- proves the cascade itself is not
    # Tier-A-specific.
    training = pd.DataFrame(
        {
            "region": ["r1", "r1", "r1", "r2", "r2", "r2"],
            "product": ["p"] * 6,
            "value": [10.0, 10.0, 10.0, 20.0, 20.0, 20.0],
        }
    )
    candidates = pd.DataFrame(
        {
            # Exact match at the finest key.
            "region": ["r1"],
            "product": ["p"],
        }
    )
    resolved = hierarchical_lookup(
        training, candidates, "value", (("region", "product"), ("product",)), min_group_size=3
    )
    np.testing.assert_allclose(resolved, [10.0])

    unseen_region = pd.DataFrame({"region": ["r_unseen"], "product": ["p"]})
    fallback = hierarchical_lookup(
        training, unseen_region, "value", (("region", "product"), ("product",)), min_group_size=3
    )
    # (region, product) has no match for r_unseen -> falls back to (product,)
    # pooling all six training rows, mean 15.0.
    np.testing.assert_allclose(fallback, [15.0])


def test_by_family_keys_match_families_present_in_the_test_split():
    outcomes = make_manufactured_plan_outcomes(n_events=160, seed=2, timing_repeats=1)
    training, calibration, test = split_by_event(outcomes, seed=2)
    reduced_train, validation = subdivide_train_events(training, seed=2)

    from terraroute.model import TerraRouteConfig, TerraRouteModel

    model = TerraRouteModel.fit(
        reduced_train,
        calibration,
        TerraRouteConfig(random_state=2),
        applicability_fit_split="validation",
        validation=validation,
    )
    predictions = model.predict(test)
    report = evaluate_outcome_predictions(
        reduced_train, predictions, test, validation=validation, bootstrap_replicates=100, seed=2
    )
    accuracy_report = report["outcomes"]["accuracy_error"]
    assert set(accuracy_report["by_family"]) == set(test["source_family"].unique())
    for family_report in accuracy_report["by_family"].values():
        # Fable review item 6, 2026-09-03: each family now also carries its
        # own event-block bootstrap improvement interval, not just a point
        # skill estimate.
        assert set(family_report) == {
            "model_mae",
            "strongest_baseline_mae",
            "skill",
            "n_events",
            "improvement_interval",
        }
        interval = family_report["improvement_interval"]
        assert interval["lower"] <= interval["upper"]
        assert interval["confidence_level"] == pytest.approx(0.95)
    assert report["h1_comparator"] == "strongest registered baseline"
    for outcome_report in report["outcomes"].values():
        strongest = outcome_report["strongest_baseline"]
        assert strongest in {"training_mean", "lookup"}
        validation_mae = outcome_report["validation_mae"]
        assert set(validation_mae) == {"training_mean", "lookup"}
        assert validation_mae[strongest] <= min(validation_mae.values())
        assert outcome_report["strongest_baseline_mae"] == pytest.approx(
            outcome_report[f"{strongest}_baseline_mae"]
        )


def _tier_a_outcome_rows(prefix: str, values_by_family: dict[str, list[float]]) -> pd.DataFrame:
    rows = [(family, value) for family, values in values_by_family.items() for value in values]
    frame = pd.DataFrame(
        {
            "event_id": [f"{prefix}-{i}" for i in range(len(rows))],
            "plan_id": [f"{prefix}-{i}-plan" for i in range(len(rows))],
            "method": "m",
            "source_family": [family for family, _ in rows],
            "src_resolution_km": 10.0,
            "resolution_ratio": 2.0,
        }
    )
    for outcome in OUTCOMES:
        frame[outcome] = [value for _, value in rows]
    return frame


def _perfect_predictions(observed: pd.DataFrame) -> pd.DataFrame:
    predictions = observed[["event_id", "plan_id", "method"]].copy()
    for outcome in OUTCOMES:
        predictions[f"predicted_{outcome}"] = observed[outcome]
    predictions["accuracy_interval_lower"] = observed["accuracy_error"] - 0.1
    predictions["accuracy_interval_upper"] = observed["accuracy_error"] + 0.1
    return predictions


def test_strongest_baseline_is_selected_on_validation_and_scored_on_test():
    family_truth = {"f1": 1.0, "f2": 3.0}
    flat_mean = sum(family_truth.values()) / len(family_truth)
    flat_mean_error = abs(flat_mean - family_truth["f1"])
    training = _tier_a_outcome_rows("train", {f: [v] * 3 for f, v in family_truth.items()})
    test = _tier_a_outcome_rows("test", {f: [v] * 3 for f, v in family_truth.items()})
    predictions = _perfect_predictions(test)

    on_flat_mean = _tier_a_outcome_rows("val", {f: [flat_mean] * 3 for f in family_truth})
    report = evaluate_outcome_predictions(
        training, predictions, test, validation=on_flat_mean, bootstrap_replicates=100
    )
    assert report["baseline_selection"] == (
        "lowest_validation_mae; selection not repeated within bootstrap"
    )
    for outcome_report in report["outcomes"].values():
        assert outcome_report["validation_mae"] == pytest.approx(
            {"training_mean": 0.0, "lookup": flat_mean_error}
        )
        assert outcome_report["strongest_baseline"] == "training_mean"
        assert outcome_report["training_mean_baseline_mae"] == pytest.approx(flat_mean_error)
        assert outcome_report["lookup_baseline_mae"] == pytest.approx(0.0)
        assert outcome_report["strongest_baseline_mae"] == pytest.approx(flat_mean_error)
        assert outcome_report["mae_skill_vs_strongest"] == pytest.approx(1.0)
        assert outcome_report["improvement_interval_vs_strongest"] == pytest.approx(
            {"lower": flat_mean_error, "upper": flat_mean_error, "confidence_level": 0.95}
        )
        for family_report in outcome_report["by_family"].values():
            assert family_report["strongest_baseline_mae"] == pytest.approx(flat_mean_error)
    assert report["n_validation_events"] == 6

    offsets = (0.2, -0.2, 0.0)
    near_truth = _tier_a_outcome_rows(
        "val", {f: [v + o for o in offsets] for f, v in family_truth.items()}
    )
    report = evaluate_outcome_predictions(
        training, predictions, test, validation=near_truth, bootstrap_replicates=100
    )
    for outcome_report in report["outcomes"].values():
        assert outcome_report["validation_mae"] == pytest.approx(
            {"training_mean": flat_mean_error, "lookup": sum(abs(o) for o in offsets) / 3}
        )
        assert outcome_report["strongest_baseline"] == "lookup"
        assert outcome_report["strongest_baseline_mae"] == pytest.approx(0.0)


def test_select_strongest_baseline_prefers_the_lookup_on_a_tie_and_scores_it_on_test():
    training = _tier_a_outcome_rows("train", {"f1": [1.0, 1.0, 1.0]})
    validation = _tier_a_outcome_rows("val", {"f1": [1.0, 1.0, 1.0]})
    test = _tier_a_outcome_rows("test", {"f1": [1.0, 1.0, 1.0]})

    def comparator_errors(frame: pd.DataFrame) -> dict[str, np.ndarray]:
        if frame["event_id"].str.startswith("val").all():
            return {"training_mean": np.full(3, 0.5), "lookup": np.array([0.4, 0.5, 0.6])}
        return {"training_mean": np.zeros(3), "lookup": np.ones(3)}

    strongest = select_strongest_baseline(
        comparator_errors, training=training, validation=validation, test=test, key="event_id"
    )
    assert strongest.name == "lookup"
    assert strongest.validation_mae == pytest.approx({"training_mean": 0.5, "lookup": 0.5})
    np.testing.assert_allclose(strongest.absolute_error, [1.0, 1.0, 1.0])
    np.testing.assert_allclose(strongest.test_absolute_errors["training_mean"], [0.0, 0.0, 0.0])


def test_select_strongest_baseline_refuses_overlap_empty_and_non_finite_validation():
    training = _tier_a_outcome_rows("train", {"f1": [1.0, 1.0, 1.0]})
    validation = _tier_a_outcome_rows("val", {"f1": [1.0, 1.0, 1.0]})
    test = _tier_a_outcome_rows("test", {"f1": [1.0, 1.0, 1.0]})

    def unit_errors(frame: pd.DataFrame) -> dict[str, np.ndarray]:
        return {"training_mean": np.ones(len(frame)), "lookup": np.ones(len(frame))}

    def nan_errors(frame: pd.DataFrame) -> dict[str, np.ndarray]:
        return {"training_mean": np.full(len(frame), np.nan), "lookup": np.ones(len(frame))}

    with pytest.raises(ValueError, match="validation and test event_id values overlap"):
        select_strongest_baseline(
            unit_errors, training=training, validation=test, test=test, key="event_id"
        )
    with pytest.raises(ValueError, match="training and validation event_id values overlap"):
        select_strongest_baseline(
            unit_errors, training=training, validation=training, test=test, key="event_id"
        )
    empty = validation.iloc[0:0]
    with pytest.raises(ValueError, match="validation must be non-empty"):
        select_strongest_baseline(
            unit_errors, training=training, validation=empty, test=test, key="event_id"
        )
    with pytest.raises(ValueError, match="finite"):
        select_strongest_baseline(
            nan_errors, training=training, validation=validation, test=test, key="event_id"
        )


def test_evaluate_outcome_predictions_refuses_validation_drawn_from_test_rows():
    training = _tier_a_outcome_rows("train", {"f1": [1.0, 1.0, 1.0], "f2": [3.0, 3.0, 3.0]})
    test = _tier_a_outcome_rows("test", {"f1": [1.0, 1.0, 1.0], "f2": [3.0, 3.0, 3.0]})
    with pytest.raises(ValueError, match="validation and test event_id values overlap"):
        evaluate_outcome_predictions(
            training, _perfect_predictions(test), test, validation=test, bootstrap_replicates=100
        )
