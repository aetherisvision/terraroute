"""Scientific contracts for the TerraRoute manufactured-field MVP."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from terraroute.budgets import add_joint_pass
from terraroute.manufactured import (
    ManufacturedBudgets,
    ManufacturedField,
    RectilinearGrid,
    conservative_regrid,
    make_manufactured_plan_outcomes,
    nearest_tie_fraction,
)
from terraroute.model import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TerraRouteConfig,
    TerraRouteModel,
)
from terraroute.mvp import run_scientific_mvp
from terraroute.opportunity import (
    DecisionValueConfig,
    assess_decision_value,
    compare_router_with_baseline,
)
from terraroute.split import split_by_event, subdivide_train_events

FIXTURES = Path(__file__).parent / "fixtures"


def test_affine_cell_means_are_exact_at_cell_centers():
    grid = RectilinearGrid.unit_square(2)
    field = ManufacturedField(family="affine", base=1.0, amplitude=0.0, p1=2.0, p2=3.0)
    expected = 1.0 + np.add.outer(3.0 * grid.y_centers, 2.0 * grid.x_centers)
    np.testing.assert_allclose(field.cell_means(grid), expected, atol=0.0, rtol=0.0)


def test_conservative_operator_preserves_domain_integral_on_misaligned_grids():
    source = RectilinearGrid.unit_square(7, 5)
    target = RectilinearGrid.unit_square(19, 13)
    values = np.arange(np.prod(source.shape), dtype=float).reshape(source.shape)
    remapped = conservative_regrid(values, source, target)
    source_integral = float(np.sum(values * source.cell_areas))
    target_integral = float(np.sum(remapped * target.cell_areas))
    assert target_integral == pytest.approx(source_integral, abs=1e-12)


@pytest.mark.parametrize("missing", [np.nan, np.inf, -np.inf])
def test_conservative_operator_refuses_missing_source_cells(missing):
    from terraroute.data.products.common import overlap_weighted_average

    source = RectilinearGrid.unit_square(4)
    target = RectilinearGrid.unit_square(6)
    values = np.ones(source.shape)
    values[1, 2] = missing
    named = f"{overlap_weighted_average.__module__}.{overlap_weighted_average.__name__}"
    with pytest.raises(ValueError, match=re.escape(named)):
        conservative_regrid(values, source, target)
    remapped = overlap_weighted_average(values, source, target)
    assert np.isnan(remapped).any() and np.isfinite(remapped).any()


@pytest.mark.parametrize(
    ("n_source", "n_target", "tied_columns"),
    [(8, 12, 4), (8, 15, 1), (8, 16, 0), (12, 19, 1)],
    ids=[
        "1.5x refinement",
        "odd target count",
        "exact 2x refinement",
        "midpoint tie that rounding splits",
    ],
)
def test_nearest_tie_fraction_counts_target_cells_whose_column_or_row_is_equidistant(
    n_source, n_target, tied_columns
):
    tied_share_per_axis = tied_columns / n_target
    expected = 1.0 - (1.0 - tied_share_per_axis) ** 2
    assert nearest_tie_fraction(
        RectilinearGrid.unit_square(n_source), RectilinearGrid.unit_square(n_target)
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("source", "target", "expected"),
    [
        (RectilinearGrid.unit_square(8, 10), RectilinearGrid.unit_square(12, 19), 7 / 19),
        (
            RectilinearGrid(np.linspace(0.0, 1.0, 9), np.array([0.0, 1.0])),
            RectilinearGrid.unit_square(12),
            1 / 3,
        ),
    ],
    ids=["unequal shares on the two axes", "one-cell source axis"],
)
def test_nearest_tie_fraction_combines_the_two_axes(source, target, expected):
    assert nearest_tie_fraction(source, target) == pytest.approx(expected)


def test_manufactured_rows_record_the_nearest_tie_share_of_their_own_geometry():
    outcomes = make_manufactured_plan_outcomes(n_events=12, seed=0, timing_repeats=1)
    assert "nearest_tie_fraction" in outcomes.columns
    events = outcomes.drop_duplicates("event_id").set_index("event_id")
    expected = [
        nearest_tie_fraction(
            RectilinearGrid.unit_square(n_source), RectilinearGrid.unit_square(n_target)
        )
        for n_source, n_target in zip(events["n_source"], events["n_target"], strict=True)
    ]
    assert events["nearest_tie_fraction"].tolist() == expected
    midpoint_tie = events.loc["manufactured-0001"]
    assert (midpoint_tie["n_source"], midpoint_tie["n_target"]) == (12, 19)
    assert midpoint_tie["nearest_tie_fraction"] == pytest.approx(37 / 361)
    assert (events["nearest_tie_fraction"] > 0).any()
    assert (events["nearest_tie_fraction"] == 0).any()
    assert outcomes.groupby("event_id")["nearest_tie_fraction"].nunique().eq(1).all()
    assert "nearest_tie_fraction" not in NUMERIC_FEATURES
    assert "nearest_tie_fraction" not in CATEGORICAL_FEATURES


def test_manufactured_rows_keep_every_column_recorded_before_the_tie_share():
    """The fixture was written by the generator at 969fbbd, before the tie column.

    A 16-cell affine ramp puts a symmetric pair of cells exactly on intermittency's
    0.30 threshold. The committed course sample, written on another machine, counts
    those cells differently from this one, so such rows may move by up to two cells.
    """
    recorded = pd.read_csv(FIXTURES / "manufactured_12_events_seed_0.csv")
    outcomes = make_manufactured_plan_outcomes(n_events=12, seed=0, timing_repeats=1)
    kept = [column for column in outcomes.columns if column in recorded.columns]
    assert kept == list(recorded.columns)
    latency_dependent = {"cold_latency_s", "joint_pass"}
    compared = [
        column for column in recorded.columns if column not in latency_dependent | {"intermittency"}
    ]
    pd.testing.assert_frame_equal(
        outcomes[compared], recorded[compared], check_exact=False, rtol=1e-9, atol=1e-12
    )
    ramp_on_threshold = (recorded["field_family"] == "affine") & (recorded["n_source"] == 16)
    slack = 2.5 / recorded["n_source"] ** 2 * ramp_on_threshold + 1e-12
    assert ((outcomes["intermittency"] - recorded["intermittency"]).abs() <= slack).all()
    pd.testing.assert_series_equal(
        add_joint_pass(outcomes.assign(cold_latency_s=0.0))["joint_pass"], recorded["joint_pass"]
    )


def test_default_rows_reproduce_the_frame_recorded_at_f118f53():
    """The ``last_bit`` columns differ at the last bit between machines."""
    recorded = pd.read_csv(FIXTURES / "manufactured_12_events_seed_0_f118f53.csv")
    outcomes, fields = make_manufactured_plan_outcomes(
        n_events=12, seed=0, timing_repeats=1, return_fields=True
    )
    assert list(outcomes.columns) == list(recorded.columns)
    last_bit = [
        "gradient_p50",
        "gradient_p95",
        "audit_generator_feature_scale_km",
        "accuracy_error",
        "abs_bias",
        "conservation_defect_rel",
        "spectrum_deviation",
    ]
    loose = set(last_bit) | {"intermittency", "cold_latency_s", "joint_pass"}
    exact = [column for column in recorded.columns if column not in loose]
    pd.testing.assert_frame_equal(outcomes[exact], recorded[exact], check_exact=True)
    pd.testing.assert_frame_equal(
        outcomes[last_bit], recorded[last_bit], check_exact=False, rtol=1e-9, atol=1e-12
    )
    cells_on_intermittency_threshold = {
        event_id: int(
            np.isclose(
                np.abs(means - np.median(means)), 0.30 * np.ptp(means), rtol=1e-9, atol=0.0
            ).sum()
        )
        for event_id, means in fields.items()
    }
    slack = (
        outcomes["event_id"].map(cells_on_intermittency_threshold) / outcomes["n_source"] ** 2
        + 1e-12
    )
    assert ((outcomes["intermittency"] - recorded["intermittency"]).abs() <= slack).all()
    pd.testing.assert_series_equal(
        add_joint_pass(outcomes.assign(cold_latency_s=0.0))["joint_pass"], recorded["joint_pass"]
    )
    within_latency_budget = (outcomes["cold_latency_s"] <= outcomes["latency_budget"]) & (
        recorded["cold_latency_s"] <= recorded["latency_budget"]
    )
    assert outcomes.loc[within_latency_budget, "joint_pass"].equals(
        recorded.loc[within_latency_budget, "joint_pass"]
    )


def test_crossed_semantics_gives_every_family_both_quantity_types():
    outcomes = make_manufactured_plan_outcomes(
        n_events=16, seed=0, timing_repeats=1, cross_semantics=True
    )
    events = outcomes.drop_duplicates("event_id")
    assert events["semantics"].tolist() == (["intensive"] * 4 + ["extensive"] * 4) * 2
    cells = pd.crosstab(events["field_family"], events["semantics"])
    assert (cells == 2).all().all()


def test_crossed_semantics_budgets_conservation_on_extensive_rows_of_every_family():
    budgets = ManufacturedBudgets(conservation=0.037)
    outcomes = make_manufactured_plan_outcomes(
        n_events=12, seed=0, timing_repeats=1, budgets=budgets, cross_semantics=True
    )
    budgeted = outcomes["conservation_budget"].notna()
    extensive = outcomes["semantics"] == "extensive"
    assert budgeted.equals(extensive)
    assert (outcomes.loc[budgeted, "conservation_budget"] == budgets.conservation).all()
    both_types = outcomes.groupby("field_family")["conservation_budget"].agg(
        lambda column: column.notna().any() and column.isna().any()
    )
    assert both_types.all()


def test_crossing_semantics_changes_only_the_quantity_type_and_its_budget():
    default = make_manufactured_plan_outcomes(n_events=12, seed=0, timing_repeats=1)
    crossed = make_manufactured_plan_outcomes(
        n_events=12, seed=0, timing_repeats=1, cross_semantics=True
    )
    moved = {"semantics", "conservation_budget", "joint_pass", "cold_latency_s"}
    same = [column for column in default.columns if column not in moved]
    pd.testing.assert_frame_equal(crossed[same], default[same], check_exact=True)
    assert not crossed["semantics"].equals(default["semantics"])
    unchanged_type = crossed["semantics"] == default["semantics"]
    pd.testing.assert_series_equal(
        crossed.loc[unchanged_type, "conservation_budget"],
        default.loc[unchanged_type, "conservation_budget"],
    )
    within_latency_budget = (crossed["cold_latency_s"] <= crossed["latency_budget"]) & (
        default["cold_latency_s"] <= default["latency_budget"]
    )
    comparable = unchanged_type & within_latency_budget
    assert crossed.loc[comparable, "joint_pass"].equals(default.loc[comparable, "joint_pass"])


def test_manufactured_sweep_has_exact_reference_and_real_rank_reversals():
    outcomes = make_manufactured_plan_outcomes(n_events=48, seed=5, timing_repeats=1)
    assert len(outcomes) == 48 * 3
    assert outcomes.groupby("event_id").size().eq(3).all()
    assert outcomes[["event_id", "plan_id"]].duplicated().sum() == 0
    assert set(outcomes["reference_provenance"]) == {"analytic-exact"}
    assert np.isfinite(
        outcomes[
            [
                "accuracy_error",
                "abs_bias",
                "conservation_defect_rel",
                "spectrum_deviation",
                "cold_latency_s",
                "peak_mem_mb",
            ]
        ].to_numpy()
    ).all()
    winners = outcomes.loc[outcomes.groupby("event_id")["accuracy_error"].idxmin()]
    assert winners["method"].nunique() > 1


def test_decision_value_gate_detects_signal_and_rejects_event_leakage():
    training = _controlled_outcomes("train", 12, alternating=False)
    evaluation = _controlled_outcomes("evaluation", 12, alternating=True)
    config = DecisionValueConfig(bootstrap_replicates=100, seed=4)
    report = assess_decision_value(training, evaluation, config)
    assert report["proceed_exploratory"] is True
    assert report["fixed_methods_from_training"] == {
        "joint_pass": "bilinear",
        "accuracy": "bilinear",
    }
    assert report["metrics"]["rank_reversal_rate"] == pytest.approx(0.5)
    assert report["metrics"]["oracle_pass_rate_gap"] == pytest.approx(0.5)

    with pytest.raises(ValueError, match="overlap"):
        assess_decision_value(training, training, config)


def test_decision_value_gate_stops_when_one_method_always_wins():
    training = _controlled_outcomes("train", 12, alternating=False)
    evaluation = _controlled_outcomes("evaluation", 12, alternating=False)
    report = assess_decision_value(
        training,
        evaluation,
        DecisionValueConfig(bootstrap_replicates=100),
    )
    assert report["proceed_exploratory"] is False
    assert report["decision"] == "stop_no_material_decision_signal"


def test_fitted_model_predict_adds_applicability_columns_mostly_high_in_distribution():
    outcomes = make_manufactured_plan_outcomes(n_events=160, seed=6, timing_repeats=1)
    training, calibration, test = split_by_event(outcomes, seed=6)
    reduced_train, validation = subdivide_train_events(training, seed=6)
    model = TerraRouteModel.fit(
        reduced_train,
        calibration,
        TerraRouteConfig(random_state=6),
        applicability_fit_split="validation",
        validation=validation,
    )

    predictions = model.predict(test)

    assert "applicability" in predictions.columns
    assert "knn_distance" in predictions.columns
    assert set(predictions["applicability"].unique()) <= {"high", "low"}
    high_rate = (predictions["applicability"] == "high").mean()
    assert high_rate >= 0.70


def test_comparator_rejects_an_unregistered_baseline():
    frame = _controlled_outcomes("train", 12, alternating=False)
    with pytest.raises(ValueError, match="unknown routing baseline"):
        compare_router_with_baseline(
            frame,
            pd.DataFrame(),
            frame,
            baseline="oracle",  # type: ignore[arg-type]
        )


@pytest.mark.slow
def test_scientific_mvp_writes_auditable_untouched_test_bundle(tmp_path):
    summary = run_scientific_mvp(
        tmp_path,
        n_events=80,
        seed=2,
        probability_threshold=0.50,
        timing_repeats=1,
        budgets=ManufacturedBudgets(accuracy=0.02),
        decision_value_config=DecisionValueConfig(
            min_rank_reversal_rate=0.0,
            min_oracle_pass_rate_gap=0.0,
            min_mean_relative_accuracy_gain=0.0,
            min_router_common_coverage=0.0,
            bootstrap_replicates=100,
            seed=2,
        ),
    )
    assert summary["status"] == "completed_untouched_test_evaluation"
    assert summary["applicability_fit_split"] == "calibration"
    assert (
        summary["n_train_events"],
        summary["n_calibration_events"],
        summary["n_test_events"],
    ) == (
        48,
        16,
        16,
    )
    assert set(summary["claims"]) == {
        "outcome_error_estimation",
        "risk_aware_routing",
    }
    gap_closed = summary["sbs_vbs_gap_closed"]
    assert set(gap_closed) == {
        "violation_rate",
        "mean_latency_s",
        "single_best_coverage",
        "virtual_best_coverage",
        "comparable",
    }
    assert 0.0 <= gap_closed["single_best_coverage"] <= 1.0
    assert 0.0 <= gap_closed["virtual_best_coverage"] <= 1.0
    # At this budget stringency the manufactured benchmark does not
    # guarantee full coverage for either baseline (confirmed by running
    # it), so assert the gate's own invariant instead of a fixed branch:
    # comparable iff both metrics resolved to a real value.
    if gap_closed["comparable"]:
        assert gap_closed["violation_rate"] is not None
        assert gap_closed["mean_latency_s"] is not None
    else:
        assert gap_closed["violation_rate"] is None
        assert gap_closed["mean_latency_s"] is None
    assert len(summary["threshold_sensitivity"]) == 6
    for filename in (
        "manufactured_measured_outcomes.csv",
        "split_assignments.csv",
        "decision_value_validation.json",
        "test_predictions.csv",
        "decisions.json",
        "paired_single_best.json",
        "paired_deterministic_incumbent.json",
        "outcome_prediction.json",
        "threshold_sensitivity.json",
        "decision_value_test.json",
        "summary.json",
    ):
        assert (tmp_path / filename).is_file()
    assert json.loads((tmp_path / "summary.json").read_text()) == summary


def _controlled_outcomes(prefix: str, n_events: int, *, alternating: bool) -> pd.DataFrame:
    rows: list[dict] = []
    for event_number in range(n_events):
        conservative_wins = alternating and event_number % 2 == 0
        for method in ("bilinear", "conservative"):
            method_wins = (method == "conservative") == conservative_wins
            accuracy_error = 0.05 if method_wins else 0.20
            rows.append(
                {
                    "event_id": f"{prefix}-{event_number:03d}",
                    "plan_id": f"{prefix}-{event_number:03d}:{method}",
                    "method": method,
                    "eligible": True,
                    "accuracy_budget": 0.10,
                    "bias_budget": 0.10,
                    "conservation_budget": np.nan,
                    "spectrum_budget": 0.10,
                    "latency_budget": 2.0,
                    "accuracy_error": accuracy_error,
                    "abs_bias": 0.01,
                    "conservation_defect_rel": 0.0,
                    "spectrum_deviation": 0.01,
                    "cold_latency_s": 0.5 if method == "bilinear" else 1.0,
                }
            )
    return pd.DataFrame(rows)
