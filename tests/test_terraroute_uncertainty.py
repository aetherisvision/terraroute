"""Scientific contracts for the TerraRoute v0.2 uncertainty experiment."""

from __future__ import annotations

import json

import numpy as np
import pytest

from terraroute.uncertainty import (
    UncertaintyExperimentConfig,
    make_uncertainty_outcomes,
    run_uncertainty_mvp,
)


def test_uncertainty_members_must_be_paired():
    with pytest.raises(ValueError, match="must be even"):
        UncertaintyExperimentConfig(n_members=9)


def test_error_attribution_closes_for_every_plan_and_member():
    outcomes = make_uncertainty_outcomes(
        n_events=16,
        seed=8,
        config=UncertaintyExperimentConfig(
            n_members=8,
            bootstrap_replicates=100,
        ),
    )
    assert len(outcomes) == 16 * 3
    assert outcomes.groupby("event_id").size().eq(3).all()
    assert outcomes[["event_id", "plan_id"]].duplicated().sum() == 0
    assert set(outcomes["reference_provenance"]) == {"analytic-exact"}
    assert set(outcomes["source_uncertainty_provenance"]) == {"controlled-known-ensemble"}
    assert outcomes["memberwise_closure_max"].max() < 1e-12
    assert outcomes["decomposition_residual"].abs().max() < 1e-12
    expected_total_mse = (
        outcomes["transformation_rmse"] ** 2
        + outcomes["propagated_source_rmse"] ** 2
        + outcomes["interaction_mse"]
    )
    np.testing.assert_allclose(
        outcomes["total_output_rmse"] ** 2,
        expected_total_mse,
        atol=1e-12,
        rtol=1e-12,
    )


def test_methods_modify_random_source_uncertainty_in_the_controlled_sweep():
    outcomes = make_uncertainty_outcomes(
        n_events=24,
        seed=11,
        config=UncertaintyExperimentConfig(
            n_members=8,
            bootstrap_replicates=100,
        ),
    )
    gains = outcomes.pivot(index="event_id", columns="method", values="random_uncertainty_gain")
    assert (gains["bilinear"] < gains["nearest"]).mean() >= 0.75
    assert (
        outcomes.groupby("event_id")["random_uncertainty_gain"].agg(
            lambda values: values.max() - values.min()
        )
        >= 0.02
    ).mean() >= 0.50


@pytest.mark.slow
def test_uncertainty_mvp_writes_auditable_untouched_test_bundle(tmp_path):
    summary = run_uncertainty_mvp(
        tmp_path,
        n_events=40,
        seed=4,
        config=UncertaintyExperimentConfig(
            n_members=8,
            bootstrap_replicates=100,
        ),
    )
    assert summary["status"] == "completed_untouched_test_evaluation"
    assert (summary["n_development_events"], summary["n_test_events"]) == (32, 8)
    assert set(summary["claims"]) == {
        "attribution_closure",
        "uncertainty_modification",
        "nonadditive_magnitudes",
        "total_error_forecasting",
    }
    for filename in (
        "uncertainty_measured_outcomes.csv",
        "uncertainty_split_assignments.csv",
        "uncertainty_test_predictions.csv",
        "uncertainty_summary.json",
    ):
        assert (tmp_path / filename).is_file()
    assert json.loads((tmp_path / "uncertainty_summary.json").read_text()) == summary
