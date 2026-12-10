"""Tests for the event-block bootstrap power analysis."""

from __future__ import annotations

import pytest

from terraroute.power import (
    bootstrap_power,
    design_effect,
    minimum_events_for_power,
    pilot_effect_from_bootstrap_ci,
)


def test_design_effect_matches_donner_and_klar_formula():
    assert design_effect(cluster_size=1.0, icc=0.5) == pytest.approx(1.0)
    assert design_effect(cluster_size=3.0, icc=0.5) == pytest.approx(2.0)
    assert design_effect(cluster_size=5.0, icc=0.0) == pytest.approx(1.0)


def test_design_effect_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="cluster_size"):
        design_effect(cluster_size=0.5, icc=0.1)
    with pytest.raises(ValueError, match="icc"):
        design_effect(cluster_size=3.0, icc=1.5)


def test_design_effect_rejects_icc_below_the_cluster_size_dependent_floor():
    # icc=-0.5 is below the real floor (-1/(m-1)=-0.25) for cluster_size=5,
    # even though it is within the generic [-1, 1] range.
    with pytest.raises(ValueError, match="icc must be between"):
        design_effect(cluster_size=5.0, icc=-0.5)


def test_pilot_effect_recovers_a_known_standard_deviation():
    n_events = 64
    true_std = 0.05
    z = 1.9599639845400545
    standard_error = true_std / (n_events**0.5)
    mean = 0.01
    recovered = pilot_effect_from_bootstrap_ci(
        mean,
        mean - z * standard_error,
        mean + z * standard_error,
        n_events,
        confidence_level=0.95,
    )
    assert recovered == pytest.approx(true_std, rel=1e-6)


def test_pilot_effect_rejects_malformed_interval():
    with pytest.raises(ValueError, match="ci_upper"):
        pilot_effect_from_bootstrap_ci(0.01, 0.02, 0.01, 64)
    with pytest.raises(ValueError, match="confidence_level"):
        pilot_effect_from_bootstrap_ci(0.01, 0.0, 0.02, 64, confidence_level=0.5)


def test_bootstrap_power_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="n_events"):
        bootstrap_power(1, 0.01, 0.05)
    with pytest.raises(ValueError, match="std_improvement"):
        bootstrap_power(50, 0.01, 0.0)


def test_bootstrap_power_is_near_alpha_when_true_effect_is_zero():
    # With no true effect, the interval should exclude zero from below only
    # by chance -- about 2.5% of the time at a 95% level, not 80%.
    power = bootstrap_power(
        n_events=200,
        mean_improvement=0.0,
        std_improvement=0.05,
        n_trials=800,
        bootstrap_replicates=300,
        seed=1,
    )
    assert power < 0.15


def test_bootstrap_power_increases_with_effect_size_and_sample_size():
    small_effect_small_n = bootstrap_power(
        n_events=30,
        mean_improvement=0.01,
        std_improvement=0.05,
        n_trials=500,
        bootstrap_replicates=300,
        seed=2,
    )
    small_effect_large_n = bootstrap_power(
        n_events=400,
        mean_improvement=0.01,
        std_improvement=0.05,
        n_trials=500,
        bootstrap_replicates=300,
        seed=2,
    )
    large_effect_small_n = bootstrap_power(
        n_events=30,
        mean_improvement=0.05,
        std_improvement=0.05,
        n_trials=500,
        bootstrap_replicates=300,
        seed=2,
    )
    assert small_effect_large_n > small_effect_small_n
    assert large_effect_small_n > small_effect_small_n


@pytest.mark.slow
def test_minimum_events_for_power_finds_a_consistent_answer():
    result = minimum_events_for_power(
        mean_improvement=0.02,
        std_improvement=0.05,
        target_power=0.80,
        candidate_events=(50, 100, 150, 200, 300, 500),
        n_trials=600,
        bootstrap_replicates=300,
        seed=3,
    )
    assert result["achieved_power"] >= 0.80
    assert result["required_n_events"] in (50, 100, 150, 200, 300, 500)
    assert len(result["power_curve"]) <= 6


def test_minimum_events_for_power_raises_when_no_candidate_reaches_target():
    with pytest.raises(ValueError, match="widen candidate_events"):
        minimum_events_for_power(
            mean_improvement=0.001,
            std_improvement=0.5,
            target_power=0.95,
            candidate_events=(20, 30),
            n_trials=200,
            bootstrap_replicates=200,
            seed=4,
        )
