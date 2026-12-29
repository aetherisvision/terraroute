"""Unit, BDD, and regression tests for ``terraroute.lifecycle.drift``.

Covers PSI, two-sample KS, and 1D Wasserstein covariate drift statistics,
sliding-window conformal coverage collapse (both row-level and grouped
``config_id``-level), deterministic alert fingerprinting, and structured logging.
"""

from __future__ import annotations

import io
import json
import logging

import numpy as np
import pytest

from terraroute.lifecycle.drift import (
    DriftMonitor,
    DriftThresholds,
    compute_interval_miscoverage,
    compute_ks,
    compute_psi,
    compute_wasserstein,
    evaluate_sliding_coverage,
)
from terraroute.logging_utils import configure_structured_logging


def test_psi_ks_wasserstein_identical_distributions_are_near_zero() -> None:
    """Identical reference and current samples produce near-zero drift metrics."""
    rng = np.random.default_rng(42)
    ref = rng.normal(loc=0.0, scale=1.0, size=1000)
    cur = rng.normal(loc=0.0, scale=1.0, size=1000)

    psi = compute_psi(ref, cur, n_bins=10)
    ks_stat, ks_pval = compute_ks(ref, cur)
    wass = compute_wasserstein(ref, cur)

    assert 0.0 <= psi < 0.10
    assert 0.0 <= ks_stat < 0.10
    assert ks_pval > 0.01
    assert 0.0 <= wass < 0.15


def test_psi_ks_wasserstein_detect_mean_shift() -> None:
    """Shifted distribution triggers elevated PSI, KS, and Wasserstein values."""
    rng = np.random.default_rng(7)
    ref = rng.normal(loc=0.0, scale=1.0, size=1000)
    cur = rng.normal(loc=2.0, scale=1.0, size=1000)

    psi = compute_psi(ref, cur, n_bins=10)
    ks_stat, ks_pval = compute_ks(ref, cur)
    wass = compute_wasserstein(ref, cur)

    assert psi > 1.0
    assert ks_stat > 0.5
    assert ks_pval < 1e-10
    assert wass == pytest.approx(2.0, abs=0.2)


def test_compute_psi_handles_constant_reference_feature() -> None:
    """Constant reference arrays do not fail with degenerate bin edges."""
    ref = np.ones(50, dtype=float)
    same = np.ones(40, dtype=float)
    shifted = np.full(40, 2.0, dtype=float)

    assert compute_psi(ref, same) == pytest.approx(0.0)
    assert compute_psi(ref, shifted) > 0.5


def test_sliding_coverage_collapse_detection_and_window_slicing() -> None:
    """Sliding window raises collapse only when trailing miscoverage > alpha + delta."""
    # First 50 units well-covered (0% miscoverage), last 20 units have 25% miscoverage.
    flags = [False] * 50 + [True] * 5 + [False] * 15
    res = evaluate_sliding_coverage(
        flags,
        alpha=0.10,
        delta=0.05,
        window_size=20,
        min_window_size=10,
    )
    assert res.window_count == 20
    assert res.total_units == 70
    assert res.empirical_miscoverage == pytest.approx(0.25)
    assert res.threshold == pytest.approx(0.15)
    assert res.collapsed is True

    # With a wider window covering all 70 units, miscoverage is 5/70 ~= 0.071 <= 0.15.
    res_wide = evaluate_sliding_coverage(
        flags,
        alpha=0.10,
        delta=0.05,
        window_size=70,
        min_window_size=10,
    )
    assert res_wide.empirical_miscoverage == pytest.approx(5.0 / 70.0)
    assert res_wide.collapsed is False


def test_sliding_coverage_grouped_by_config_id_prevents_row_dilution() -> None:
    """Regression: per-config_id grouping catches group miscoverage even when most rows pass."""
    # 10 configs, each with 5 rows. 3 configs have 1 miscovered row each:
    # Row-level miscoverage is 3/50 = 6% (below 15%),
    # but config-level miscoverage is 3/10 = 30% (above alpha+delta = 15%).
    group_ids: list[str] = []
    miscovered: list[bool] = []
    for cfg_idx in range(10):
        for row_idx in range(5):
            group_ids.append(f"cfg_{cfg_idx:02d}")
            miscovered.append(cfg_idx >= 7 and row_idx == 0)

    res = evaluate_sliding_coverage(
        miscovered,
        alpha=0.10,
        delta=0.05,
        window_size=10,
        min_window_size=10,
        group_ids=group_ids,
    )
    assert res.unit == "config_id"
    assert res.window_count == 10
    assert res.empirical_miscoverage == pytest.approx(0.30)
    assert res.collapsed is True


def test_compute_interval_miscoverage_one_sided_and_two_sided() -> None:
    """Interval miscoverage supports both one-sided upper bounds and two-sided intervals."""
    y_true = np.array([1.0, 2.5, 0.2, 4.0])
    upper = np.array([1.5, 2.0, 0.5, 4.0])
    lower = np.array([0.5, 1.0, 0.3, 3.0])

    one_sided = compute_interval_miscoverage(y_true, upper=upper)
    assert one_sided.tolist() == [False, True, False, False]

    two_sided = compute_interval_miscoverage(y_true, upper=upper, lower=lower)
    assert two_sided.tolist() == [False, True, True, False]


def test_drift_monitor_reproducible_alerts_and_structured_logging_bdd() -> None:
    """BDD: Given drifted covariates and collapsed coverage, monitor emits reproducible alerts."""
    rng = np.random.default_rng(123)
    ref_features = {
        "scale_ratio": rng.normal(1.0, 0.2, size=500),
        "gradient_l2": rng.normal(5.0, 1.0, size=500),
    }
    cur_features = {
        "scale_ratio": rng.normal(1.0, 0.2, size=500),  # stable
        "gradient_l2": rng.normal(8.0, 1.0, size=500),  # shifted
    }
    miscovered = [True] * 6 + [False] * 14  # 30% > 15%

    stream = io.StringIO()
    logger = configure_structured_logging(
        "terraroute.test.lifecycle.drift",
        level=logging.INFO,
        stream=stream,
        trace_id="trace-drift-bdd",
    )
    thresholds = DriftThresholds(
        psi_threshold=0.20,
        ks_statistic_threshold=0.15,
        ks_pvalue_threshold=0.01,
        wasserstein_threshold=0.50,
        alpha=0.10,
        delta=0.05,
        window_size=20,
        min_window_size=10,
    )
    monitor = DriftMonitor(ref_features, thresholds=thresholds, logger=logger)

    report_a = monitor.evaluate(cur_features, miscovered=miscovered)
    report_b = monitor.evaluate(cur_features, miscovered=miscovered)

    assert report_a.drift_detected is True
    assert report_a.retraining_recommended is True
    assert report_a.coverage_result is not None
    assert report_a.coverage_result.collapsed is True

    # Reproducibility: identical inputs yield identical alert fingerprints.
    assert [a.fingerprint for a in report_a.alerts] == [a.fingerprint for a in report_b.alerts]
    alert_types = {a.alert_type for a in report_a.alerts}
    assert alert_types == {"covariate_drift", "coverage_collapse"}

    # Stable feature should not raise alerts; shifted feature should.
    by_feat = {r.feature: r for r in report_a.feature_results}
    assert by_feat["scale_ratio"].drifted is False
    assert by_feat["gradient_l2"].drifted is True

    # Structured JSON logs emitted.
    log_records = [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]
    events = {rec.get("event") for rec in log_records}
    assert "lifecycle.drift.alert" in events
    assert "lifecycle.drift.evaluated" in events


def test_drift_validation_rejects_empty_or_nan_inputs() -> None:
    """Empty or non-finite arrays raise ValueError."""
    with pytest.raises(ValueError, match="non-empty"):
        compute_psi(np.array([]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="finite"):
        compute_wasserstein(np.array([1.0, np.nan]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="alpha"):
        DriftThresholds(alpha=1.2)
