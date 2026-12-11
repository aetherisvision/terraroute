"""Unit tests for ``terraroute.lifecycle.drift``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from terraroute.lifecycle.drift import (
    DriftMonitor,
    DriftThresholds,
    LedgerValidationError,
    ReferenceStats,
    load_forecast_ledger,
)
from terraroute.lifecycle.store import DatasetStore


def _make_store_df(
    *, n_families: int = 30, start_family_idx: int = 0, seed: int = 42
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for fam_i in range(start_family_idx, start_family_idx + n_families):
        base_grad = float(rng.uniform(0.1, 3.0))
        ratio = float(rng.choice([0.5, 1.0, 2.0, 4.0]))
        for m_idx, method in enumerate(("nearest", "bilinear", "conservative")):
            rows.append(
                {
                    "config_id": f"cfg-{fam_i:03d}-0",
                    "family": f"fam-{fam_i:03d}",
                    "src_dy_km": 10.0,
                    "src_dx_km": 8.0,
                    "dst_dy_km": 10.0 / ratio,
                    "dst_dx_km": 8.0 / ratio,
                    "extent_ns_km": 100.0,
                    "extent_ew_km": 100.0,
                    "resolution_ratio": ratio,
                    "mask_fraction": float(rng.uniform(0.0, 0.2)),
                    "gradient_p50": base_grad,
                    "gradient_p95": base_grad * 3.0,
                    "variogram_range_km": float(rng.uniform(15.0, 60.0)),
                    "zero_fraction": float(rng.uniform(0.0, 0.5)),
                    "value_discreteness": 0.0,
                    "variable": "precipitation",
                    "semantics": "extensive" if m_idx % 2 == 0 else "intensive",
                    "src_grid_kind": "rectilinear",
                    "dst_grid_kind": "rectilinear",
                    "method": method,
                    "rmse": float(
                        0.05 + 0.03 * base_grad + (0.04 if method == "nearest" else 0.01)
                    ),
                }
            )
    return pd.DataFrame(rows)


def _load_ref(tmp_path: Path):
    store = DatasetStore(tmp_path / "store")
    df = _make_store_df(n_families=30, start_family_idx=0)
    store.append_dataframe("ref", df, source_label="base")
    frame, _, _ = store.load_snapshot("ref")
    ref = ReferenceStats.from_frame(frame, baseline_coverage=0.90, baseline_ood_rate=0.02)
    return frame, ref


def test_drift_nominal_covariates_and_outcomes(tmp_path: Path) -> None:
    frame, ref = _load_ref(tmp_path)
    actual = frame.outcomes["rmse"].to_numpy(dtype=float)
    upper = actual + 0.05
    report = DriftMonitor.evaluate(
        ref,
        frame.inputs,
        actual_rmse=actual,
        predicted_rmse=actual,
        upper_bound_90=upper,
        tolerance_rmse=1.0,
        in_envelope=np.ones(len(actual), dtype=bool),
    )
    assert report.severity == "nominal"
    assert report.recommended_action == "none"


def test_drift_severe_covariate_and_unseen_category_trigger_full_retrain(tmp_path: Path) -> None:
    frame, ref = _load_ref(tmp_path)
    shifted = frame.inputs.copy()
    shifted["gradient_p50"] = shifted["gradient_p50"] + 25.0
    report = DriftMonitor.evaluate(ref, shifted)
    assert report.severity == "retrain_required"
    assert report.recommended_action == "full_retrain"
    assert any("covariate-alert:gradient_p50" in rule for rule in report.triggered_rules)

    unseen = frame.inputs.copy()
    unseen["src_grid_kind"] = "geos_fixed_grid"
    report_cat = DriftMonitor.evaluate(ref, unseen)
    assert report_cat.severity == "retrain_required"
    assert report_cat.recommended_action == "full_retrain"
    assert report_cat.unseen_category_rates["src_grid_kind"] == pytest.approx(1.0)


def test_drift_coverage_drop_only_triggers_conformal_recalibration(tmp_path: Path) -> None:
    frame, ref = _load_ref(tmp_path)
    actual = frame.outcomes["rmse"].to_numpy(dtype=float)
    # 80% coverage (< 85% floor, >= 75% emergency threshold), with nominal RMSE and covariates.
    bounds = np.where(np.arange(len(actual)) % 5 == 0, actual - 0.01, actual + 0.05)
    report = DriftMonitor.evaluate(
        ref,
        frame.inputs,
        actual_rmse=actual,
        predicted_rmse=actual,
        upper_bound_90=bounds,
        tolerance_rmse=1.0,
        in_envelope=np.ones(len(actual), dtype=bool),
    )
    assert report.severity == "retrain_required"
    assert report.recommended_action == "recalibrate_conformal_only"


def test_drift_emergency_risk_or_coverage_collapse_triggers_fallback(tmp_path: Path) -> None:
    frame, ref = _load_ref(tmp_path)
    actual = frame.outcomes["rmse"].to_numpy(dtype=float)
    bounds = actual - 0.01  # 0% coverage -> emergency collapse
    report = DriftMonitor.evaluate(
        ref,
        frame.inputs,
        actual_rmse=actual,
        upper_bound_90=bounds,
        tolerance_rmse=0.001,
        executed_mask=np.ones(len(actual), dtype=bool),
        thresholds=DriftThresholds(min_samples=10),
    )
    assert report.severity == "halt_and_abstain"
    assert report.recommended_action == "validate_first_fallback"


def test_forecast_ledger_loading_and_drift_validation(tmp_path: Path) -> None:
    ledger_path = tmp_path / "ledger.jsonl"
    lines = []
    for i in range(25):
        lines.append(
            json.dumps(
                {
                    "job_id": f"job-{i}",
                    "field": "precip",
                    "advisor": "terraroute",
                    "advisor_version": "1.0",
                    "method": "conservative",
                    "predicted_risk": 0.05,
                    "predicted_at": "2026-12-10T10:00:00+00:00",
                    "measured_score": 0.90,
                    "measured_at": "2026-12-10T10:05:00+00:00",
                }
            )
        )
    ledger_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    records = load_forecast_ledger(ledger_path)
    assert len(records) == 25

    frame, ref = _load_ref(tmp_path)
    report = DriftMonitor.evaluate(ref, frame.inputs, forecast_ledger=records)
    assert report.ledger_metric is not None
    assert report.ledger_metric.alert is True
    assert report.recommended_action == "full_retrain"

    bad_ledger = tmp_path / "bad_ledger.jsonl"
    bad_ledger.write_text(
        json.dumps(
            {
                "job_id": "bad",
                "advisor": "terraroute",
                "advisor_version": "1.0",
                "method": "bilinear",
                "predicted_risk": 0.1,
                "predicted_at": "2026-12-10T12:00:00+00:00",
                "measured_score": 0.1,
                "measured_at": "2026-12-10T11:00:00+00:00",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(LedgerValidationError, match="precedes predicted_at"):
        load_forecast_ledger(bad_ledger)
