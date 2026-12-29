"""Unit, BDD, integration, and regression tests for ``terraroute.lifecycle.retrain``.

Covers gated champion-challenger evaluation against preregistered accuracy,
selective risk, execution rate, and latency gates, clean promotion on pass,
rejection without mutating the champion on failure, automatic rollback when
post-promotion verification fails, and end-to-end drift-to-retrain workflows.
"""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path

import numpy as np

from terraroute.lifecycle.drift import DriftMonitor, DriftThresholds
from terraroute.lifecycle.retrain import (
    CandidateArtifactBundle,
    CandidateMetrics,
    PromotionGates,
    RetrainingHarness,
    evaluate_promotion_gates,
)
from terraroute.lifecycle.store import (
    ConformalThresholds,
    FeatureSchema,
    FeatureSpec,
    SnapshotRecord,
    VersionedArtifactStore,
)
from terraroute.logging_utils import configure_structured_logging


def _bundle(version_tag: str, weight_val: float) -> CandidateArtifactBundle:
    return CandidateArtifactBundle(
        dataset_manifest={"dataset_id": f"ds_{version_tag}", "config_count": 100},
        feature_schema=FeatureSchema(
            schema_version="0.8",
            features=(FeatureSpec(name="scale_ratio", dtype="float64"),),
        ),
        conformal_thresholds=ConformalThresholds(
            alpha=0.10,
            delta=0.05,
            conformal_radius=0.15,
            selective_margin=0.06,
            calibration_unit="config_id",
            calibration_count=100,
        ),
        weights={"w": [weight_val]},
        weights_format="json",
        model_family="gbr",
        tags={"tag": version_tag},
    )


def _seed_champion(store: VersionedArtifactStore, version_id: str = "champ_v1") -> None:
    b = _bundle("champ", 1.0)
    store.save_snapshot(
        version_id=version_id,
        dataset_manifest=b.dataset_manifest,
        feature_schema=b.feature_schema,
        conformal_thresholds=b.conformal_thresholds,
        weights=b.weights,
        weights_format=b.weights_format,
        model_family=b.model_family,
        tags=b.tags,
        set_active=True,
        reason="seed_champion",
    )


def test_evaluate_promotion_gates_checks_all_preregistered_constraints() -> None:
    """Gate evaluation reports per-gate pass/fail across accuracy, risk, coverage, and latency."""
    gates = PromotionGates(
        max_mae=0.20,
        max_selective_risk=0.10,
        max_p95_latency_ms=25.0,
        max_miscoverage=0.12,
        min_execution_rate=0.60,
        max_mae_regression_rel=0.05,
        min_eval_units=30,
    )
    champion = CandidateMetrics(
        mae=0.15,
        selective_risk=0.08,
        p95_latency_ms=15.0,
        miscoverage=0.09,
        execution_rate=0.80,
        eval_units=50,
    )
    passing_challenger = CandidateMetrics(
        mae=0.14,
        selective_risk=0.07,
        p95_latency_ms=18.0,
        miscoverage=0.08,
        execution_rate=0.78,
        eval_units=50,
    )
    results = evaluate_promotion_gates(passing_challenger, gates, champion=champion)
    assert all(r.passed for r in results)

    failing_challenger = CandidateMetrics(
        mae=0.19,  # <= 0.20 absolute, but > 0.15 * 1.05 relative regression!
        selective_risk=0.14,  # fails selective_risk
        p95_latency_ms=40.0,  # fails latency
        miscoverage=0.18,  # fails miscoverage
        execution_rate=0.40,  # fails min_execution_rate
        eval_units=10,  # fails min_eval_units
    )
    fail_results = evaluate_promotion_gates(failing_challenger, gates, champion=champion)
    failed_names = {r.gate for r in fail_results if not r.passed}
    assert failed_names == {
        "mae_non_regression",
        "selective_risk",
        "p95_latency_ms",
        "miscoverage",
        "execution_rate",
        "min_eval_units",
    }


def test_harness_promotes_challenger_when_all_gates_pass_bdd(tmp_path: Path) -> None:
    """BDD: Given a passing shadow challenger, harness promotes it and logs provenance."""
    stream = io.StringIO()
    logger = configure_structured_logging(
        "terraroute.test.lifecycle.retrain.promote",
        level=logging.INFO,
        stream=stream,
        trace_id="trace-retrain-promote",
    )
    store = VersionedArtifactStore(tmp_path / "store", logger=logger)
    _seed_champion(store, "champ_v1")

    gates = PromotionGates(
        max_mae=0.20,
        max_selective_risk=0.10,
        max_p95_latency_ms=30.0,
        min_execution_rate=0.50,
        min_eval_units=20,
    )
    harness = RetrainingHarness(store, gates, logger=logger)

    decision = harness.evaluate_and_promote(
        challenger_bundle=_bundle("challenger_v2", 2.0),
        challenger_metrics=CandidateMetrics(
            mae=0.12,
            selective_risk=0.06,
            p95_latency_ms=12.5,
            execution_rate=0.85,
            eval_units=40,
        ),
        challenger_version_id="challenger_v2",
    )

    assert decision.status == "promoted"
    assert decision.champion_version_id == "champ_v1"
    assert decision.challenger_version_id == "challenger_v2"
    assert decision.active_version_id == "challenger_v2"
    assert decision.failed_gates == ()
    assert store.get_active_version() == "challenger_v2"
    assert len(decision.challenger_manifest_sha256) == 64

    loaded = store.load_snapshot("challenger_v2", verify=True)
    assert loaded.manifest.parent_version_id == "champ_v1"

    events = [
        json.loads(line).get("event")
        for line in stream.getvalue().splitlines()
        if line.strip()
    ]
    assert "lifecycle.retrain.promoted" in events


def test_harness_rejects_challenger_and_keeps_champion_on_gate_failure(tmp_path: Path) -> None:
    """BDD: Given a challenger failing selective risk or latency, champion stays active."""
    store = VersionedArtifactStore(tmp_path / "store")
    _seed_champion(store, "champ_v1")

    gates = PromotionGates(
        max_mae=0.20,
        max_selective_risk=0.10,
        max_p95_latency_ms=25.0,
    )
    harness = RetrainingHarness(store, gates)

    decision = harness.evaluate_and_promote(
        challenger_bundle=_bundle("bad_v2", 9.0),
        challenger_metrics=CandidateMetrics(
            mae=0.11,
            selective_risk=0.18,
            p95_latency_ms=35.0,
            execution_rate=0.90,
            eval_units=50,
        ),
        challenger_version_id="bad_v2",
    )

    assert decision.status == "rejected"
    assert decision.active_version_id == "champ_v1"
    assert store.get_active_version() == "champ_v1"
    assert set(decision.failed_gates) == {"selective_risk", "p95_latency_ms"}
    # Rejected shadow candidate is still snapshotted for auditability.
    assert "bad_v2" in store.list_versions()


def test_harness_rolls_back_cleanly_when_post_promotion_check_fails(tmp_path: Path) -> None:
    """Regression: Failed post-promotion check rolls active pointer back to champion."""
    store = VersionedArtifactStore(tmp_path / "store")
    _seed_champion(store, "champ_v1")

    gates = PromotionGates(
        max_mae=0.20,
        max_selective_risk=0.10,
        max_p95_latency_ms=25.0,
    )
    harness = RetrainingHarness(store, gates)

    def _failing_canary(record: SnapshotRecord) -> bool:
        assert record.manifest.version_id == "canary_v2"
        return False

    decision = harness.evaluate_and_promote(
        challenger_bundle=_bundle("canary_v2", 3.0),
        challenger_metrics=CandidateMetrics(
            mae=0.12,
            selective_risk=0.05,
            p95_latency_ms=10.0,
            execution_rate=0.90,
            eval_units=50,
        ),
        challenger_version_id="canary_v2",
        post_promotion_check=_failing_canary,
    )

    assert decision.status == "rolled_back"
    assert decision.active_version_id == "champ_v1"
    assert store.get_active_version() == "champ_v1"
    assert "post_promotion_check" in decision.failed_gates


def test_end_to_end_drift_triggered_retrain_cycle_integration(tmp_path: Path) -> None:
    """Integration: Drift alert -> run_cycle(trainer, evaluator) -> verified promotion."""
    rng = np.random.default_rng(99)
    ref = {"scale_ratio": rng.normal(1.0, 0.1, size=200)}
    shifted = {"scale_ratio": rng.normal(2.5, 0.1, size=200)}

    monitor = DriftMonitor(
        ref,
        thresholds=DriftThresholds(psi_threshold=0.20, alpha=0.10, delta=0.05, window_size=20),
    )
    drift_report = monitor.evaluate(shifted, miscovered=[True] * 5 + [False] * 15)
    assert drift_report.retraining_recommended is True

    store = VersionedArtifactStore(tmp_path / "store")
    _seed_champion(store, "champ_v1")
    gates = PromotionGates(
        max_mae=0.15,
        max_selective_risk=0.08,
        max_p95_latency_ms=20.0,
        min_eval_units=30,
    )
    harness = RetrainingHarness(store, gates)

    def _trainer(champion: SnapshotRecord | None) -> CandidateArtifactBundle:
        assert champion is not None
        assert champion.manifest.version_id == "champ_v1"
        return _bundle("retrained_v2", 1.5)

    def _evaluator(challenger: SnapshotRecord) -> CandidateMetrics:
        assert challenger.manifest.version_id == "retrained_v2"
        return CandidateMetrics(
            mae=0.10,
            selective_risk=0.05,
            p95_latency_ms=11.0,
            miscoverage=0.07,
            execution_rate=0.88,
            eval_units=45,
        )

    decision = harness.run_cycle(
        trainer=_trainer,
        evaluator=_evaluator,
        challenger_version_id="retrained_v2",
    )
    assert decision.status == "promoted"
    assert store.get_active_version() == "retrained_v2"
