"""TerraRoute lifecycle management: versioned artifact store, drift monitoring, and retraining.

Public exports cover three cohesive submodules:

- :mod:`terraroute.lifecycle.store`: immutable SHA-256 verified artifact snapshots
  and atomic active-version promotion/rollback.
- :mod:`terraroute.lifecycle.drift`: PSI, KS, and Wasserstein covariate drift
  detectors plus sliding-window conformal coverage collapse alerts.
- :mod:`terraroute.lifecycle.retrain`: gated champion-challenger retraining and
  fail-closed promotion/rollback harness.
"""

from __future__ import annotations

from terraroute.lifecycle.drift import (
    CoverageDriftResult,
    DriftAlert,
    DriftMonitor,
    DriftReport,
    DriftThresholds,
    FeatureDriftResult,
    compute_interval_miscoverage,
    compute_ks,
    compute_psi,
    compute_wasserstein,
    evaluate_sliding_coverage,
)
from terraroute.lifecycle.retrain import (
    CandidateArtifactBundle,
    CandidateEvaluator,
    CandidateMetrics,
    CandidateTrainer,
    GateCheckResult,
    PostPromotionCheck,
    PromotionDecision,
    PromotionGates,
    RetrainingHarness,
    evaluate_promotion_gates,
)
from terraroute.lifecycle.store import (
    ActivePointer,
    ArtifactDigest,
    ArtifactIntegrityError,
    ArtifactStoreError,
    ConformalThresholds,
    FeatureSchema,
    FeatureSpec,
    SnapshotManifest,
    SnapshotNotFoundError,
    SnapshotRecord,
    VersionedArtifactStore,
)

__all__ = [
    "ActivePointer",
    "ArtifactDigest",
    "ArtifactIntegrityError",
    "ArtifactStoreError",
    "CandidateArtifactBundle",
    "CandidateEvaluator",
    "CandidateMetrics",
    "CandidateTrainer",
    "ConformalThresholds",
    "CoverageDriftResult",
    "DriftAlert",
    "DriftMonitor",
    "DriftReport",
    "DriftThresholds",
    "FeatureDriftResult",
    "FeatureSchema",
    "FeatureSpec",
    "GateCheckResult",
    "PostPromotionCheck",
    "PromotionDecision",
    "PromotionGates",
    "RetrainingHarness",
    "SnapshotManifest",
    "SnapshotNotFoundError",
    "SnapshotRecord",
    "VersionedArtifactStore",
    "compute_interval_miscoverage",
    "compute_ks",
    "compute_psi",
    "compute_wasserstein",
    "evaluate_promotion_gates",
    "evaluate_sliding_coverage",
]
