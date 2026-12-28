"""Wave-1 H4 3-part pre-execution applicability envelope."""

from terraroute.study.envelope.ensemble_spread import (
    MIN_CALIBRATION_FAMILIES,
    SCHEMA,
    EnsembleSpreadGate,
    ThreePartApplicabilityEnvelope,
    compute_epistemic_spread,
)
from terraroute.study.envelope.mahalanobis_ood import (
    FORBIDDEN_POST_EXECUTION_COLUMNS,
    DeterministicVetoPolicy,
    FeatureScreeningSummary,
    MahalanobisOODModel,
    PreExecutionLeakageError,
    TransformKind,
    assert_strictly_pre_execution,
    canonicalize_crs,
    evaluate_deterministic_vetoes,
)

__all__ = [
    "FORBIDDEN_POST_EXECUTION_COLUMNS",
    "MIN_CALIBRATION_FAMILIES",
    "SCHEMA",
    "DeterministicVetoPolicy",
    "EnsembleSpreadGate",
    "FeatureScreeningSummary",
    "MahalanobisOODModel",
    "PreExecutionLeakageError",
    "ThreePartApplicabilityEnvelope",
    "TransformKind",
    "assert_strictly_pre_execution",
    "canonicalize_crs",
    "compute_epistemic_spread",
    "evaluate_deterministic_vetoes",
]
