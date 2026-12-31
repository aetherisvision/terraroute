"""External execution-engine integration adapters for TerraRoute.

This package defines strict, fail-closed translation seams that convert
TerraRoute pre-execution advisor decisions into target execution-engine job
requests and score post-execution telemetry against predicted uncertainty bands.

Currently supported engine bridges:
- ``omni_gridder``: ``terraroute.integrations.omni_gridder`` (contract
  ``terraroute-og-joint.v1``).
"""

from terraroute.integrations.omni_gridder import (
    JOINT_CONTRACT_VERSION,
    OG_NETCDF_HDF5_BACKEND_ENV,
    OG_PURE_RUST_HDF5_BACKEND,
    OMNI_GRIDDER_METHODS,
    OMNI_GRIDDER_OUTPUT_FORMATS,
    OMNI_GRIDDER_QUANTITY_CLASSES,
    OMNI_GRIDDER_SHARDABLE_METHODS,
    TERRAROUTE_TO_OG_METHOD,
    TERRAROUTE_TO_OG_QUANTITY_CLASS,
    AdvisorDecision,
    JointContractError,
    JointExecutionRequest,
    JointVerificationResult,
    OgMethod,
    OgOutputFormat,
    OgQuantityClass,
    RectShardingSpec,
    evaluate_omni_gridder_execution_against_prediction,
    map_semantics_to_og_quantity_class,
    map_terraroute_method_to_og,
    translate_advisor_decision_to_og_request,
    validate_physical_admissibility,
)

__all__ = [
    "AdvisorDecision",
    "JOINT_CONTRACT_VERSION",
    "JointContractError",
    "JointExecutionRequest",
    "JointVerificationResult",
    "OG_NETCDF_HDF5_BACKEND_ENV",
    "OG_PURE_RUST_HDF5_BACKEND",
    "OMNI_GRIDDER_METHODS",
    "OMNI_GRIDDER_OUTPUT_FORMATS",
    "OMNI_GRIDDER_QUANTITY_CLASSES",
    "OMNI_GRIDDER_SHARDABLE_METHODS",
    "OgMethod",
    "OgOutputFormat",
    "OgQuantityClass",
    "RectShardingSpec",
    "TERRAROUTE_TO_OG_METHOD",
    "TERRAROUTE_TO_OG_QUANTITY_CLASS",
    "evaluate_omni_gridder_execution_against_prediction",
    "map_semantics_to_og_quantity_class",
    "map_terraroute_method_to_og",
    "translate_advisor_decision_to_og_request",
    "validate_physical_admissibility",
]
