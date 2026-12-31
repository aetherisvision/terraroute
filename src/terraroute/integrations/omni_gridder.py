"""Fail-closed TerraRoute <-> omni-gridder joint execution contract (v1).

Translates a TerraRoute Wave-1 advisor decision (chosen regridding operator,
monotonic ``[q10, q50, q90]`` NRMSE uncertainty band, H4 applicability envelope
gate, Schema 0.8 quantity semantics, and ``pyproj``-validated source/destination
CRS) into a schema-validated ``omni-gridder`` :class:`JointExecutionRequest`.

Wire compatibility is pinned directly to ``omni-gridder`` Rust types:
- ``og_core::route::ResolvedMethod::wire_name`` (closed set ``OMNI_GRIDDER_METHODS``)
- ``og_core::selection::QuantityClass::wire_name`` (closed set ``OMNI_GRIDDER_QUANTITY_CLASSES``)
- ``og_core::output_artifact::OutputFormat::id`` (default ``"zarr3"`` / ``OutputFormat::Zarr3``)
- ``og_process::rect_sharding::RectShardingRequest`` (``tile_shape``, ``dst_halo``,
  ``max_bytes`` with ``#[serde(deny_unknown_fields)]`` and ``max_bytes >= 32``)
- ``OG_NETCDF_HDF5_BACKEND=rust`` (pure-Rust HDF5 decoding pin)

Physical admissibility and H4 envelope gates fail closed with
:class:`JointContractError` rather than emitting an unsafe execution spec.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from terraroute.data.contract import (
    ContractError,
    QuantityClass,
    normalize_quantity_class,
    validate_crs,
)
from terraroute.study.baselines.physics_rule import (
    CONSERVATIVE_METHODS,
    DISCRETE_METHODS,
    MONOTONE_BOUNDED_METHODS,
)

JOINT_CONTRACT_VERSION = "terraroute-og-joint.v1"
OG_NETCDF_HDF5_BACKEND_ENV = "OG_NETCDF_HDF5_BACKEND"
OG_PURE_RUST_HDF5_BACKEND = "rust"

OgMethod = Literal[
    "nearest",
    "bilinear",
    "conservative",
    "conservative2",
    "bucket_average",
    "ewa",
    "spherical_harmonic",
    "ud_grade",
    "bilinear_healpix",
]
OMNI_GRIDDER_METHODS: tuple[OgMethod, ...] = (
    "nearest",
    "bilinear",
    "conservative",
    "conservative2",
    "bucket_average",
    "ewa",
    "spherical_harmonic",
    "ud_grade",
    "bilinear_healpix",
)
OMNI_GRIDDER_SHARDABLE_METHODS: frozenset[OgMethod] = frozenset(
    {"nearest", "bilinear", "conservative"}
)

OgQuantityClass = Literal["intensive", "extensive", "cell-total", "categorical"]
OMNI_GRIDDER_QUANTITY_CLASSES: tuple[OgQuantityClass, ...] = (
    "intensive",
    "extensive",
    "cell-total",
    "categorical",
)

OgOutputFormat = Literal["netcdf-cf", "zarr3", "parquet", "grib2", "cog"]
OMNI_GRIDDER_OUTPUT_FORMATS: tuple[OgOutputFormat, ...] = (
    "netcdf-cf",
    "zarr3",
    "parquet",
    "grib2",
    "cog",
)

OgGridKind = Literal[
    "rectilinear",
    "curvilinear",
    "projected",
    "swath",
    "healpix",
    "unstructured",
    "point_list",
]
OMNI_GRIDDER_GRID_KINDS: tuple[OgGridKind, ...] = (
    "rectilinear",
    "curvilinear",
    "projected",
    "swath",
    "healpix",
    "unstructured",
    "point_list",
)

OgHealpixOrdering = Literal["RING", "NESTED"]
_HEALPIX_CONSERVATIVE_METHODS: frozenset[str] = frozenset({"ud_grade", "healpix_conservative"})
_HEALPIX_MONOTONE_METHODS: frozenset[str] = frozenset(
    {"ud_grade", "healpix_conservative", "bilinear_healpix"}
)

TERRAROUTE_TO_OG_METHOD: Mapping[str, OgMethod] = MappingProxyType(
    {
        "nearest": "nearest",
        "nearest_s2d": "nearest",
        "kdtree_nearest": "nearest",
        "mode": "nearest",
        "largest_area_fraction": "nearest",
        "bilinear": "bilinear",
        "patch": "bilinear",
        "bicubic": "bilinear",
        "rotated_bilinear": "bilinear",
        "vector_bilinear": "bilinear",
        "conservative": "conservative",
        "conservative_normed": "conservative",
        "monotone_conservative": "conservative",
        "curvilinear_conservative": "conservative",
        "rotated_conservative": "conservative",
        "vector_conservative": "conservative",
        "conservative2": "conservative2",
        "bucket_average": "bucket_average",
        "ewa": "ewa",
        "spherical_harmonic": "spherical_harmonic",
        "ud_grade": "ud_grade",
        "healpix_conservative": "ud_grade",
        "bilinear_healpix": "bilinear_healpix",
    }
)

TERRAROUTE_TO_OG_QUANTITY_CLASS: Mapping[QuantityClass, OgQuantityClass] = MappingProxyType(
    {
        "smooth_intensive": "intensive",
        "flux_extensive": "extensive",
        "cell_total": "cell-total",
        "bounded_fraction": "intensive",
        "categorical": "categorical",
        "vector": "intensive",
    }
)

_UNROTATED_VECTOR_PREFIXES = ("unrotated_", "scalar_")
_ROTATED_VECTOR_PREFIXES = ("rotated_", "vector_")
_MIN_SHARD_MAX_BYTES = 32


class JointContractError(ValueError):
    """Raised fail-closed when a TerraRoute -> omni-gridder contract rule is violated."""


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    """Compute a deterministic lowercase SHA-256 hex digest over canonical JSON."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _require_finite_non_negative(value: float, name: str) -> float:
    """Validate that ``value`` is a finite, non-negative float."""
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")
    return numeric


class RectShardingSpec(BaseModel):
    """Mirror of ``omni-gridder``'s ``RectShardingRequest`` (``#[serde(deny_unknown_fields)]``).

    Attributes:
        tile_shape: Positive ``(rows, cols)`` destination tile shape in cells.
        dst_halo: Non-negative destination halo width in cells (defaults to ``0``;
            the ``halo`` alias is intentionally forbidden to match ``og#978 F2``).
        max_bytes: Optional per-shard memory cap in bytes; when set, must be ``>= 32``
            to satisfy ``omni-gridder``'s pre-decode lower bound.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    tile_shape: tuple[int, int]
    dst_halo: int = Field(default=0, ge=0)
    max_bytes: int | None = Field(default=None, ge=_MIN_SHARD_MAX_BYTES)

    @field_validator("tile_shape")
    @classmethod
    def _validate_positive_tile_shape(cls, value: tuple[int, int]) -> tuple[int, int]:
        if value[0] <= 0 or value[1] <= 0:
            raise ValueError(f"tile_shape entries must be positive integers, got {value!r}")
        return value

    def to_og_dict(self) -> dict[str, Any]:
        """Serialize into the exact JSON object accepted by ``RectShardingRequest``."""
        payload: dict[str, Any] = {
            "tile_shape": [self.tile_shape[0], self.tile_shape[1]],
            "dst_halo": self.dst_halo,
        }
        if self.max_bytes is not None:
            payload["max_bytes"] = self.max_bytes
        return payload


class AdvisorDecision(BaseModel):
    """Pre-execution Wave-1 TerraRoute advisor recommendation for one regrid job.

    Attributes:
        config_id: Stable configuration identifier.
        regime: Wave-1 benchmark regime (e.g. ``hrrr``, ``mrms``, ``stage4``,
            ``mur-sst``, ``satellite-swath``).
        variable: Physical variable name (e.g. ``t2m``, ``apcp``, ``u10_v10``).
        method: TerraRoute operator name chosen by the advisor.
        semantics: Schema 0.8 quantity class or legacy semantics string.
        src_crs: Source coordinate reference system (EPSG, WKT2, or PROJ string).
        dst_crs: Destination coordinate reference system (EPSG, WKT2, or PROJ string).
        predicted_q10: 10th-percentile predicted NRMSE (dimensionless, ``>= 0``).
        predicted_q50: 50th-percentile predicted NRMSE (dimensionless, ``>= q10``).
        predicted_q90: 90th-percentile predicted NRMSE (dimensionless, ``>= q50``).
        in_envelope: H4 applicability envelope gate verdict (``True`` = in-envelope).
        cqr_upper: Optional conformalized upper NRMSE bound (dimensionless, ``>= 0``).
        vector_rotated: Explicit Earth-relative vector rotation flag for ``vector`` fields.
        uv_relative_to_grid: Whether source wind components are grid-relative.
        vector_frame: Optional vector reference frame (``"grid_relative"`` or ``"earth_relative"``).
        allow_ood_override: Explicit caller opt-in to override an H4 out-of-envelope veto.
        ood_override_reason: Required audit justification when ``allow_ood_override=True``.
        src_grid_kind: Optional source grid topology (e.g. ``"healpix"``, ``"rectilinear"``).
        dst_grid_kind: Optional destination grid topology (e.g. ``"healpix"``, ``"rectilinear"``).
        healpix_nside: Optional HEALPix ``nside`` (power of two ``>= 1``) when a HEALPix
            grid is involved.
        healpix_ordering: Optional HEALPix ordering (``"RING"`` or ``"NESTED"``).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    config_id: str = Field(min_length=1)
    regime: str = Field(min_length=1)
    variable: str = Field(min_length=1)
    method: str = Field(min_length=1)
    semantics: str = Field(min_length=1)
    src_crs: str = Field(min_length=1)
    dst_crs: str = Field(min_length=1)
    predicted_q10: float
    predicted_q50: float
    predicted_q90: float
    in_envelope: bool
    cqr_upper: float | None = None
    vector_rotated: bool | None = None
    uv_relative_to_grid: bool | None = None
    vector_frame: str | None = None
    allow_ood_override: bool = False
    ood_override_reason: str | None = None
    src_grid_kind: OgGridKind | None = None
    dst_grid_kind: OgGridKind | None = None
    healpix_nside: int | None = None
    healpix_ordering: OgHealpixOrdering | None = None

    @field_validator("src_crs", "dst_crs")
    @classmethod
    def _validate_crs_string(cls, value: str) -> str:
        try:
            validate_crs(value)
        except ContractError as exc:
            raise ValueError(str(exc)) from exc
        return value

    @field_validator("semantics")
    @classmethod
    def _validate_semantics_string(cls, value: str) -> str:
        try:
            normalize_quantity_class(value)
        except ContractError as exc:
            raise ValueError(str(exc)) from exc
        return value

    @model_validator(mode="after")
    def _validate_quantiles(self) -> AdvisorDecision:
        q10 = _require_finite_non_negative(self.predicted_q10, "predicted_q10")
        q50 = _require_finite_non_negative(self.predicted_q50, "predicted_q50")
        q90 = _require_finite_non_negative(self.predicted_q90, "predicted_q90")
        if not (q10 <= q50 <= q90):
            raise ValueError(
                f"predicted quantiles must be monotonic (q10 <= q50 <= q90), "
                f"got ({q10}, {q50}, {q90})"
            )
        if self.cqr_upper is not None:
            _require_finite_non_negative(self.cqr_upper, "cqr_upper")
        return self


class JointExecutionRequest(BaseModel):
    """Schema-validated ``omni-gridder`` execution request emitted by TerraRoute.

    Carries exact ``omni-gridder`` wire identifiers, pure-Rust HDF5 backend pin,
    optional ``RectShardingSpec``, TerraRoute pre-execution NRMSE prediction band,
    and a deterministic SHA-256 provenance digest.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    contract_version: Literal["terraroute-og-joint.v1"] = JOINT_CONTRACT_VERSION
    job_id: str = Field(min_length=1)
    config_id: str = Field(min_length=1)
    regime: str = Field(min_length=1)
    variable: str = Field(min_length=1)
    method: OgMethod
    terraroute_method: str = Field(min_length=1)
    quantity_class: OgQuantityClass
    terraroute_quantity_class: QuantityClass
    output_format: OgOutputFormat = "zarr3"
    src_crs: str = Field(min_length=1)
    dst_crs: str = Field(min_length=1)
    src_grid_kind: OgGridKind | None = None
    dst_grid_kind: OgGridKind | None = None
    healpix_nside: int | None = None
    healpix_ordering: OgHealpixOrdering | None = None
    sharding: RectShardingSpec | None = None
    env: dict[str, str]
    vector_rotation_applied: bool = False
    in_envelope: bool
    ood_override_applied: bool = False
    predicted_nrmse_band: tuple[float, float, float]
    cqr_upper: float | None = None
    provenance_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    def to_og_job_params(self) -> dict[str, Any]:
        """Return the ``JobSpec.params`` JSON payload matching ``omni-gridder``'s wire schema."""
        params: dict[str, Any] = {
            "method": self.method,
            "quantity_class": self.quantity_class,
            "output_format": self.output_format,
            "src_crs": self.src_crs,
            "dst_crs": self.dst_crs,
        }
        if self.src_grid_kind is not None:
            params["src_grid_kind"] = self.src_grid_kind
        if self.dst_grid_kind is not None:
            params["dst_grid_kind"] = self.dst_grid_kind
        if self.healpix_nside is not None:
            params["healpix_nside"] = self.healpix_nside
        if self.healpix_ordering is not None:
            params["healpix_ordering"] = self.healpix_ordering
        if self.sharding is not None:
            params["sharding"] = self.sharding.to_og_dict()
        return params


class JointVerificationResult(BaseModel):
    """Structured pass/fail verification record comparing actual vs predicted execution.

    Attributes:
        contract_version: Joint contract schema identifier.
        passed: ``True`` iff both conformal/quantile error bound and conservation checks pass.
        actual_nrmse: Observed dimensionless NRMSE from ``omni-gridder`` execution.
        predicted_q10: Pre-execution 10th-percentile NRMSE prediction.
        predicted_q50: Pre-execution 50th-percentile NRMSE prediction.
        predicted_q90: Pre-execution 90th-percentile NRMSE prediction.
        cqr_upper: Optional conformalized upper NRMSE bound.
        conservation_defect: Optional relative conservation defect (dimensionless).
        within_q10_q90: Whether ``predicted_q10 <= actual_nrmse <= predicted_q90``.
        within_cqr_upper: Whether ``actual_nrmse <= cqr_upper`` (or ``predicted_q90`` if None).
        conservation_passed: Whether ``abs(conservation_defect) <= max_abs_conservation_defect``.
        residual_vs_q50: Signed residual ``actual_nrmse - predicted_q50``.
        failure_reasons: Deterministic tuple of failed check descriptions (empty on pass).
        provenance_sha256: Deterministic SHA-256 hex digest of the canonical verification payload.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    contract_version: Literal["terraroute-og-joint.v1"] = JOINT_CONTRACT_VERSION
    passed: bool
    actual_nrmse: float
    predicted_q10: float
    predicted_q50: float
    predicted_q90: float
    cqr_upper: float | None
    conservation_defect: float | None
    within_q10_q90: bool
    within_cqr_upper: bool
    conservation_passed: bool
    residual_vs_q50: float
    failure_reasons: tuple[str, ...]
    provenance_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


def map_terraroute_method_to_og(method: str) -> OgMethod:
    """Map a TerraRoute operator name to ``omni-gridder``'s exact ``ResolvedMethod`` wire name.

    Args:
        method: TerraRoute operator identifier (case-insensitive).

    Returns:
        Exact ``omni-gridder`` wire method name in ``OMNI_GRIDDER_METHODS``.

    Raises:
        JointContractError: If ``method`` has no ratified ``omni-gridder`` wire mapping.
    """
    normalized = method.strip().lower()
    mapped = TERRAROUTE_TO_OG_METHOD.get(normalized)
    if mapped is None:
        raise JointContractError(
            f"unsupported-method: TerraRoute method {method!r} has no ratified "
            f"omni-gridder wire mapping; allowed TerraRoute methods: "
            f"{sorted(TERRAROUTE_TO_OG_METHOD)}"
        )
    return mapped


def map_semantics_to_og_quantity_class(semantics: str) -> tuple[QuantityClass, OgQuantityClass]:
    """Normalize TerraRoute semantics and map to ``omni-gridder``'s closed ``QuantityClass`` enum.

    Args:
        semantics: Schema 0.8 quantity class or legacy 0.2-0.7 semantics label.

    Returns:
        Tuple ``(terraroute_quantity_class, og_quantity_class)``.

    Raises:
        JointContractError: If ``semantics`` is not a recognized TerraRoute quantity class.
    """
    try:
        tr_class = normalize_quantity_class(semantics)
    except ContractError as exc:
        raise JointContractError(f"invalid-quantity-class: {exc}") from exc
    return tr_class, TERRAROUTE_TO_OG_QUANTITY_CLASS[tr_class]


def _is_vector_decision_admissible(decision: AdvisorDecision) -> bool:
    """Return True iff a vector decision enforces Earth-relative wind rotation."""
    method_lower = decision.method.strip().lower()
    if method_lower.startswith(_UNROTATED_VECTOR_PREFIXES):
        return False
    if decision.vector_rotated is False:
        return False
    needs_rotation = (
        decision.vector_frame is not None
        and decision.vector_frame.strip().lower() == "grid_relative"
    ) or bool(decision.uv_relative_to_grid is True)
    if needs_rotation:
        return decision.vector_rotated is True or method_lower.startswith(_ROTATED_VECTOR_PREFIXES)
    return True


def validate_physical_admissibility(decision: AdvisorDecision) -> None:
    """Enforce fail-closed physical and H4 applicability rules on ``decision``.

    Refuses:
    - Out-of-envelope H4 inputs (``in_envelope=False``) without both
      ``allow_ood_override=True`` and a non-empty ``ood_override_reason``.
    - Non-conservative operators on ``flux_extensive`` or ``cell_total`` fields.
    - Non-discrete operators on ``categorical`` fields.
    - Non-monotone operators on ``bounded_fraction`` fields.
    - Unrotated scalar wind regridding on ``vector`` fields.

    Raises:
        JointContractError: With a machine-readable refusal prefix on any violation.
    """
    if not decision.in_envelope:
        has_reason = bool(decision.ood_override_reason and decision.ood_override_reason.strip())
        if not (decision.allow_ood_override and has_reason):
            raise JointContractError(
                f"ood-envelope-veto: config {decision.config_id!r} is outside the H4 "
                f"applicability envelope and has no explicit override with audit reason"
            )

    tr_class, _ = map_semantics_to_og_quantity_class(decision.semantics)
    method_lower = decision.method.strip().lower()

    if tr_class in ("flux_extensive", "cell_total"):
        if (
            method_lower not in CONSERVATIVE_METHODS
            and method_lower not in _HEALPIX_CONSERVATIVE_METHODS
        ):
            raise JointContractError(
                f"inadmissible-non-conservative-flux: method {decision.method!r} is not "
                f"conservative and cannot be applied to {tr_class!r} variable "
                f"{decision.variable!r}"
            )
    elif tr_class == "categorical":
        if method_lower not in DISCRETE_METHODS:
            raise JointContractError(
                f"inadmissible-non-discrete-categorical: method {decision.method!r} is not "
                f"discrete and cannot be applied to categorical variable {decision.variable!r}"
            )
    elif tr_class == "bounded_fraction":
        if (
            method_lower not in MONOTONE_BOUNDED_METHODS
            and method_lower not in _HEALPIX_MONOTONE_METHODS
        ):
            raise JointContractError(
                f"inadmissible-non-monotone-bounded-fraction: method {decision.method!r} "
                f"can overshoot [0, 1] bounds on bounded_fraction variable {decision.variable!r}"
            )
    elif tr_class == "vector" and not _is_vector_decision_admissible(decision):
        raise JointContractError(
            f"inadmissible-unrotated-vector: unrotated scalar method {decision.method!r} "
            f"is refused for vector variable {decision.variable!r}; rotate winds to "
            f"Earth-relative coordinates first"
        )


def _validate_healpix_grid_params(
    src_grid_kind: OgGridKind | None,
    dst_grid_kind: OgGridKind | None,
    healpix_nside: int | None,
    healpix_ordering: OgHealpixOrdering | None,
    sharding: RectShardingSpec | None,
) -> None:
    """Fail closed on invalid HEALPix grid metadata or incompatible rectangular sharding."""
    if healpix_nside is not None:
        if (
            isinstance(healpix_nside, bool)
            or not isinstance(healpix_nside, int)
            or healpix_nside < 1
            or (healpix_nside & (healpix_nside - 1)) != 0
        ):
            raise JointContractError(
                f"invalid-healpix-nside: healpix_nside must be a positive power of two, "
                f"got {healpix_nside!r}"
            )
    if healpix_ordering is not None and healpix_ordering not in ("RING", "NESTED"):
        raise JointContractError(
            f"invalid-healpix-ordering: expected 'RING' or 'NESTED', got {healpix_ordering!r}"
        )
    if sharding is not None and (src_grid_kind == "healpix" or dst_grid_kind == "healpix"):
        raise JointContractError(
            "shard-grid-kind-unsupported: omni-gridder rectangular sharding cannot be "
            "applied to HEALPix grids"
        )


def translate_advisor_decision_to_og_request(
    decision: AdvisorDecision,
    *,
    output_format: OgOutputFormat = "zarr3",
    sharding: RectShardingSpec | None = None,
    job_id: str | None = None,
    extra_env: Mapping[str, str] | None = None,
    src_grid_kind: OgGridKind | None = None,
    dst_grid_kind: OgGridKind | None = None,
    healpix_nside: int | None = None,
    healpix_ordering: OgHealpixOrdering | None = None,
) -> JointExecutionRequest:
    """Translate a TerraRoute advisor decision into a validated ``omni-gridder`` request.

    Args:
        decision: Pre-execution Wave-1/Wave-2 advisor decision.
        output_format: Target ``omni-gridder`` output format (defaults to ``"zarr3"``).
        sharding: Optional ``RectShardingSpec`` matching ``omni-gridder``'s
            ``RectShardingRequest`` schema.
        job_id: Optional explicit job identifier; defaults to
            ``f"tr-{decision.regime}-{decision.config_id}"``.
        extra_env: Optional additional environment variables; must not override
            ``OG_NETCDF_HDF5_BACKEND`` away from ``"rust"``.
        src_grid_kind: Optional source grid topology override (e.g. ``"healpix"``).
        dst_grid_kind: Optional destination grid topology override (e.g. ``"healpix"``).
        healpix_nside: Optional HEALPix ``nside`` override (must be a power of two ``>= 1``).
        healpix_ordering: Optional HEALPix ordering override (``"RING"`` or ``"NESTED"``).

    Returns:
        Frozen, schema-validated :class:`JointExecutionRequest` with SHA-256 provenance.

    Raises:
        JointContractError: On physical inadmissibility, OOD veto, unsupported method,
            invalid HEALPix metadata, unsupported sharding shape, or HDF5 backend pin
            violation.
    """
    validate_physical_admissibility(decision)
    og_method = map_terraroute_method_to_og(decision.method)
    tr_class, og_qclass = map_semantics_to_og_quantity_class(decision.semantics)

    resolved_src_kind = src_grid_kind if src_grid_kind is not None else decision.src_grid_kind
    resolved_dst_kind = dst_grid_kind if dst_grid_kind is not None else decision.dst_grid_kind
    resolved_nside = healpix_nside if healpix_nside is not None else decision.healpix_nside
    resolved_ordering = (
        healpix_ordering if healpix_ordering is not None else decision.healpix_ordering
    )
    _validate_healpix_grid_params(
        resolved_src_kind,
        resolved_dst_kind,
        resolved_nside,
        resolved_ordering,
        sharding,
    )

    if sharding is not None:
        if og_method not in OMNI_GRIDDER_SHARDABLE_METHODS:
            raise JointContractError(
                f"shard-method-not-plan-backed: omni-gridder rectangular sharding only "
                f"supports {sorted(OMNI_GRIDDER_SHARDABLE_METHODS)}, got {og_method!r}"
            )
        if og_qclass == "cell-total":
            raise JointContractError(
                "shard-variable-stage-unsupported: omni-gridder rectangular sharding "
                "refuses cell-total variables"
            )

    env: dict[str, str] = {}
    if extra_env is not None:
        for key, value in extra_env.items():
            if key == OG_NETCDF_HDF5_BACKEND_ENV and value != OG_PURE_RUST_HDF5_BACKEND:
                raise JointContractError(
                    f"hdf5-backend-pin-violation: {OG_NETCDF_HDF5_BACKEND_ENV} must be "
                    f"{OG_PURE_RUST_HDF5_BACKEND!r}, got {value!r}"
                )
            env[str(key)] = str(value)
    env[OG_NETCDF_HDF5_BACKEND_ENV] = OG_PURE_RUST_HDF5_BACKEND

    resolved_job_id = job_id or f"tr-{decision.regime}-{decision.config_id}"
    vector_rotation_applied = tr_class == "vector" and (
        decision.vector_rotated is True
        or decision.method.strip().lower().startswith(_ROTATED_VECTOR_PREFIXES)
    )
    ood_override_applied = not decision.in_envelope and decision.allow_ood_override

    provenance_body: dict[str, Any] = {
        "contract_version": JOINT_CONTRACT_VERSION,
        "job_id": resolved_job_id,
        "config_id": decision.config_id,
        "regime": decision.regime,
        "variable": decision.variable,
        "method": og_method,
        "terraroute_method": decision.method,
        "quantity_class": og_qclass,
        "terraroute_quantity_class": tr_class,
        "output_format": output_format,
        "src_crs": decision.src_crs,
        "dst_crs": decision.dst_crs,
        "sharding": sharding.to_og_dict() if sharding is not None else None,
        "env": dict(sorted(env.items())),
        "vector_rotation_applied": vector_rotation_applied,
        "in_envelope": decision.in_envelope,
        "ood_override_applied": ood_override_applied,
        "predicted_nrmse_band": [
            decision.predicted_q10,
            decision.predicted_q50,
            decision.predicted_q90,
        ],
        "cqr_upper": decision.cqr_upper,
    }
    if resolved_src_kind is not None:
        provenance_body["src_grid_kind"] = resolved_src_kind
    if resolved_dst_kind is not None:
        provenance_body["dst_grid_kind"] = resolved_dst_kind
    if resolved_nside is not None:
        provenance_body["healpix_nside"] = resolved_nside
    if resolved_ordering is not None:
        provenance_body["healpix_ordering"] = resolved_ordering
    digest = _canonical_sha256(provenance_body)

    return JointExecutionRequest(
        contract_version=JOINT_CONTRACT_VERSION,
        job_id=resolved_job_id,
        config_id=decision.config_id,
        regime=decision.regime,
        variable=decision.variable,
        method=og_method,
        terraroute_method=decision.method,
        quantity_class=og_qclass,
        terraroute_quantity_class=tr_class,
        output_format=output_format,
        src_crs=decision.src_crs,
        dst_crs=decision.dst_crs,
        src_grid_kind=resolved_src_kind,
        dst_grid_kind=resolved_dst_kind,
        healpix_nside=resolved_nside,
        healpix_ordering=resolved_ordering,
        sharding=sharding,
        env=dict(sorted(env.items())),
        vector_rotation_applied=vector_rotation_applied,
        in_envelope=decision.in_envelope,
        ood_override_applied=ood_override_applied,
        predicted_nrmse_band=(
            decision.predicted_q10,
            decision.predicted_q50,
            decision.predicted_q90,
        ),
        cqr_upper=decision.cqr_upper,
        provenance_sha256=digest,
    )


def translate_advisor_decision_to_omni_gridder(
    decision: AdvisorDecision,
    *,
    output_format: OgOutputFormat = "zarr3",
    sharding: RectShardingSpec | None = None,
    job_id: str | None = None,
    extra_env: Mapping[str, str] | None = None,
    src_grid_kind: OgGridKind | None = None,
    dst_grid_kind: OgGridKind | None = None,
    healpix_nside: int | None = None,
    healpix_ordering: OgHealpixOrdering | None = None,
) -> JointExecutionRequest:
    """Alias for :func:`translate_advisor_decision_to_og_request` with explicit HEALPix support."""
    return translate_advisor_decision_to_og_request(
        decision,
        output_format=output_format,
        sharding=sharding,
        job_id=job_id,
        extra_env=extra_env,
        src_grid_kind=src_grid_kind,
        dst_grid_kind=dst_grid_kind,
        healpix_nside=healpix_nside,
        healpix_ordering=healpix_ordering,
    )


def evaluate_omni_gridder_execution_against_prediction(
    actual_nrmse: float,
    predicted_q10: float,
    predicted_q50: float,
    predicted_q90: float,
    cqr_upper: float | None = None,
    conservation_defect: float | None = None,
    *,
    max_abs_conservation_defect: float = 1e-4,
) -> JointVerificationResult:
    """Compare observed ``omni-gridder`` execution metrics against TerraRoute predictions.

    Args:
        actual_nrmse: Observed dimensionless NRMSE from ``omni-gridder`` execution (``>= 0``).
        predicted_q10: Pre-execution 10th-percentile predicted NRMSE (``>= 0``).
        predicted_q50: Pre-execution 50th-percentile predicted NRMSE (``>= predicted_q10``).
        predicted_q90: Pre-execution 90th-percentile predicted NRMSE (``>= predicted_q50``).
        cqr_upper: Optional conformalized upper NRMSE bound. When omitted, ``predicted_q90``
            serves as the upper acceptance bound.
        conservation_defect: Optional relative conservation defect (dimensionless). When
            provided, ``abs(conservation_defect)`` must not exceed
            ``max_abs_conservation_defect``.
        max_abs_conservation_defect: Maximum permissible absolute relative conservation
            defect (default ``1e-4``).

    Returns:
        Frozen :class:`JointVerificationResult` with deterministic SHA-256 provenance.

    Raises:
        JointContractError: If any numeric input is non-finite, negative where disallowed,
            or violates ``predicted_q10 <= predicted_q50 <= predicted_q90``.
    """
    try:
        actual = _require_finite_non_negative(actual_nrmse, "actual_nrmse")
        q10 = _require_finite_non_negative(predicted_q10, "predicted_q10")
        q50 = _require_finite_non_negative(predicted_q50, "predicted_q50")
        q90 = _require_finite_non_negative(predicted_q90, "predicted_q90")
        max_defect = _require_finite_non_negative(
            max_abs_conservation_defect, "max_abs_conservation_defect"
        )
        cqr = (
            _require_finite_non_negative(cqr_upper, "cqr_upper") if cqr_upper is not None else None
        )
    except ValueError as exc:
        raise JointContractError(f"invalid-verification-input: {exc}") from exc

    if not (q10 <= q50 <= q90):
        raise JointContractError(
            f"invalid-verification-input: quantiles must be monotonic (q10 <= q50 <= q90), "
            f"got ({q10}, {q50}, {q90})"
        )

    defect: float | None = None
    if conservation_defect is not None:
        defect = float(conservation_defect)
        if not math.isfinite(defect):
            raise JointContractError(
                f"invalid-verification-input: conservation_defect must be finite, "
                f"got {conservation_defect!r}"
            )

    within_q10_q90 = q10 <= actual <= q90
    upper_bound = cqr if cqr is not None else q90
    within_cqr_upper = actual <= upper_bound
    conservation_passed = True if defect is None else abs(defect) <= max_defect

    reasons: list[str] = []
    if not within_cqr_upper:
        reasons.append(
            f"actual_nrmse={actual:.6g} exceeded upper bound {upper_bound:.6g}"
        )
    if not conservation_passed and defect is not None:
        reasons.append(
            f"abs(conservation_defect)={abs(defect):.6g} exceeded max {max_defect:.6g}"
        )

    passed = within_cqr_upper and conservation_passed
    residual_vs_q50 = actual - q50

    provenance_body: dict[str, Any] = {
        "contract_version": JOINT_CONTRACT_VERSION,
        "passed": passed,
        "actual_nrmse": actual,
        "predicted_q10": q10,
        "predicted_q50": q50,
        "predicted_q90": q90,
        "cqr_upper": cqr,
        "conservation_defect": defect,
        "within_q10_q90": within_q10_q90,
        "within_cqr_upper": within_cqr_upper,
        "conservation_passed": conservation_passed,
        "residual_vs_q50": residual_vs_q50,
        "failure_reasons": reasons,
    }
    digest = _canonical_sha256(provenance_body)

    return JointVerificationResult(
        contract_version=JOINT_CONTRACT_VERSION,
        passed=passed,
        actual_nrmse=actual,
        predicted_q10=q10,
        predicted_q50=q50,
        predicted_q90=q90,
        cqr_upper=cqr,
        conservation_defect=defect,
        within_q10_q90=within_q10_q90,
        within_cqr_upper=within_cqr_upper,
        conservation_passed=conservation_passed,
        residual_vs_q50=residual_vs_q50,
        failure_reasons=tuple(reasons),
        provenance_sha256=digest,
    )
