"""Sweep-export data contract, schema versions 0.2 through 0.8.

A sweep export is a directory::

    <root>/
        manifest.json
        labels.arrow            # Arrow IPC file (Feather v2), or labels/part-*.parquet (0.8)
        pairs/<config_id>.nc    # NetCDF-CF via h5netcdf, or pairs/shard-*.nc + index.json (0.8)

The contract is enforced strictly: missing columns, extra columns,
wrongly-typed columns, and malformed values are all rejected with a
:class:`ContractError` that lists every problem found. Column names and
types are validated against the Arrow schema of ``labels.arrow``.

Schema 0.3 (omni-gridder PR #511 / og#465) adds curvilinear-source pair
support: no field moved and no 0.2 export becomes invalid, so both versions
are accepted (see ``SUPPORTED_SCHEMA_VERSIONS``) rather than requiring an
exact "0.3" match. What changed, at the *engine/schema* level, is which
configs carry a pair: the 0.2 schema permitted a config with none (recorded
as a named refusal before og-io had a curvilinear writer at all), the 0.3
schema never does. This module's own pair check is unaffected by that
version difference and always has been: ``SweepExportReader`` is
fail-closed on a missing pair for *either* schema version -- a config in
``labels.arrow`` with no matching ``pairs/<config_id>.nc`` raises
:class:`ContractError` rather than being silently dropped, so a 0.2 export
containing pair-less configs was never read as a narrower dataset by this
reader; it failed to load at all. The other 0.3 change is the shape of
`coarse`'s source-grid coordinates for a curvilinear-source config: 2-D
auxiliary `lat_src`/`lon_src`, rather than 1-D dimension coordinates. See
:func:`is_curvilinear_source` and :func:`source_cell_latlon` -- and the
former's docstring in particular for why detection is ndim-based rather
than based on a CF `coordinates` attribute, despite that attribute being
the signal og-io's writer emits and the one the spec names first. A
rectilinear-source `coarse` is unchanged.

Schema 0.4 (omni-gridder PR #526 / og#509 item 5) adds a new
`accuracy_discrimination` column (35th, string: ``discriminating`` or
``vacuous-exact-agreement``) and two new `reference_provenance` values:
``analytic-cell-average`` and ``analytic-exact-point-referee-vs-cell-average-method``.
0.2 and 0.3 files are unchanged (34 columns, old provenance values only).
The new column marks rows whose RMSE values are exact-agreement artifacts
(e.g. categorical nearest at degenerate aggregation) and must be filtered
before ML training. A 0.4 export missing `accuracy_discrimination` is
rejected; 0.2/0.3 exports without it are still accepted (rows implicitly
treated as all-discriminating). The new provenance values are only valid
in 0.4 exports; 0.2/0.3 files carrying them are rejected as malformed.

Schema 0.5 (terraroute-originated -- the first version bump that does not
mirror an omni-gridder PR; TerraRoute Tier B, 2026-08-24) adds one new
`reference_provenance` value: ``product-self-reference``. It marks rows whose
error metrics were scored against a reference constructed from the source
product itself by a high-precision operator on a declared target support --
real-product rows (e.g. GOES ABI, GPM IMERG, MRMS) where no analytic truth
exists and the product is deliberately NOT treated as atmospheric truth.
Grouping statistics by `reference_provenance` is what keeps Tier A
(analytic-truth) and Tier B (product-self-reference) accuracy numbers from
silently pooling, which would contaminate transformation-error aggregates
with product retrieval noise. The column set is unchanged from 0.4 (35
columns). The new value is only valid in 0.5 exports; 0.2/0.3/0.4 files
carrying it are rejected as malformed.

Schema 0.6 (TerraRoute Tier B, 2026-10-31) lets a pair's source grid be
coarser than its target without nesting it. Either the fine grid is an
integer refinement of the coarse grid (every earlier version's only shape),
or the coarse grid is rectilinear and strictly coarser on both axes with one
ratio on both axes, and the four CF bounds variables (``lat_bounds``,
``lon_bounds``, ``lat_src_bounds``, ``lon_src_bounds``) are present, finite,
increasing and contiguous, hold their cell centres and share the same outer
edges, so the grids can be rebuilt exactly. Any pair whose source is coarser
than its target carries at least one ``conservation_defect_block_<method>``
variable, one float per source cell, and beside each one
``conservation_block_valid_area_<method>``: the finite, non-negative area
of the source cell under the target cells the method scored, zero where it
scored none. Where the defect is finite it is that cell's weight in
``conservation_defect_rel``, so a finite defect always has a positive
weight and the scalar can be rebuilt from the stored pair. A same-shape
pair carries neither. Labels are unchanged from 0.5. Earlier versions keep
rejecting non-nesting pairs.

Schema 0.7 (TerraRoute estates on the library operators, 2026-11-08;
``notes/estates-spec-2026-11-08.md``) changes no column, variable or rule.
It declares what the rows mean: the methods are the ESMF policies of
``study.operators.geographic`` and ``method_params`` states the policy; the
block valid areas are spherical-box areas in km2 on the IUGG sphere and the
pair carries ``area_model`` (``spherical-box``); the manifest's
``engine_version`` names the installed engines; the weight build time per
method is a pair attribute (``weights_build_s_<method>``) because
``runtime_s`` is the apply alone; and ``unmapped_target_frac`` is nonzero by
policy for bilinear on a downscaling case, where in 0.6 it signalled an
operator regression. Tier A rows of the spectral generator carry
``analytic-cell-average`` provenance and Tier B rows
``product-self-reference``; one export holds one estate. A 0.7 export is
declared by its manifest; ``read_labels`` without a version still infers
0.6 for a 35-column file, since the two are the same at the labels level.

Schema 0.8 (Wave-1 AIES Omni-Parity contract, 2026-12-28) extends the
contract while keeping 0.2 through 0.7 exports byte-for-byte readable under
their original strict Study 1 invariants:

- **Unified 6-class physical quantity enum** (``QUANTITY_CLASSES``):
  ``smooth_intensive``, ``flux_extensive``, ``cell_total``,
  ``bounded_fraction``, ``categorical``, and ``vector``. Legacy 0.2–0.7
  exports retain ``SEMANTICS_VALUES`` (``intensive``, ``extensive``,
  ``categorical``) and map cleanly via :func:`normalize_quantity_class`.
- **Coarsening and general CRS support**: lifts the refinement-only shape
  ban so coarsening pairs (source finer than target, e.g. 2x/4x/8x) and
  non-nested/projected grids pass validation cleanly, and replaces the
  ``EPSG:4326`` hardcode with :func:`validate_crs` backed by ``pyproj``
  (accepting EPSG codes, WKT2, and PROJ strings including ``+nadgrids=@null``).
- **Pre-execution source scaling, telemetry, CRS/datum, and vector columns**
  (``SCHEMA_08_EXTRA_COLUMNS``): ``scale_src`` (strictly positive
  pre-execution source scale), ``nrmse`` (dimensionless ``rmse / scale_src``),
  ``wall_time_ms``, ``peak_rss_mb``, ``src_crs``, ``dst_crs``, ``src_datum``,
  ``dst_datum``, ``operation_direction``, ``vector_rmse``,
  ``vector_curl_rmse``, and ``vector_divergence_rmse``.
- **Sharded estate storage**: supports Parquet label shards
  (``labels/part-*.parquet``) and grouped HDF5/NetCDF-CF (or optional Zarr)
  pair shards (``pairs/index.json`` + ``pairs/shard-*.nc``) keeping total
  estate objects strictly below ``MAX_ESTATE_OBJECTS = 500``.

Rubric element: Data Cleaning.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Literal, get_args

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import xarray as xr
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
)
from pyproj import CRS
from pyproj.exceptions import CRSError

# Schema versions this reader accepts. 0.2 exports remain byte-for-byte
# readable under 0.3 -- the bump is about which configs carry a pair and
# about a second (curvilinear) source-coordinate shape, not a field that
# moved or a 0.2 file that stopped parsing. 0.3 exports remain readable
# under 0.4 -- the bump is about a new column (accuracy_discrimination)
# required for 0.4 and new provenance values, not structural changes to the
# existing 34 columns. SweepManifest's Literal type below is therefore a
# *union*, not upgraded to require exactly "0.4": an exact-match validator
# that dropped "0.2"/"0.3" would reject every export written before 0.4 for
# no semantic reason. 0.4 exports remain readable under 0.5 -- that bump
# (terraroute-originated, Tier B) adds one provenance value and no columns.
# 0.8 adds the 6-class quantity enum, coarsening, projected CRS, telemetry,
# pre-execution source scaling, and sharded estate storage without loosening
# any 0.2-0.7 Study 1 rule.
SchemaVersion = Literal["0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8"]
SUPPORTED_SCHEMA_VERSIONS = get_args(SchemaVersion)

SEMANTICS_VALUES = ("intensive", "extensive", "categorical")

QUANTITY_CLASSES = (
    "smooth_intensive",
    "flux_extensive",
    "cell_total",
    "bounded_fraction",
    "categorical",
    "vector",
)
QuantityClass = Literal[
    "smooth_intensive",
    "flux_extensive",
    "cell_total",
    "bounded_fraction",
    "categorical",
    "vector",
]
LEGACY_SEMANTICS_TO_QUANTITY_CLASS: dict[str, QuantityClass] = {
    "intensive": "smooth_intensive",
    "extensive": "flux_extensive",
    "categorical": "categorical",
}

OPERATION_DIRECTIONS = ("refinement", "coarsening", "same_scale_shift", "mixed")
OperationDirection = Literal["refinement", "coarsening", "same_scale_shift", "mixed"]
StorageFormat = Literal["legacy", "sharded-parquet-nc", "sharded-parquet-zarr"]
MAX_ESTATE_OBJECTS = 500

# How a row's error metrics were scored: against a closed-form reference or
# against a numerically remapped high-resolution truth.
# Schema 0.2/0.3: only ("analytic-exact", "numeric-highres")
# Schema 0.4 adds: "analytic-cell-average" (cell average truth) and
# "analytic-exact-point-referee-vs-cell-average-method" (method scored
# against point truth because no closed form for cell average exists).
# Schema 0.5 adds: "product-self-reference" (Tier B real-product rows --
# scored against a reference constructed from the source product itself by a
# high-precision operator on a declared target support; the product is
# deliberately NOT atmospheric truth, and grouping by this column is what
# keeps Tier A and Tier B accuracy statistics from silently pooling).
REFERENCE_PROVENANCE_VALUES = (
    "analytic-exact",
    "numeric-highres",
    "analytic-cell-average",
    "analytic-exact-point-referee-vs-cell-average-method",
    "product-self-reference",
)

Semantics = Literal["intensive", "extensive", "categorical"]


class ContractError(ValueError):
    """A sweep export violates the data contract."""

    def __init__(self, problems: list[str] | str):
        if isinstance(problems, str):
            problems = [problems]
        self.problems = problems
        schema_versions = "/".join(SUPPORTED_SCHEMA_VERSIONS)
        problem_list = "\n  - ".join(problems)
        super().__init__(
            f"sweep export violates data contract (schema {schema_versions}):\n  - {problem_list}"
        )


class Provenance(BaseModel):
    """`manifest.json` provenance block."""

    model_config = ConfigDict(extra="forbid")

    generator: str = Field(min_length=1)
    seed: int
    suite_digest: str = Field(min_length=1)


class ConfirmatoryStamp(BaseModel):
    """Marks an export as held-out data built for the one confirmatory run."""

    model_config = ConfigDict(extra="forbid")

    preregistration_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    tier_a_held_out_parameters: tuple[str, ...] = ()


class SweepManifest(BaseModel):
    """`manifest.json` schema."""

    model_config = ConfigDict(extra="forbid")

    sweep_id: str = Field(min_length=1)
    created_at: datetime
    engine_version: str = Field(min_length=1)
    schema_version: SchemaVersion
    platform: str = Field(min_length=1)
    provenance: Provenance
    n_configs: int = Field(ge=0)
    n_methods: int = Field(ge=0)
    n_label_rows: int = Field(ge=0)
    notes: str = ""
    confirmatory: ConfirmatoryStamp | None = None
    storage_format: StorageFormat | None = None
    n_label_shards: int | None = Field(default=None, ge=1)
    n_pair_shards: int | None = Field(default=None, ge=1)

    @model_serializer(mode="wrap")
    def _omit_an_absent_stamp(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        # A development manifest keeps the shape it had before optional fields
        # existed, whichever writer dumps it.
        dumped = handler(self)
        for optional_key in ("confirmatory", "storage_format", "n_label_shards", "n_pair_shards"):
            if dumped.get(optional_key) is None:
                dumped.pop(optional_key, None)
        return dumped


# Exact labels.arrow column set and logical types. Order is canonical.
# Schema 0.4 adds accuracy_discrimination (35th column, string: "discriminating" |
# "vacuous-exact-agreement"); 0.2/0.3 exports have 34 columns and must not have it.
LABEL_COLUMNS: dict[str, str] = {
    "config_id": "str",
    "sweep_id": "str",
    "variable": "str",
    "semantics": "str",
    "units": "str",
    "src_grid_kind": "str",
    "dst_grid_kind": "str",
    "src_res_deg": "float",
    "dst_res_deg": "float",
    "resolution_ratio": "float",
    "lat_min": "float",
    "lat_max": "float",
    "lon_min": "float",
    "lon_max": "float",
    "mask_fraction": "float",
    "gradient_p50": "float",
    "gradient_p95": "float",
    "variogram_range_km": "float",
    "zero_fraction": "float",
    "value_discreteness": "float",
    "method": "str",
    "method_params": "str",
    "reference_provenance": "str",
    "rmse": "float",
    "mae": "float",
    "bias": "float",
    "conservation_defect_rel": "float",
    "variance_ratio": "float",
    # Denominator convention (documented per Fable review 2026-08-24): the
    # fraction is over mask-VALID destination cells, not all destination
    # cells. Only Tier B measures it (the synthetic writer plants a value);
    # in every Tier B geometry it is structurally 0.0 -- conservative
    # raises on coverage gaps, np.interp clamps, nearest is total -- so a
    # nonzero value would itself signal an operator-coverage regression.
    "unmapped_target_frac": "float",
    "nan_bleed_count": "int",
    "runtime_s": "float",
    "peak_mem_mb": "float",
    "device": "str",
    "cost_usd_est": "float",
    "accuracy_discrimination": "str",  # Schema 0.4+ only
}

# Schema 0.8 additional columns appended after the 35 Study 1 columns.
# Keeping LABEL_COLUMNS unchanged at 35 columns preserves byte-for-byte
# backward compatibility for Schema 0.4-0.7 writers and tests.
SCHEMA_08_EXTRA_COLUMNS: dict[str, str] = {
    "scale_src": "float",
    "nrmse": "float",
    "wall_time_ms": "float",
    "peak_rss_mb": "float",
    "src_crs": "str",
    "dst_crs": "str",
    "src_datum": "str",
    "dst_datum": "str",
    "operation_direction": "str",
    "vector_rmse": "float",
    "vector_curl_rmse": "float",
    "vector_divergence_rmse": "float",
}

LABEL_COLUMNS_08: dict[str, str] = {**LABEL_COLUMNS, **SCHEMA_08_EXTRA_COLUMNS}


def normalize_quantity_class(value: str) -> QuantityClass:
    """Map either a Schema 0.8 quantity class or legacy 0.2–0.7 semantics to ``QuantityClass``."""
    if value in QUANTITY_CLASSES:
        return value  # type: ignore[return-value]
    if value in LEGACY_SEMANTICS_TO_QUANTITY_CLASS:
        return LEGACY_SEMANTICS_TO_QUANTITY_CLASS[value]
    raise ContractError(
        f"invalid quantity class / semantics {value!r}; allowed 0.8 classes: "
        f"{list(QUANTITY_CLASSES)}, legacy semantics: {list(SEMANTICS_VALUES)}"
    )


def validate_crs(crs_value: object) -> CRS:
    """Validate a CRS string (EPSG, WKT, or PROJ) with ``pyproj.CRS``. Raises ContractError."""
    if not isinstance(crs_value, str) or not crs_value.strip():
        raise ContractError(f"invalid CRS {crs_value!r}: must be a non-empty string")
    try:
        return CRS.from_user_input(crs_value)
    except (CRSError, ValueError, TypeError) as exc:
        raise ContractError(f"invalid CRS {crs_value!r}: {exc}") from exc


def label_columns_for_version(schema_version: str) -> dict[str, str]:
    """Return the ordered column-name -> logical-type map for ``schema_version``."""
    _require_supported_version(schema_version)
    if schema_version in ("0.2", "0.3"):
        return {k: v for k, v in LABEL_COLUMNS.items() if k != "accuracy_discrimination"}
    if schema_version == "0.8":
        return dict(LABEL_COLUMNS_08)
    return dict(LABEL_COLUMNS)


def _require_supported_version(schema_version: str) -> None:
    """Raise ContractError if schema_version is not in SUPPORTED_SCHEMA_VERSIONS.

    Prevents silent fall-through to wrong rules via else branches when an
    invalid version (e.g., typo "0.04") is passed.
    """
    if schema_version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ContractError(
            f"schema_version {schema_version!r} not supported; allowed: {SUPPORTED_SCHEMA_VERSIONS}"
        )


_ARROW_CANONICAL = {"str": pa.string(), "float": pa.float64(), "int": pa.int64()}

_ARROW_PREDICATES = {
    "str": lambda t: pa.types.is_string(t) or pa.types.is_large_string(t),
    "float": lambda t: pa.types.is_floating(t),
    "int": lambda t: pa.types.is_integer(t),
}

# Float columns that must be finite (no NaN/inf) in every row.
_REQUIRED_FINITE = (
    "src_res_deg",
    "dst_res_deg",
    "resolution_ratio",
    "lat_min",
    "lat_max",
    "lon_min",
    "lon_max",
)

# Float columns that must be non-negative wherever they are finite.
_NON_NEGATIVE = (
    "rmse",
    "mae",
    "runtime_s",
    "peak_mem_mb",
    "cost_usd_est",
    "mask_fraction",
    "zero_fraction",
    "unmapped_target_frac",
)

# Required structure of a pair store. `baseline`/`fine_truth`/`mask` are
# always on the destination grid (rectilinear in every config) and unchanged
# since 0.2. `coarse` is on the source grid, whose coordinate shape depends
# on whether the source is rectilinear or curvilinear -- see
# SOURCE_COORD_NAMES / is_curvilinear_source below; `coarse`'s own dims are
# the same (y_src, x_src) either way.
PAIR_VARS: dict[str, tuple[str, ...]] = {
    "coarse": ("y_src", "x_src"),
    "baseline": ("y", "x"),
    "fine_truth": ("y", "x"),
    "mask": ("y", "x"),
}
# Destination-grid coordinates: always 1-D dimension coordinates.
PAIR_COORDS: dict[str, tuple[str, ...]] = {
    "lat": ("y",),
    "lon": ("x",),
}
# Source-grid coordinates. Validated separately from PAIR_COORDS (see
# _validate_source_coords) because their required shape branches on their
# own dimensionality (see is_curvilinear_source for why ndim, not a CF
# `coordinates` attribute, is the signal):
#   - rectilinear source (1-D): lat_src(y_src,), lon_src(x_src,) -- the
#     source grid is their outer product.
#   - curvilinear source (2-D): lat_src(y_src, x_src), lon_src(y_src, x_src)
#     -- naming each cell's position directly; NOT an outer product.
SOURCE_COORD_NAMES = ("lat_src", "lon_src")
PAIR_REQUIRED_ATTRS = ("units", "semantics", "crs")
PAIR_BOUNDS: dict[str, tuple[str, str]] = {
    "lat_bounds": ("y", "bounds"),
    "lon_bounds": ("x", "bounds"),
    "lat_src_bounds": ("y_src", "bounds"),
    "lon_src_bounds": ("x_src", "bounds"),
}
BLOCK_DEFECT_PREFIX = "conservation_defect_block_"
BLOCK_VALID_AREA_PREFIX = "conservation_block_valid_area_"
_NESTED_ONLY_VERSIONS = ("0.2", "0.3", "0.4", "0.5")


_SCHEMA_08_NON_NEGATIVE = (
    "nrmse",
    "wall_time_ms",
    "peak_rss_mb",
    "vector_rmse",
    "vector_curl_rmse",
    "vector_divergence_rmse",
)
_SCHEMA_08_REQUIRED_FINITE = (
    "scale_src",
    "wall_time_ms",
    "peak_rss_mb",
)


def labels_arrow_schema(schema_version: str = "0.4") -> pa.Schema:
    """Canonical Arrow schema for labels.arrow / labels Parquet shards.

    schema_version: Must be one of SUPPORTED_SCHEMA_VERSIONS. Determines which
    columns are included: 0.2/0.3 exclude accuracy_discrimination (34 cols);
    0.4-0.7 include it (35 cols); 0.8 adds Schema 0.8 columns (47 cols).
    """
    cols = label_columns_for_version(schema_version)
    return pa.schema([(name, _ARROW_CANONICAL[kind]) for name, kind in cols.items()])


def validate_labels_schema(schema: pa.Schema, schema_version: str = "0.4") -> None:
    """Validate the Arrow schema (names + types). Raises ContractError.

    schema_version determines column requirements: 0.2/0.3 exports have 34
    columns and must not have accuracy_discrimination; 0.4-0.7 exports must
    have all 35 columns; 0.8 exports must have all 47 Schema 0.8 columns.
    """
    _require_supported_version(schema_version)
    problems: list[str] = []
    present = set(schema.names)
    expected_map = label_columns_for_version(schema_version)
    expected = set(expected_map)

    if schema_version in ("0.2", "0.3") and "accuracy_discrimination" in present:
        problems.append(
            f"schema version {schema_version} must not have "
            f"'accuracy_discrimination' column (0.4+ only)"
        )

    for col in sorted(expected - present):
        problems.append(f"missing column '{col}'")
    extra = present - expected
    if schema_version in ("0.2", "0.3"):
        extra = extra - {"accuracy_discrimination"}
    for col in sorted(extra):
        problems.append(f"unexpected extra column '{col}'")

    for name, kind in expected_map.items():
        if name not in present:
            continue
        arrow_type = schema.field(name).type
        if not _ARROW_PREDICATES[kind](arrow_type):
            problems.append(f"column '{name}' must be {kind}-typed, got Arrow type {arrow_type}")
    if problems:
        raise ContractError(problems)


def validate_labels_values(df: pd.DataFrame, schema_version: str = "0.4") -> None:
    """Value-level validation of a schema-valid labels frame. Raises ContractError.

    schema_version determines allowed semantics and reference_provenance values:
    0.2-0.7 allow legacy SEMANTICS_VALUES; 0.8 enforces the 6-class
    QUANTITY_CLASSES enum plus scale_src, nrmse, telemetry, and pyproj CRS
    validation.
    """
    _require_supported_version(schema_version)
    problems: list[str] = []

    if schema_version == "0.8":
        bad = set(df["semantics"].dropna()) - set(QUANTITY_CLASSES)
        if bad or df["semantics"].isna().any():
            problems.append(
                f"invalid semantics values {sorted(map(str, bad))}; "
                f"allowed for schema 0.8: {list(QUANTITY_CLASSES)}"
            )
    else:
        bad = set(df["semantics"].dropna()) - set(SEMANTICS_VALUES)
        if bad:
            problems.append(
                f"invalid semantics values {sorted(bad)}; allowed: {list(SEMANTICS_VALUES)}"
            )

    # Version-aware reference_provenance validation. Each version allows
    # exactly the values that existed when it was current -- a newer value
    # in an older export is malformed, not forward-compatible.
    if schema_version in ("0.2", "0.3"):
        allowed_provenance = ("analytic-exact", "numeric-highres")
    elif schema_version == "0.4":
        allowed_provenance = (
            "analytic-exact",
            "numeric-highres",
            "analytic-cell-average",
            "analytic-exact-point-referee-vs-cell-average-method",
        )
    else:  # 0.5+
        allowed_provenance = REFERENCE_PROVENANCE_VALUES

    bad_ref = set(df["reference_provenance"].dropna()) - set(allowed_provenance)
    if bad_ref or df["reference_provenance"].isna().any():
        problems.append(
            f"invalid reference_provenance values {sorted(map(str, bad_ref))}; "
            f"allowed for schema {schema_version}: {list(allowed_provenance)}"
        )

    for name in ("config_id", "sweep_id", "variable", "method", "device"):
        s = df[name]
        if s.isna().any() or (s.astype(str).str.len() == 0).any():
            problems.append(f"column '{name}' contains null or empty values")

    for i, raw in df["method_params"].items():
        try:
            parsed = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            problems.append(f"method_params row {i} is not valid JSON")
            continue
        if not isinstance(parsed, dict):
            problems.append(f"method_params row {i} must be a JSON object")

    for name in _REQUIRED_FINITE:
        vals = df[name].to_numpy(dtype=np.float64)
        if not np.isfinite(vals).all():
            problems.append(f"column '{name}' must be finite in every row")

    ratio = df["resolution_ratio"].to_numpy(dtype=np.float64)
    if np.isfinite(ratio).all() and (ratio <= 0).any():
        problems.append("column 'resolution_ratio' must be strictly positive")

    for name in _NON_NEGATIVE:
        vals = df[name].to_numpy(dtype=np.float64)
        finite = np.isfinite(vals)
        if (vals[finite] < 0).any():
            problems.append(f"column '{name}' must be non-negative where finite")

    if (df["nan_bleed_count"].to_numpy() < 0).any():
        problems.append("column 'nan_bleed_count' must be non-negative")

    # Schema 0.4+: validate accuracy_discrimination values (0.2/0.3 don't
    # have this column). Gated open-ended on NOT the pre-column versions:
    # a closed allowlist ("0.4", "0.5") would re-create the == "0.4" trap
    # at 0.6 and silently skip value validation again. Safe because
    # _require_supported_version above already fences the input.
    if schema_version not in ("0.2", "0.3") and "accuracy_discrimination" in df.columns:
        allowed_accuracy = {"discriminating", "vacuous-exact-agreement"}
        bad_accuracy = set(df["accuracy_discrimination"].dropna()) - allowed_accuracy
        if bad_accuracy:
            problems.append(
                f"invalid accuracy_discrimination values {sorted(bad_accuracy)}; "
                f"allowed: {sorted(allowed_accuracy)}"
            )
        if df["accuracy_discrimination"].isna().any():
            problems.append("column 'accuracy_discrimination' contains null values")

    if schema_version == "0.8":
        for name in _SCHEMA_08_REQUIRED_FINITE:
            vals = df[name].to_numpy(dtype=np.float64)
            if not np.isfinite(vals).all():
                problems.append(f"column '{name}' must be finite in every row")
        scale_vals = df["scale_src"].to_numpy(dtype=np.float64)
        if np.isfinite(scale_vals).all() and (scale_vals <= 0.0).any():
            problems.append("column 'scale_src' must be strictly positive")
        for name in _SCHEMA_08_NON_NEGATIVE:
            vals = df[name].to_numpy(dtype=np.float64)
            finite = np.isfinite(vals)
            if (vals[finite] < 0.0).any():
                problems.append(f"column '{name}' must be non-negative where finite")
        for name in ("src_crs", "dst_crs"):
            s = df[name]
            if s.isna().any() or (s.astype(str).str.strip().str.len() == 0).any():
                problems.append(f"column '{name}' contains null or empty values")
            else:
                for crs_val in sorted(set(s.astype(str))):
                    try:
                        validate_crs(crs_val)
                    except ContractError as exc:
                        problems.append(f"column '{name}': {exc.problems[0]}")
        for name in ("src_datum", "dst_datum"):
            s = df[name]
            if s.isna().any() or (s.astype(str).str.strip().str.len() == 0).any():
                problems.append(f"column '{name}' contains null or empty values")
        bad_dir = set(df["operation_direction"].dropna()) - set(OPERATION_DIRECTIONS)
        if bad_dir or df["operation_direction"].isna().any():
            problems.append(
                f"invalid operation_direction values {sorted(map(str, bad_dir))}; "
                f"allowed: {list(OPERATION_DIRECTIONS)}"
            )

    if problems:
        raise ContractError(problems)


def _infer_schema_version_from_names(names: set[str] | list[str]) -> str:
    present = set(names)
    if present & set(SCHEMA_08_EXTRA_COLUMNS):
        return "0.8"
    if "accuracy_discrimination" in present:
        return "0.6"
    return "0.3"


def read_labels(path: str | Path, schema_version: str | None = None) -> pd.DataFrame:
    """Read + fully validate labels.arrow (Arrow IPC file / Feather v2).

    schema_version: If None (default), auto-detects from the Arrow schema:
    "0.8" if any Schema 0.8 column is present, "0.6" if accuracy_discrimination
    column is present (0.4, 0.5, 0.6 and 0.7 are structurally identical at the
    labels level), else validates under pre-0.4 rules ("0.3"). When passed
    explicitly, must be one of SUPPORTED_SCHEMA_VERSIONS and enforces strict
    validation.

    The auto-detect default is a convenience for standalone use; SweepExportReader
    passes the manifest's schema_version explicitly (the manifest is authoritative).
    """
    path = Path(path)
    if not path.is_file():
        raise ContractError(f"missing {path.name}")
    try:
        with pa.OSFile(str(path), "rb") as source:
            table = pa.ipc.open_file(source).read_all()
    except pa.ArrowInvalid as exc:
        raise ContractError(f"{path.name} is not a valid Arrow IPC file: {exc}") from exc

    if schema_version is None:
        schema_version = _infer_schema_version_from_names(table.schema.names)
    else:
        _require_supported_version(schema_version)

    validate_labels_schema(table.schema, schema_version=schema_version)
    df = table.to_pandas()
    validate_labels_values(df, schema_version=schema_version)
    return df


def write_labels(df: pd.DataFrame, path: str | Path, schema_version: str | None = None) -> None:
    """Write a labels frame as an Arrow IPC file with the canonical schema.

    schema_version: If None, inferred from the dataframe columns ("0.8" if any
    Schema 0.8 column is present, "0.6" if accuracy_discrimination is present,
    otherwise "0.3"). Must be one of SUPPORTED_SCHEMA_VERSIONS if specified
    explicitly.
    """
    if schema_version is None:
        schema_version = _infer_schema_version_from_names(list(df.columns))

    _require_supported_version(schema_version)

    has_accuracy_col = "accuracy_discrimination" in df.columns
    if schema_version in ("0.2", "0.3"):
        if has_accuracy_col:
            raise ContractError(
                f"cannot write schema {schema_version} with accuracy_discrimination column "
                f"present; either drop the column or write schema 0.4. "
                f"(The None-inferred inference path is safe — accuracy_discrimination absence "
                f"would have inferred 0.3.)"
            )
    if schema_version != "0.8":
        extra_08 = sorted(set(df.columns) & set(SCHEMA_08_EXTRA_COLUMNS))
        if extra_08:
            raise ContractError(
                f"cannot write schema {schema_version} with Schema 0.8 columns present: "
                f"{extra_08}; drop them or write schema 0.8."
            )

    table = pa.Table.from_pandas(
        df, schema=labels_arrow_schema(schema_version=schema_version), preserve_index=False
    )
    with pa.OSFile(str(path), "wb") as sink:
        with pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)


def read_labels_parquet(path: str | Path, schema_version: str | None = None) -> pd.DataFrame:
    """Read + fully validate a Parquet labels file or directory of ``part-*.parquet`` shards."""
    target = Path(path)
    if target.is_dir():
        shard_paths = sorted(target.glob("*.parquet"))
        if not shard_paths:
            raise ContractError(f"labels directory {target.name} contains no .parquet shards")
    elif target.is_file():
        shard_paths = [target]
    else:
        raise ContractError(f"missing labels parquet path {target.name}")

    tables: list[pa.Table] = []
    detected_version = schema_version
    for shard in shard_paths:
        try:
            tbl = pq.read_table(shard)
        except (pa.ArrowInvalid, OSError) as exc:
            raise ContractError(f"{shard.name} is not a valid Parquet file: {exc}") from exc
        if detected_version is None:
            detected_version = _infer_schema_version_from_names(tbl.schema.names)
        else:
            _require_supported_version(detected_version)
        validate_labels_schema(tbl.schema, schema_version=detected_version)
        tables.append(tbl)

    assert detected_version is not None
    combined = pa.concat_tables(tables) if len(tables) > 1 else tables[0]
    df = combined.to_pandas()
    validate_labels_values(df, schema_version=detected_version)
    return df


def write_labels_parquet(
    df: pd.DataFrame, path: str | Path, schema_version: str | None = None
) -> None:
    """Write a validated labels frame to a Parquet file using the canonical Arrow schema."""
    if schema_version is None:
        schema_version = _infer_schema_version_from_names(list(df.columns))
    _require_supported_version(schema_version)
    if schema_version != "0.8":
        extra_08 = sorted(set(df.columns) & set(SCHEMA_08_EXTRA_COLUMNS))
        if extra_08:
            raise ContractError(
                f"cannot write schema {schema_version} with Schema 0.8 columns present: {extra_08}"
            )
    table = pa.Table.from_pandas(
        df, schema=labels_arrow_schema(schema_version=schema_version), preserve_index=False
    )
    validate_labels_schema(table.schema, schema_version=schema_version)
    validate_labels_values(table.to_pandas(), schema_version=schema_version)
    pq.write_table(table, Path(path), compression="snappy")


def filter_discriminating_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Return labels with `accuracy_discrimination != 'vacuous-exact-agreement'`.

    For schema 0.4 exports, filters rows marked vacuous-exact-agreement
    (whose RMSE is an exact-agreement artifact, not a genuine performance
    metric). For 0.2/0.3 exports that lack the column, returns the entire
    frame (implicitly all-discriminating).

    Use this before ML training to avoid contaminating the training set with
    vacuous RMSE values.

    Returns:
        DataFrame: Rows with discriminating RMSE (or entire input if column missing).
    """
    if "accuracy_discrimination" not in df.columns:
        # 0.2/0.3 export: no column means all rows are discriminating
        return df.copy()
    return df[df["accuracy_discrimination"] != "vacuous-exact-agreement"].copy()


def is_curvilinear_source(ds: xr.Dataset) -> bool:
    """True if `coarse`'s source grid is curvilinear.

    Ground truth is `lat_src`/`lon_src`'s own dimensionality: 2-D means
    curvilinear (row-major cell *k* is at ``(lat_src.ravel()[k],
    lon_src.ravel()[k])``, NOT an outer product -- see
    :func:`source_cell_latlon`); 1-D means rectilinear.

    A CF `coordinates` attribute is deliberately NOT used as the signal here,
    even though it is exactly what og-io's curvilinear writer declares (og
    PR #511 / og#465) and what the spec names first. Verified empirically
    against this repo's own writer: xarray's CF encoder adds that same
    attribute (in `.encoding`, post round-trip) to *every* non-dimension
    coordinate it writes, curvilinear or not -- `lat_src`/`lon_src` are
    non-dimension coordinates in the rectilinear case too, because their
    names don't match their own dimension names (`y_src`/`x_src`). A plain
    rectilinear pair written by `TierBSweepWriter` and read back already
    carries ``coarse.encoding["coordinates"] == "lat_src lon_src"``, so
    attribute presence cannot distinguish the two shapes in this repo's
    on-disk format; only ndim can. (`_validate_source_coords` below still
    uses an in-memory `coordinates` declaration as a secondary, defense-in-
    depth check -- see its docstring for why that is safe where ndim alone
    is not.)
    """
    return "lat_src" in ds.coords and ds["lat_src"].ndim == 2


def source_cell_latlon(ds: xr.Dataset) -> tuple[np.ndarray, np.ndarray]:
    """Return `coarse`'s per-cell (lat, lon), each shaped like `coarse`.

    Rectilinear source: `lat_src`/`lon_src` are 1-D dimension coordinates
    and the grid is their outer product.

    Curvilinear source: `lat_src`/`lon_src` are 2-D auxiliary coordinates.
    They are returned as-is -- cell *k* in row-major order is at
    ``(lat.ravel()[k], lon.ravel()[k])``. This is deliberately NOT computed
    as an outer product of two 1-D arrays; a curvilinear source grid's
    position is not separable, so reducing it to two 1-D axes first (e.g.
    by taking one row and one column) silently produces a different grid
    than the one exported.

    This is a public helper -- called directly by tests and available to
    any future caller, not just `SweepExportReader` (whose own
    `validate_pair_dataset` call already catches a missing/malformed
    `lat_src`/`lon_src` before a consumer ever reaches this function). So it
    validates both coordinates itself rather than assuming
    `validate_pair_dataset` ran first: raises :class:`ContractError` (never
    `KeyError`) naming whichever of `lat_src`/`lon_src` is missing, and
    raises :class:`ContractError` if the two disagree on dimensionality
    (e.g. `lat_src` 2-D, `lon_src` 1-D) rather than silently returning
    mismatched shapes.
    """
    for name in ("lat_src", "lon_src"):
        if name not in ds.coords:
            raise ContractError(f"missing coordinate '{name}'")
    lat_src = ds["lat_src"]
    lon_src = ds["lon_src"]
    if lat_src.ndim != lon_src.ndim:
        raise ContractError(
            f"'lat_src' is {lat_src.ndim}-D but 'lon_src' is {lon_src.ndim}-D; "
            f"they must have matching dimensionality"
        )
    if lat_src.ndim == 2:
        return lat_src.values, lon_src.values
    if lat_src.ndim == 1:
        lat2d = np.broadcast_to(lat_src.values[:, None], (lat_src.size, lon_src.size))
        lon2d = np.broadcast_to(lon_src.values[None, :], (lat_src.size, lon_src.size))
        return np.array(lat2d), np.array(lon2d)
    raise ContractError(f"'lat_src' has unsupported ndim {lat_src.ndim}, expected 1 or 2")


def _validate_source_coords(ds: xr.Dataset, config_id: str, problems: list[str]) -> None:
    """Validate `lat_src`/`lon_src` against the shape `coarse` declares.

    Appends to `problems` in place (matching the rest of
    :func:`validate_pair_dataset`) rather than raising directly.
    """
    prefix = f"pair '{config_id}':"
    curvilinear = is_curvilinear_source(ds)
    coarse_dims = tuple(ds["coarse"].dims) if "coarse" in ds.data_vars else None

    # Secondary, defense-in-depth check: `is_curvilinear_source` above is
    # ndim-only because `.encoding` is unreliable (see its docstring), but
    # `.attrs` genuinely is empty for anything that has round-tripped
    # through NetCDF -- xarray moves the `coordinates` attribute out of
    # `.attrs` on decode. So a Dataset validated *before* ever being
    # written (e.g. a writer checking its own output in memory, or a
    # hand-built test fixture) that explicitly declares
    # `coarse.attrs["coordinates"]` naming a coordinate which is NOT
    # actually 2-D is a genuinely inconsistent pair store -- declared
    # curvilinear, shaped rectilinear -- and is rejected here by name
    # rather than silently read as rectilinear.
    if not curvilinear and "coarse" in ds.data_vars:
        declared = str(ds["coarse"].attrs.get("coordinates", "")).split()
        for coord in declared:
            if coord in SOURCE_COORD_NAMES and coord in ds.coords and ds[coord].ndim != 2:
                problems.append(
                    f"{prefix} 'coarse' declares an in-memory `coordinates` attribute "
                    f"naming '{coord}' (curvilinear source) but '{coord}' is "
                    f"{ds[coord].ndim}-D with dims {tuple(ds[coord].dims)}; a curvilinear "
                    f"source coordinate must be 2-D"
                )

    for coord in SOURCE_COORD_NAMES:
        if coord not in ds.coords:
            problems.append(f"{prefix} missing coordinate '{coord}'")
            continue
        dims = tuple(ds[coord].dims)
        ndim = ds[coord].ndim
        if curvilinear:
            # `curvilinear` is decided from `lat_src`'s own ndim (see
            # is_curvilinear_source); this still checks `lon_src`
            # independently, since a writer bug could leave one 2-D and
            # the other 1-D -- a mismatched pair, not a consistent grid.
            if ndim != 2:
                problems.append(
                    f"{prefix} source grid is curvilinear ('lat_src' is 2-D) but "
                    f"coordinate '{coord}' is {ndim}-D with dims {dims}; expected 2-D "
                    f"dims {coarse_dims} to match"
                )
            elif coarse_dims is not None and dims != coarse_dims:
                problems.append(
                    f"{prefix} curvilinear coordinate '{coord}' has dims {dims}, expected "
                    f"{coarse_dims} (coarse's own dims -- row-major cell k is "
                    f"({coord}.ravel()[k]), not an outer product)"
                )
        else:
            expected_dim = ("y_src",) if coord == "lat_src" else ("x_src",)
            if ndim != 1:
                problems.append(
                    f"{prefix} coordinate '{coord}' is {ndim}-D with dims {dims}, expected "
                    f"1-D dims {expected_dim} ('coarse' has no `coordinates` attribute, so a "
                    f"rectilinear source grid -- 1-D dimension coordinates -- is expected)"
                )
            elif dims != expected_dim:
                problems.append(
                    f"{prefix} coordinate '{coord}' has dims {dims}, expected {expected_dim}"
                )


def _validate_bounds(
    ds: xr.Dataset, name: str, dims: tuple[str, str], prefix: str, problems: list[str]
) -> np.ndarray | None:
    if name not in ds.variables:
        problems.append(
            f"{prefix} missing CF bounds variable '{name}', required when the grids do not nest"
        )
        return None
    var = ds[name]
    if tuple(var.dims) != dims:
        problems.append(f"{prefix} variable '{name}' has dims {tuple(var.dims)}, expected {dims}")
        return None
    if var.sizes["bounds"] != 2:
        problems.append(f"{prefix} variable '{name}' must hold two bounds per cell")
        return None
    coord = name.removesuffix("_bounds")
    if var.dtype.kind not in "fiu" or ds[coord].dtype.kind not in "fiu":
        problems.append(f"{prefix} variable '{name}' and coordinate '{coord}' must be numeric")
        return None
    values = np.asarray(var.values, dtype=np.float64)
    centres = np.asarray(ds[coord].values, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        problems.append(f"{prefix} variable '{name}' has non-finite bounds")
    elif not (
        np.all(values[:, 0] < values[:, 1]) and np.array_equal(values[1:, 0], values[:-1, 1])
    ):
        problems.append(f"{prefix} variable '{name}' must be increasing and contiguous")
    elif not np.all((values[:, 0] <= centres) & (centres <= values[:, 1])):
        problems.append(f"{prefix} coordinate '{coord}' has centres outside '{name}'")
    else:
        return np.append(values[:, 0], values[-1, 1])
    return None


def _validate_unnested_grids(ds: xr.Dataset, config_id: str, problems: list[str]) -> bool:
    prefix = f"pair '{config_id}':"
    before = len(problems)
    ny, nx = ds["fine_truth"].shape
    nys, nxs = ds["coarse"].shape
    if nys == 0 or nxs == 0:
        problems.append(f"{prefix} coarse grid {(nys, nxs)} is empty")
        return False
    if not (nys < ny and nxs < nx):
        problems.append(
            f"{prefix} coarse grid {(nys, nxs)} is not coarser than fine grid {(ny, nx)} "
            f"on both axes"
        )
    elif ny * nxs != nx * nys:
        problems.append(
            f"{prefix} fine grid {(ny, nx)} over coarse grid {(nys, nxs)} has a different "
            f"ratio on each axis"
        )
    if is_curvilinear_source(ds):
        problems.append(f"{prefix} a curvilinear source grid must nest in the fine grid")
        return False
    edges = {
        name: _validate_bounds(ds, name, dims, prefix, problems)
        for name, dims in PAIR_BOUNDS.items()
    }
    if len(problems) == before:
        for axis in ("lat", "lon"):
            fine = edges[f"{axis}_bounds"][[0, -1]]
            coarse = edges[f"{axis}_src_bounds"][[0, -1]]
            if not np.allclose(fine, coarse, rtol=0.0, atol=1e-9):
                problems.append(
                    f"{prefix} {axis} outer edges differ between the coarse grid "
                    f"{coarse.tolist()} and the fine grid {fine.tolist()}"
                )
    return len(problems) == before


def _validate_block_labels(
    ds: xr.Dataset, config_id: str, coarser: bool, problems: list[str]
) -> None:
    prefix = f"pair '{config_id}':"
    blocks = [str(name) for name in ds.data_vars if str(name).startswith(BLOCK_DEFECT_PREFIX)]
    areas = [str(name) for name in ds.data_vars if str(name).startswith(BLOCK_VALID_AREA_PREFIX)]
    if coarser and not blocks:
        problems.append(
            f"{prefix} a coarser source needs at least one '{BLOCK_DEFECT_PREFIX}<method>' variable"
        )
    if (blocks or areas) and not coarser:
        problems.append(
            f"{prefix} block variables {blocks + areas} belong to a coarser source; these grids "
            f"have the same shape"
        )
    well_formed: set[str] = set()
    for name in blocks + areas:
        if name in (BLOCK_DEFECT_PREFIX, BLOCK_VALID_AREA_PREFIX):
            problems.append(f"{prefix} variable '{name}' names no method")
        elif tuple(ds[name].dims) != ("y_src", "x_src"):
            problems.append(
                f"{prefix} variable '{name}' has dims {tuple(ds[name].dims)}, "
                f"expected ('y_src', 'x_src')"
            )
        elif ds[name].dtype.kind != "f":
            problems.append(f"{prefix} variable '{name}' must be float, got {ds[name].dtype}")
        elif name in blocks and np.isinf(ds[name].values).any():
            problems.append(f"{prefix} variable '{name}' must not hold infinities")
        elif name in areas and not np.isfinite(ds[name].values).all():
            problems.append(f"{prefix} variable '{name}' must be finite")
        elif name in areas and (ds[name].values < 0.0).any():
            problems.append(f"{prefix} variable '{name}' must not be negative")
        else:
            well_formed.add(name)
    # Every block label travels with the weight its cells carried in the scalar, and a
    # finite defect with no weight would be a value the scalar never saw.
    for name in blocks:
        method = name.removeprefix(BLOCK_DEFECT_PREFIX)
        partner = f"{BLOCK_VALID_AREA_PREFIX}{method}"
        if method and partner not in areas:
            problems.append(f"{prefix} block label '{name}' has no '{partner}'")
        elif name in well_formed and partner in well_formed:
            unweighted = np.isfinite(ds[name].values) & (ds[partner].values == 0.0)
            if unweighted.any():
                problems.append(
                    f"{prefix} block label '{name}' is finite where its valid area is zero"
                )
    for name in areas:
        method = name.removeprefix(BLOCK_VALID_AREA_PREFIX)
        partner = f"{BLOCK_DEFECT_PREFIX}{method}"
        if method and partner not in blocks:
            problems.append(f"{prefix} valid area '{name}' has no '{partner}'")


def _validate_schema_08_grids(ds: xr.Dataset, config_id: str, problems: list[str]) -> None:
    """Validate Schema 0.8 pair grid shapes (refinement, coarsening, shifted, projected)."""
    prefix = f"pair '{config_id}':"
    ny, nx = ds["fine_truth"].shape
    nys, nxs = ds["coarse"].shape
    if ny == 0 or nx == 0:
        problems.append(f"{prefix} fine grid {(ny, nx)} is empty")
        return
    if nys == 0 or nxs == 0:
        problems.append(f"{prefix} coarse grid {(nys, nxs)} is empty")
        return

    same_shape = (nys, nxs) == (ny, nx)
    nests_refine = ny % nys == 0 and nx % nxs == 0 and ny // nys == nx // nxs and nys < ny
    nests_coarsen = nys % ny == 0 and nxs % nx == 0 and nys // ny == nxs // nx and nys > ny
    src_coarser = nys < ny and nxs < nx
    src_finer = nys > ny and nxs > nx

    src_crs = ds.attrs.get("src_crs")
    dst_crs = ds.attrs.get("dst_crs")
    cross_crs = src_crs is not None and dst_crs is not None and str(src_crs) != str(dst_crs)
    curvilinear = is_curvilinear_source(ds) or ds["lat"].ndim == 2 or ds["lon"].ndim == 2

    if same_shape:
        _validate_block_labels(ds, config_id, False, problems)
        return

    if nests_coarsen:
        _validate_block_labels(ds, config_id, False, problems)
        return

    if src_finer:
        if not (curvilinear or cross_crs):
            before = len(problems)
            edges = {
                name: _validate_bounds(ds, name, dims, prefix, problems)
                for name, dims in PAIR_BOUNDS.items()
            }
            if len(problems) == before:
                for axis in ("lat", "lon"):
                    fine_e = edges[f"{axis}_bounds"][[0, -1]]
                    coarse_e = edges[f"{axis}_src_bounds"][[0, -1]]
                    if not np.allclose(fine_e, coarse_e, rtol=0.0, atol=1e-9):
                        problems.append(
                            f"{prefix} {axis} outer edges differ between the source grid "
                            f"{coarse_e.tolist()} and the target grid {fine_e.tolist()}"
                        )
        _validate_block_labels(ds, config_id, False, problems)
        return

    if src_coarser:
        shape_ok = nests_refine
        if not shape_ok:
            if curvilinear or cross_crs:
                shape_ok = True
            else:
                shape_ok = _validate_unnested_grids(ds, config_id, problems)
        if shape_ok:
            has_block_vars = any(
                str(name).startswith((BLOCK_DEFECT_PREFIX, BLOCK_VALID_AREA_PREFIX))
                for name in ds.data_vars
            )
            require_blocks = not cross_crs and not curvilinear
            if require_blocks or has_block_vars:
                _validate_block_labels(ds, config_id, True, problems)
        return

    # Mixed axis directions (e.g., finer on one axis and coarser on the other).
    if not (curvilinear or cross_crs):
        for name, dims in PAIR_BOUNDS.items():
            _validate_bounds(ds, name, dims, prefix, problems)
    _validate_block_labels(ds, config_id, False, problems)


def validate_pair_dataset(ds: xr.Dataset, config_id: str, *, schema_version: str) -> None:
    """Validate one pair store's structure. Raises ContractError."""
    _require_supported_version(schema_version)
    problems: list[str] = []
    prefix = f"pair '{config_id}':"
    is_08 = schema_version == "0.8"

    for var, dims in PAIR_VARS.items():
        if var not in ds.data_vars:
            problems.append(f"{prefix} missing variable '{var}'")
        elif tuple(ds[var].dims) != dims:
            problems.append(
                f"{prefix} variable '{var}' has dims {tuple(ds[var].dims)}, expected {dims}"
            )
    for coord, dims in PAIR_COORDS.items():
        if coord not in ds.coords:
            problems.append(f"{prefix} missing coordinate '{coord}'")
        else:
            actual_dims = tuple(ds[coord].dims)
            if is_08 and actual_dims == ("y", "x"):
                continue
            if actual_dims != dims:
                problems.append(
                    f"{prefix} coordinate '{coord}' has dims {actual_dims}, expected {dims}"
                )
    if "coarse" in ds.data_vars:
        _validate_source_coords(ds, config_id, problems)

    if "mask" in ds.data_vars and ds["mask"].dtype != np.bool_:
        problems.append(f"{prefix} 'mask' must be boolean, got {ds['mask'].dtype}")

    for attr in PAIR_REQUIRED_ATTRS:
        if attr not in ds.attrs:
            problems.append(f"{prefix} missing dataset attr '{attr}'")

    if is_08:
        if "crs" in ds.attrs:
            try:
                validate_crs(ds.attrs["crs"])
            except ContractError as exc:
                problems.append(f"{prefix} attr crs {exc.problems[0]}")
        for crs_attr in ("src_crs", "dst_crs"):
            if crs_attr in ds.attrs:
                try:
                    validate_crs(ds.attrs[crs_attr])
                except ContractError as exc:
                    problems.append(f"{prefix} attr {crs_attr} {exc.problems[0]}")
        if "semantics" in ds.attrs and ds.attrs["semantics"] not in QUANTITY_CLASSES:
            problems.append(
                f"{prefix} attr semantics {ds.attrs['semantics']!r} invalid for schema 0.8; "
                f"allowed: {list(QUANTITY_CLASSES)}"
            )
    else:
        if ds.attrs.get("crs") is not None and ds.attrs.get("crs") != "EPSG:4326":
            problems.append(
                f"{prefix} attr crs must be 'EPSG:4326', got {ds.attrs.get('crs')!r}"
            )
        if "semantics" in ds.attrs and ds.attrs["semantics"] not in SEMANTICS_VALUES:
            problems.append(f"{prefix} attr semantics {ds.attrs['semantics']!r} invalid")

    if not problems and {"coarse", "fine_truth"} <= set(ds.data_vars):
        ny, nx = ds["fine_truth"].shape
        nys, nxs = ds["coarse"].shape
        nests = nys > 0 and nxs > 0 and ny % nys == 0 and nx % nxs == 0 and ny // nys == nx // nxs
        if schema_version in _NESTED_ONLY_VERSIONS:
            if not nests:
                problems.append(
                    f"{prefix} fine grid {(ny, nx)} is not an integer refinement of "
                    f"coarse grid {(nys, nxs)}"
                )
        elif is_08:
            _validate_schema_08_grids(ds, config_id, problems)
        elif ny == 0 or nx == 0:
            problems.append(f"{prefix} fine grid {(ny, nx)} is empty")
        else:
            shape_ok = nests or _validate_unnested_grids(ds, config_id, problems)
            if shape_ok:
                _validate_block_labels(ds, config_id, (nys, nxs) != (ny, nx), problems)

    if problems:
        raise ContractError(problems)


class SweepExportReader:
    """Validating reader for a sweep export directory (legacy and Schema 0.8 sharded)."""

    def __init__(self, root: str | Path, *, require_pairs: bool = True):
        """Validate and open a sweep export.

        ``require_pairs`` (default ``True``) keeps the reader fail-closed on a
        missing ``pairs/`` directory or any missing pair entry. Pass
        ``require_pairs=False`` only for a deliberately labels-only copy of an
        export, such as the course-safe sample under ``data/course_sample/``.
        """
        self.root = Path(root)
        self.require_pairs = bool(require_pairs)
        if not self.root.is_dir():
            raise ContractError(f"sweep export root {self.root} is not a directory")

        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            raise ContractError("missing manifest.json")
        try:
            raw = json.loads(manifest_path.read_text())
        except json.JSONDecodeError as exc:
            raise ContractError(f"manifest.json is not valid JSON: {exc}") from exc
        try:
            self.manifest = SweepManifest.model_validate(raw)
        except Exception as exc:
            raise ContractError(f"manifest.json failed validation: {exc}") from exc

        sharded_formats = {"sharded-parquet-nc", "sharded-parquet-zarr"}
        self._sharded = (
            self.manifest.storage_format in sharded_formats
            or (
                self.manifest.schema_version == "0.8"
                and (self.root / "labels").is_dir()
                and not (self.root / "labels.arrow").is_file()
            )
        )
        if self._sharded and self.manifest.schema_version != "0.8":
            raise ContractError(
                f"sharded storage_format is only supported in schema 0.8, "
                f"got schema {self.manifest.schema_version!r}"
            )

        self._pair_index: dict[str, dict[str, str]] | None = None
        if self._sharded:
            labels_dir = self.root / "labels"
            shard_files = sorted(labels_dir.glob("*.parquet")) if labels_dir.is_dir() else []
            self.labels = read_labels_parquet(
                labels_dir, schema_version=self.manifest.schema_version
            )
        else:
            shard_files = []
            self.labels = read_labels(
                self.root / "labels.arrow", schema_version=self.manifest.schema_version
            )

        problems: list[str] = []
        if self._sharded and self.manifest.n_label_shards is not None:
            if len(shard_files) != self.manifest.n_label_shards:
                problems.append(
                    f"labels/ has {len(shard_files)} parquet shard(s), "
                    f"manifest says {self.manifest.n_label_shards}"
                )

        sweep_ids = set(self.labels["sweep_id"])
        if sweep_ids != {self.manifest.sweep_id}:
            problems.append(
                f"labels sweep_id values {sorted(sweep_ids)} do not match "
                f"manifest sweep_id {self.manifest.sweep_id!r}"
            )
        if len(self.labels) != self.manifest.n_label_rows:
            problems.append(
                f"labels has {len(self.labels)} rows, manifest says {self.manifest.n_label_rows}"
            )
        if self.labels["config_id"].nunique() != self.manifest.n_configs:
            problems.append(
                f"labels has {self.labels['config_id'].nunique()} configs, "
                f"manifest says {self.manifest.n_configs}"
            )
        if self.labels["method"].nunique() != self.manifest.n_methods:
            problems.append(
                f"labels has {self.labels['method'].nunique()} methods, "
                f"manifest says {self.manifest.n_methods}"
            )

        pairs_dir = self.root / "pairs"
        if self.require_pairs:
            if not pairs_dir.is_dir():
                problems.append("missing pairs/ directory")
            elif self._sharded:
                index_path = pairs_dir / "index.json"
                if not index_path.is_file():
                    problems.append("missing pairs/index.json for sharded export")
                else:
                    try:
                        parsed_index = json.loads(index_path.read_text())
                    except json.JSONDecodeError as exc:
                        problems.append(f"pairs/index.json is not valid JSON: {exc}")
                        parsed_index = None
                    if not isinstance(parsed_index, dict):
                        if parsed_index is not None:
                            problems.append("pairs/index.json must be a JSON object")
                    else:
                        self._pair_index = parsed_index
                        referenced_shards: set[str] = set()
                        for config_id in self.config_ids():
                            entry = parsed_index.get(config_id)
                            if not isinstance(entry, dict) or "shard" not in entry:
                                problems.append(
                                    f"pairs/index.json missing shard mapping for '{config_id}'"
                                )
                                continue
                            shard_name = str(entry["shard"])
                            referenced_shards.add(shard_name)
                            if not (pairs_dir / shard_name).exists():
                                problems.append(f"missing pair shard pairs/{shard_name}")
                        if (
                            self.manifest.n_pair_shards is not None
                            and len(referenced_shards) != self.manifest.n_pair_shards
                        ):
                            problems.append(
                                f"pairs/ references {len(referenced_shards)} shard(s), "
                                f"manifest says {self.manifest.n_pair_shards}"
                            )
            else:
                for config_id in self.config_ids():
                    if not (pairs_dir / f"{config_id}.nc").is_file():
                        problems.append(f"missing pair store pairs/{config_id}.nc")

        if problems:
            raise ContractError(problems)

    def config_ids(self) -> list[str]:
        return sorted(self.labels["config_id"].unique())

    def _open_pair_dataset(self, config_id: str) -> xr.Dataset:
        if self._sharded:
            if self._pair_index is None:
                index_path = self.root / "pairs" / "index.json"
                if not index_path.is_file():
                    raise ContractError("missing pairs/index.json for sharded export")
                self._pair_index = json.loads(index_path.read_text())
            entry = self._pair_index.get(config_id)
            if not isinstance(entry, dict) or "shard" not in entry:
                raise ContractError(f"missing pair shard entry for '{config_id}'")
            shard_path = self.root / "pairs" / str(entry["shard"])
            if not shard_path.exists():
                raise ContractError(f"missing pair shard pairs/{entry['shard']}")
            group = str(entry.get("group", config_id))
            fmt = str(entry.get("format", "h5netcdf"))
            if fmt == "zarr":
                with xr.open_dataset(shard_path, engine="zarr", group=group) as handle:
                    return handle.load()
            with xr.open_dataset(shard_path, engine="h5netcdf", group=group) as handle:
                return handle.load()

        path = self.root / "pairs" / f"{config_id}.nc"
        if not path.is_file():
            raise ContractError(f"missing pair store pairs/{config_id}.nc")
        with xr.open_dataset(path, engine="h5netcdf") as handle:
            return handle.load()

    def load_pair(self, config_id: str) -> xr.Dataset:
        ds = self._open_pair_dataset(config_id)
        validate_pair_dataset(ds, config_id, schema_version=self.manifest.schema_version)
        nys, nxs = ds["coarse"].shape
        ny, nx = ds["fine_truth"].shape
        check_blocks = False
        if self.manifest.schema_version == "0.8":
            has_blocks = any(
                str(name).startswith(BLOCK_DEFECT_PREFIX) for name in ds.data_vars
            )
            check_blocks = has_blocks or (nys < ny and nxs < nx and not is_curvilinear_source(ds))
            src_crs = ds.attrs.get("src_crs")
            dst_crs = ds.attrs.get("dst_crs")
            if src_crs is not None and dst_crs is not None and str(src_crs) != str(dst_crs):
                check_blocks = has_blocks
        elif self.manifest.schema_version not in _NESTED_ONLY_VERSIONS:
            check_blocks = (nys, nxs) != (ny, nx)

        if check_blocks:
            labelled = set(self.labels_for_config(config_id)["method"])
            stored = {
                str(name).removeprefix(BLOCK_DEFECT_PREFIX)
                for name in ds.data_vars
                if str(name).startswith(BLOCK_DEFECT_PREFIX)
            }
            if labelled != stored:
                raise ContractError(
                    f"pair '{config_id}' block labels do not match the labelled methods: "
                    f"missing {sorted(labelled - stored)}, extra {sorted(stored - labelled)}"
                )
        return ds

    def iter_pairs(self) -> Iterator[tuple[str, xr.Dataset]]:
        for config_id in self.config_ids():
            yield config_id, self.load_pair(config_id)

    def labels_for_config(self, config_id: str) -> pd.DataFrame:
        return self.labels[self.labels["config_id"] == config_id]
