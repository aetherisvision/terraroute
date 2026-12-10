"""Sweep-export data contract, schema versions 0.2 through 0.7.

A sweep export is a directory::

    <root>/
        manifest.json
        labels.arrow            # Arrow IPC file (Feather v2)
        pairs/<config_id>.nc    # NetCDF-CF via h5netcdf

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
import xarray as xr
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
)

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
SchemaVersion = Literal["0.2", "0.3", "0.4", "0.5", "0.6", "0.7"]
SUPPORTED_SCHEMA_VERSIONS = get_args(SchemaVersion)

SEMANTICS_VALUES = ("intensive", "extensive", "categorical")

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

    @model_serializer(mode="wrap")
    def _omit_an_absent_stamp(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        # A development manifest keeps the shape it had before the stamp existed,
        # whichever writer dumps it.
        dumped = handler(self)
        if dumped.get("confirmatory") is None:
            dumped.pop("confirmatory", None)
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


def labels_arrow_schema(schema_version: str = "0.4") -> pa.Schema:
    """Canonical Arrow schema for labels.arrow.

    schema_version: Must be one of SUPPORTED_SCHEMA_VERSIONS. Determines which
    columns are included: 0.2/0.3 exclude accuracy_discrimination; 0.4+ include it.
    """
    _require_supported_version(schema_version)
    if schema_version in ("0.2", "0.3"):
        cols = {k: v for k, v in LABEL_COLUMNS.items() if k != "accuracy_discrimination"}
    else:  # 0.4+
        cols = LABEL_COLUMNS
    return pa.schema([(name, _ARROW_CANONICAL[kind]) for name, kind in cols.items()])


def validate_labels_schema(schema: pa.Schema, schema_version: str = "0.4") -> None:
    """Validate the Arrow schema (names + types). Raises ContractError.

    schema_version determines column requirements: 0.2/0.3 exports have 34
    columns and must not have accuracy_discrimination; 0.4+ exports must have
    all 35 columns including accuracy_discrimination.
    """
    _require_supported_version(schema_version)
    problems: list[str] = []
    present = set(schema.names)

    # Build expected column set based on version
    if schema_version in ("0.2", "0.3"):
        # 0.2/0.3: must have exactly the first 34 columns, not accuracy_discrimination
        expected = set(LABEL_COLUMNS) - {"accuracy_discrimination"}
        if "accuracy_discrimination" in present:
            problems.append(
                f"schema version {schema_version} must not have "
                f"'accuracy_discrimination' column (0.4+ only)"
            )
    else:  # 0.4+
        # 0.4: must have all 35 columns including accuracy_discrimination
        expected = set(LABEL_COLUMNS)

    for col in sorted(expected - present):
        problems.append(f"missing column '{col}'")
    for col in sorted((present - expected) - {"accuracy_discrimination"}):
        problems.append(f"unexpected extra column '{col}'")

    for name, kind in LABEL_COLUMNS.items():
        if name not in present:
            continue
        arrow_type = schema.field(name).type
        if not _ARROW_PREDICATES[kind](arrow_type):
            problems.append(f"column '{name}' must be {kind}-typed, got Arrow type {arrow_type}")
    if problems:
        raise ContractError(problems)


def validate_labels_values(df: pd.DataFrame, schema_version: str = "0.4") -> None:
    """Value-level validation of a schema-valid labels frame. Raises ContractError.

    schema_version determines allowed reference_provenance values: 0.2/0.3
    only allow the first two ("analytic-exact", "numeric-highres"); 0.4
    allows four; 0.5+ additionally allows "product-self-reference".
    """
    _require_supported_version(schema_version)
    problems: list[str] = []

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

    if problems:
        raise ContractError(problems)


def read_labels(path: str | Path, schema_version: str | None = None) -> pd.DataFrame:
    """Read + fully validate labels.arrow (Arrow IPC file / Feather v2).

    schema_version: If None (default), auto-detects from the Arrow schema:
    "0.6" if accuracy_discrimination column is present (0.4, 0.5 and 0.6 are
    structurally identical at the labels level, so auto-detect picks the
    newest matching, value-permissive version -- the same convention that
    labels every pre-0.4 file "0.3"), else validates under
    pre-0.4 rules (0.2 and 0.3 are indistinguishable at the labels level —
    identical schemas and allowed values). When passed explicitly, must be one
    of SUPPORTED_SCHEMA_VERSIONS and enforces strict validation (a 0.4 file
    read with explicit "0.2"/"0.3" fails, and vice versa).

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

    # Auto-detect schema_version if not explicitly provided
    if schema_version is None:
        schema_version = "0.6" if "accuracy_discrimination" in table.schema.names else "0.3"
    else:
        _require_supported_version(schema_version)

    validate_labels_schema(table.schema, schema_version=schema_version)
    df = table.to_pandas()
    validate_labels_values(df, schema_version=schema_version)
    return df


def write_labels(df: pd.DataFrame, path: str | Path, schema_version: str | None = None) -> None:
    """Write a labels frame as an Arrow IPC file with the canonical schema.

    schema_version: If None, inferred from the dataframe: if accuracy_discrimination
    is present, uses 0.6 (structurally identical to 0.4 and 0.5, value-permissive);
    otherwise uses 0.3. Must be one of SUPPORTED_SCHEMA_VERSIONS
    if specified explicitly. Determines which columns are written (0.2/0.3 exclude
    accuracy_discrimination; 0.4+ include it).
    """
    if schema_version is None:
        schema_version = "0.6" if "accuracy_discrimination" in df.columns else "0.3"

    _require_supported_version(schema_version)

    # Ensure accuracy_discrimination state matches schema_version
    has_accuracy_col = "accuracy_discrimination" in df.columns
    if schema_version in ("0.2", "0.3"):
        # 0.2/0.3: must not have accuracy_discrimination. If present and explicit,
        # it's a caller bug (silent drop would hide it). None-inferred path is safe
        # (we inferred "0.3" because the column was absent).
        if has_accuracy_col:
            raise ContractError(
                f"cannot write schema {schema_version} with accuracy_discrimination column "
                f"present; either drop the column or write schema 0.4. "
                f"(The None-inferred inference path is safe — accuracy_discrimination absence "
                f"would have inferred 0.3.)"
            )
        df_to_write = df
    else:  # 0.4+
        df_to_write = df

    table = pa.Table.from_pandas(
        df_to_write, schema=labels_arrow_schema(schema_version=schema_version), preserve_index=False
    )
    with pa.OSFile(str(path), "wb") as sink:
        with pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)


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


def validate_pair_dataset(ds: xr.Dataset, config_id: str, *, schema_version: str) -> None:
    """Validate one pair store's structure. Raises ContractError."""
    _require_supported_version(schema_version)
    problems: list[str] = []
    prefix = f"pair '{config_id}':"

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
        elif tuple(ds[coord].dims) != dims:
            problems.append(
                f"{prefix} coordinate '{coord}' has dims {tuple(ds[coord].dims)}, expected {dims}"
            )
    if "coarse" in ds.data_vars:
        _validate_source_coords(ds, config_id, problems)

    if "mask" in ds.data_vars and ds["mask"].dtype != np.bool_:
        problems.append(f"{prefix} 'mask' must be boolean, got {ds['mask'].dtype}")

    for attr in PAIR_REQUIRED_ATTRS:
        if attr not in ds.attrs:
            problems.append(f"{prefix} missing dataset attr '{attr}'")
    if ds.attrs.get("crs") is not None and ds.attrs.get("crs") != "EPSG:4326":
        problems.append(f"{prefix} attr crs must be 'EPSG:4326', got {ds.attrs.get('crs')!r}")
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
        elif ny == 0 or nx == 0:
            problems.append(f"{prefix} fine grid {(ny, nx)} is empty")
        else:
            shape_ok = nests or _validate_unnested_grids(ds, config_id, problems)
            if shape_ok:
                _validate_block_labels(ds, config_id, (nys, nxs) != (ny, nx), problems)

    if problems:
        raise ContractError(problems)


class SweepExportReader:
    """Validating reader for a sweep export directory."""

    def __init__(self, root: str | Path, *, require_pairs: bool = True):
        """Validate and open a sweep export.

        ``require_pairs`` (default ``True``) keeps the reader fail-closed on a
        missing ``pairs/`` directory or any missing ``pairs/<config_id>.nc``,
        which is the contract every producer (omni-gridder's exporter,
        ``TierBSweepWriter``) is held to. Pass ``require_pairs=False`` only
        for a deliberately labels-only copy of an export, such as the
        course-safe sample under ``data/course_sample/``, where the pair
        store is omitted for size: manifest and labels are still validated
        exactly as before, and ``load_pair``/``iter_pairs`` will raise on
        use. This is an explicit opt-in at the call site, never a fallback.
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

        self.labels = read_labels(
            self.root / "labels.arrow", schema_version=self.manifest.schema_version
        )

        problems: list[str] = []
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
            else:
                for config_id in self.config_ids():
                    if not (pairs_dir / f"{config_id}.nc").is_file():
                        problems.append(f"missing pair store pairs/{config_id}.nc")

        if problems:
            raise ContractError(problems)

    def config_ids(self) -> list[str]:
        return sorted(self.labels["config_id"].unique())

    def load_pair(self, config_id: str) -> xr.Dataset:
        path = self.root / "pairs" / f"{config_id}.nc"
        if not path.is_file():
            raise ContractError(f"missing pair store pairs/{config_id}.nc")
        with xr.open_dataset(path, engine="h5netcdf") as handle:
            ds = handle.load()
        validate_pair_dataset(ds, config_id, schema_version=self.manifest.schema_version)
        if (
            self.manifest.schema_version not in _NESTED_ONLY_VERSIONS
            and ds["coarse"].shape != ds["fine_truth"].shape
        ):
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
