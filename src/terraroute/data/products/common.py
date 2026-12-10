"""Shared machinery for Tier B real-product sweep exports.

Tier B deliberately measures *transformations*, not retrieval accuracy.  The
stored product is therefore the source of both the candidate remap and the
independently implemented reference.  Keeping those paths separate is
important: calling the conservative candidate to manufacture its own truth
would turn the most important verification assertion into a tautology.

The factor-one shifted geometry needs an explicit finite-window boundary
rule.  An infinite grid can be translated by half a cell everywhere, but an
``N``-cell translated window cannot remain both fully source-covered and
``N`` cells wide.  :func:`shifted_edges` consequently anchors the two outside
edges and half-shifts every interior edge toward its right-hand neighbour.
This is the fully covered closure accepted by the required candidate
operators.  Pair files store explicit CF bounds so the boundary convention
is never inferred from cell centres.

Exported ``mask_fraction``/``gradient_p50``/``gradient_p95``/
``variogram_range_km``/``zero_fraction``/``value_discreteness`` label
columns are computed from ``coarse`` at ``source_resolution`` -- the field a
user actually holds before running any candidate -- never from
``reference`` (the truth used only afterward to score predictions).  For
shifted geometry ``coarse`` already *is* the native product field, so this
is a distinction without a difference.  For reconstruction and unnested
geometry ``coarse`` is the coarsened source and ``reference`` is the native
fine field it was averaged from: those two differ materially whenever the
fine field has sub-block structure, and computing "pre-execution" features
from the fine truth would leak the answer's own texture into a feature that
is supposed to describe only what was known before any method ran.  A
consequence: ``variogram_range_km`` on a small coarse field (e.g. a 5x5
IMERG reconstruction source) clamps to ``shape[1] // 2`` autocorrelation
lags and is only a lower bound on the true correlation length, not a
measurement of it -- see :func:`data.grid_ops.correlation_range_km`.

Rubric element: Data Cleaning.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform as _platform
import re
import shutil
import sys
import tempfile
import tracemalloc
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from terraroute.data.contract import (
    BLOCK_DEFECT_PREFIX,
    BLOCK_VALID_AREA_PREFIX,
    LABEL_COLUMNS,
    Provenance,
    SweepManifest,
    validate_pair_dataset,
    write_labels,
)
from terraroute.data.grid_ops import block_average, correlation_range_km
from terraroute.eval import metrics
from terraroute.manufactured import (
    RectilinearGrid,
    bilinear_regrid,
    conservative_regrid,
    nearest_regrid,
)

Geometry = Literal["shifted", "reconstruction", "unnested"]
Method = Literal["nearest", "bilinear", "conservative"]

_SCHEMA_VERSION = "0.6"
_METHODS: tuple[Method, ...] = ("nearest", "bilinear", "conservative")
_OPERATORS = {
    "nearest": nearest_regrid,
    "bilinear": bilinear_regrid,
    "conservative": conservative_regrid,
}
_GRID_KINDS: dict[Geometry, tuple[str, str]] = {
    "shifted": ("rectilinear-product-native", "rectilinear-shifted"),
    "reconstruction": ("rectilinear-block-average", "rectilinear-product-native"),
    "unnested": ("rectilinear-overlap-average", "rectilinear-product-native"),
}
_COARSENING_NOTES: dict[Geometry, str] = {
    "reconstruction": (
        " Reconstruction rows combine declared block-aggregation information loss "
        "with method error and must be reported separately from shifted rows."
    ),
    "unnested": (
        " Unnested rows combine declared overlap-aggregation information loss "
        "with method error and must be reported separately from shifted rows."
    ),
}
_TINY = np.finfo(np.float64).tiny
_SAFE_ID = re.compile(r"[^a-z0-9-]+")


class SpatialWindow(BaseModel):
    """A named, non-wrapping latitude/longitude crop.

    Registered windows are config-like data, so validation happens at their
    boundary instead of allowing an empty crop to fail much later in metric
    code.  Dateline-crossing windows are intentionally not guessed here;
    callers must represent them as two registered windows.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    region: str = Field(min_length=1)
    lat_min: float = Field(ge=-90.0, le=90.0)
    lat_max: float = Field(ge=-90.0, le=90.0)
    lon_min: float = Field(ge=-180.0, le=360.0)
    lon_max: float = Field(ge=-180.0, le=360.0)

    @model_validator(mode="after")
    def _ordered_bounds(self) -> SpatialWindow:
        if self.lat_min >= self.lat_max:
            raise ValueError("lat_min must be smaller than lat_max")
        if self.lon_min >= self.lon_max:
            raise ValueError("lon_min must be smaller than lon_max")
        return self


class TierBEvent(BaseModel):
    """One product/window/time/geometry configuration to export.

    ``fetch_identity`` is the immutable remote identity (normally the exact
    HTTPS URL), never an authorization token or cache path.  It is the sole
    input to the manifest provenance digest.

    Three geometries share one native field.  ``shifted`` keeps the native
    resolution and translates the target by half a cell.  ``reconstruction``
    block-averages ``factor`` x ``factor`` native cells into a nested source,
    on which nearest and first-order conservative are one operator.
    ``unnested`` lays ``coarse_cells`` coarse cells over every ``factor``
    native cells and averages by exact overlap, so the two operators differ
    and conservative no longer keeps each coarse total.
    """

    # Events are validated once and then used to derive both scientific arrays
    # and holdout/provenance metadata.  Freezing the envelope prevents a caller
    # from replacing (for example) its normalized timestamp after validation and
    # silently bypassing those coupled invariants.  The contained DataArray is
    # intentionally not deep-copied: xarray payload ownership remains with the
    # caller, while the event's identity-bearing fields cannot be reassigned.
    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        extra="forbid",
        frozen=True,
    )

    product: str = Field(min_length=1)
    region: str = Field(min_length=1)
    timestamp: datetime
    geometry: Geometry
    field: xr.DataArray
    units: str = Field(min_length=1)
    variable: str = Field(min_length=1)
    # Both products in the Tier B design are precipitation accumulations.
    # Keeping this as a literal prevents a caller from producing a perfectly
    # contract-valid export with scientifically false conservation semantics.
    semantics: Literal["extensive"] = "extensive"
    fetch_identity: str = Field(min_length=1)
    factor: int = Field(default=1, ge=1)
    coarse_cells: int = Field(
        default=1,
        ge=1,
        description=(
            "coarse cells laid evenly over each run of `factor` native cells "
            "(unnested geometry only)"
        ),
    )

    @field_validator("field")
    @classmethod
    def _field_is_two_dimensional(cls, value: xr.DataArray) -> xr.DataArray:
        if value.ndim != 2:
            raise ValueError(f"field must be two-dimensional, got dims {value.dims}")
        if "lat" not in value.coords or "lon" not in value.coords:
            raise ValueError("field must have one-dimensional 'lat' and 'lon' coordinates")
        if value["lat"].ndim != 1 or value["lon"].ndim != 1:
            raise ValueError("field coordinates 'lat' and 'lon' must be one-dimensional")
        if set(value.dims) != {value["lat"].dims[0], value["lon"].dims[0]}:
            raise ValueError("field dimensions must be exactly the latitude/longitude dimensions")
        return value

    @field_validator("timestamp")
    @classmethod
    def _timestamp_is_utc(cls, value: datetime) -> datetime:
        """Normalize event instants before IDs and holdout comparisons.

        Product archives use UTC.  Treating an offset-bearing timestamp and
        its equivalent naive UTC spelling as different observations could
        accidentally bypass the same-time spatial holdout, so normalization
        belongs at the model boundary rather than at individual call sites.
        """

        if value.tzinfo is None or value.utcoffset() is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def _geometry_factor(self) -> TierBEvent:
        if self.geometry == "shifted" and self.factor != 1:
            raise ValueError("shifted geometry requires factor=1")
        if self.geometry == "reconstruction" and self.factor < 2:
            raise ValueError("reconstruction geometry requires factor>=2")
        if self.geometry != "unnested":
            if self.coarse_cells != 1:
                raise ValueError(f"{self.geometry} geometry requires coarse_cells=1")
            return self
        if self.coarse_cells < 2:
            raise ValueError(
                "unnested geometry requires coarse_cells>=2; "
                "coarse_cells=1 is the nested reconstruction"
            )
        if self.coarse_cells >= self.factor:
            raise ValueError(
                "unnested geometry requires coarse_cells<factor so the source is coarser "
                "than the product"
            )
        if math.gcd(self.factor, self.coarse_cells) != 1:
            raise ValueError(
                "unnested geometry requires factor and coarse_cells to be coprime; a reducible "
                "ratio such as 8:6 is the 4:3 geometry under another name"
            )
        if self.coarse_cells % 2 == 0:
            raise ValueError(
                "unnested geometry requires an odd coarse_cells; an even count puts native "
                "centres on coarse edges and ties nearest"
            )
        return self


def crop_window(data: xr.DataArray, window: SpatialWindow) -> xr.DataArray:
    """Crop a decoded product to a registered window and canonicalize axes.

    Product files differ on whether latitude is north-to-south or
    south-to-north.  Regrid edge arrays must be increasing, so this function
    sorts both axes explicitly and rejects duplicate coordinates rather than
    relying on backend slice semantics.
    """

    if "lat" not in data.coords or "lon" not in data.coords:
        raise ValueError("data must have 'lat' and 'lon' coordinates before cropping")
    if data["lat"].ndim != 1 or data["lon"].ndim != 1:
        raise ValueError("crop_window supports one-dimensional lat/lon coordinates only")

    lat_dim = data["lat"].dims[0]
    lon_dim = data["lon"].dims[0]
    if data.ndim != 2 or set(data.dims) != {lat_dim, lon_dim}:
        raise ValueError("crop_window expects exactly one latitude and one longitude dimension")

    result = data.transpose(lat_dim, lon_dim).sortby("lat").sortby("lon")
    lat = np.asarray(result["lat"].values, dtype=np.float64)
    lon = np.asarray(result["lon"].values, dtype=np.float64)
    if not np.isfinite(lat).all() or not np.isfinite(lon).all():
        raise ValueError("lat/lon coordinates must be finite")
    if np.any(np.diff(lat) <= 0) or np.any(np.diff(lon) <= 0):
        raise ValueError("lat/lon coordinates must be unique after sorting")

    lat_keep = (lat >= window.lat_min) & (lat <= window.lat_max)
    lon_keep = (lon >= window.lon_min) & (lon <= window.lon_max)
    if lat_keep.sum() < 2 or lon_keep.sum() < 2:
        raise ValueError(
            f"window {window.region!r} must contain at least two cells per axis; "
            f"got {(int(lat_keep.sum()), int(lon_keep.sum()))}"
        )
    return result.isel({lat_dim: lat_keep, lon_dim: lon_keep})


def cell_edges(centers: np.ndarray) -> np.ndarray:
    """Infer rectilinear cell edges from strictly increasing cell centres."""

    values = np.asarray(centers, dtype=np.float64)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("centers must be a one-dimensional array with at least two values")
    if not np.isfinite(values).all() or np.any(np.diff(values) <= 0):
        raise ValueError("centers must be finite and strictly increasing")
    middle = 0.5 * (values[:-1] + values[1:])
    first = values[0] - 0.5 * (values[1] - values[0])
    last = values[-1] + 0.5 * (values[-1] - values[-2])
    return np.concatenate(([first], middle, [last]))


def _validate_flat_rectangle(*, lon_edges: np.ndarray, lat_edges: np.ndarray, region: str) -> None:
    """Refuse a latitude-longitude grid the regrid operators cannot treat as a flat rectangle.

    The manufactured operators and the overlap reference have no periodic
    longitude and no pole handling.  A longitude span of 360 degrees or a
    latitude reach of 90 degrees is refused to within half the smallest
    cell.  The band must exceed the float32 coordinate error of IMERG,
    about 1.5e-5 degrees in longitude, and stay under one cell so that a
    grid one cell short of a limit passes.  A uniform longitude lattice
    whose cell divides 360 and a pole-aligned latitude lattice such as
    IMERG's both stop a whole number of cells short of the limit, so
    neither can land inside the band.  A lattice that sits half a cell off
    a limit, such as a latitude lattice offset half a cell from the pole,
    lands exactly on the threshold and rounding decides; no current
    product does this.
    """

    lon_span = float(lon_edges[-1] - lon_edges[0])
    if lon_span >= 360.0 - 0.5 * float(np.diff(lon_edges).min()):
        raise ValueError(
            f"event {region!r} longitude edges span {lon_span:.8g} degrees; the regrid "
            "operators treat a grid as a flat rectangle with no periodic longitude"
        )
    lat_reach = float(np.abs(lat_edges).max())
    if lat_reach >= 90.0 - 0.5 * float(np.diff(lat_edges).min()):
        raise ValueError(
            f"event {region!r} latitude edges reach {lat_reach:.8g} degrees in magnitude; the "
            "regrid operators treat a grid as a flat rectangle with no pole handling"
        )


def shifted_edges(native_edges: np.ndarray) -> np.ndarray:
    """Return fully covered factor-one edges with half-shifted interiors.

    Anchoring the outside source edges is the finite-window closure required
    by the manufactured operators, which correctly reject target cells that
    lack complete source support.  The resulting boundary cell widths are
    serialized explicitly as CF bounds in every pair dataset.
    """

    edges = np.asarray(native_edges, dtype=np.float64)
    if edges.ndim != 1 or edges.size < 3:
        raise ValueError("native_edges must describe at least two cells")
    if not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
        raise ValueError("native_edges must be finite and strictly increasing")
    shifted = edges.copy()
    shifted[1:-1] += 0.5 * (edges[2:] - edges[1:-1])
    if np.any(np.diff(shifted) <= 0):  # defensive for extreme floating-point spacing
        raise ValueError("half-shifted edges are not strictly increasing")
    return shifted


def _unnested_edges(native_edges: np.ndarray, factor: int, coarse_cells: int) -> np.ndarray:
    runs = (native_edges.size - 1) // factor
    index = np.arange(runs * coarse_cells + 1) * factor / coarse_cells
    return np.interp(index, np.arange(native_edges.size), native_edges)


def _overlap_weights(
    source_edges: np.ndarray,
    target_edges: np.ndarray,
    *,
    require_full_coverage: bool,
) -> np.ndarray:
    """Compute normalized target-by-source overlap without candidate code."""

    source = np.asarray(source_edges, dtype=np.float64)
    target = np.asarray(target_edges, dtype=np.float64)
    for name, edges in (("source_edges", source), ("target_edges", target)):
        if edges.ndim != 1 or edges.size < 2 or np.any(np.diff(edges) <= 0):
            raise ValueError(f"{name} must be a strictly increasing one-dimensional array")
    lower = np.maximum(target[:-1, None], source[None, :-1])
    upper = np.minimum(target[1:, None], source[None, 1:])
    overlap = np.maximum(upper - lower, 0.0)
    weights = overlap / np.diff(target)[:, None]
    if require_full_coverage and not np.allclose(weights.sum(axis=1), 1.0, atol=1e-12, rtol=0.0):
        raise ValueError("target grid is not fully covered by the source grid")
    return weights


def overlap_weighted_average(
    values: np.ndarray,
    source: RectilinearGrid,
    target: RectilinearGrid,
    *,
    require_full_coverage: bool = True,
) -> np.ndarray:
    """Exact rectangular-overlap average for product cell means.

    Missing source cells invalidate only destination cells whose support
    touches them.  When ``require_full_coverage`` is false, cells outside the
    finite source domain are likewise returned as NaN.  Explicit zero-filling
    in the numerator avoids NumPy's ``0 * NaN`` matrix-product propagation
    into unrelated destinations.
    """

    array = np.asarray(values, dtype=np.float64)
    if array.shape != source.shape:
        raise ValueError(f"values shape {array.shape} does not match source grid {source.shape}")
    wx = _overlap_weights(
        source.x_edges,
        target.x_edges,
        require_full_coverage=require_full_coverage,
    )
    wy = _overlap_weights(
        source.y_edges,
        target.y_edges,
        require_full_coverage=require_full_coverage,
    )
    finite = np.isfinite(array)
    numerator = wy @ np.where(finite, array, 0.0) @ wx.T
    support = wy @ finite.astype(np.float64) @ wx.T
    return np.where(np.isclose(support, 1.0, atol=1e-12, rtol=0.0), numerator, np.nan)


def compute_field_features(
    field: np.ndarray,
    mask: np.ndarray,
    resolution_deg: float,
    *,
    lat_deg: float,
) -> dict[str, float]:
    """Compute the canonical field features shared across Tier B products.

    Reuses :func:`data.grid_ops.correlation_range_km` for
    ``variogram_range_km`` -- there must remain one autocorrelation recipe.
    ``lat_deg`` is the latitude at which that recipe converts longitude lags
    to ground distance, normally the centre latitude of the field's rows.
    The recipe reads ``resolution_deg`` as the along-x spacing; the writer
    passes the median spacing of both axes, which is the same number on
    the square IMERG and MRMS grids and would not be on a non-square one.
    (Earlier, the now-removed ``SyntheticSweepWriter`` also called this
    helper, and importing both modules at module scope would have created a
    cycle; that constraint disappeared with it, so the import is a normal
    top-level one now.)

    Deliberate semantic change, not a pure refactor (Fable review,
    2026-08-24): ``mask_fraction`` is the *realized* invalid fraction of the
    actual field/mask pair, where the synthetic writer previously recorded
    its *sampled quantile parameter*.  The measured value is the honest
    description of the exported data; the parameter was only the sampling
    intent.  Regenerated synthetic sweeps therefore differ from earlier ones
    in this one column (delta ~1e-4 at size 32, masked configs only).  Safe
    because no frozen scientific artifact pins synthetic labels: the frozen
    v0.1/v0.2 results run through ``terraroute.manufactured``, and the
    synthetic generator feeds only regenerable development fixtures.

    A single-cell axis (shape ``(1, n)`` or ``(n, 1)``) is a real input here
    now that Tier B computes these features from the *coarse* source field
    (``data/products/common.py`` -- a small factor-reconstructed window can
    block-average down to one row or column) rather than always from a
    larger fine field.  ``np.gradient`` has no finite-difference stencil for
    a length-1 axis, so that axis's gradient component is treated as exactly
    zero (no local variation is observable along a direction with only one
    sample) instead of raising.
    """

    values = np.asarray(field, dtype=np.float64)
    valid_mask = np.asarray(mask, dtype=bool)
    if values.ndim != 2 or valid_mask.shape != values.shape:
        raise ValueError("field and mask must be same-shaped two-dimensional arrays")
    if not np.isfinite(resolution_deg) or resolution_deg <= 0:
        raise ValueError("resolution_deg must be finite and positive")
    valid_mask = valid_mask & np.isfinite(values)
    if not valid_mask.any():
        raise ValueError("feature computation requires at least one valid finite cell")

    valid = values[valid_mask]
    # Missing-value fill exists only to prevent gradients/autocorrelation at
    # one missing source pixel poisoning the full FFT or adjacent valid cells.
    finite_field = np.where(np.isfinite(values), values, float(valid.mean()))
    n_rows, n_cols = finite_field.shape
    gy = np.gradient(finite_field, axis=0) if n_rows >= 2 else np.zeros_like(finite_field)
    gx = np.gradient(finite_field, axis=1) if n_cols >= 2 else np.zeros_like(finite_field)
    gradient = np.hypot(gy, gx)[valid_mask]
    return {
        "mask_fraction": float(1.0 - valid_mask.mean()),
        "gradient_p50": float(np.percentile(gradient, 50)),
        "gradient_p95": float(np.percentile(gradient, 95)),
        "variogram_range_km": correlation_range_km(
            finite_field, resolution_deg, lat_deg=lat_deg
        ),
        "zero_fraction": float(np.mean(valid == 0.0)),
        "value_discreteness": float(1.0 - np.unique(valid).size / valid.size),
    }


def fetch_identity_digest(identities: Sequence[str]) -> str:
    """Hash only immutable fetch identities, independent of event ordering."""

    normalized = sorted(set(identities))
    if not normalized or any(not item for item in normalized):
        raise ValueError("at least one non-empty fetch identity is required")
    return hashlib.sha256("\n".join(normalized).encode("utf-8")).hexdigest()


def _timestamp_id_part(timestamp: datetime) -> str:
    """Encode the complete event instant in a stable, filesystem-safe form.

    The design's nominal ``{date}`` slot also says that *time* belongs in the
    config ID.  That distinction matters for hourly MRMS events: using only a
    calendar day would collide two valid configurations.  Aware datetimes are
    normalized to UTC and naive values are treated as UTC, matching the MRMS
    archive convention.  Fractional seconds are retained only when present.
    """

    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        instant = timestamp.replace(tzinfo=UTC)
    else:
        instant = timestamp.astimezone(UTC)
    token = instant.strftime("%Y%m%dt%H%M%S")
    if instant.microsecond:
        token += f"{instant.microsecond:06d}"
    return f"{token}z"


@dataclass(frozen=True)
class _PreparedEvent:
    """One validated event's geometry and arrays, ready to execute and score.

    ``coarse`` is the field available *before* any candidate method runs --
    the native product field itself for shifted geometry, or its
    block-averaged (reconstruction) or overlap-averaged (unnested)
    coarsening -- on ``source``
    at ``source_resolution``.  It is both the input every candidate operator
    regrids and the sole input to :func:`compute_field_features`: those
    label columns must describe the task as it looks before execution, not
    leak information from the answer.

    ``reference`` is the truth on ``target`` at ``target_resolution``: the
    independently computed overlap-average for shifted geometry, or the
    native fine field itself for the two coarsening geometries.  It is used only
    to score a candidate's prediction after the fact (rmse/mae/bias/
    conservation), never as a feature input.
    """

    event: TierBEvent
    config_id: str
    source: RectilinearGrid
    target: RectilinearGrid
    coarse: np.ndarray
    reference: np.ndarray
    mask: np.ndarray
    source_resolution: float
    target_resolution: float


@dataclass(frozen=True)
class _MeasuredResult:
    prediction: np.ndarray
    geometrically_mapped: np.ndarray
    runtime_s: float
    peak_mem_mb: float


@dataclass(frozen=True)
class _BlockDefect:
    """Per-source-cell conservation label: the signed defect and the weight it carries.

    ``valid_area`` is the area of each source cell under the target cells the method
    scored, zero where it scored none; over the cells whose defect is finite it is the
    weight of the scalar's L1. Both arrays are written to the pair.
    """

    defect: np.ndarray
    valid_area: np.ndarray


class TierBSweepWriter:
    """Execute Tier B candidates and write a validating schema-0.6 export.

    Runtime is the median of repeated ``perf_counter`` measurements, matching
    the manufactured benchmark's timing pattern.  Peak memory is measured by
    a separate instrumented execution so allocation tracing does not distort
    the runtime label.  No error, timing, missingness, or memory label is
    planted.
    """

    def __init__(
        self,
        out_dir: str | Path,
        *,
        sweep_id: str = "tierb-products",
        engine_version: str = "terraroute-product-operators",
        methods: Sequence[Method] = _METHODS,
        timing_repeats: int = 3,
        notes: str = "",
    ) -> None:
        if not sweep_id:
            raise ValueError("sweep_id must be non-empty")
        if isinstance(timing_repeats, bool) or not isinstance(timing_repeats, int):
            raise ValueError("timing_repeats must be an integer")
        if timing_repeats < 1:
            raise ValueError("timing_repeats must be positive")
        selected = tuple(methods)
        if len(set(selected)) != len(selected):
            raise ValueError("methods must not contain duplicates")
        unknown = set(selected) - set(_METHODS)
        if unknown:
            raise ValueError(f"unknown methods: {sorted(unknown)}")
        if set(selected) != set(_METHODS):
            raise ValueError("Tier B exports require exactly nearest, bilinear, and conservative")
        self.out_dir = Path(out_dir)
        self.sweep_id = sweep_id
        self.engine_version = engine_version
        self.methods = selected
        self.timing_repeats = timing_repeats
        self.notes = notes

    def write(self, events: Sequence[TierBEvent]) -> Path:
        """Write pairs, measured labels, and provenance manifest atomically.

        A sweep is useful only as a complete three-part export.  Building in
        a sibling temporary directory and publishing it with one rename keeps
        an operator or serializer failure from leaving a plausible-looking
        partial result for a later reader.
        """

        event_list = [TierBEvent.model_validate(event) for event in events]
        if not event_list:
            raise ValueError("Tier B export requires at least one event")
        prepared = [self._prepare_event(event) for event in event_list]
        self._validate_collection(prepared)

        if self.out_dir.exists():
            raise FileExistsError(
                f"refusing to overwrite an existing sweep export at {self.out_dir}"
            )
        self.out_dir.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{self.out_dir.name}.",
                dir=self.out_dir.parent,
            )
        )
        try:
            self._write_prepared(prepared, event_list, staging)
            os.replace(staging, self.out_dir)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return self.out_dir

    def _write_prepared(
        self,
        prepared: Sequence[_PreparedEvent],
        event_list: Sequence[TierBEvent],
        export_dir: Path,
    ) -> None:
        """Serialize a validated event collection into a private directory."""

        pairs_dir = export_dir / "pairs"
        pairs_dir.mkdir(parents=True, exist_ok=True)

        rows: list[dict[str, object]] = []
        for item in prepared:
            rows.extend(self._write_event(item, pairs_dir))

        labels = pd.DataFrame(rows, columns=list(LABEL_COLUMNS))
        for name, kind in LABEL_COLUMNS.items():
            if kind == "float":
                labels[name] = labels[name].astype(np.float64)
            elif kind == "int":
                labels[name] = labels[name].astype(np.int64)
        labels_path = export_dir / "labels.arrow"
        write_labels(labels, labels_path, schema_version=_SCHEMA_VERSION)

        geometries = {item.event.geometry for item in prepared}
        reconstruction_note = "".join(
            text for geometry, text in _COARSENING_NOTES.items() if geometry in geometries
        )
        event_note = "; ".join(
            f"{item.config_id}={item.event.timestamp.isoformat()}" for item in prepared
        )
        notes = " ".join(
            part for part in (self.notes.strip(), reconstruction_note.strip(), event_note) if part
        )
        manifest = SweepManifest(
            sweep_id=self.sweep_id,
            created_at=datetime.now(UTC),
            engine_version=self.engine_version,
            schema_version=_SCHEMA_VERSION,
            platform=f"{sys.platform}/{_platform.machine()}",
            provenance=Provenance(
                generator="terraroute.data.products",
                seed=0,
                suite_digest=fetch_identity_digest([event.fetch_identity for event in event_list]),
            ),
            n_configs=len(prepared),
            n_methods=len(self.methods),
            n_label_rows=len(labels),
            notes=notes,
        )
        manifest_path = export_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest.model_dump(mode="json"), indent=2))

        # M2 split-freezing needs product/region/timestamp per config_id to
        # group "whole-family" holdouts (ROADMAP.md M2). config_id encodes
        # these (data/products/common.py's config_id construction above) but
        # is not safely re-parseable: region names may themselves contain the
        # "-" the ID uses as a separator (e.g. "southern-plains"), so a
        # splitter would have to guess where region ends and the timestamp
        # begins. Writing the structured fields this class already has,
        # rather than asking a downstream reader to reverse-engineer a
        # display string, is a sidecar (not a labels.arrow/manifest.json
        # schema change) because product/region/timestamp are meaningless
        # for other sweep producers (e.g. og's analytic curvilinear sweeps).
        event_index = {
            item.config_id: {
                "product": item.event.product,
                "region": item.event.region,
                "event_timestamp": item.event.timestamp.isoformat(),
                "geometry": item.event.geometry,
            }
            for item in prepared
        }
        event_index_path = export_dir / "event_index.json"
        event_index_path.write_text(json.dumps(event_index, indent=2, sort_keys=True))

    def _prepare_event(self, event: TierBEvent) -> _PreparedEvent:
        field = _canonical_field(event.field)
        native = np.asarray(field.values, dtype=np.float64)
        lat_edges = cell_edges(field["lat"].values)
        lon_edges = cell_edges(field["lon"].values)
        _validate_flat_rectangle(lon_edges=lon_edges, lat_edges=lat_edges, region=event.region)
        native_grid = RectilinearGrid(lon_edges, lat_edges)
        native_resolution = float(
            np.median(np.concatenate((np.diff(lat_edges), np.diff(lon_edges))))
        )

        geometry_suffix = event.geometry
        if event.geometry == "shifted":
            target = RectilinearGrid(shifted_edges(lon_edges), shifted_edges(lat_edges))
            source = native_grid
            coarse = native
            reference = overlap_weighted_average(native, source, target)
            source_resolution = target_resolution = native_resolution
        elif event.geometry == "unnested":
            factor, coarse_cells = event.factor, event.coarse_cells
            if native.shape[0] % factor or native.shape[1] % factor:
                raise ValueError(
                    f"event {event.region!r} native shape {native.shape} is not divisible "
                    f"by unnested factor {factor}"
                )
            source = RectilinearGrid(
                _unnested_edges(lon_edges, factor, coarse_cells),
                _unnested_edges(lat_edges, factor, coarse_cells),
            )
            target = native_grid
            coarse = overlap_weighted_average(native, native_grid, source)
            reference = native.copy()
            source_resolution = native_resolution * factor / coarse_cells
            target_resolution = native_resolution
            geometry_suffix = f"unnested-{factor}to{coarse_cells}"
        else:
            factor = event.factor
            if native.shape[0] % factor or native.shape[1] % factor:
                raise ValueError(
                    f"event {event.region!r} native shape {native.shape} is not divisible "
                    f"by reconstruction factor {factor}"
                )
            coarse = block_average(native, factor)
            source = RectilinearGrid(lon_edges[::factor], lat_edges[::factor])
            target = native_grid
            reference = native.copy()
            source_resolution = native_resolution * factor
            target_resolution = native_resolution
            geometry_suffix = f"reconstruction-f{factor}"

        config_id = "-".join(
            (
                "tierb",
                _id_part(event.product),
                _id_part(event.region),
                _timestamp_id_part(event.timestamp),
                geometry_suffix,
            )
        )
        mask = np.isfinite(reference)
        if not mask.any():
            raise ValueError(f"event {config_id} has no finite reference cells")
        return _PreparedEvent(
            event=event,
            config_id=config_id,
            source=source,
            target=target,
            coarse=coarse,
            reference=reference,
            mask=mask,
            source_resolution=source_resolution,
            target_resolution=target_resolution,
        )

    def _validate_collection(self, prepared: Sequence[_PreparedEvent]) -> None:
        ids = [item.config_id for item in prepared]
        if len(set(ids)) != len(ids):
            raise ValueError(
                "Tier B config IDs must be unique; use distinct timestamps/regions/factors"
            )

        # Geometry siblings intentionally share one physical observation.
        # Compare unique observation identities so the mandatory shifted +
        # reconstruction pair does not falsely violate the spatial holdout
        # rule, while distinct registered observations still cannot overlap.
        observations: dict[tuple[str, str, datetime, str], _PreparedEvent] = {}
        for item in prepared:
            key = (
                item.event.product,
                item.event.region,
                item.event.timestamp,
                item.event.fetch_identity,
            )
            existing = observations.get(key)
            if existing is None:
                observations[key] = item
            elif not _same_observation(existing.event, item.event):
                raise ValueError(
                    "events sharing a fetch identity, region, and instant must contain "
                    f"the same physical observation: {existing.config_id!r} and "
                    f"{item.config_id!r}"
                )
        unique = list(observations.values())
        for index, left in enumerate(unique):
            for right in unique[index + 1 :]:
                if left.event.timestamp != right.event.timestamp:
                    continue
                if _positive_grid_overlap(left.target, right.target):
                    raise ValueError(
                        "Tier B events may not use spatially overlapping windows at the same time: "
                        f"{left.config_id!r} and {right.config_id!r}"
                    )

    def _write_event(self, item: _PreparedEvent, pairs_dir: Path) -> list[dict[str, object]]:
        measured = {
            method: self._measure_operator(method, item.coarse, item.source, item.target)
            for method in self.methods
        }
        if "conservative" in measured:
            baseline = measured["conservative"].prediction
        else:
            baseline = _run_with_support("conservative", item.coarse, item.source, item.target)

        if item.event.geometry == "shifted" and not np.allclose(
            baseline, item.reference, atol=1e-12, rtol=1e-12, equal_nan=True
        ):
            raise AssertionError(
                "conservative candidate disagrees with independent overlap "
                f"reference for {item.config_id}"
            )

        blocks: dict[Method, _BlockDefect] = {}
        if item.source.shape != item.target.shape:
            blocks = {
                method: _block_conservation(result.prediction, item)
                for method, result in measured.items()
            }
        pair = _pair_dataset(item, baseline, blocks)
        validate_pair_dataset(pair, item.config_id, schema_version=_SCHEMA_VERSION)
        pair_path = pairs_dir / f"{item.config_id}.nc"
        if pair_path.exists():
            raise FileExistsError(f"refusing to overwrite pair {pair_path}")
        pair.to_netcdf(pair_path, engine="h5netcdf")
        with xr.open_dataset(pair_path, engine="h5netcdf") as handle:
            validate_pair_dataset(handle, item.config_id, schema_version=_SCHEMA_VERSION)

        # Features describe the task as it looks before execution, so they
        # are computed from item.coarse (the field a user actually holds
        # pre-run) at item.source_resolution -- never from item.reference
        # (the truth), which would leak answer texture into a routing
        # feature for reconstruction geometry.  See _PreparedEvent's and
        # this module's docstrings.
        centre_lat_deg = float(item.source.y_centers.mean())
        features = compute_field_features(
            item.coarse,
            np.isfinite(item.coarse),
            item.source_resolution,
            lat_deg=centre_lat_deg,
        )
        rows = []
        for method in self.methods:
            result = measured[method]
            rows.append(self._label_row(item, method, result, features, blocks.get(method)))
        return rows

    def _measure_operator(
        self,
        method: Method,
        values: np.ndarray,
        source: RectilinearGrid,
        target: RectilinearGrid,
    ) -> _MeasuredResult:
        operator = _OPERATORS[method]
        finite = np.isfinite(values)
        filled = np.where(finite, values, 0.0)
        finite_support = finite.astype(np.float64)
        timings: list[float] = []
        raw: np.ndarray | None = None
        support: np.ndarray | None = None
        for _ in range(self.timing_repeats):
            start = perf_counter()
            raw = operator(filled, source, target)
            support = operator(finite_support, source, target)
            elapsed = perf_counter() - start
            timings.append(elapsed)
        assert raw is not None and support is not None

        # tracemalloc materially changes short NumPy timings.  Measure peak
        # allocation in its own real operator execution so runtime retains the
        # manufactured benchmark's median-of-uninstrumented-repeats meaning.
        # tracemalloc is process-global.  Starting/stopping it while a caller owns an
        # active trace would both contaminate this event's peak and disable the
        # caller's instrumentation.  Refuse that ambiguous state rather than emit a
        # plausible-looking but scientifically invalid memory metric.
        if tracemalloc.is_tracing():
            raise RuntimeError(
                "TierBSweepWriter peak-memory measurement requires tracemalloc to be inactive"
            )

        tracemalloc.start()
        try:
            # Keep both arrays alive through the second pass.  The emitted
            # NaN-safe prediction requires ``raw`` and ``support`` together,
            # so releasing the first result here would understate the real
            # peak as merely the larger of two single-pass allocations.
            peak_raw = operator(filled, source, target)
            peak_support = operator(finite_support, source, target)
            _, peak = tracemalloc.get_traced_memory()
            del peak_raw, peak_support
        finally:
            # Regrid failures must not leave process-global tracing active and
            # contaminate later measurements in the same worker.
            tracemalloc.stop()
        # Geometric support is deliberately measured with the candidate
        # operator on an all-valid field.  It answers a different question
        # from finite-data support: whether the target is mapped at all versus
        # whether a mapped value was invalidated by a source NaN.  The latter
        # is part of the actual NaN-safe candidate and is therefore included
        # in every timing and peak-memory repeat above; geometric support is
        # evaluation instrumentation and is not charged to candidate runtime.
        geometric_support = operator(np.ones_like(filled), source, target)
        geometrically_mapped = np.isfinite(geometric_support) & np.isclose(
            geometric_support,
            1.0,
            atol=1e-12,
            rtol=0.0,
        )
        complete_data_support = geometrically_mapped & np.isclose(
            support,
            geometric_support,
            atol=1e-12,
            rtol=0.0,
        )
        prediction = np.where(complete_data_support, raw, np.nan)
        return _MeasuredResult(
            prediction=prediction,
            geometrically_mapped=geometrically_mapped,
            runtime_s=float(np.median(timings)),
            peak_mem_mb=float(peak / 1_000_000.0),
        )

    def _label_row(
        self,
        item: _PreparedEvent,
        method: Method,
        result: _MeasuredResult,
        features: dict[str, float],
        block: _BlockDefect | None,
    ) -> dict[str, object]:
        prediction = result.prediction
        score_mask = item.mask & np.isfinite(prediction)
        if not score_mask.any():
            raise ValueError(f"method {method!r} mapped no valid cells for {item.config_id}")
        weights = item.target.cell_areas
        geometrically_unmapped = item.mask & ~result.geometrically_mapped
        nan_bleed = item.mask & result.geometrically_mapped & ~np.isfinite(prediction)
        valid_count = int(item.mask.sum())

        if item.event.geometry == "reconstruction":
            safe_prediction = np.where(score_mask, prediction, 0.0)
            conservation = metrics.conservation_defect_rel(
                safe_prediction,
                item.coarse,
                item.event.factor,
                mask=score_mask,
                weights=weights,
            )
        elif item.event.geometry == "unnested":
            defined = np.isfinite(block.defect)
            if not defined.any():
                conservation = float("nan")
            else:
                area = block.valid_area[defined]
                numerator = float((area * np.abs(block.defect[defined])).sum())
                denominator = float((area * np.abs(item.coarse[defined])).sum())
                conservation = numerator / max(denominator, _TINY)
        else:
            difference = np.where(score_mask, prediction - item.reference, 0.0)
            numerator = abs(float((weights * difference).sum()))
            denominator = float((weights * np.where(score_mask, np.abs(item.reference), 0.0)).sum())
            conservation = numerator / max(denominator, _TINY)

        pred_valid = prediction[score_mask]
        ref_valid = item.reference[score_mask]
        reference_variance = float(ref_valid.var())
        prediction_variance = float(pred_valid.var())
        if (
            reference_variance <= np.finfo(np.float64).eps
            and prediction_variance <= np.finfo(np.float64).eps
        ):
            variance_ratio = 1.0
        else:
            variance_ratio = prediction_variance / max(reference_variance, _TINY)

        params = {
            "nearest": {"k": 1},
            "bilinear": {"prefilter": False},
            "conservative": {"order": 1},
        }
        event = item.event
        src_grid_kind, dst_grid_kind = _GRID_KINDS[event.geometry]
        return {
            "config_id": item.config_id,
            "sweep_id": self.sweep_id,
            "variable": event.variable,
            "semantics": event.semantics,
            "units": event.units,
            "src_grid_kind": src_grid_kind,
            "dst_grid_kind": dst_grid_kind,
            "src_res_deg": item.source_resolution,
            "dst_res_deg": item.target_resolution,
            "resolution_ratio": item.source_resolution / item.target_resolution,
            "lat_min": float(item.target.y_edges[0]),
            "lat_max": float(item.target.y_edges[-1]),
            "lon_min": float(item.target.x_edges[0]),
            "lon_max": float(item.target.x_edges[-1]),
            **features,
            "method": method,
            "method_params": json.dumps(params[method], sort_keys=True),
            "reference_provenance": "product-self-reference",
            "rmse": metrics.rmse(prediction, item.reference, score_mask, weights),
            "mae": metrics.mae(prediction, item.reference, score_mask, weights),
            "bias": metrics.bias(prediction, item.reference, score_mask, weights),
            "conservation_defect_rel": conservation,
            "variance_ratio": variance_ratio,
            "unmapped_target_frac": float(geometrically_unmapped.sum() / valid_count),
            "nan_bleed_count": int(nan_bleed.sum()),
            "runtime_s": result.runtime_s,
            "peak_mem_mb": result.peak_mem_mb,
            "device": "cpu",
            # No external compute price is incurred or observable locally;
            # zero is the measured local charge, not a runtime-derived model.
            "cost_usd_est": 0.0,
            "accuracy_discrimination": "vacuous-exact-agreement"
            if event.geometry == "shifted" and method == "conservative"
            else "discriminating",
        }


def _canonical_field(field: xr.DataArray) -> xr.DataArray:
    lat_dim = field["lat"].dims[0]
    lon_dim = field["lon"].dims[0]
    result = field.transpose(lat_dim, lon_dim).sortby("lat").sortby("lon")
    lat = np.asarray(result["lat"].values, dtype=np.float64)
    lon = np.asarray(result["lon"].values, dtype=np.float64)
    if lat.size < 2 or lon.size < 2:
        raise ValueError("event field must have at least two cells on each axis")
    if not np.isfinite(lat).all() or not np.isfinite(lon).all():
        raise ValueError("event coordinates must be finite")
    if np.any(np.diff(lat) <= 0) or np.any(np.diff(lon) <= 0):
        raise ValueError("event coordinates must be unique")
    return result


def _same_observation(left: TierBEvent, right: TierBEvent) -> bool:
    """Verify that geometry siblings truly reuse one physical observation.

    The holdout check may collapse shifted and reconstruction configurations
    only when their immutable fetch identity and decoded content agree.  This
    prevents a reused URL or bookkeeping key from becoming an accidental
    escape hatch for overlapping, different fields.
    """

    if (left.variable, left.units, left.semantics) != (
        right.variable,
        right.units,
        right.semantics,
    ):
        return False
    left_field = _canonical_field(left.field)
    right_field = _canonical_field(right.field)
    return bool(
        np.array_equal(left_field["lat"].values, right_field["lat"].values)
        and np.array_equal(left_field["lon"].values, right_field["lon"].values)
        and np.array_equal(
            np.asarray(left_field.values, dtype=np.float64),
            np.asarray(right_field.values, dtype=np.float64),
            equal_nan=True,
        )
    )


def _run_with_support(
    method: Method,
    values: np.ndarray,
    source: RectilinearGrid,
    target: RectilinearGrid,
) -> np.ndarray:
    operator = _OPERATORS[method]
    finite = np.isfinite(values)
    prediction = operator(np.where(finite, values, 0.0), source, target)
    support = operator(finite.astype(np.float64), source, target)
    return np.where(np.isclose(support, 1.0, atol=1e-12, rtol=0.0), prediction, np.nan)


def _block_conservation(prediction: np.ndarray, item: _PreparedEvent) -> _BlockDefect:
    scored = item.mask & np.isfinite(prediction)
    wy = _overlap_weights(
        source_edges=item.target.y_edges,
        target_edges=item.source.y_edges,
        require_full_coverage=True,
    )
    wx = _overlap_weights(
        source_edges=item.target.x_edges,
        target_edges=item.source.x_edges,
        require_full_coverage=True,
    )
    fraction = wy @ scored.astype(np.float64) @ wx.T
    total = wy @ np.where(scored, prediction, 0.0) @ wx.T
    defined = (fraction > 0.0) & np.isfinite(item.coarse)
    defect = np.full(item.coarse.shape, np.nan)
    defect[defined] = total[defined] / fraction[defined] - item.coarse[defined]
    return _BlockDefect(defect, fraction * item.source.cell_areas)


def _pair_dataset(
    item: _PreparedEvent,
    baseline: np.ndarray,
    blocks: dict[Method, _BlockDefect],
) -> xr.Dataset:
    event = item.event
    ds = xr.Dataset(
        data_vars={
            "coarse": (("y_src", "x_src"), item.coarse),
            "baseline": (("y", "x"), baseline),
            "fine_truth": (("y", "x"), item.reference),
            "mask": (("y", "x"), item.mask.astype(bool)),
            # Centre-only inference loses the deliberately nonuniform finite
            # closure cells.  CF bounds preserve the exact grids used by all
            # measured operators without changing schema-0.5 required fields.
            "lat_bounds": (("y", "bounds"), _bounds_from_edges(item.target.y_edges)),
            "lon_bounds": (("x", "bounds"), _bounds_from_edges(item.target.x_edges)),
            "lat_src_bounds": (
                ("y_src", "bounds"),
                _bounds_from_edges(item.source.y_edges),
            ),
            "lon_src_bounds": (
                ("x_src", "bounds"),
                _bounds_from_edges(item.source.x_edges),
            ),
        },
        coords={
            "lat": (
                "y",
                item.target.y_centers,
                {
                    "units": "degrees_north",
                    "standard_name": "latitude",
                    "bounds": "lat_bounds",
                },
            ),
            "lon": (
                "x",
                item.target.x_centers,
                {
                    "units": "degrees_east",
                    "standard_name": "longitude",
                    "bounds": "lon_bounds",
                },
            ),
            "lat_src": (
                "y_src",
                item.source.y_centers,
                {
                    "units": "degrees_north",
                    "standard_name": "latitude",
                    "bounds": "lat_src_bounds",
                },
            ),
            "lon_src": (
                "x_src",
                item.source.x_centers,
                {
                    "units": "degrees_east",
                    "standard_name": "longitude",
                    "bounds": "lon_src_bounds",
                },
            ),
        },
        attrs={
            "units": event.units,
            "semantics": event.semantics,
            "crs": "EPSG:4326",
            "config_id": item.config_id,
            "variable": event.variable,
            "factor": event.factor,
            "geometry": event.geometry,
            "product": event.product,
            "timestamp": event.timestamp.isoformat(),
            "fetch_identity": event.fetch_identity,
            "Conventions": "CF-1.8",
        },
    )
    if event.geometry == "unnested":
        ds.attrs["coarse_cells"] = event.coarse_cells
    for method, block in blocks.items():
        long_name = f"{method} prediction aggregated over the source cell minus the coarse value"
        ds[f"{BLOCK_DEFECT_PREFIX}{method}"] = (
            ("y_src", "x_src"),
            block.defect,
            {"units": event.units, "long_name": long_name},
        )
        weight_name = (
            f"area of the source cell under the target cells {method} scored; where the "
            "block defect is finite, its weight in conservation_defect_rel"
        )
        ds[f"{BLOCK_VALID_AREA_PREFIX}{method}"] = (
            ("y_src", "x_src"),
            block.valid_area,
            {"units": "degree2", "long_name": weight_name},
        )
    return ds


def _bounds_from_edges(edges: np.ndarray) -> np.ndarray:
    """Convert an edge vector into the CF ``(cell, bounds)`` representation."""

    values = np.asarray(edges, dtype=np.float64)
    return np.column_stack((values[:-1], values[1:]))


def _id_part(value: str) -> str:
    result = _SAFE_ID.sub("-", value.strip().lower()).strip("-")
    if not result:
        raise ValueError(f"cannot form a config-id component from {value!r}")
    return result


def _positive_grid_overlap(left: RectilinearGrid, right: RectilinearGrid) -> bool:
    x_overlap = min(left.x_edges[-1], right.x_edges[-1]) - max(left.x_edges[0], right.x_edges[0])
    y_overlap = min(left.y_edges[-1], right.y_edges[-1]) - max(left.y_edges[0], right.y_edges[0])
    return bool(x_overlap > 0 and y_overlap > 0)


# A concise alias is convenient in registration files and notebooks.
Window = SpatialWindow


__all__ = [
    "SpatialWindow",
    "TierBEvent",
    "TierBSweepWriter",
    "Window",
    "cell_edges",
    "compute_field_features",
    "crop_window",
    "fetch_identity_digest",
    "overlap_weighted_average",
    "shifted_edges",
]
