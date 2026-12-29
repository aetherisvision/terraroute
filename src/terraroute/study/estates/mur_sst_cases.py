"""Wave-1 JPL MUR SST v4.1 coastal and frontal estate builder and mask-policy evaluator.

Constructs smooth-intensive sea surface temperature (``quantity_class="smooth_intensive"``,
units ``K``) cases across ``4x`` and ``8x`` coarsening and refinement behind
:class:`~terraroute.study.holdout_wave1.Wave1HoldoutGuard`, evaluates
``{nearest, bilinear, bicubic/patch, conservative}`` with explicit ``FRACAREA``
versus ``DESTAREA`` coastal land masks, and publishes sharded Schema 0.8 exports
strictly below :data:`~terraroute.data.contract.MAX_ESTATE_OBJECTS` (``500`` objects)
via :class:`~terraroute.study.estates.writer.EstateWriter`.
"""

from __future__ import annotations

import math
import resource
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr

from terraroute.data.contract import MAX_ESTATE_OBJECTS
from terraroute.data.products.common import SpatialWindow, cell_edges, crop_window
from terraroute.data.products.mur_sst import (
    DEFAULT_VARIABLE,
    PRODUCT,
    QUANTITY_CLASS,
    UNITS,
    NormalizedRegionalBounds,
    Opener,
    RegionalBounds,
    check_wave1_guard,
    fetch_mur_sst_subset,
    normalize_subset_bounds,
)
from terraroute.eval import metrics
from terraroute.study.estates.cases import (
    EstateCase,
    Geometry,
    axis_overlap_weights,
    product_cases,
)
from terraroute.study.estates.mrms_scaleup import wave1_monthly_family
from terraroute.study.estates.writer import SCHEMA_VERSION_08, EstateWriter
from terraroute.study.holdout_wave1 import Wave1HoldoutGuard
from terraroute.study.operators.geographic import (
    EARTH_RADIUS_KM,
    ExtendedMethod,
    GeoGrid,
    MaskPolicy,
    conservative_regrid,
    regrid_timed,
)

ESTATE: Literal["mur-sst"] = "mur-sst"
MUR_SST_FACTORS: tuple[int, ...] = (4, 8)
MUR_SST_GEOMETRIES: tuple[Geometry, ...] = (
    Geometry("coarsening", factor=4),
    Geometry("coarsening", factor=8),
    Geometry("refinement", factor=4),
    Geometry("refinement", factor=8),
)
"""Wave-1 MUR SST geometries: 4x/8x coarsening and 4x/8x refinement."""

MUR_SST_EVAL_METHODS: tuple[ExtendedMethod, ...] = (
    "nearest",
    "bilinear",
    "bicubic",
    "conservative",
)
"""Wave-1 4-method comparison set (``bicubic`` aliases ESMF higher-order ``patch``)."""

MUR_SST_MASK_POLICIES: tuple[MaskPolicy, ...] = ("fracarea", "destarea")
"""Explicit coastal conservative normalization policies compared in Wave 1."""

COASTAL_LAND_FRACTION_MIN = 0.01
"""Minimum masked land/ice share to tag a scene coastal when no edge adjacency check overrides."""

FRONTAL_GRADIENT_P95_K_PER_KM = 0.05
"""Strong oceanic thermal front threshold (0.05 K/km == 0.5 K per 10 km)."""

RegimeTag = Literal["coastal-frontal", "coastal", "frontal", "open-ocean"]

_TINY = np.finfo(np.float64).tiny


@dataclass(frozen=True)
class MurSstRegimeStats:
    """Pre-execution coastal and thermal-front diagnostics computed strictly on the source SST."""

    regime: RegimeTag
    ocean_fraction: float
    land_ice_fraction: float
    coastal_boundary_fraction: float
    gradient_p50_k_per_km: float
    gradient_p95_k_per_km: float
    gradient_max_k_per_km: float


@dataclass(frozen=True)
class CoastalMaskComparison:
    """Direct ``FRACAREA`` vs. ``DESTAREA`` coastal mask evaluation for one coarsening factor."""

    factor: int
    source_shape: tuple[int, int]
    target_shape: tuple[int, int]
    n_partial_coastal_cells: int
    n_full_ocean_cells: int
    n_all_land_cells: int
    ocean_coverage: np.ndarray
    fracarea_values: np.ndarray
    destarea_values: np.ndarray
    fracarea_reference: np.ndarray
    destarea_reference: np.ndarray
    fracarea_max_coastal_err_k: float
    destarea_max_coastal_err_k: float
    fracarea_coastal_bias_k: float
    destarea_coastal_bias_k: float
    fracarea_integral_rel_err: float
    destarea_integral_rel_err: float


@dataclass(frozen=True)
class MurSstMethodEval:
    """One measured ``(case, method, mask_policy)`` evaluation row for MUR SST."""

    config_id: str
    geometry: str
    operation_direction: str
    factor: int
    regime: str
    method: str
    mask_policy: str
    scale_src: float
    rmse: float
    mae: float
    bias: float
    nrmse: float
    coastal_partial_cells: int
    coastal_max_abs_err_k: float
    intensive_coastal_bias_k: float
    masked_integral_rel_err: float
    unmapped_ocean_frac: float
    wall_time_ms: float
    peak_rss_mb: float


@dataclass(frozen=True)
class MurSstExportResult:
    """Published sharded Schema 0.8 MUR SST export and optional extended-method evaluation."""

    export_dir: Path
    n_cases: int
    n_objects: int
    extended_eval_path: Path | None
    extended_eval: pd.DataFrame | None


def _peak_rss_mb() -> float:
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def _canonical_sst_field(field: xr.DataArray) -> xr.DataArray:
    """Validate Kelvin smooth-intensive metadata and canonicalize ``(lat, lon)`` ordering."""
    if not isinstance(field, xr.DataArray):
        raise TypeError(f"field must be an xarray.DataArray, got {type(field).__name__}")
    if field.ndim != 2 or "lat" not in field.coords or "lon" not in field.coords:
        raise ValueError("MUR SST field must be 2-D with 1-D 'lat' and 'lon' coordinates")

    units = str(field.attrs.get("units", "")).strip()
    if units != UNITS:
        raise ValueError(f"MUR SST field must carry Kelvin units {UNITS!r}, got {units!r}")

    qclass = str(field.attrs.get("quantity_class", field.attrs.get("semantics", ""))).strip()
    if qclass != QUANTITY_CLASS:
        raise ValueError(
            f"MUR SST field must carry quantity_class/semantics {QUANTITY_CLASS!r}, got {qclass!r}"
        )

    lat_dim = field["lat"].dims[0]
    lon_dim = field["lon"].dims[0]
    data = field.transpose(lat_dim, lon_dim).rename({lat_dim: "lat", lon_dim: "lon"})
    if np.any(np.diff(data["lat"].values) < 0):
        data = data.sortby("lat")
    if np.any(np.diff(data["lon"].values) < 0):
        data = data.sortby("lon")
    if data.sizes["lat"] < 2 or data.sizes["lon"] < 2:
        raise ValueError(f"MUR SST field {dict(data.sizes)} needs at least 2 cells per axis")
    return data


def classify_mur_sst_regime(field: xr.DataArray) -> MurSstRegimeStats:
    """Classify a decoded MUR SST scene as coastal, frontal, coastal-frontal, or open-ocean.

    Computed strictly on the pre-execution input field using ocean-to-ocean
    neighbor finite differences on IUGG spherical metric spacings so land/ice
    ``NaN`` masks never contaminate thermal front magnitudes.
    """
    data = _canonical_sst_field(field)
    values = np.asarray(data.values, dtype=np.float64)
    lat = np.asarray(data["lat"].values, dtype=np.float64)
    lon = np.asarray(data["lon"].values, dtype=np.float64)

    ocean = np.isfinite(values)
    if not ocean.any():
        raise ValueError("MUR SST field contains no valid open-ocean cells")

    ocean_fraction = float(ocean.mean())
    land_ice_fraction = float(1.0 - ocean_fraction)

    # Identify ocean cells adjacent (4-connected) to at least one masked land/ice cell.
    masked = ~ocean
    adjacent_to_mask = np.zeros_like(ocean)
    adjacent_to_mask[1:, :] |= masked[:-1, :]
    adjacent_to_mask[:-1, :] |= masked[1:, :]
    adjacent_to_mask[:, 1:] |= masked[:, :-1]
    adjacent_to_mask[:, :-1] |= masked[:, 1:]
    coastal_ocean = ocean & adjacent_to_mask
    coastal_boundary_fraction = float(coastal_ocean.sum() / ocean.sum())

    # Spherical metric spacings (km) between adjacent cell centres.
    dlat_km = EARTH_RADIUS_KM * np.deg2rad(np.diff(lat))[:, None]
    dlon_rad = np.deg2rad(np.diff(lon))[None, :]
    cos_lat = np.maximum(np.cos(np.deg2rad(lat))[:, None], 1e-6)
    dlon_km = EARTH_RADIUS_KM * cos_lat * dlon_rad

    # Pairwise ocean-only finite differences (never crossing masked land/ice cells).
    valid_y = ocean[1:, :] & ocean[:-1, :]
    valid_x = ocean[:, 1:] & ocean[:, :-1]
    grad_samples: list[np.ndarray] = []

    if valid_y.any():
        gy = np.abs(values[1:, :] - values[:-1, :]) / np.maximum(dlat_km, _TINY)
        grad_samples.append(gy[valid_y])
    if valid_x.any():
        gx = np.abs(values[:, 1:] - values[:, :-1]) / np.maximum(dlon_km, _TINY)
        grad_samples.append(gx[valid_x])

    # Where both orthogonal ocean differences exist on the interior, combine magnitudes.
    valid_both = (
        ocean[1:-1, 1:-1]
        & ocean[:-2, 1:-1]
        & ocean[2:, 1:-1]
        & ocean[1:-1, :-2]
        & ocean[1:-1, 2:]
    )
    if valid_both.any():
        dy_c = EARTH_RADIUS_KM * np.deg2rad(lat[2:] - lat[:-2])[:, None]
        dx_c = (
            EARTH_RADIUS_KM
            * np.maximum(np.cos(np.deg2rad(lat[1:-1]))[:, None], 1e-6)
            * np.deg2rad(lon[2:] - lon[:-2])[None, :]
        )
        grad_y = (values[2:, 1:-1] - values[:-2, 1:-1]) / np.maximum(dy_c, _TINY)
        grad_x = (values[1:-1, 2:] - values[1:-1, :-2]) / np.maximum(dx_c, _TINY)
        gmag = np.hypot(grad_x, grad_y)[valid_both]
    elif grad_samples:
        gmag = np.concatenate(grad_samples)
    else:
        gmag = np.array([0.0], dtype=np.float64)

    grad_p50 = float(np.percentile(gmag, 50))
    grad_p95 = float(np.percentile(gmag, 95))
    grad_max = float(np.max(gmag))

    is_coastal = coastal_boundary_fraction > 0.0 or land_ice_fraction >= COASTAL_LAND_FRACTION_MIN
    is_frontal = grad_p95 >= FRONTAL_GRADIENT_P95_K_PER_KM

    if is_coastal and is_frontal:
        regime: RegimeTag = "coastal-frontal"
    elif is_coastal:
        regime = "coastal"
    elif is_frontal:
        regime = "frontal"
    else:
        regime = "open-ocean"

    return MurSstRegimeStats(
        regime=regime,
        ocean_fraction=ocean_fraction,
        land_ice_fraction=land_ice_fraction,
        coastal_boundary_fraction=coastal_boundary_fraction,
        gradient_p50_k_per_km=grad_p50,
        gradient_p95_k_per_km=grad_p95,
        gradient_max_k_per_km=grad_max,
    )


def masked_spherical_overlap_average(
    values: np.ndarray,
    source: GeoGrid,
    target: GeoGrid,
    *,
    mask_policy: MaskPolicy = "fracarea",
) -> tuple[np.ndarray, np.ndarray]:
    """Exact spherical-box overlap remap under ``FRACAREA`` or ``DESTAREA`` coastal masking.

    Returns ``(remapped, ocean_coverage)`` on ``target.shape``:
    - ``ocean_coverage`` is the exact spherical area fraction of each target cell
      covered by finite (open-ocean) source cells in ``[0, 1]``.
    - Under ``mask_policy="fracarea"``, every target cell with ``ocean_coverage > 0``
      is normalized by its valid ocean fraction so constant coastal SST is preserved
      exactly to machine precision; all-land cells (``ocean_coverage == 0``) are ``NaN``.
    - Under ``mask_policy="destarea"``, every target cell with ``ocean_coverage > 0``
      is normalized by full target cell area so the masked area integral
      ``sum(remapped * target_area)`` equals ``sum(source_ocean * source_area)`` exactly.
    """
    if mask_policy not in ("fracarea", "destarea"):
        raise ValueError(f"mask_policy must be 'fracarea' or 'destarea', got {mask_policy!r}")
    array = np.asarray(values, dtype=np.float64)
    if array.shape != source.shape:
        raise ValueError(f"values have shape {array.shape}; expected source shape {source.shape}")

    wx = axis_overlap_weights(source.lon_edges, target.lon_edges, sine=False)
    wy = axis_overlap_weights(source.lat_edges, target.lat_edges, sine=True)
    finite = np.isfinite(array)
    numerator = wy @ np.where(finite, array, 0.0) @ wx.T
    coverage = np.clip(wy @ finite.astype(np.float64) @ wx.T, 0.0, 1.0)
    covered = coverage > 1e-12
    if mask_policy == "fracarea":
        remapped = np.where(covered, numerator / np.where(covered, coverage, 1.0), np.nan)
    else:
        remapped = np.where(covered, numerator, np.nan)
    return remapped, coverage


def compare_fracarea_vs_destarea(
    field: xr.DataArray,
    *,
    factor: int = 4,
) -> CoastalMaskComparison:
    """Compare ESMF ``FRACAREA`` vs. ``DESTAREA`` coastal masking on one MUR SST field.

    Demonstrates and quantifies both physical invariants on coastal cells:
    - ``FRACAREA`` preserves constant SST across partially covered coastal cells
      (zero coastal bias) while inflating the masked integral.
    - ``DESTAREA`` conserves the masked extensive integral while attenuating
      partially covered coastal SST proportionally to ocean coverage fraction.
    """
    if isinstance(factor, bool) or not isinstance(factor, int) or factor < 2:
        raise ValueError("factor must be an integer >= 2")
    data = _canonical_sst_field(field)
    ny = data.sizes["lat"] - data.sizes["lat"] % factor
    nx = data.sizes["lon"] - data.sizes["lon"] % factor
    if ny < factor or nx < factor:
        raise ValueError(f"field shape {dict(data.sizes)} is too small for factor {factor}")
    trimmed = data.isel(lat=slice(0, ny), lon=slice(0, nx))

    native = np.asarray(trimmed.values, dtype=np.float64)
    ocean_mask = np.isfinite(native)
    if not ocean_mask.any():
        raise ValueError("field contains no finite open-ocean cells")

    lat_edges = cell_edges(trimmed["lat"].values)
    lon_edges = cell_edges(trimmed["lon"].values)
    source = GeoGrid(lon_edges, lat_edges)
    target = GeoGrid(lon_edges[::factor], lat_edges[::factor])

    filled = np.where(ocean_mask, native, 0.0)
    out_frac = conservative_regrid(
        filled, source, target, mask_policy="fracarea", src_mask=ocean_mask
    )
    out_dest = conservative_regrid(
        filled, source, target, mask_policy="destarea", src_mask=ocean_mask
    )
    ref_frac, coverage = masked_spherical_overlap_average(
        native, source, target, mask_policy="fracarea"
    )
    ref_dest, _ = masked_spherical_overlap_average(
        native, source, target, mask_policy="destarea"
    )

    partial = (coverage > 1e-6) & (coverage < 1.0 - 1e-6)
    full_ocean = coverage >= 1.0 - 1e-6
    all_land = coverage <= 1e-6

    if partial.any():
        frac_partial_diff = out_frac[partial] - ref_frac[partial]
        dest_partial_diff = out_dest[partial] - ref_dest[partial]
        dest_intensive_diff = out_dest[partial] - ref_frac[partial]
        frac_max_err = float(np.nanmax(np.abs(frac_partial_diff)))
        dest_max_err = float(np.nanmax(np.abs(dest_partial_diff)))
        frac_bias = float(np.nanmean(frac_partial_diff))
        dest_bias = float(np.nanmean(dest_intensive_diff))
    else:
        frac_max_err = float("nan")
        dest_max_err = float("nan")
        frac_bias = float("nan")
        dest_bias = float("nan")

    area_s = source.cell_areas_km2
    area_t = target.cell_areas_km2
    src_integral = float(np.sum(np.where(ocean_mask, native, 0.0) * area_s))
    denom = max(abs(src_integral), _TINY)
    frac_integral = float(np.nansum(out_frac * area_t))
    dest_integral = float(np.nansum(out_dest * area_t))

    return CoastalMaskComparison(
        factor=factor,
        source_shape=source.shape,
        target_shape=target.shape,
        n_partial_coastal_cells=int(partial.sum()),
        n_full_ocean_cells=int(full_ocean.sum()),
        n_all_land_cells=int(all_land.sum()),
        ocean_coverage=coverage,
        fracarea_values=out_frac,
        destarea_values=out_dest,
        fracarea_reference=ref_frac,
        destarea_reference=ref_dest,
        fracarea_max_coastal_err_k=frac_max_err,
        destarea_max_coastal_err_k=dest_max_err,
        fracarea_coastal_bias_k=frac_bias,
        destarea_coastal_bias_k=dest_bias,
        fracarea_integral_rel_err=abs(frac_integral - src_integral) / denom,
        destarea_integral_rel_err=abs(dest_integral - src_integral) / denom,
    )


def evaluate_mur_sst_case(
    case: EstateCase,
    *,
    methods: Sequence[ExtendedMethod] = MUR_SST_EVAL_METHODS,
    mask_policies: Sequence[MaskPolicy] = MUR_SST_MASK_POLICIES,
) -> list[MurSstMethodEval]:
    """Evaluate one MUR SST case across ``{nearest, bilinear, bicubic/patch, conservative}``.

    Conservative runs under every requested ``mask_policy`` (default both
    ``FRACAREA`` and ``DESTAREA``); point/higher-order operators run with the
    explicit ocean ``src_mask`` so land/ice cells never bleed into ocean stencils.
    """
    if case.estate != ESTATE:
        raise ValueError(f"expected estate {ESTATE!r}, got {case.estate!r}")
    if case.semantics != QUANTITY_CLASS:
        raise ValueError(
            f"expected smooth_intensive semantics {QUANTITY_CLASS!r}, got {case.semantics!r}"
        )
    if case.units != UNITS:
        raise ValueError(f"expected Kelvin units {UNITS!r}, got {case.units!r}")

    src_mask = np.isfinite(case.coarse)
    if not src_mask.any():
        raise ValueError(f"case {case.config_id} has no valid open-ocean source cells")
    filled_src = np.where(src_mask, case.coarse, 0.0)
    src_weights = case.source.cell_areas_km2
    dst_weights = case.target.cell_areas_km2
    scale_src = metrics.source_scale(case.coarse, mask=src_mask, weights=src_weights)

    is_coarsening = case.operation_direction == "coarsening"
    if is_coarsening:
        ref_frac, coverage = masked_spherical_overlap_average(
            case.coarse, case.source, case.target, mask_policy="fracarea"
        )
        ref_dest, _ = masked_spherical_overlap_average(
            case.coarse, case.source, case.target, mask_policy="destarea"
        )
        ocean_target_mask = coverage > 1e-12
        partial_mask = (coverage > 1e-6) & (coverage < 1.0 - 1e-6)
    else:
        ref_frac = case.reference
        ref_dest = case.reference
        ocean_target_mask = np.isfinite(case.reference)
        partial_mask = np.zeros(case.target.shape, dtype=bool)

    src_integral = float(np.sum(filled_src * src_mask * src_weights))
    integral_denom = max(abs(src_integral), _TINY)
    factor = int(case.attributes.get("factor", 1))
    regime = str(case.attributes.get("regime", "unknown"))

    rows: list[MurSstMethodEval] = []
    for method in methods:
        policies: tuple[MaskPolicy, ...] = (
            tuple(mask_policies) if method == "conservative" else ("fracarea",)
        )
        for policy in policies:
            res = regrid_timed(
                method,
                filled_src,
                case.source,
                case.target,
                mask_policy=policy,
                src_mask=src_mask,
            )
            pred = res.values
            is_destarea = method == "conservative" and policy == "destarea"
            reference = ref_dest if is_destarea else ref_frac
            valid_score = np.isfinite(reference) & np.isfinite(pred)
            if valid_score.any():
                rmse_val = metrics.rmse(pred, reference, valid_score, dst_weights)
                mae_val = metrics.mae(pred, reference, valid_score, dst_weights)
                bias_val = metrics.bias(pred, reference, valid_score, dst_weights)
                nrmse_val = metrics.nrmse(pred, reference, scale_src, valid_score, dst_weights)
            else:
                rmse_val = mae_val = bias_val = nrmse_val = float("nan")

            partial_scored = partial_mask & np.isfinite(pred) & np.isfinite(reference)
            if partial_scored.any():
                coastal_max_err = float(
                    np.max(np.abs(pred[partial_scored] - reference[partial_scored]))
                )
                intensive_coastal_bias = float(
                    np.mean(pred[partial_scored] - ref_frac[partial_scored])
                )
            else:
                coastal_max_err = float("nan")
                intensive_coastal_bias = float("nan")

            dst_integral = float(np.nansum(pred * dst_weights))
            integral_rel_err = abs(dst_integral - src_integral) / integral_denom
            unmapped_ocean = ocean_target_mask & ~np.isfinite(pred)
            unmapped_ocean_frac = (
                float(unmapped_ocean.sum() / ocean_target_mask.sum())
                if ocean_target_mask.any()
                else 0.0
            )
            rows.append(
                MurSstMethodEval(
                    config_id=case.config_id,
                    geometry=case.geometry,
                    operation_direction=case.operation_direction,
                    factor=factor,
                    regime=regime,
                    method=method,
                    mask_policy=policy,
                    scale_src=scale_src,
                    rmse=rmse_val,
                    mae=mae_val,
                    bias=bias_val,
                    nrmse=nrmse_val,
                    coastal_partial_cells=int(partial_mask.sum()),
                    coastal_max_abs_err_k=coastal_max_err,
                    intensive_coastal_bias_k=intensive_coastal_bias,
                    masked_integral_rel_err=integral_rel_err,
                    unmapped_ocean_frac=unmapped_ocean_frac,
                    wall_time_ms=res.apply_s * 1000.0,
                    peak_rss_mb=_peak_rss_mb(),
                )
            )
    return rows


def evaluate_mur_sst_suite(
    cases: Sequence[EstateCase],
    *,
    methods: Sequence[ExtendedMethod] = MUR_SST_EVAL_METHODS,
    mask_policies: Sequence[MaskPolicy] = MUR_SST_MASK_POLICIES,
) -> pd.DataFrame:
    """Evaluate a sequence of MUR SST cases and return a tidy comparison DataFrame."""
    records: list[dict[str, object]] = []
    for case in cases:
        for row in evaluate_mur_sst_case(
            case, methods=methods, mask_policies=mask_policies
        ):
            records.append(row.__dict__)
    return pd.DataFrame(records)


def _infer_bounds_from_field(field: xr.DataArray, region: str) -> NormalizedRegionalBounds:
    lat = np.asarray(field["lat"].values, dtype=np.float64)
    lon = np.asarray(field["lon"].values, dtype=np.float64)
    lat_edges = cell_edges(lat)
    lon_edges = cell_edges(lon)
    raw = RegionalBounds(
        region=region,
        lat_min=float(max(-90.0, lat_edges[0])),
        lat_max=float(min(90.0, lat_edges[-1])),
        lon_min=float(lon_edges[0]),
        lon_max=float(lon_edges[-1]),
    )
    return normalize_subset_bounds(raw)


def build_mur_sst_cases(
    guard: Wave1HoldoutGuard,
    field: xr.DataArray,
    *,
    region: str,
    timestamp: datetime,
    identity: str,
    geometries: Sequence[Geometry] = MUR_SST_GEOMETRIES,
    bounds: SpatialWindow | RegionalBounds | NormalizedRegionalBounds | None = None,
) -> list[EstateCase]:
    """Build Wave-1 MUR SST ``EstateCase`` instances from a decoded Kelvin SST field.

    Checks :class:`Wave1HoldoutGuard` (product scope, spatial separation >= 400 km,
    and temporal buffer >= 7 days) before cropping or constructing any case.
    """
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware (UTC)")
    utc_time = timestamp.astimezone(UTC)

    canonical = _canonical_sst_field(field)
    effective_bounds = (
        normalize_subset_bounds(bounds)
        if bounds is not None
        else _infer_bounds_from_field(canonical, region)
    )
    normalized = check_wave1_guard(guard, effective_bounds, utc_time)

    # Crop on continuous longitude bounds (works cleanly for antimeridian-stitched fields too).
    crop_box = SpatialWindow(
        region=normalized.region,
        lat_min=normalized.lat_min,
        lat_max=normalized.lat_max,
        lon_min=normalized.lon_min_continuous,
        lon_max=normalized.lon_max_continuous,
    )
    cropped = crop_window(canonical, crop_box)
    stats = classify_mur_sst_regime(cropped)

    lcm = 1
    for geom in geometries:
        lcm = math.lcm(lcm, geom.factor)
    ny = cropped.sizes["lat"] - cropped.sizes["lat"] % lcm
    nx = cropped.sizes["lon"] - cropped.sizes["lon"] % lcm
    if ny < lcm or nx < lcm:
        raise ValueError(
            f"cropped MUR SST field {dict(cropped.sizes)} is too small for geometry LCM {lcm}"
        )

    raw_cases = product_cases(
        estate=ESTATE,
        product=PRODUCT,
        region=normalized.region,
        timestamp=utc_time,
        field=cropped,
        units=UNITS,
        variable=str(cropped.name or DEFAULT_VARIABLE),
        identity=identity,
        geometries=geometries,
        family=wave1_monthly_family(PRODUCT, normalized.region, utc_time),
        semantics=QUANTITY_CLASS,
        src_crs="EPSG:4326",
        dst_crs="EPSG:4326",
        src_datum="WGS84",
        dst_datum="WGS84",
    )

    enriched: list[EstateCase] = []
    for case in raw_cases:
        attrs = dict(case.attributes)
        attrs.update(
            {
                "regime": stats.regime,
                "ocean_fraction": stats.ocean_fraction,
                "land_ice_fraction": stats.land_ice_fraction,
                "coastal_boundary_fraction": stats.coastal_boundary_fraction,
                "gradient_p50_k_per_km": stats.gradient_p50_k_per_km,
                "gradient_p95_k_per_km": stats.gradient_p95_k_per_km,
                "gradient_max_k_per_km": stats.gradient_max_k_per_km,
                "crosses_antimeridian": int(normalized.crosses_antimeridian),
            }
        )
        enriched.append(
            EstateCase(
                estate=case.estate,
                config_id=case.config_id,
                family=case.family,
                variable=case.variable,
                units=case.units,
                semantics=case.semantics,
                source=case.source,
                target=case.target,
                coarse=case.coarse,
                reference=case.reference,
                geometry=case.geometry,
                src_grid_kind=case.src_grid_kind,
                dst_grid_kind=case.dst_grid_kind,
                reference_provenance=case.reference_provenance,
                identity=case.identity,
                vacuous_methods=case.vacuous_methods,
                attributes=attrs,
                src_crs=case.src_crs,
                dst_crs=case.dst_crs,
                src_datum=case.src_datum,
                dst_datum=case.dst_datum,
            )
        )
    return enriched


def cases_for_day(
    guard: Wave1HoldoutGuard,
    bounds: SpatialWindow | RegionalBounds | NormalizedRegionalBounds,
    day: date,
    cache_dir: str | Path,
    *,
    opener: Opener | None = None,
    cmr_opener: Opener | None = None,
    geometries: Sequence[Geometry] = MUR_SST_GEOMETRIES,
) -> list[EstateCase]:
    """Fetch (or read from cache), decode, and build MUR SST estate cases for one UTC day."""
    fetched = fetch_mur_sst_subset(
        guard,
        bounds,
        day,
        cache_dir,
        opener=opener,
        cmr_opener=cmr_opener,
    )
    timestamp = datetime.combine(day, time.min, tzinfo=UTC)
    return build_mur_sst_cases(
        guard,
        fetched.field,
        region=fetched.bounds.region,
        timestamp=timestamp,
        identity=fetched.identity,
        geometries=geometries,
        bounds=fetched.bounds,
    )


def write_mur_sst_estate(
    out_dir: str | Path,
    cases: Sequence[EstateCase],
    *,
    sweep_id: str = "wave1-mur-sst",
    seed: int = 0,
    timing_repeats: int = 1,
    cases_per_shard: int = 32,
    rows_per_label_shard: int = 50_000,
    pair_format: Literal["nc", "zarr"] = "nc",
    notes: str = "",
    preregistration_sha256: str | None = None,
    write_extended_eval: bool = True,
) -> MurSstExportResult:
    """Write sharded Schema 0.8 MUR SST outputs (< 500 objects) via :class:`EstateWriter`.

    When ``write_extended_eval`` is True (default), also writes
    ``mur_sst_extended_eval.parquet`` containing the explicit
    ``{nearest, bilinear, bicubic, conservative}`` x ``{fracarea, destarea}``
    coastal/frontal evaluation table while enforcing the ``< 500`` object budget.
    """
    case_list = list(cases)
    if not case_list:
        raise ValueError("write_mur_sst_estate requires at least one MUR SST EstateCase")
    for case in case_list:
        if case.estate != ESTATE:
            raise ValueError(f"expected estate {ESTATE!r}, got {case.estate!r}")
        if case.semantics != QUANTITY_CLASS:
            raise ValueError(
                f"expected smooth_intensive semantics {QUANTITY_CLASS!r}, got {case.semantics!r}"
            )
        if case.units != UNITS:
            raise ValueError(f"expected Kelvin units {UNITS!r}, got {case.units!r}")

    writer = EstateWriter(
        out_dir,
        sweep_id=sweep_id,
        generator="terraroute.study.estates.mur_sst_cases",
        seed=seed,
        timing_repeats=timing_repeats,
        notes=notes,
        preregistration_sha256=preregistration_sha256,
        schema_version=SCHEMA_VERSION_08,
        sharded=True,
        cases_per_shard=cases_per_shard,
        rows_per_label_shard=rows_per_label_shard,
        pair_format=pair_format,
    )
    export_dir = writer.write(case_list)

    eval_df: pd.DataFrame | None = None
    eval_path: Path | None = None
    if write_extended_eval:
        eval_df = evaluate_mur_sst_suite(case_list)
        eval_path = export_dir / "mur_sst_extended_eval.parquet"
        eval_df.to_parquet(eval_path, index=False, compression="snappy")

    n_objects = sum(1 for p in export_dir.rglob("*") if p.is_file())
    if n_objects >= MAX_ESTATE_OBJECTS:
        raise RuntimeError(
            f"MUR SST sharded estate wrote {n_objects} objects, reaching or exceeding "
            f"MAX_ESTATE_OBJECTS={MAX_ESTATE_OBJECTS}"
        )

    return MurSstExportResult(
        export_dir=export_dir,
        n_cases=len(case_list),
        n_objects=n_objects,
        extended_eval_path=eval_path,
        extended_eval=eval_df,
    )


__all__ = [
    "COASTAL_LAND_FRACTION_MIN",
    "ESTATE",
    "FRONTAL_GRADIENT_P95_K_PER_KM",
    "MUR_SST_EVAL_METHODS",
    "MUR_SST_FACTORS",
    "MUR_SST_GEOMETRIES",
    "MUR_SST_MASK_POLICIES",
    "CoastalMaskComparison",
    "MurSstExportResult",
    "MurSstMethodEval",
    "MurSstRegimeStats",
    "RegimeTag",
    "build_mur_sst_cases",
    "cases_for_day",
    "classify_mur_sst_regime",
    "compare_fracarea_vs_destarea",
    "evaluate_mur_sst_case",
    "evaluate_mur_sst_suite",
    "masked_spherical_overlap_average",
    "write_mur_sst_estate",
]
