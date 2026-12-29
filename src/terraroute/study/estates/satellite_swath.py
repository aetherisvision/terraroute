"""Wave-1 GOES-18/19 ABI geostationary and VIIRS polar swath Schema 0.8 estate builder.

Generates stratified, offline-reproducible satellite benchmark cases directly on
top of :mod:`terraroute.study.operators.geos`,
:mod:`terraroute.study.operators.parallax`,
:mod:`terraroute.study.operators.swath`, and
:mod:`terraroute.study.operators.satellite`, writing sharded Schema 0.8 outputs
(``< 500`` GCS objects) via :class:`~terraroute.study.estates.writer.EstateWriter`
alongside a family-disjoint ``split_assignments.csv`` sidecar spanning
``train``, ``validation``, ``calibration``, and held-out ``test`` splits.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from terraroute.data.contract import MAX_ESTATE_OBJECTS
from terraroute.data.family_split import validate_split_coverage, write_split_assignments
from terraroute.data.products.common import shifted_edges
from terraroute.logging_utils import configure_structured_logging
from terraroute.study.estates.cases import EstateCase
from terraroute.study.estates.writer import SCHEMA_VERSION_08, EstateWriter
from terraroute.study.operators.geographic import GeoGrid
from terraroute.study.operators.geos import (
    GOES_18_WEST_LON_DEG,
    GOES_19_EAST_LON_DEG,
    GOES_PERSPECTIVE_HEIGHT_M,
    GRS80_SEMI_MAJOR_M,
    GRS80_SEMI_MINOR_M,
    GeosGrid,
    SatelliteName,
)
from terraroute.study.operators.satellite import (
    SensorFamily,
    regrid_satellite,
    satellite_distortion_covariates,
)
from terraroute.study.operators.swath import SwathGrid, SwathMethod

ESTATE: Literal["satellite-swath"] = "satellite-swath"
DEFAULT_N_SATELLITE_CASES = 256
"""Default case/family count (128 train / 44 validation / 44 calibration / 40 test)."""

SPLIT_NAMES: tuple[str, ...] = ("train", "validation", "calibration", "test")
VzaBand = Literal["low_vza", "mid_vza", "high_vza"]
SatelliteOperation = Literal["coarsening-f2", "refinement-f2", "shifted"]

GOES_CLOUD_TOP_HEIGHTS_M: tuple[float, ...] = (0.0, 4_000.0, 8_000.0, 12_000.0)
"""Stratified cloud-top height levels (metres) for GOES-18/19 ABI parallax draws."""

GOES_VZA_SECTORS: dict[VzaBand, tuple[tuple[float, float], tuple[float, float]]] = {
    "low_vza": ((-0.030, 0.030), (0.025, 0.065)),
    "mid_vza": ((-0.075, -0.015), (0.055, 0.095)),
    "high_vza": ((-0.105, -0.045), (0.075, 0.115)),
}
"""Fixed-grid ABI ``(x_bounds_rad, y_bounds_rad)`` sectors spanning low, mid, and high VZA."""

SATELLITE_OPERATIONS: tuple[SatelliteOperation, ...] = (
    "coarsening-f2",
    "refinement-f2",
    "shifted",
)
SATELLITE_RESAMPLE_METHODS: tuple[SwathMethod, ...] = ("nearest", "gaussian", "idw")

GOES_19_PROJ4 = (
    f"+proj=geos +h={GOES_PERSPECTIVE_HEIGHT_M} +lon_0={GOES_19_EAST_LON_DEG} "
    f"+sweep=x +a={GRS80_SEMI_MAJOR_M} +b={GRS80_SEMI_MINOR_M} +units=m +no_defs"
)
GOES_18_PROJ4 = (
    f"+proj=geos +h={GOES_PERSPECTIVE_HEIGHT_M} +lon_0={GOES_18_WEST_LON_DEG} "
    f"+sweep=x +a={GRS80_SEMI_MAJOR_M} +b={GRS80_SEMI_MINOR_M} +units=m +no_defs"
)

_LOGGER = logging.getLogger("terraroute.estates.satellite_swath")


@dataclass(frozen=True)
class SatelliteSwathCaseSpec:
    """Deterministic specification for one GOES-18/19 ABI or VIIRS swath benchmark family."""

    index: int
    family: str
    config_id: str
    split: str
    sensor_family: SensorFamily
    satellite: str
    operation: SatelliteOperation
    resample_method: SwathMethod
    seed: int
    vza_band: VzaBand | None = None
    cloud_top_height_m: float = 0.0
    center_lat_deg: float = 38.0
    center_lon_deg: float = -97.5
    track_heading_deg: float = -12.0
    swath_half_angle_deg: float = 54.0

    def sha256(self) -> str:
        """Return a stable SHA-256 identity digest for this case specification."""
        payload = json.dumps(self.__dict__, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class SatelliteSwathExportResult:
    """Summary of a published sharded Schema 0.8 satellite-swath estate export."""

    export_dir: Path
    n_cases: int
    n_objects: int
    split_family_counts: dict[str, int]
    sensor_counts: dict[str, int]


def allocate_satellite_splits(n_cases: int) -> tuple[str, ...]:
    """Deterministically assign ``n_cases`` families across train/val/cal/test.

    For ``n_cases == 256`` (default), allocates exactly:
    ``128 train / 44 validation / 44 calibration / 40 test`` families, ensuring
    ``>= 40`` validation families, ``>= 40`` calibration families
    (well above ``WAVE1_MIN_CALIBRATION_FAMILIES = 30``), and ``>= 40``
    held-out test families for Stage E5 confirmatory evaluation.

    Args:
        n_cases: Total number of distinct satellite families (must be ``>= 4``).

    Returns:
        Tuple of split names of length ``n_cases``.

    Raises:
        ValueError: If ``n_cases < 4``.
    """
    if isinstance(n_cases, bool) or not isinstance(n_cases, int) or n_cases < 4:
        raise ValueError(f"n_cases must be an integer >= 4, got {n_cases!r}")

    if n_cases == DEFAULT_N_SATELLITE_CASES:
        counts = {"train": 128, "validation": 44, "calibration": 44, "test": 40}
    else:
        n_val = max(1, round(n_cases * 44 / 256))
        n_cal = max(1, round(n_cases * 44 / 256))
        n_test = max(1, round(n_cases * 40 / 256))
        while n_val + n_cal + n_test >= n_cases:
            if n_test > 1:
                n_test -= 1
            elif n_cal > 1:
                n_cal -= 1
            else:
                n_val -= 1
        n_train = n_cases - n_val - n_cal - n_test
        counts = {"train": n_train, "validation": n_val, "calibration": n_cal, "test": n_test}

    # Emit contiguous blocks per split so alternating GOES/VIIRS indices balance
    # both sensor families evenly inside every split.
    assignments: list[str] = []
    for split_name in SPLIT_NAMES:
        assignments.extend([split_name] * counts[split_name])
    return tuple(assignments)


def build_satellite_swath_specs(
    n_cases: int = DEFAULT_N_SATELLITE_CASES,
    *,
    seed: int = 20261228,
) -> list[SatelliteSwathCaseSpec]:
    """Build deterministic stratified GOES-18/19 ABI and VIIRS polar swath specs.

    Alternates geostationary (``geos``) and polar-swath (``swath``) sensors so
    every split receives an equal 50/50 balance of GOES-18/19 ABI and VIIRS
    families, while stratifying VZA sectors, cloud-top parallax heights, scan
    half-angles, orbital headings, and target grid operations.

    Args:
        n_cases: Number of distinct satellite families/cases to build (``>= 4``).
        seed: Deterministic NumPy RNG seed.

    Returns:
        List of :class:`SatelliteSwathCaseSpec` instances.
    """
    splits = allocate_satellite_splits(n_cases)
    rng = np.random.default_rng(seed)
    vza_bands: tuple[VzaBand, ...] = ("low_vza", "mid_vza", "high_vza")
    geos_sats: tuple[SatelliteName, ...] = ("goes19", "goes18")

    specs: list[SatelliteSwathCaseSpec] = []
    geos_idx = 0
    swath_idx = 0

    for idx, split_name in enumerate(splits):
        sensor: SensorFamily = "geos" if idx % 2 == 0 else "swath"
        operation = SATELLITE_OPERATIONS[idx % len(SATELLITE_OPERATIONS)]
        resample_method = SATELLITE_RESAMPLE_METHODS[(idx // 2) % len(SATELLITE_RESAMPLE_METHODS)]
        draw_seed = int(rng.integers(1, 2**31 - 1))

        if sensor == "geos":
            sat = geos_sats[geos_idx % len(geos_sats)]
            band = vza_bands[(geos_idx // len(geos_sats)) % len(vza_bands)]
            cth_m = GOES_CLOUD_TOP_HEIGHTS_M[
                (geos_idx // (len(geos_sats) * len(vza_bands))) % len(GOES_CLOUD_TOP_HEIGHTS_M)
            ]
            fam = f"sat-{sat}-{band}-{geos_idx:04d}"
            cfg = f"sat-{sat}-{band}-{operation}-{geos_idx:04d}"
            specs.append(
                SatelliteSwathCaseSpec(
                    index=idx,
                    family=fam,
                    config_id=cfg,
                    split=split_name,
                    sensor_family="geos",
                    satellite=sat,
                    operation=operation,
                    resample_method=resample_method,
                    seed=draw_seed,
                    vza_band=band,
                    cloud_top_height_m=float(cth_m),
                )
            )
            geos_idx += 1
        else:
            center_lat = float(rng.uniform(22.0, 62.0))
            center_lon = float(rng.uniform(-145.0, -65.0))
            heading = float(rng.uniform(-22.0, 22.0))
            half_angle = float(rng.uniform(42.0, 56.28))
            fam = f"sat-viirs-{swath_idx:04d}"
            cfg = f"sat-viirs-{operation}-{swath_idx:04d}"
            specs.append(
                SatelliteSwathCaseSpec(
                    index=idx,
                    family=fam,
                    config_id=cfg,
                    split=split_name,
                    sensor_family="swath",
                    satellite="viirs",
                    operation=operation,
                    resample_method=resample_method,
                    seed=draw_seed,
                    center_lat_deg=center_lat,
                    center_lon_deg=center_lon,
                    track_heading_deg=heading,
                    swath_half_angle_deg=half_angle,
                )
            )
            swath_idx += 1

    return specs


def _analytic_brightness_temperature_k(
    lon_deg: np.ndarray,
    lat_deg: np.ndarray,
    *,
    lon_bounds: tuple[float, float],
    lat_bounds: tuple[float, float],
    seed: int,
) -> np.ndarray:
    """Evaluate a smooth multi-scale analytic brightness temperature field (K).

    Produces realistic cloud-top / surface radiometric temperature structure in
    ``~235-295 K`` with deterministic spectral harmonics over normalised domain
    coordinates ``(u, v) in [0, 1]^2``.
    """
    rng = np.random.default_rng(seed)
    span_lon = max(lon_bounds[1] - lon_bounds[0], 1e-6)
    span_lat = max(lat_bounds[1] - lat_bounds[0], 1e-6)
    u = (np.asarray(lon_deg, dtype=float) - lon_bounds[0]) / span_lon
    v = (np.asarray(lat_deg, dtype=float) - lat_bounds[0]) / span_lat

    base_k = float(rng.uniform(255.0, 282.0))
    beta = float(rng.uniform(2.0, 3.8))
    aniso = float(rng.uniform(0.7, 1.5))
    stretch = np.sqrt(aniso)

    field = np.zeros_like(u, dtype=float)
    norm_sq = 0.0
    modes: list[tuple[int, int, float, float, float]] = []
    for i in range(1, 5):
        for j in range(1, 5):
            k_mag = float(np.hypot(stretch * i, j / stretch))
            amp = k_mag ** (-beta / 2.0)
            px = float(rng.uniform(0.0, 2.0 * np.pi))
            py = float(rng.uniform(0.0, 2.0 * np.pi))
            modes.append((i, j, amp, px, py))
            norm_sq += amp * amp

    scale = 18.0 / np.sqrt(max(norm_sq, 1e-12))
    for i, j, amp, px, py in modes:
        field = field + (amp * scale) * np.sin(2.0 * np.pi * i * u + px) * np.cos(
            2.0 * np.pi * j * v + py
        )
    return base_k + field


def _build_operation_grids(
    lon_bounds: tuple[float, float],
    lat_bounds: tuple[float, float],
    operation: SatelliteOperation,
) -> tuple[GeoGrid, GeoGrid, tuple[str, ...]]:
    """Construct ``(source_grid, target_grid, vacuous_methods)`` for ``operation``."""
    lon0, lon1 = lon_bounds
    lat0, lat1 = lat_bounds
    if operation == "coarsening-f2":
        source = GeoGrid(np.linspace(lon0, lon1, 17), np.linspace(lat0, lat1, 17))
        target = GeoGrid(np.linspace(lon0, lon1, 9), np.linspace(lat0, lat1, 9))
        return source, target, ()
    if operation == "refinement-f2":
        source = GeoGrid(np.linspace(lon0, lon1, 9), np.linspace(lat0, lat1, 9))
        target = GeoGrid(np.linspace(lon0, lon1, 17), np.linspace(lat0, lat1, 17))
        return source, target, ()
    # operation == "shifted": reference is independent analytic truth (not self-reference),
    # so conservative is discriminating rather than vacuous.
    src_lon = np.linspace(lon0, lon1, 13)
    src_lat = np.linspace(lat0, lat1, 13)
    source = GeoGrid(src_lon, src_lat)
    target = GeoGrid(shifted_edges(src_lon), shifted_edges(src_lat))
    return source, target, ()


def _interior_lon_lat_bounds(
    lon_deg: np.ndarray,
    lat_deg: np.ndarray,
    valid_mask: np.ndarray,
    *,
    low_pct: float = 20.0,
    high_pct: float = 80.0,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Compute a strictly interior rectangular ``(lon_bounds, lat_bounds)`` box."""
    valid_lon = lon_deg[valid_mask]
    valid_lat = lat_deg[valid_mask]
    if valid_lon.size < 4:
        raise RuntimeError("satellite footprint has too few valid pixels to build target domain")
    lon0 = float(np.percentile(valid_lon, low_pct))
    lon1 = float(np.percentile(valid_lon, high_pct))
    lat0 = float(np.percentile(valid_lat, low_pct))
    lat1 = float(np.percentile(valid_lat, high_pct))
    if not (lon0 < lon1 and lat0 < lat1):
        raise RuntimeError("degenerate satellite interior footprint bounds")
    return (lon0, lon1), (lat0, lat1)


def _fill_isolated_nans(arr: np.ndarray) -> np.ndarray:
    """Replace any isolated unmapped edge NaNs with the finite median so metrics stay finite."""
    finite = np.isfinite(arr)
    if not finite.any():
        raise RuntimeError("satellite regrid produced an all-NaN source field")
    if finite.all():
        return arr
    median_val = float(np.median(arr[finite]))
    return np.where(finite, arr, median_val)


def _build_geos_case(spec: SatelliteSwathCaseSpec) -> EstateCase:
    """Build one GOES-18/19 ABI geostationary benchmark ``EstateCase``."""
    assert spec.vza_band is not None
    x_bounds, y_bounds = GOES_VZA_SECTORS[spec.vza_band]
    sat_name: SatelliteName = "goes19" if spec.satellite == "goes19" else "goes18"
    geos_grid = GeosGrid.abi_sector(
        satellite=sat_name,
        x_bounds_rad=x_bounds,
        y_bounds_rad=y_bounds,
        n_x=28,
        n_y=28,
    )
    lon_deg, lat_deg, on_disk = geos_grid.lon_lat_centers()
    lon_bounds, lat_bounds = _interior_lon_lat_bounds(lon_deg, lat_deg, on_disk)
    source_grid, target_grid, vacuous = _build_operation_grids(
        lon_bounds, lat_bounds, spec.operation
    )

    covariates = satellite_distortion_covariates(
        geos_grid, cloud_top_height_m=spec.cloud_top_height_m
    )
    sat_bt = np.where(
        on_disk,
        _analytic_brightness_temperature_k(
            np.where(on_disk, lon_deg, lon_bounds[0]),
            np.where(on_disk, lat_deg, lat_bounds[0]),
            lon_bounds=lon_bounds,
            lat_bounds=lat_bounds,
            seed=spec.seed,
        ),
        np.nan,
    )
    report = regrid_satellite(
        sat_bt,
        geos_grid,
        source_grid,
        method=spec.resample_method,
        cloud_top_height_m=spec.cloud_top_height_m,
    )
    coarse = _fill_isolated_nans(report.regrid_result.values)

    tgt_lon, tgt_lat = np.meshgrid(target_grid.lon_centers, target_grid.lat_centers)
    reference = _analytic_brightness_temperature_k(
        tgt_lon,
        tgt_lat,
        lon_bounds=lon_bounds,
        lat_bounds=lat_bounds,
        seed=spec.seed,
    )

    vza_arr = np.asarray(covariates["viewing_zenith_deg"], dtype=float)
    stretch_arr = np.asarray(covariates["limb_area_stretch"], dtype=float)
    elong_arr = np.asarray(covariates["footprint_elongation"], dtype=float)
    src_crs = GOES_19_PROJ4 if sat_name == "goes19" else GOES_18_PROJ4

    attrs: dict[str, str | int | float] = {
        "sensor_family": "geos",
        "satellite": sat_name,
        "vza_band": spec.vza_band,
        "resample_method": spec.resample_method,
        "vza_mean_deg": float(np.nanmean(vza_arr)),
        "vza_max_deg": float(np.nanmax(vza_arr)),
        "limb_area_stretch_max": float(np.nanmax(stretch_arr)),
        "footprint_elongation_max": float(np.nanmax(elong_arr)),
        "off_disk_fraction": float(covariates["off_disk_fraction"]),
        "cloud_top_height_m": float(spec.cloud_top_height_m),
        "parallax_max_shift_m": float(covariates["parallax_max_shift_m"]),
        "occlusion_fold_fraction": float(covariates["occlusion_fold_fraction"]),
        "mapped_target_fraction": float(report.mapped_target_fraction),
        "split": spec.split,
        "std_coarse": float(np.std(coarse)),
        "activity_class": "active",
    }
    return EstateCase(
        estate=ESTATE,
        config_id=spec.config_id,
        family=spec.family,
        variable="abi_bt_ir",
        units="K",
        semantics="smooth_intensive",
        source=source_grid,
        target=target_grid,
        coarse=coarse,
        reference=reference,
        geometry=spec.operation,
        src_grid_kind="geos-abi-fixed-grid",
        dst_grid_kind="rectilinear-target",
        reference_provenance="analytic-exact",
        identity=f"terraroute-satellite-swath/{spec.sha256()}",
        vacuous_methods=vacuous,
        attributes=attrs,
        src_crs=src_crs,
        dst_crs="EPSG:4326",
        src_datum="GRS80",
        dst_datum="WGS84",
    )


def _build_viirs_case(spec: SatelliteSwathCaseSpec) -> EstateCase:
    """Build one polar-orbiting VIIRS swath benchmark ``EstateCase``."""
    swath = SwathGrid.synthetic_viirs_swath(
        n_scans=3,
        detectors_per_scan=8,
        n_across=33,
        center_lat_deg=spec.center_lat_deg,
        center_lon_deg=spec.center_lon_deg,
        track_heading_deg=spec.track_heading_deg,
        swath_half_angle_deg=spec.swath_half_angle_deg,
        nadir_along_spacing_km=12.0,
        include_bowtie_deletion=True,
        name=f"viirs_{spec.index:04d}",
    )
    valid = (
        swath.valid_mask
        if swath.valid_mask is not None
        else (np.isfinite(swath.lon_deg) & np.isfinite(swath.lat_deg))
    )
    lon_bounds, lat_bounds = _interior_lon_lat_bounds(
        swath.lon_deg, swath.lat_deg, valid, low_pct=25.0, high_pct=75.0
    )
    source_grid, target_grid, vacuous = _build_operation_grids(
        lon_bounds, lat_bounds, spec.operation
    )

    covariates = satellite_distortion_covariates(swath)
    swath_bt = np.where(
        valid,
        _analytic_brightness_temperature_k(
            np.where(valid, swath.lon_deg, lon_bounds[0]),
            np.where(valid, swath.lat_deg, lat_bounds[0]),
            lon_bounds=lon_bounds,
            lat_bounds=lat_bounds,
            seed=spec.seed,
        ),
        np.nan,
    )
    report = regrid_satellite(
        swath_bt,
        swath,
        source_grid,
        method=spec.resample_method,
    )
    coarse = _fill_isolated_nans(report.regrid_result.values)

    tgt_lon, tgt_lat = np.meshgrid(target_grid.lon_centers, target_grid.lat_centers)
    reference = _analytic_brightness_temperature_k(
        tgt_lon,
        tgt_lat,
        lon_bounds=lon_bounds,
        lat_bounds=lat_bounds,
        seed=spec.seed,
    )

    attrs: dict[str, str | int | float] = {
        "sensor_family": "swath",
        "satellite": "viirs",
        "resample_method": spec.resample_method,
        "bowtie_fraction": float(covariates["bowtie_fraction"]),
        "max_widening_ratio": float(covariates["max_widening_ratio"]),
        "spacing_cv": float(covariates["spacing_cv"]),
        "valid_source_fraction": float(covariates["valid_fraction"]),
        "vza_max_deg": float(report.max_viewing_zenith_deg),
        "mapped_target_fraction": float(report.mapped_target_fraction),
        "swath_half_angle_deg": float(spec.swath_half_angle_deg),
        "track_heading_deg": float(spec.track_heading_deg),
        "split": spec.split,
        "std_coarse": float(np.std(coarse)),
        "activity_class": "active",
    }
    return EstateCase(
        estate=ESTATE,
        config_id=spec.config_id,
        family=spec.family,
        variable="viirs_bt_m15",
        units="K",
        semantics="smooth_intensive",
        source=source_grid,
        target=target_grid,
        coarse=coarse,
        reference=reference,
        geometry=spec.operation,
        src_grid_kind="viirs-curvilinear-swath",
        dst_grid_kind="rectilinear-target",
        reference_provenance="analytic-exact",
        identity=f"terraroute-satellite-swath/{spec.sha256()}",
        vacuous_methods=vacuous,
        attributes=attrs,
        src_crs="EPSG:4326",
        dst_crs="EPSG:4326",
        src_datum="WGS84",
        dst_datum="WGS84",
    )


def generate_satellite_swath_cases(
    n_cases: int = DEFAULT_N_SATELLITE_CASES,
    *,
    seed: int = 20261228,
) -> tuple[list[EstateCase], pd.DataFrame]:
    """Generate GOES-18/19 ABI + VIIRS polar swath cases and family split assignments.

    Args:
        n_cases: Total number of distinct satellite families/cases (default 256).
        seed: Deterministic NumPy RNG seed.

    Returns:
        Tuple ``(cases, split_assignments)`` where ``split_assignments`` has
        columns ``config_id``, ``family_key``, and ``split`` covering
        ``train``, ``validation``, ``calibration``, and ``test`` with zero
        cross-split family overlap.
    """
    specs = build_satellite_swath_specs(n_cases=n_cases, seed=seed)
    cases: list[EstateCase] = []
    split_rows: list[dict[str, str]] = []
    for spec in specs:
        case = _build_geos_case(spec) if spec.sensor_family == "geos" else _build_viirs_case(spec)
        cases.append(case)
        split_rows.append(
            {
                "config_id": case.config_id,
                "family_key": case.family,
                "split": spec.split,
            }
        )
    split_df = pd.DataFrame(split_rows)
    validate_split_coverage([c.config_id for c in cases], split_df)
    return cases, split_df


def write_satellite_swath_estate(
    out_dir: str | Path,
    cases: Sequence[EstateCase],
    split_assignments: pd.DataFrame,
    *,
    sweep_id: str = "wave1-satellite-swath",
    seed: int = 20261228,
    timing_repeats: int = 1,
    cases_per_shard: int = 32,
    rows_per_label_shard: int = 50_000,
    notes: str = (
        "Wave-1 GOES-18/19 ABI geostationary (limb + cloud-top parallax) and "
        "VIIRS polar swath (bowtie + off-nadir widening) benchmark estate."
    ),
    log_file: Path | str | None = None,
) -> SatelliteSwathExportResult:
    """Write a sharded Schema 0.8 satellite-swath estate strictly below 500 objects.

    Persists ``split_assignments.csv`` alongside the sharded Parquet labels and
    HDF5/NetCDF-CF pair shards so Stage E2-E4a, Stage E4b, and Stage E5 load
    disjoint ``train``/``validation``/``calibration``/``test`` splits cleanly.

    Args:
        out_dir: Destination estate directory (must not already exist).
        cases: Sequence of ``satellite-swath`` :class:`EstateCase` instances.
        split_assignments: DataFrame with ``config_id``, ``family_key``, ``split``.
        sweep_id: Canonical sweep identifier stamped in ``manifest.json``.
        seed: Reproducibility seed recorded in ``manifest.json``.
        timing_repeats: Number of timing repeats per ESMF operator measurement.
        cases_per_shard: Maximum cases packed into each NetCDF/HDF5 pair shard.
        rows_per_label_shard: Maximum label rows per Parquet shard.
        notes: Provenance notes written to ``manifest.json``.
        log_file: Optional rotating JSON log file path.

    Returns:
        :class:`SatelliteSwathExportResult` with object count and split summary.

    Raises:
        ValueError: If ``cases`` is empty, has wrong estate, or fails split coverage.
        RuntimeError: If the exported object count reaches ``MAX_ESTATE_OBJECTS``.
    """
    case_list = list(cases)
    if not case_list:
        raise ValueError("write_satellite_swath_estate requires at least one EstateCase")
    for case in case_list:
        if case.estate != ESTATE:
            raise ValueError(f"expected estate {ESTATE!r}, got {case.estate!r}")

    validate_split_coverage([c.config_id for c in case_list], split_assignments)

    writer = EstateWriter(
        out_dir,
        sweep_id=sweep_id,
        generator="terraroute.study.estates.satellite_swath",
        seed=seed,
        timing_repeats=timing_repeats,
        notes=notes,
        schema_version=SCHEMA_VERSION_08,
        sharded=True,
        cases_per_shard=cases_per_shard,
        rows_per_label_shard=rows_per_label_shard,
    )
    export_dir = writer.write(case_list)
    write_split_assignments(split_assignments, export_dir / "split_assignments.csv")

    n_objects = sum(1 for p in export_dir.rglob("*") if p.is_file())
    if n_objects >= MAX_ESTATE_OBJECTS:
        raise RuntimeError(
            f"satellite-swath sharded estate wrote {n_objects} objects >= "
            f"MAX_ESTATE_OBJECTS={MAX_ESTATE_OBJECTS}"
        )

    split_counts = {
        str(split_name): int(group["family_key"].nunique())
        for split_name, group in split_assignments.groupby("split", sort=True)
    }
    sensor_counts = dict(
        Counter(str(c.attributes.get("sensor_family", "unknown")) for c in case_list)
    )

    log = (
        configure_structured_logging("terraroute.estates.satellite_swath", log_file=log_file)
        if log_file is not None
        else _LOGGER
    )
    log.info(
        "Published sharded Schema 0.8 satellite-swath estate",
        extra={
            "event": "satellite_swath_estate_written",
            "n_cases": len(case_list),
            "n_objects": n_objects,
            "split_family_counts": split_counts,
            "sensor_counts": sensor_counts,
        },
    )

    return SatelliteSwathExportResult(
        export_dir=export_dir,
        n_cases=len(case_list),
        n_objects=n_objects,
        split_family_counts=split_counts,
        sensor_counts=sensor_counts,
    )


__all__ = [
    "DEFAULT_N_SATELLITE_CASES",
    "ESTATE",
    "GOES_18_PROJ4",
    "GOES_19_PROJ4",
    "GOES_CLOUD_TOP_HEIGHTS_M",
    "GOES_VZA_SECTORS",
    "SATELLITE_OPERATIONS",
    "SATELLITE_RESAMPLE_METHODS",
    "SPLIT_NAMES",
    "SatelliteOperation",
    "SatelliteSwathCaseSpec",
    "SatelliteSwathExportResult",
    "VzaBand",
    "allocate_satellite_splits",
    "build_satellite_swath_specs",
    "generate_satellite_swath_cases",
    "write_satellite_swath_estate",
]
