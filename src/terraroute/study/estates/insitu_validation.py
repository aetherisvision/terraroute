"""Public-domain federal in-situ sensitivity checks and cross-resolution coarsening.

Frames all in-situ checks strictly as support-matched or upper-bound physical
realism checks rather than unidentifiable single-gauge regridding truth:

1. **Dense USDA ARS Micronet clusters** (:func:`evaluate_dense_micronet_cluster`):
   groups co-located sub-grid gauges inside individual Stage IV / MRMS cells to
   measure empirical intra-cell sample variance (representativeness variance)
   directly alongside the cell-mean comparison.
2. **Single-station NOAA USCRN / NOAA SURFRAD checks**
   (:func:`evaluate_single_station_sensitivity`): explicitly stamps every record
   and aggregate with ``sensitivity_class="confounded_upper_bound"``,
   ``identifies_regridding_truth=False``, and
   ``variance_decomposition_identifiable=False``. Single-point vs. cell-mean
   discrepancy confounds regridding error, sub-grid representativeness variance,
   and product retrieval/model bias, so variance decomposition is mathematically
   unidentifiable from one gauge per cell.
3. **Cross-resolution coarsening (`1 km MRMS -> 4 km Stage IV`)**
   (:func:`evaluate_mrms_to_stage4_coarsening`): compares fine MRMS coarsened
   onto the 4 km Stage IV target grid directly at matched target support,
   avoiding product-to-gauge double-penalty bias.

Every entry point enforces :class:`Wave1HoldoutGuard` on spatial windows and
UTC timestamps and refuses restricted state Mesonets, MUR-assimilated ocean
buoys, naive timestamps, and MUR SST in-situ point checks.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from importlib import import_module
from typing import Literal

import numpy as np

from terraroute.data.contract import QuantityClass
from terraroute.data.products.common import SpatialWindow
from terraroute.data.products.insitu_federal import (
    LICENSE_CLASS_PUBLIC_DOMAIN,
    InSituObservation,
    RestrictedNetworkError,
    require_public_domain_network,
    require_utc_timestamp,
)
from terraroute.eval import metrics
from terraroute.study.holdout_wave1 import Wave1HoldoutGuard
from terraroute.study.operators.geographic import ExtendedMethod, GeoGrid, MaskPolicy
from terraroute.study.operators.projected import GridLike, ProjectedGrid, regrid_projected_timed

SENSITIVITY_DENSE_CLUSTER: Literal["support_matched_dense_cluster"] = (
    "support_matched_dense_cluster"
)
SENSITIVITY_CONFOUNDED_UPPER_BOUND: Literal["confounded_upper_bound"] = "confounded_upper_bound"
SENSITIVITY_CROSS_RESOLUTION: Literal["support_matched_cross_resolution"] = (
    "support_matched_cross_resolution"
)

SINGLE_STATION_ALLOWED_NETWORKS: frozenset[str] = frozenset({"noaa_uscrn", "noaa_surfrad"})
PROHIBITED_INSITU_GRID_PRODUCTS: frozenset[str] = frozenset({"mur_sst"})

_TINY = float(np.finfo(np.float64).tiny)


@dataclass(frozen=True)
class CellClusterSummary:
    """Empirical intra-cell representativeness summary for one grid cell."""

    cell_index: tuple[int, int]
    cell_center_lat_deg: float
    cell_center_lon_deg: float
    n_gauges_total: int
    n_gauges_valid: int
    gauge_ids: tuple[str, ...]
    gauge_mean: float
    intra_cell_variance: float
    intra_cell_std: float
    representativeness_se: float
    grid_value: float
    cell_mean_error: float
    abs_cell_mean_error: float


@dataclass(frozen=True)
class DenseClusterSensitivityResult:
    """Support-matched dense USDA ARS Micronet cluster evaluation."""

    network: Literal["usda_ars_micronets"]
    watershed: str
    product: str
    method: str
    region: str
    timestamp_utc: datetime
    license_class: Literal["public_domain_federal"]
    sensitivity_class: Literal["support_matched_dense_cluster"]
    n_cells_evaluated: int
    n_cells_insufficient_gauges: int
    n_gauges_used: int
    n_gauges_missing_or_qc_failed: int
    mean_intra_cell_variance: float
    pooled_intra_cell_std: float
    cell_mean_rmse: float
    cell_mean_mae: float
    cell_mean_bias: float
    excess_rmse_over_sampling_se: float
    cells: tuple[CellClusterSummary, ...]
    scope_note: str


@dataclass(frozen=True)
class StationComparisonRecord:
    """One single-station point-to-cell comparison (confounded upper bound only)."""

    station_id: str
    network: str
    lat_deg: float
    lon_deg: float
    cell_index: tuple[int, int]
    station_value: float
    grid_value: float
    discrepancy: float
    abs_discrepancy: float
    sensitivity_class: Literal["confounded_upper_bound"] = SENSITIVITY_CONFOUNDED_UPPER_BOUND


@dataclass(frozen=True)
class SingleStationSensitivityResult:
    """Single-station NOAA USCRN / SURFRAD confounded upper-bound realism check."""

    network: str
    product: str
    variable: str
    units: str
    quantity_class: QuantityClass
    method: str
    region: str
    timestamp_utc: datetime
    license_class: Literal["public_domain_federal"]
    sensitivity_class: Literal["confounded_upper_bound"]
    identifies_regridding_truth: Literal[False]
    variance_decomposition_identifiable: Literal[False]
    n_stations_total: int
    n_stations_valid: int
    n_stations_skipped: int
    upper_bound_rmse: float
    upper_bound_mae: float
    mean_discrepancy: float
    records: tuple[StationComparisonRecord, ...]
    scope_note: str


@dataclass(frozen=True)
class CrossResolutionMethodSummary:
    """Matched-support metrics for one operator coarsening 1 km MRMS -> 4 km Stage IV."""

    method: ExtendedMethod
    mask_policy: MaskPolicy
    n_valid_cells: int
    unmapped_target_frac: float
    scale_src: float
    vs_conservative_rmse: float
    vs_conservative_nrmse: float
    vs_stage4_rmse: float
    vs_stage4_mae: float
    vs_stage4_bias: float
    vs_stage4_nrmse: float
    conservation_defect_rel: float
    total_volume_ratio_vs_stage4: float
    wet_fraction_coarsened: float
    wet_fraction_stage4: float
    build_s: float
    apply_s: float


@dataclass(frozen=True)
class CrossResolutionCoarseningResult:
    """Support-matched cross-resolution coarsening comparison (1 km MRMS -> 4 km Stage IV)."""

    source_product: Literal["mrms"]
    target_product: Literal["stage4"]
    quantity_class: Literal["flux_extensive"]
    operation_direction: Literal["coarsening"]
    sensitivity_class: Literal["support_matched_cross_resolution"]
    region: str
    timestamp_utc: datetime
    source_median_cell_km: float
    target_median_cell_km: float
    coarsening_ratio: float
    methods: dict[str, CrossResolutionMethodSummary]
    scope_note: str


def _locate_axis_index(edges: np.ndarray, coord: float) -> int | None:
    """Return cell index ``i`` with ``edges[i] <= coord < edges[i + 1]`` (inclusive right edge)."""
    if not math.isfinite(coord):
        return None
    if coord < float(edges[0]) or coord > float(edges[-1]):
        return None
    idx = int(np.searchsorted(edges, coord, side="right")) - 1
    return min(max(idx, 0), len(edges) - 2)


def locate_cell_for_point(
    grid: GridLike,
    lat_deg: float,
    lon_deg: float,
) -> tuple[int, int] | None:
    """Locate the ``(iy, ix)`` grid cell containing ``(lat_deg, lon_deg)``, or ``None``.

    Supports both rectilinear :class:`GeoGrid` (normalizing ``-180..180`` vs.
    ``0..360`` longitude conventions) and :class:`ProjectedGrid` (projecting
    from ``grid.geographic_crs`` to ``grid.crs`` under the grid's NCEP datum
    policy so no silent sphere-to-WGS-84 shift occurs).
    """
    if not (math.isfinite(lat_deg) and math.isfinite(lon_deg)):
        return None
    if isinstance(grid, GeoGrid):
        lon_q = float(lon_deg)
        if grid.lon_edges[-1] > 180.0 and lon_q < 0.0:
            lon_q += 360.0
        elif grid.lon_edges[0] < 0.0 and lon_q > 180.0:
            lon_q -= 360.0
        iy = _locate_axis_index(grid.lat_edges, float(lat_deg))
        ix = _locate_axis_index(grid.lon_edges, lon_q)
        if iy is None or ix is None:
            return None
        return (iy, ix)

    if isinstance(grid, ProjectedGrid):
        pyproj = import_module("pyproj")
        fwd = pyproj.Transformer.from_crs(grid.geographic_crs, grid.crs, always_xy=True)
        x_m, y_m = fwd.transform(float(lon_deg), float(lat_deg))
        iy = _locate_axis_index(grid.y_edges, float(y_m))
        ix = _locate_axis_index(grid.x_edges, float(x_m))
        if iy is None or ix is None:
            return None
        return (iy, ix)

    raise TypeError(f"unsupported grid type: {type(grid).__name__}")


def _cell_center_latlon(grid: GridLike, iy: int, ix: int) -> tuple[float, float]:
    if isinstance(grid, GeoGrid):
        return float(grid.lat_centers[iy]), float(grid.lon_centers[ix])
    lon_c, lat_c = grid.lon_lat_centers()
    return float(lat_c[iy, ix]), float(lon_c[iy, ix])


def extract_grid_value_at_point(
    values: np.ndarray,
    grid: GridLike,
    lat_deg: float,
    lon_deg: float,
) -> tuple[tuple[int, int] | None, float]:
    """Return ``(cell_index, grid_value)`` at ``(lat_deg, lon_deg)`` or ``(None, nan)``."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != grid.shape:
        raise ValueError(f"values shape {arr.shape} does not match grid shape {grid.shape}")
    cell = locate_cell_for_point(grid, lat_deg, lon_deg)
    if cell is None:
        return None, float("nan")
    iy, ix = cell
    return cell, float(arr[iy, ix])


def _select_aligned_station_observations(
    observations: Sequence[InSituObservation],
    target_utc: datetime,
    *,
    time_tolerance_minutes: int,
) -> dict[str, InSituObservation]:
    """Pick the closest observation per station within ``time_tolerance_minutes`` of target."""
    if time_tolerance_minutes < 0 or time_tolerance_minutes > 60:
        raise ValueError("time_tolerance_minutes must lie in [0, 60]")
    max_delta = timedelta(minutes=time_tolerance_minutes)
    chosen: dict[str, tuple[float, bool, InSituObservation]] = {}
    for obs in observations:
        delta = abs(obs.timestamp_utc - target_utc)
        if delta > max_delta:
            continue
        delta_s = delta.total_seconds()
        is_valid = obs.qc_passed and obs.value is not None
        prev = chosen.get(obs.station_id)
        if prev is None:
            chosen[obs.station_id] = (delta_s, is_valid, obs)
        else:
            prev_s, prev_valid, _ = prev
            # Prefer closer timestamp; on exact tie prefer valid QC-passed observation.
            if delta_s < prev_s or (delta_s == prev_s and is_valid and not prev_valid):
                chosen[obs.station_id] = (delta_s, is_valid, obs)
    return {sid: rec[2] for sid, rec in chosen.items()}


def evaluate_dense_micronet_cluster(
    guard: Wave1HoldoutGuard,
    window: SpatialWindow,
    *,
    product: str,
    timestamp_utc: datetime,
    values: np.ndarray,
    grid: GridLike,
    observations: Sequence[InSituObservation],
    method: str = "native",
    watershed: str | None = None,
    min_gauges_per_cell: int = 2,
    time_tolerance_minutes: int = 10,
) -> DenseClusterSensitivityResult:
    """Evaluate gridded precipitation against dense sub-grid USDA ARS Micronet clusters.

    Groups co-located USDA ARS Micronet gauges inside each target Stage IV /
    MRMS grid cell and directly computes empirical intra-cell sample variance
    (``ddof=1``) alongside the cell-mean comparison. Enforces
    :class:`Wave1HoldoutGuard` on both ``window`` and ``timestamp_utc``.
    """
    if min_gauges_per_cell < 2:
        raise ValueError(
            "min_gauges_per_cell must be >= 2 so intra-cell sample variance is directly measurable"
        )
    if product in PROHIBITED_INSITU_GRID_PRODUCTS:
        raise ValueError(
            f"product {product!r} is prohibited for in-situ point/buoy validation in Wave 1"
        )
    ts_utc = require_utc_timestamp(timestamp_utc)
    guard.check_window(window, product=product)
    guard.check_time(product, ts_utc)

    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != grid.shape:
        raise ValueError(f"values shape {arr.shape} does not match grid shape {grid.shape}")

    require_public_domain_network("usda_ars_micronets")
    watersheds_seen: set[str] = set()
    for obs in observations:
        require_public_domain_network(obs.network)
        if obs.network != "usda_ars_micronets":
            raise ValueError(
                "evaluate_dense_micronet_cluster requires network='usda_ars_micronets'; "
                f"got {obs.network!r}"
            )
        if watershed is not None and obs.watershed != watershed:
            raise ValueError(
                f"observation station {obs.station_id!r} belongs to watershed {obs.watershed!r}, "
                f"expected {watershed!r}"
            )
        if obs.watershed:
            watersheds_seen.add(obs.watershed)

    resolved_watershed = (
        watershed
        if watershed is not None
        else (next(iter(watersheds_seen)) if len(watersheds_seen) == 1 else "multi_watershed")
    )

    aligned = _select_aligned_station_observations(
        observations,
        ts_utc,
        time_tolerance_minutes=time_tolerance_minutes,
    )

    cell_buckets: dict[tuple[int, int], list[InSituObservation]] = defaultdict(list)
    n_missing_or_failed = 0
    for obs in aligned.values():
        cell = locate_cell_for_point(grid, obs.lat_deg, obs.lon_deg)
        if cell is None:
            continue
        cell_buckets[cell].append(obs)
        if not obs.qc_passed or obs.value is None:
            n_missing_or_failed += 1

    evaluated_cells: list[CellClusterSummary] = []
    n_insufficient = 0
    n_gauges_used = 0

    for (iy, ix), bucket in sorted(cell_buckets.items()):
        grid_val = float(arr[iy, ix])
        valid_obs = [o for o in bucket if o.qc_passed and o.value is not None]
        if len(valid_obs) < min_gauges_per_cell or not math.isfinite(grid_val):
            n_insufficient += 1
            continue

        vals = np.asarray([float(o.value) for o in valid_obs if o.value is not None], dtype=float)
        n_valid = int(vals.size)
        gauge_mean = float(np.mean(vals))
        intra_var = float(np.var(vals, ddof=1))
        intra_std = float(math.sqrt(max(intra_var, 0.0)))
        rep_se = float(intra_std / math.sqrt(n_valid))
        err = grid_val - gauge_mean
        lat_c, lon_c = _cell_center_latlon(grid, iy, ix)

        evaluated_cells.append(
            CellClusterSummary(
                cell_index=(iy, ix),
                cell_center_lat_deg=lat_c,
                cell_center_lon_deg=lon_c,
                n_gauges_total=len(bucket),
                n_gauges_valid=n_valid,
                gauge_ids=tuple(sorted(o.station_id for o in valid_obs)),
                gauge_mean=gauge_mean,
                intra_cell_variance=intra_var,
                intra_cell_std=intra_std,
                representativeness_se=rep_se,
                grid_value=grid_val,
                cell_mean_error=err,
                abs_cell_mean_error=abs(err),
            )
        )
        n_gauges_used += n_valid

    if evaluated_cells:
        errors = np.asarray([c.cell_mean_error for c in evaluated_cells], dtype=float)
        variances = np.asarray([c.intra_cell_variance for c in evaluated_cells], dtype=float)
        dofs = np.asarray([c.n_gauges_valid - 1 for c in evaluated_cells], dtype=float)
        se_sq = np.asarray([c.representativeness_se**2 for c in evaluated_cells], dtype=float)

        mse = float(np.mean(errors**2))
        mean_intra_var = float(np.mean(variances))
        pooled_var = float(np.sum(dofs * variances) / max(float(np.sum(dofs)), _TINY))
        pooled_std = float(math.sqrt(max(pooled_var, 0.0)))
        cell_mean_rmse = float(math.sqrt(mse))
        cell_mean_mae = float(np.mean(np.abs(errors)))
        cell_mean_bias = float(np.mean(errors))
        excess_rmse = float(math.sqrt(max(0.0, mse - float(np.mean(se_sq)))))
    else:
        mean_intra_var = float("nan")
        pooled_std = float("nan")
        cell_mean_rmse = float("nan")
        cell_mean_mae = float("nan")
        cell_mean_bias = float("nan")
        excess_rmse = float("nan")

    return DenseClusterSensitivityResult(
        network="usda_ars_micronets",
        watershed=resolved_watershed,
        product=product,
        method=method,
        region=window.region,
        timestamp_utc=ts_utc,
        license_class=LICENSE_CLASS_PUBLIC_DOMAIN,
        sensitivity_class=SENSITIVITY_DENSE_CLUSTER,
        n_cells_evaluated=len(evaluated_cells),
        n_cells_insufficient_gauges=n_insufficient,
        n_gauges_used=n_gauges_used,
        n_gauges_missing_or_qc_failed=n_missing_or_failed,
        mean_intra_cell_variance=mean_intra_var,
        pooled_intra_cell_std=pooled_std,
        cell_mean_rmse=cell_mean_rmse,
        cell_mean_mae=cell_mean_mae,
        cell_mean_bias=cell_mean_bias,
        excess_rmse_over_sampling_se=excess_rmse,
        cells=tuple(evaluated_cells),
        scope_note=(
            "Support-matched dense sub-grid cluster sensitivity check (USDA ARS Micronets, "
            "public_domain_federal). Intra-cell sample variance is measured directly across "
            "co-located gauges; comparison remains a physical realism check rather than "
            "atmospheric truth."
        ),
    )


def evaluate_single_station_sensitivity(
    guard: Wave1HoldoutGuard,
    window: SpatialWindow,
    *,
    network: str,
    product: str,
    timestamp_utc: datetime,
    values: np.ndarray,
    grid: GridLike,
    observations: Sequence[InSituObservation],
    method: str = "native",
    time_tolerance_minutes: int = 10,
) -> SingleStationSensitivityResult:
    """Evaluate single-station NOAA USCRN or NOAA SURFRAD sensitivity checks.

    Explicitly stamps ``sensitivity_class="confounded_upper_bound"``,
    ``identifies_regridding_truth=False``, and
    ``variance_decomposition_identifiable=False``. Refuses restricted state
    Mesonets, MUR-assimilated ocean buoys, MUR SST validation, naive
    timestamps, and held-out windows/times.
    """
    license_rec = require_public_domain_network(network)
    if license_rec.network_id not in SINGLE_STATION_ALLOWED_NETWORKS:
        raise RestrictedNetworkError(
            f"network {network!r} is not a single-station federal sensitivity network; "
            f"expected one of {sorted(SINGLE_STATION_ALLOWED_NETWORKS)}"
        )
    if product in PROHIBITED_INSITU_GRID_PRODUCTS:
        raise ValueError(
            f"product {product!r} is prohibited for in-situ single-station/buoy validation "
            "(MUR SST assimilates ocean buoys; circular validation is disallowed)"
        )
    ts_utc = require_utc_timestamp(timestamp_utc)
    guard.check_window(window, product=product)
    guard.check_time(product, ts_utc)

    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != grid.shape:
        raise ValueError(f"values shape {arr.shape} does not match grid shape {grid.shape}")

    for obs in observations:
        obs_rec = require_public_domain_network(obs.network)
        if obs_rec.network_id != license_rec.network_id:
            raise ValueError(
                f"observation station {obs.station_id!r} has network {obs.network!r}, "
                f"expected {license_rec.network_id!r}"
            )

    aligned = _select_aligned_station_observations(
        observations,
        ts_utc,
        time_tolerance_minutes=time_tolerance_minutes,
    )

    records: list[StationComparisonRecord] = []
    n_skipped = 0
    variable = ""
    units = ""
    quantity_class: QuantityClass = "flux_extensive"

    for station_id, obs in sorted(aligned.items()):
        if not variable:
            variable = obs.variable
            units = obs.units
            quantity_class = obs.quantity_class
        if not obs.qc_passed or obs.value is None:
            n_skipped += 1
            continue
        cell, grid_val = extract_grid_value_at_point(arr, grid, obs.lat_deg, obs.lon_deg)
        if cell is None or not math.isfinite(grid_val):
            n_skipped += 1
            continue
        diff = grid_val - float(obs.value)
        records.append(
            StationComparisonRecord(
                station_id=station_id,
                network=license_rec.network_id,
                lat_deg=obs.lat_deg,
                lon_deg=obs.lon_deg,
                cell_index=cell,
                station_value=float(obs.value),
                grid_value=grid_val,
                discrepancy=diff,
                abs_discrepancy=abs(diff),
                sensitivity_class=SENSITIVITY_CONFOUNDED_UPPER_BOUND,
            )
        )

    if not variable and observations:
        first = observations[0]
        variable = first.variable
        units = first.units
        quantity_class = first.quantity_class

    if records:
        diffs = np.asarray([r.discrepancy for r in records], dtype=float)
        ub_rmse = float(math.sqrt(float(np.mean(diffs**2))))
        ub_mae = float(np.mean(np.abs(diffs)))
        mean_disc = float(np.mean(diffs))
    else:
        ub_rmse = float("nan")
        ub_mae = float("nan")
        mean_disc = float("nan")

    return SingleStationSensitivityResult(
        network=license_rec.network_id,
        product=product,
        variable=variable or "unknown",
        units=units or "unknown",
        quantity_class=quantity_class,
        method=method,
        region=window.region,
        timestamp_utc=ts_utc,
        license_class=LICENSE_CLASS_PUBLIC_DOMAIN,
        sensitivity_class=SENSITIVITY_CONFOUNDED_UPPER_BOUND,
        identifies_regridding_truth=False,
        variance_decomposition_identifiable=False,
        n_stations_total=len(aligned),
        n_stations_valid=len(records),
        n_stations_skipped=n_skipped,
        upper_bound_rmse=ub_rmse,
        upper_bound_mae=ub_mae,
        mean_discrepancy=mean_disc,
        records=tuple(records),
        scope_note=(
            "Confounded upper-bound sensitivity check only: a single point gauge per grid cell "
            "confounds regridding transformation error, unmeasured sub-grid representativeness "
            "variance, and product retrieval/model bias. Variance decomposition is unidentifiable."
        ),
    )


def evaluate_mrms_to_stage4_coarsening(
    guard: Wave1HoldoutGuard,
    window: SpatialWindow,
    *,
    timestamp_utc: datetime,
    mrms_values: np.ndarray,
    mrms_grid: GridLike,
    stage4_values: np.ndarray,
    stage4_grid: GridLike,
    methods: Sequence[ExtendedMethod] = ("nearest", "bilinear", "patch", "conservative"),
    mask_policy: MaskPolicy = "fracarea",
    wet_threshold_mm: float = 0.25,
) -> CrossResolutionCoarseningResult:
    """Compare ``1 km MRMS -> 4 km Stage IV`` directly at matched target support.

    Coarsens ``mrms_values`` onto ``stage4_grid`` with each candidate method
    and scores both:

    * **Method transformation discrepancy** vs. area-conservative coarsening on
      the 4 km Stage IV support (``vs_conservative_rmse``,
      ``vs_conservative_nrmse``, ``conservation_defect_rel``), and
    * **Support-matched cross-product realism** vs. ``stage4_values`` on the
      exact same 4 km cells (``vs_stage4_rmse``, ``vs_stage4_mae``,
      ``vs_stage4_bias``, ``total_volume_ratio_vs_stage4``), eliminating
      product-to-gauge double-penalty bias.

    Pre-execution ``scale_src`` is computed strictly from ``mrms_values`` via
    :func:`terraroute.eval.metrics.source_scale` without inspecting
    ``stage4_values``. Enforces :class:`Wave1HoldoutGuard` on both ``mrms``
    and ``stage4``.
    """
    if not methods:
        raise ValueError("methods must be non-empty")
    if not math.isfinite(wet_threshold_mm) or wet_threshold_mm < 0.0:
        raise ValueError("wet_threshold_mm must be finite and non-negative")

    ts_utc = require_utc_timestamp(timestamp_utc)
    guard.check_window(window, product="mrms")
    guard.check_window(window, product="stage4")
    guard.check_time("mrms", ts_utc)
    guard.check_time("stage4", ts_utc)

    mrms_arr = np.asarray(mrms_values, dtype=np.float64)
    stage4_arr = np.asarray(stage4_values, dtype=np.float64)
    if mrms_arr.shape != mrms_grid.shape:
        raise ValueError(
            f"mrms_values shape {mrms_arr.shape} does not match mrms_grid shape {mrms_grid.shape}"
        )
    if stage4_arr.shape != stage4_grid.shape:
        raise ValueError(
            f"stage4_values shape {stage4_arr.shape} does not match "
            f"stage4_grid shape {stage4_grid.shape}"
        )

    src_areas = np.asarray(mrms_grid.cell_areas_km2, dtype=np.float64)
    dst_areas = np.asarray(stage4_grid.cell_areas_km2, dtype=np.float64)
    src_cell_km = float(np.median(np.sqrt(src_areas)))
    dst_cell_km = float(np.median(np.sqrt(dst_areas)))
    if dst_cell_km <= src_cell_km:
        raise ValueError(
            f"cross-resolution coarsening requires target cell scale ({dst_cell_km:.3f} km) > "
            f"source cell scale ({src_cell_km:.3f} km)"
        )

    src_valid = np.isfinite(mrms_arr)
    if not src_valid.any():
        raise ValueError("mrms_values has no finite cells")
    stage4_valid = np.isfinite(stage4_arr)
    if not stage4_valid.any():
        raise ValueError("stage4_values has no finite cells")

    # Pre-execution scale strictly from source MRMS (never touches Stage IV).
    scale_src_val = metrics.source_scale(mrms_arr, mask=src_valid, weights=src_areas)
    mrms_clean = np.where(src_valid, mrms_arr, 0.0)

    cons_result = regrid_projected_timed(
        "conservative",
        mrms_clean,
        mrms_grid,
        stage4_grid,
        mask_policy=mask_policy,
        src_mask=src_valid,
    )
    cons_values = cons_result.values
    cons_valid = np.isfinite(cons_values)

    summaries: dict[str, CrossResolutionMethodSummary] = {}
    for method in methods:
        res = (
            cons_result
            if method == "conservative"
            else regrid_projected_timed(
                method,
                mrms_clean,
                mrms_grid,
                stage4_grid,
                mask_policy=mask_policy,
                src_mask=src_valid,
            )
        )
        pred = res.values
        pred_valid = np.isfinite(pred)
        unmapped_frac = float(np.mean(~pred_valid[stage4_valid]))

        ref_mask = pred_valid & cons_valid
        s4_mask = pred_valid & stage4_valid

        if ref_mask.any():
            vs_cons_rmse = metrics.rmse(pred, cons_values, mask=ref_mask, weights=dst_areas)
            vs_cons_nrmse = metrics.nrmse(
                pred, cons_values, scale_src_val, mask=ref_mask, weights=dst_areas
            )
            pred_int = float(np.sum(pred[ref_mask] * dst_areas[ref_mask]))
            cons_int = float(np.sum(cons_values[ref_mask] * dst_areas[ref_mask]))
            if abs(cons_int) <= _TINY and abs(pred_int) <= _TINY:
                cons_defect = 0.0
            else:
                cons_defect = float(abs(pred_int - cons_int) / max(abs(cons_int), _TINY))
        else:
            vs_cons_rmse = float("nan")
            vs_cons_nrmse = float("nan")
            cons_defect = float("nan")

        if s4_mask.any():
            vs_s4_rmse = metrics.rmse(pred, stage4_arr, mask=s4_mask, weights=dst_areas)
            vs_s4_mae = metrics.mae(pred, stage4_arr, mask=s4_mask, weights=dst_areas)
            vs_s4_bias = metrics.bias(pred, stage4_arr, mask=s4_mask, weights=dst_areas)
            vs_s4_nrmse = metrics.nrmse(
                pred, stage4_arr, scale_src_val, mask=s4_mask, weights=dst_areas
            )
            s4_int = float(np.sum(stage4_arr[s4_mask] * dst_areas[s4_mask]))
            pred_s4_int = float(np.sum(pred[s4_mask] * dst_areas[s4_mask]))
            vol_ratio = float(pred_s4_int / s4_int) if abs(s4_int) > _TINY else float("nan")
            wet_coarsened = float(np.mean(pred[s4_mask] >= wet_threshold_mm))
            wet_stage4 = float(np.mean(stage4_arr[s4_mask] >= wet_threshold_mm))
        else:
            vs_s4_rmse = float("nan")
            vs_s4_mae = float("nan")
            vs_s4_bias = float("nan")
            vs_s4_nrmse = float("nan")
            vol_ratio = float("nan")
            wet_coarsened = float("nan")
            wet_stage4 = float("nan")

        summaries[method] = CrossResolutionMethodSummary(
            method=method,
            mask_policy=mask_policy,
            n_valid_cells=int(s4_mask.sum()),
            unmapped_target_frac=unmapped_frac,
            scale_src=scale_src_val,
            vs_conservative_rmse=vs_cons_rmse,
            vs_conservative_nrmse=vs_cons_nrmse,
            vs_stage4_rmse=vs_s4_rmse,
            vs_stage4_mae=vs_s4_mae,
            vs_stage4_bias=vs_s4_bias,
            vs_stage4_nrmse=vs_s4_nrmse,
            conservation_defect_rel=cons_defect,
            total_volume_ratio_vs_stage4=vol_ratio,
            wet_fraction_coarsened=wet_coarsened,
            wet_fraction_stage4=wet_stage4,
            build_s=res.build_s,
            apply_s=res.apply_s,
        )

    return CrossResolutionCoarseningResult(
        source_product="mrms",
        target_product="stage4",
        quantity_class="flux_extensive",
        operation_direction="coarsening",
        sensitivity_class=SENSITIVITY_CROSS_RESOLUTION,
        region=window.region,
        timestamp_utc=ts_utc,
        source_median_cell_km=src_cell_km,
        target_median_cell_km=dst_cell_km,
        coarsening_ratio=dst_cell_km / src_cell_km,
        methods=summaries,
        scope_note=(
            "Support-matched cross-resolution coarsening check (1 km MRMS -> 4 km Stage IV) "
            "evaluated on identical 4 km target cells without point-vs-cell double-penalty bias. "
            "Stage IV is an independent operational QPE cross-check, not atmospheric truth."
        ),
    )


__all__ = [
    "PROHIBITED_INSITU_GRID_PRODUCTS",
    "SENSITIVITY_CONFOUNDED_UPPER_BOUND",
    "SENSITIVITY_CROSS_RESOLUTION",
    "SENSITIVITY_DENSE_CLUSTER",
    "SINGLE_STATION_ALLOWED_NETWORKS",
    "CellClusterSummary",
    "CrossResolutionCoarseningResult",
    "CrossResolutionMethodSummary",
    "DenseClusterSensitivityResult",
    "SingleStationSensitivityResult",
    "StationComparisonRecord",
    "evaluate_dense_micronet_cluster",
    "evaluate_mrms_to_stage4_coarsening",
    "evaluate_single_station_sensitivity",
    "extract_grid_value_at_point",
    "locate_cell_for_point",
]
