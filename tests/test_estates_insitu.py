"""Offline tests for federal in-situ sensitivity checks and MRMS -> Stage IV coarsening."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import pytest

from terraroute.data.products.common import SpatialWindow
from terraroute.data.products.insitu_federal import (
    LICENSE_CLASS_PUBLIC_DOMAIN,
    FederalInSituDecodeError,
    InSituObservation,
    RestrictedNetworkError,
)
from terraroute.study.estates.insitu_validation import (
    SENSITIVITY_CONFOUNDED_UPPER_BOUND,
    SENSITIVITY_CROSS_RESOLUTION,
    SENSITIVITY_DENSE_CLUSTER,
    evaluate_dense_micronet_cluster,
    evaluate_mrms_to_stage4_coarsening,
    evaluate_single_station_sensitivity,
    locate_cell_for_point,
)
from terraroute.study.holdout import HeldOutDataError
from terraroute.study.holdout_wave1 import Wave1HoldoutGuard, proposed_wave1_manifest
from terraroute.study.operators.geographic import GeoGrid
from terraroute.study.operators.projected import ProjectedGrid, regrid_projected


@pytest.fixture(scope="module")
def wave1_guard() -> Wave1HoldoutGuard:
    return Wave1HoldoutGuard(proposed_wave1_manifest())


@pytest.fixture(scope="module")
def dev_window() -> SpatialWindow:
    return SpatialWindow(
        region="wave1-dev-southern-plains",
        lat_min=35.0,
        lat_max=36.5,
        lon_min=-98.0,
        lon_max=-96.5,
    )


@pytest.fixture(scope="module")
def held_window() -> SpatialWindow:
    return SpatialWindow(
        region="wave1-held-gulf-south",
        lat_min=26.5,
        lat_max=28.0,
        lon_min=-98.5,
        lon_max=-97.0,
    )


def _ars_obs(
    station_id: str,
    lat: float,
    lon: float,
    value: float | None,
    ts: datetime,
    *,
    qc_passed: bool = True,
    qc_flag: str = "0",
    watershed: str = "little_washita",
) -> InSituObservation:
    return InSituObservation(
        network="usda_ars_micronets",
        station_id=station_id,
        timestamp_utc=ts,
        lat_deg=lat,
        lon_deg=lon,
        variable="precip_mm",
        value=value,
        units="mm",
        quantity_class="flux_extensive",
        qc_flag=qc_flag,
        qc_passed=qc_passed,
        watershed=watershed,
    )


# ---------------------------------------------------------------------------
# Dense USDA ARS Micronet cluster intra-cell variance
# ---------------------------------------------------------------------------


def test_dense_micronet_cluster_computes_exact_intra_cell_variance_on_geogrid(
    wave1_guard: Wave1HoldoutGuard,
    dev_window: SpatialWindow,
):
    ts = datetime(2025, 5, 15, 18, 0, tzinfo=UTC)
    # 3x3 coarse 0.1-deg cells covering [35.2, 35.5] x [262.2, 262.5] (0..360 convention).
    grid = GeoGrid(
        lon_edges=np.array([262.2, 262.3, 262.4, 262.5]),
        lat_edges=np.array([35.2, 35.3, 35.4, 35.5]),
    )
    values = np.full((3, 3), 5.0, dtype=float)
    values[1, 1] = 15.0  # Cell (1, 1): [35.3, 35.4] x [-97.7, -97.6]
    values[2, 2] = 20.0  # Cell (2, 2): [35.4, 35.5] x [-97.6, -97.5]

    # Cell (1, 1): 3 valid gauges (10, 14, 18 -> mean 14.0, ddof=1 var = 16.0) + 1 QC-failed.
    # Cell (2, 2): 2 valid gauges (18, 22 -> mean 20.0, ddof=1 var = 8.0).
    # Cell (0, 0): only 1 valid gauge -> insufficient for intra-cell variance.
    observations = [
        _ars_obs("LW01", 35.32, -97.68, 10.0, ts),
        _ars_obs("LW02", 35.35, -97.65, 14.0, ts),
        _ars_obs("LW03", 35.38, -97.62, 18.0, ts),
        _ars_obs("LW04", 35.36, -97.64, None, ts, qc_passed=False, qc_flag="BAD"),
        _ars_obs("LW05", 35.43, -97.57, 18.0, ts),
        _ars_obs("LW06", 35.47, -97.53, 22.0, ts),
        _ars_obs("LW07", 35.25, -97.75, 4.0, ts),
    ]

    result = evaluate_dense_micronet_cluster(
        wave1_guard,
        dev_window,
        product="mrms",
        timestamp_utc=ts,
        values=values,
        grid=grid,
        observations=observations,
        method="conservative",
        watershed="little_washita",
    )

    assert result.network == "usda_ars_micronets"
    assert result.license_class == LICENSE_CLASS_PUBLIC_DOMAIN
    assert result.sensitivity_class == SENSITIVITY_DENSE_CLUSTER
    assert result.n_cells_evaluated == 2
    assert result.n_cells_insufficient_gauges == 1
    assert result.n_gauges_used == 5
    assert result.n_gauges_missing_or_qc_failed == 1

    cell_11, cell_22 = result.cells
    assert cell_11.cell_index == (1, 1)
    assert cell_11.n_gauges_total == 4
    assert cell_11.n_gauges_valid == 3
    assert cell_11.gauge_mean == pytest.approx(14.0)
    assert cell_11.intra_cell_variance == pytest.approx(16.0)
    assert cell_11.intra_cell_std == pytest.approx(4.0)
    assert cell_11.representativeness_se == pytest.approx(4.0 / math.sqrt(3.0))
    assert cell_11.cell_mean_error == pytest.approx(1.0)

    assert cell_22.cell_index == (2, 2)
    assert cell_22.n_gauges_valid == 2
    assert cell_22.gauge_mean == pytest.approx(20.0)
    assert cell_22.intra_cell_variance == pytest.approx(8.0)
    assert cell_22.cell_mean_error == pytest.approx(0.0)

    # Mean intra-cell variance = (16 + 8) / 2 = 12.0; DOF-weighted pooled var = (2*16 + 1*8) / 3.
    assert result.mean_intra_cell_variance == pytest.approx(12.0)
    assert result.pooled_intra_cell_std == pytest.approx(math.sqrt(40.0 / 3.0))
    # Cell-mean errors are [1.0, 0.0] -> RMSE = sqrt(0.5), MAE = 0.5, bias = 0.5.
    assert result.cell_mean_rmse == pytest.approx(math.sqrt(0.5))
    assert result.cell_mean_mae == pytest.approx(0.5)
    assert result.cell_mean_bias == pytest.approx(0.5)
    # Sampling SE^2 mean = (16/3 + 8/2) / 2 > MSE (0.5) -> excess RMSE floored at 0.0.
    assert result.excess_rmse_over_sampling_se == pytest.approx(0.0)


def test_dense_micronet_cluster_works_on_stage4_polar_stereographic_grid(
    wave1_guard: Wave1HoldoutGuard,
    dev_window: SpatialWindow,
):
    ts = datetime(2025, 5, 15, 18, 0, tzinfo=UTC)
    s4_grid = ProjectedGrid.stage4_polar_stereographic(
        nx=6, ny=6, lon1_deg=-97.7, lat1_deg=35.4
    )
    lon_c, lat_c = s4_grid.lon_lat_centers()
    target_lat = float(lat_c[2, 3])
    target_lon = float(lon_c[2, 3])

    # Place 3 co-located gauges within +/- 0.004 deg (~400 m) of cell (2, 3) centre.
    observations = [
        _ars_obs("FC01", target_lat - 0.003, target_lon - 0.003, 8.0, ts, watershed="fort_cobb"),
        _ars_obs("FC02", target_lat, target_lon, 11.0, ts, watershed="fort_cobb"),
        _ars_obs("FC03", target_lat + 0.003, target_lon + 0.003, 14.0, ts, watershed="fort_cobb"),
    ]
    values = np.zeros(s4_grid.shape, dtype=float)
    values[2, 3] = 16.0

    for obs in observations:
        assert locate_cell_for_point(s4_grid, obs.lat_deg, obs.lon_deg) == (2, 3)

    result = evaluate_dense_micronet_cluster(
        wave1_guard,
        dev_window,
        product="stage4",
        timestamp_utc=ts,
        values=values,
        grid=s4_grid,
        observations=observations,
        watershed="fort_cobb",
    )
    assert result.n_cells_evaluated == 1
    assert result.cells[0].cell_index == (2, 3)
    assert result.cells[0].intra_cell_variance == pytest.approx(9.0)
    assert result.cell_mean_rmse == pytest.approx(5.0)
    # MSE = 25.0, sampling SE^2 = 9 / 3 = 3.0 -> excess RMSE = sqrt(22.0).
    assert result.excess_rmse_over_sampling_se == pytest.approx(math.sqrt(22.0))


def test_dense_micronet_cluster_enforces_guard_min_gauges_and_utc(
    wave1_guard: Wave1HoldoutGuard,
    dev_window: SpatialWindow,
    held_window: SpatialWindow,
):
    ts = datetime(2025, 5, 15, 18, 0, tzinfo=UTC)
    grid = GeoGrid(np.array([-98.0, -97.5, -97.0]), np.array([35.0, 35.5, 36.0]))
    vals = np.ones(grid.shape)

    with pytest.raises(ValueError, match="min_gauges_per_cell must be >= 2"):
        evaluate_dense_micronet_cluster(
            wave1_guard,
            dev_window,
            product="mrms",
            timestamp_utc=ts,
            values=vals,
            grid=grid,
            observations=[],
            min_gauges_per_cell=1,
        )

    with pytest.raises(HeldOutDataError):
        evaluate_dense_micronet_cluster(
            wave1_guard,
            held_window,
            product="mrms",
            timestamp_utc=ts,
            values=vals,
            grid=grid,
            observations=[],
        )

    # Temporal gap violation: 2025-12-28 is within the 7-day buffer before held-out 2026.
    with pytest.raises(HeldOutDataError):
        evaluate_dense_micronet_cluster(
            wave1_guard,
            dev_window,
            product="mrms",
            timestamp_utc=datetime(2025, 12, 28, 12, 0, tzinfo=UTC),
            values=vals,
            grid=grid,
            observations=[],
        )

    with pytest.raises(FederalInSituDecodeError, match="naive timestamp"):
        evaluate_dense_micronet_cluster(
            wave1_guard,
            dev_window,
            product="mrms",
            timestamp_utc=datetime(2025, 5, 15, 18, 0),
            values=vals,
            grid=grid,
            observations=[],
        )


# ---------------------------------------------------------------------------
# Single-station USCRN / SURFRAD confounded upper-bound flagging
# ---------------------------------------------------------------------------


def test_single_station_uscrn_and_surfrad_flag_confounded_upper_bound(
    wave1_guard: Wave1HoldoutGuard,
    dev_window: SpatialWindow,
):
    ts = datetime(2025, 5, 15, 18, 0, tzinfo=UTC)

    # 1) NOAA USCRN hourly precip on GeoGrid
    grid = GeoGrid(
        lon_edges=np.array([-97.8, -97.6, -97.4, -97.2]),
        lat_edges=np.array([35.2, 35.4, 35.6, 35.8]),
    )
    precip_field = np.full(grid.shape, 10.0)
    uscrn_obs = [
        InSituObservation(
            network="noaa_uscrn",
            station_id="53974",
            timestamp_utc=ts,
            lat_deg=35.50,
            lon_deg=-97.50,
            variable="precip_mm",
            value=7.0,
            units="mm",
            quantity_class="flux_extensive",
            qc_flag="0",
            qc_passed=True,
        ),
        InSituObservation(
            network="noaa_uscrn",
            station_id="53975",
            timestamp_utc=ts,
            lat_deg=35.30,
            lon_deg=-97.70,
            variable="precip_mm",
            value=None,
            units="mm",
            quantity_class="flux_extensive",
            qc_flag="MISSING",
            qc_passed=False,
        ),
    ]

    uscrn_res = evaluate_single_station_sensitivity(
        wave1_guard,
        dev_window,
        network="noaa_uscrn",
        product="mrms",
        timestamp_utc=ts,
        values=precip_field,
        grid=grid,
        observations=uscrn_obs,
        method="bilinear",
    )
    assert uscrn_res.sensitivity_class == SENSITIVITY_CONFOUNDED_UPPER_BOUND
    assert uscrn_res.identifies_regridding_truth is False
    assert uscrn_res.variance_decomposition_identifiable is False
    assert uscrn_res.n_stations_valid == 1
    assert uscrn_res.n_stations_skipped == 1
    assert uscrn_res.upper_bound_rmse == pytest.approx(3.0)
    assert uscrn_res.records[0].sensitivity_class == SENSITIVITY_CONFOUNDED_UPPER_BOUND

    # 2) NOAA SURFRAD DSWRF on projected HRRR 3 km LCC grid
    hrrr_grid = ProjectedGrid.hrrr_lcc(nx=6, ny=6, lon1_deg=-97.7, lat1_deg=35.4)
    lon_c, lat_c = hrrr_grid.lon_lat_centers()
    dswrf_field = np.full(hrrr_grid.shape, 745.0)
    surfrad_obs = [
        InSituObservation(
            network="noaa_surfrad",
            station_id="tbl_synth",
            timestamp_utc=ts,
            lat_deg=float(lat_c[3, 2]),
            lon_deg=float(lon_c[3, 2]),
            variable="dswrf_w_m2",
            value=720.0,
            units="W/m^2",
            quantity_class="flux_extensive",
            qc_flag="0",
            qc_passed=True,
        )
    ]

    surfrad_res = evaluate_single_station_sensitivity(
        wave1_guard,
        dev_window,
        network="noaa_surfrad",
        product="hrrr",
        timestamp_utc=ts,
        values=dswrf_field,
        grid=hrrr_grid,
        observations=surfrad_obs,
        method="conservative",
    )
    assert surfrad_res.sensitivity_class == SENSITIVITY_CONFOUNDED_UPPER_BOUND
    assert surfrad_res.identifies_regridding_truth is False
    assert surfrad_res.variance_decomposition_identifiable is False
    assert surfrad_res.quantity_class == "flux_extensive"
    assert surfrad_res.units == "W/m^2"
    assert surfrad_res.records[0].cell_index == (3, 2)
    assert surfrad_res.upper_bound_rmse == pytest.approx(25.0)


def test_single_station_refuses_restricted_mesonets_buoys_and_mur_sst(
    wave1_guard: Wave1HoldoutGuard,
    dev_window: SpatialWindow,
):
    ts = datetime(2025, 5, 15, 18, 0, tzinfo=UTC)
    grid = GeoGrid(np.array([-98.0, -97.5, -97.0]), np.array([35.0, 35.5, 36.0]))
    vals = np.ones(grid.shape)

    for bad_net in ("ok_mesonet", "ny_mesonet", "ndbc", "tao", "gdp"):
        with pytest.raises(RestrictedNetworkError):
            evaluate_single_station_sensitivity(
                wave1_guard,
                dev_window,
                network=bad_net,
                product="mrms",
                timestamp_utc=ts,
                values=vals,
                grid=grid,
                observations=[],
            )

    # MUR SST in-situ point validation is explicitly prohibited.
    with pytest.raises(ValueError, match="prohibited"):
        evaluate_single_station_sensitivity(
            wave1_guard,
            dev_window,
            network="noaa_uscrn",
            product="mur_sst",
            timestamp_utc=ts,
            values=vals,
            grid=grid,
            observations=[],
        )


# ---------------------------------------------------------------------------
# Cross-resolution coarsening: 1 km MRMS -> 4 km Stage IV
# ---------------------------------------------------------------------------


def test_mrms_to_stage4_coarsening_compares_at_matched_4km_support(
    wave1_guard: Wave1HoldoutGuard,
    dev_window: SpatialWindow,
):
    ts = datetime(2025, 5, 15, 18, 0, tzinfo=UTC)

    # 1 km-scale MRMS rectilinear GeoGrid (0.01 deg ~ 1.1 km) on [35.30, 35.75] x [-97.80, -97.25]
    mrms_grid = GeoGrid(
        lon_edges=np.linspace(-97.80, -97.25, 56),
        lat_edges=np.linspace(35.30, 35.75, 46),
    )
    # 4.7625 km NCEP Stage IV Polar Stereographic HRAP sub-domain strictly inside the MRMS grid.
    stage4_grid = ProjectedGrid.stage4_polar_stereographic(
        nx=6, ny=6, lon1_deg=-97.68, lat1_deg=35.40
    )

    # Deterministic heterogeneous convective rainband on the 1 km MRMS grid.
    lon_2d, lat_2d = np.meshgrid(mrms_grid.lon_centers, mrms_grid.lat_centers)
    mrms_values = (
        18.0
        * np.exp(-((lat_2d - 35.52) / 0.04) ** 2 - ((lon_2d + 97.52) / 0.05) ** 2)
        + 6.0 * (np.sin(25.0 * (lat_2d - 35.30)) * np.cos(25.0 * (lon_2d + 97.80)) > 0.35)
    )

    # Construct matched-support 4 km Stage IV field = conservative coarsened MRMS + small offset.
    cons_true = regrid_projected("conservative", mrms_values, mrms_grid, stage4_grid)
    stage4_values = np.where(np.isfinite(cons_true), cons_true + 0.5, np.nan)

    result = evaluate_mrms_to_stage4_coarsening(
        wave1_guard,
        dev_window,
        timestamp_utc=ts,
        mrms_values=mrms_values,
        mrms_grid=mrms_grid,
        stage4_values=stage4_values,
        stage4_grid=stage4_grid,
        methods=("nearest", "bilinear", "patch", "conservative"),
    )

    assert result.source_product == "mrms"
    assert result.target_product == "stage4"
    assert result.quantity_class == "flux_extensive"
    assert result.operation_direction == "coarsening"
    assert result.sensitivity_class == SENSITIVITY_CROSS_RESOLUTION
    assert result.coarsening_ratio > 3.5

    cons = result.methods["conservative"]
    near = result.methods["nearest"]
    bilin = result.methods["bilinear"]

    assert cons.n_valid_cells == stage4_grid.shape[0] * stage4_grid.shape[1]
    assert cons.unmapped_target_frac == pytest.approx(0.0)
    assert cons.vs_conservative_rmse == pytest.approx(0.0, abs=1e-12)
    assert cons.conservation_defect_rel == pytest.approx(0.0, abs=1e-12)
    assert cons.vs_stage4_rmse == pytest.approx(0.5, abs=1e-10)
    assert cons.vs_stage4_bias == pytest.approx(-0.5, abs=1e-10)

    # Point-sampling methods lose sub-grid variance & volume conservation under 4x coarsening.
    assert near.vs_conservative_rmse > 0.1
    assert bilin.vs_conservative_rmse > 0.1
    assert near.conservation_defect_rel > 0.0

    # Pre-execution scale_src must not leak Stage IV target values.
    mutated = evaluate_mrms_to_stage4_coarsening(
        wave1_guard,
        dev_window,
        timestamp_utc=ts,
        mrms_values=mrms_values,
        mrms_grid=mrms_grid,
        stage4_values=stage4_values * 3.0 + 10.0,
        stage4_grid=stage4_grid,
        methods=("conservative",),
    )
    assert mutated.methods["conservative"].scale_src == pytest.approx(cons.scale_src)


def test_mrms_to_stage4_coarsening_refuses_non_coarsening_and_held_out_data(
    wave1_guard: Wave1HoldoutGuard,
    dev_window: SpatialWindow,
    held_window: SpatialWindow,
):
    ts = datetime(2025, 5, 15, 18, 0, tzinfo=UTC)
    coarse = GeoGrid(np.linspace(-97.8, -97.4, 5), np.linspace(35.3, 35.7, 5))
    fine = GeoGrid(np.linspace(-97.75, -97.45, 13), np.linspace(35.35, 35.65, 13))

    # Passing a finer target than source is refinement, not coarsening -> refused.
    with pytest.raises(ValueError, match="cross-resolution coarsening requires"):
        evaluate_mrms_to_stage4_coarsening(
            wave1_guard,
            dev_window,
            timestamp_utc=ts,
            mrms_values=np.ones(coarse.shape),
            mrms_grid=coarse,
            stage4_values=np.ones(fine.shape),
            stage4_grid=fine,
            methods=("conservative",),
        )

    # Held-out window refused by Wave1HoldoutGuard.
    with pytest.raises(HeldOutDataError):
        evaluate_mrms_to_stage4_coarsening(
            wave1_guard,
            held_window,
            timestamp_utc=ts,
            mrms_values=np.ones(fine.shape),
            mrms_grid=fine,
            stage4_values=np.ones(coarse.shape),
            stage4_grid=coarse,
            methods=("conservative",),
        )

    # Held-out year 2026 refused by Wave1HoldoutGuard.
    with pytest.raises(HeldOutDataError):
        evaluate_mrms_to_stage4_coarsening(
            wave1_guard,
            dev_window,
            timestamp_utc=datetime(2026, 5, 15, 18, 0, tzinfo=UTC),
            mrms_values=np.ones(fine.shape),
            mrms_grid=fine,
            stage4_values=np.ones(coarse.shape),
            stage4_grid=coarse,
            methods=("conservative",),
        )
