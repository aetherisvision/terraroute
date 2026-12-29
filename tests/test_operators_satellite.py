"""Unit, BDD, integration, and regression tests for GOES ABI and VIIRS swath operators.

Covers:
* ``terraroute.study.operators.geos`` (GOES-18/19 ABI fixed-grid transforms,
  off-disk space-pixel masking, VZA limb stretching, footprint elongation,
  and regridding).
* ``terraroute.study.operators.swath`` (polar-orbiting VIIRS irregular 2-D
  swath geometry, bowtie growth/deletion, off-nadir footprint widening,
  antimeridian spacing safety, and pyresample-backed regridding).
* ``terraroute.study.operators.satellite`` (unified satellite facade,
  pre-execution distortion covariates, and engine version reporting).

All tests are deterministic and offline (zero live satellite downloads or
radiative transfer dependencies).
"""

from __future__ import annotations

import numpy as np
import pytest

from terraroute.study.operators.geographic import GeoGrid
from terraroute.study.operators.geos import (
    GOES_18_WEST_LON_DEG,
    GOES_19_EAST_LON_DEG,
    GOES_PERSPECTIVE_HEIGHT_M,
    GeosGrid,
    compute_geos_viewing_geometry,
    geos_rad_to_lonlat,
    lonlat_to_geos_rad,
    regrid_geos,
)
from terraroute.study.operators.projected import ProjectedGrid
from terraroute.study.operators.satellite import (
    SatelliteOperatorReport,
    regrid_satellite,
    satellite_distortion_covariates,
    satellite_engine_versions,
)
from terraroute.study.operators.swath import (
    VIIRS_ORBITAL_ALTITUDE_M,
    SwathGrid,
    analyze_swath_geometry,
    regrid_swath,
    regrid_swath_timed,
)


def _conus_target_grid(n_lat: int = 16, n_lon: int = 20) -> GeoGrid:
    """Small deterministic CONUS target GeoGrid over the central/eastern US."""
    return GeoGrid(
        lon_edges=np.linspace(-95.0, -75.0, n_lon + 1),
        lat_edges=np.linspace(25.0, 41.0, n_lat + 1),
    )


# ---------------------------------------------------------------------------
# Unit tests: GOES-18/19 ABI fixed-grid geostationary coordinate transforms
# ---------------------------------------------------------------------------


def test_geos_nadir_pixel_exact_identity() -> None:
    """Nadir (x=0, y=0) maps to subsatellite longitude, equator, VZA=0, elongation=1."""
    grid = GeosGrid.goes19_east(
        x_rad=np.array([-0.01, 0.0, 0.01]),
        y_rad=np.array([0.01, 0.0, -0.01]),
    )
    lon, lat, on_disk = grid.lon_lat_centers()
    geom = grid.viewing_geometry()

    assert on_disk[1, 1]
    assert np.isclose(lon[1, 1], GOES_19_EAST_LON_DEG, atol=1e-9)
    assert np.isclose(lat[1, 1], 0.0, atol=1e-9)
    assert np.isclose(geom.viewing_zenith_deg[1, 1], 0.0, atol=1e-7)
    assert np.isclose(geom.footprint_elongation[1, 1], 1.0, atol=1e-7)
    assert np.isclose(geom.limb_area_stretch[1, 1], 1.0, atol=1e-7)
    assert np.isclose(geom.slant_range_m[1, 1], GOES_PERSPECTIVE_HEIGHT_M, rtol=1e-9)


@pytest.mark.parametrize(
    ("subsat_lon", "sweep_axis"),
    [
        (GOES_19_EAST_LON_DEG, "x"),
        (GOES_18_WEST_LON_DEG, "x"),
        (GOES_19_EAST_LON_DEG, "y"),
    ],
)
def test_geos_forward_inverse_roundtrip(subsat_lon: float, sweep_axis: str) -> None:
    """geos_rad_to_lonlat and lonlat_to_geos_rad invert each other to < 1e-10 rad."""
    x_1d = np.linspace(-0.08, 0.08, 9)
    y_1d = np.linspace(0.08, -0.08, 9)
    xx, yy = np.meshgrid(x_1d, y_1d)

    lon, lat, on_disk = geos_rad_to_lonlat(
        xx,
        yy,
        subsatellite_lon_deg=subsat_lon,
        sweep_axis=sweep_axis,  # type: ignore[arg-type]
    )
    assert np.all(on_disk)

    x_rec, y_rec, visible = lonlat_to_geos_rad(
        lon,
        lat,
        subsatellite_lon_deg=subsat_lon,
        sweep_axis=sweep_axis,  # type: ignore[arg-type]
    )
    assert np.all(visible)
    assert np.allclose(x_rec, xx, atol=1e-10)
    assert np.allclose(y_rec, yy, atol=1e-10)


def test_geos_off_disk_space_pixel_masking_and_back_of_earth() -> None:
    """Full-disk corner pixels outside Earth limb are cleanly masked as space (NaN)."""
    grid = GeosGrid.goes19_east(
        x_rad=np.linspace(-0.16, 0.16, 17),
        y_rad=np.linspace(0.16, -0.16, 17),
    )
    lon, lat, on_disk = grid.lon_lat_centers()
    geom = grid.viewing_geometry()

    # Four corners at (+/-0.16, +/-0.16) rad are well beyond the ~0.1518 rad Earth limb.
    for r, c in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
        assert not on_disk[r, c]
        assert np.isnan(lon[r, c])
        assert np.isnan(lat[r, c])
        assert np.isnan(geom.viewing_zenith_deg[r, c])
        assert np.isnan(geom.footprint_elongation[r, c])
        assert np.isnan(geom.limb_area_stretch[r, c])

    # Center nadir pixel is on-disk; off-disk fraction is strictly between 0 and 1.
    assert on_disk[8, 8]
    assert 0.15 < geom.off_disk_fraction < 0.65

    # Back-of-Earth point (opposite meridian +105 E for GOES-19 at -75 W) is not visible.
    x_back, y_back, vis_back = lonlat_to_geos_rad(
        np.array([105.0, GOES_19_EAST_LON_DEG]),
        np.array([0.0, 0.0]),
        subsatellite_lon_deg=GOES_19_EAST_LON_DEG,
    )
    assert not vis_back[0]
    assert np.isnan(x_back[0]) and np.isnan(y_back[0])
    assert vis_back[1]


def test_geos_limb_vza_and_footprint_elongation_divergence() -> None:
    """VZA and footprint elongation grow monotonically toward the Earth limb."""
    x_rad = np.array([0.0, 0.04, 0.08, 0.12, 0.145, 0.1505])
    y_rad = np.array([0.0])
    grid = GeosGrid.goes19_east(x_rad=x_rad, y_rad=y_rad)
    geom = compute_geos_viewing_geometry(grid)

    vza = geom.viewing_zenith_deg[0]
    elong = geom.footprint_elongation[0]
    stretch = geom.limb_area_stretch[0]

    assert np.all(geom.on_disk_mask[0])
    assert np.all(np.diff(vza) > 0.0)
    assert np.all(np.diff(elong) > 0.0)
    assert np.all(np.diff(stretch) > 0.0)
    assert vza[-1] > 78.0
    assert elong[-1] > 5.0
    assert stretch[-1] > elong[-1]


def test_geos_grid_validation_rejects_non_monotonic_axes() -> None:
    """Non-monotonic or single-element scan axes raise ValueError."""
    with pytest.raises(ValueError, match="strictly"):
        GeosGrid.goes19_east(x_rad=np.array([0.0, 0.02, 0.01]), y_rad=np.array([0.0, 0.01]))
    with pytest.raises(ValueError, match="at least 1"):
        GeosGrid.goes19_east(x_rad=np.array([]), y_rad=np.array([0.0]))


def test_geos_vza_max_filter_regression() -> None:
    """Regression: vza_max_deg masks extreme-limb pixels before regridding."""
    grid = GeosGrid.goes19_east(
        x_rad=np.linspace(-0.15, 0.15, 31),
        y_rad=np.linspace(0.15, -0.15, 31),
    )
    field = np.full(grid.shape, 290.0)
    target = GeoGrid(
        lon_edges=np.linspace(-130.0, -20.0, 12),
        lat_edges=np.linspace(-40.0, 40.0, 10),
    )

    res_all = regrid_geos(field, grid, target, method="nearest", vza_max_deg=89.0)
    res_strict = regrid_geos(field, grid, target, method="nearest", vza_max_deg=40.0)

    valid_all = int(np.sum(np.isfinite(res_all.values)))
    valid_strict = int(np.sum(np.isfinite(res_strict.values)))
    assert valid_strict < valid_all
    assert np.allclose(res_strict.values[np.isfinite(res_strict.values)], 290.0, atol=1e-12)


# ---------------------------------------------------------------------------
# Unit & regression tests: Polar-orbiting VIIRS swath geometry & regridding
# ---------------------------------------------------------------------------


def test_viirs_swath_non_uniform_widening_and_bowtie_detection() -> None:
    """VIIRS swath exhibits off-nadir footprint widening and bowtie overlap at scan edges."""
    swath = SwathGrid.synthetic_viirs_swath(
        n_scans=3,
        detectors_per_scan=16,
        n_across=65,
        center_lat_deg=38.0,
        center_lon_deg=-97.5,
        include_bowtie_deletion=True,
    )
    diag = analyze_swath_geometry(swath)

    assert swath.orbital_altitude_m == VIIRS_ORBITAL_ALTITUDE_M
    assert diag.max_widening_ratio > 1.5
    assert diag.spacing_cv > 0.05
    assert diag.bowtie_fraction > 0.0
    assert 0.0 < diag.valid_fraction < 1.0

    # Nadir across-track spacing must be strictly smaller than edge spacing.
    mid_col = swath.shape[1] // 2
    nadir_dx = np.nanmedian(diag.across_track_spacing_km[:, mid_col])
    edge_dx = np.nanmedian(diag.across_track_spacing_km[:, 2])
    assert edge_dx > 1.5 * nadir_dx


def test_viirs_swath_regrid_constant_and_smooth_fields() -> None:
    """Swath regridding preserves constants and improves smooth-field RMSE with gaussian/idw."""
    swath = SwathGrid.synthetic_viirs_swath(
        n_scans=4,
        detectors_per_scan=8,
        n_across=45,
        center_lat_deg=35.0,
        center_lon_deg=-95.0,
        swath_half_angle_deg=35.0,
        include_bowtie_deletion=True,
    )
    target = GeoGrid(
        lon_edges=np.linspace(-100.0, -90.0, 13),
        lat_edges=np.linspace(33.5, 36.5, 11),
    )

    const_field = np.full(swath.shape, 285.5)
    for method in ("nearest", "gaussian", "idw"):
        res = regrid_swath(const_field, swath, target, method=method)
        mapped = np.isfinite(res.values)
        assert np.any(mapped)
        assert np.allclose(res.values[mapped], 285.5, atol=1e-10)

    # Smooth analytic field on the swath & target.
    smooth_src = 280.0 + 3.0 * np.sin(np.deg2rad(4.0 * swath.lon_deg)) * np.cos(
        np.deg2rad(4.0 * swath.lat_deg)
    )
    t_lon, t_lat = np.meshgrid(target.lon_centers, target.lat_centers)
    smooth_ref = 280.0 + 3.0 * np.sin(np.deg2rad(4.0 * t_lon)) * np.cos(np.deg2rad(4.0 * t_lat))

    res_nn = regrid_swath_timed(smooth_src, swath, target, method="nearest")
    res_gauss = regrid_swath_timed(smooth_src, swath, target, method="gaussian")
    res_idw = regrid_swath_timed(smooth_src, swath, target, method="idw")

    both_valid = np.isfinite(res_nn.values) & np.isfinite(res_gauss.values) & np.isfinite(
        res_idw.values
    )
    assert np.sum(both_valid) >= 20
    rmse_nn = float(np.sqrt(np.mean((res_nn.values[both_valid] - smooth_ref[both_valid]) ** 2)))
    rmse_gauss = float(
        np.sqrt(np.mean((res_gauss.values[both_valid] - smooth_ref[both_valid]) ** 2))
    )
    rmse_idw = float(np.sqrt(np.mean((res_idw.values[both_valid] - smooth_ref[both_valid]) ** 2)))
    assert rmse_gauss <= rmse_nn + 1e-6
    assert rmse_idw <= rmse_nn + 1e-6
    assert res_gauss.build_s >= 0.0 and res_gauss.apply_s >= 0.0


def test_viirs_swath_antimeridian_spacing_regression() -> None:
    """Regression: swath crossing +/-180 deg longitude has no 360-degree spacing spike."""
    swath = SwathGrid.synthetic_viirs_swath(
        n_scans=2,
        detectors_per_scan=8,
        n_across=31,
        center_lat_deg=50.0,
        center_lon_deg=179.5,
        swath_half_angle_deg=25.0,
        include_bowtie_deletion=False,
    )
    diag = analyze_swath_geometry(swath)
    finite_dx = diag.across_track_spacing_km[np.isfinite(diag.across_track_spacing_km)]
    assert np.all(finite_dx > 0.0)
    assert float(np.max(finite_dx)) < 250.0


def test_swath_validation_errors() -> None:
    """Malformed swath arrays or invalid regrid arguments raise ValueError."""
    with pytest.raises(ValueError, match="2-D"):
        SwathGrid(lon_deg=np.array([1.0, 2.0]), lat_deg=np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="shape"):
        SwathGrid(lon_deg=np.zeros((2, 3)), lat_deg=np.zeros((3, 2)))

    swath = SwathGrid.synthetic_viirs_swath(n_scans=1, detectors_per_scan=4, n_across=9)
    target = _conus_target_grid(4, 4)
    with pytest.raises(ValueError, match="method"):
        regrid_swath(np.ones(swath.shape), swath, target, method="unsupported")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="radius_of_influence_m"):
        regrid_swath(np.ones(swath.shape), swath, target, radius_of_influence_m=-100.0)


# ---------------------------------------------------------------------------
# BDD & Integration tests: unified satellite operator facade
# ---------------------------------------------------------------------------


def test_bdd_goes19_abi_regrid_with_parallax_and_covariates() -> None:
    """Given a GOES-19 ABI sector with off-disk corners and a 10 km cloud top,
    When regridded onto a CONUS GeoGrid through regrid_satellite,
    Then space pixels are masked, constants are preserved, and parallax/VZA
    diagnostics are populated without target reference leakage.
    """
    geos = GeosGrid.abi_sector(
        satellite="goes19",
        x_bounds_rad=(-0.10, 0.02),
        y_bounds_rad=(0.05, 0.16),
        n_x=25,
        n_y=25,
    )
    target = _conus_target_grid(10, 12)
    field = np.full(geos.shape, 240.0)

    report = regrid_satellite(
        field,
        geos,
        target,
        method="gaussian",
        cloud_top_height_m=10_000.0,
    )
    assert isinstance(report, SatelliteOperatorReport)
    assert report.sensor_family == "geos"
    assert report.off_disk_or_bowtie_fraction > 0.0
    assert report.mapped_target_fraction > 0.0
    assert report.parallax_max_shift_m is not None
    assert report.parallax_max_shift_m > 1000.0
    mapped = np.isfinite(report.regrid_result.values)
    assert np.allclose(report.regrid_result.values[mapped], 240.0, atol=1e-10)

    cov = satellite_distortion_covariates(geos, cloud_top_height_m=10_000.0)
    assert "viewing_zenith_deg" in cov
    assert "footprint_elongation" in cov
    assert "parallax_shift_m" in cov
    assert cov["off_disk_fraction"] == pytest.approx(report.off_disk_or_bowtie_fraction)


def test_bdd_viirs_swath_regrid_to_projected_grid() -> None:
    """Given a synthetic VIIRS polar swath over the Great Plains,
    When regridded onto a ProjectedGrid (HRRR LCC subdomain) via regrid_satellite,
    Then irregular 2-D swath geometry maps cleanly onto the projected target.
    """
    swath = SwathGrid.synthetic_viirs_swath(
        n_scans=3,
        detectors_per_scan=8,
        n_across=35,
        center_lat_deg=35.5,
        center_lon_deg=-97.5,
        swath_half_angle_deg=30.0,
        include_bowtie_deletion=True,
    )
    hrrr_sub = ProjectedGrid.hrrr_lcc(
        nx=12,
        ny=10,
        dx_m=12_000.0,
        dy_m=12_000.0,
        lon1_deg=-98.5,
        lat1_deg=34.5,
    )
    field = np.full(swath.shape, 301.25)

    report = regrid_satellite(field, swath, hrrr_sub, method="idw")
    assert report.sensor_family == "swath"
    assert report.mapped_target_fraction > 0.5
    assert report.max_footprint_elongation > 1.0
    mapped = np.isfinite(report.regrid_result.values)
    assert np.allclose(report.regrid_result.values[mapped], 301.25, atol=1e-10)

    cov = satellite_distortion_covariates(swath)
    assert "across_track_spacing_km" in cov
    assert "bowtie_overlap_mask" in cov
    assert "off_nadir_widening_ratio" in cov

    versions = satellite_engine_versions()
    assert versions["pyresample"] is not None
    assert versions["numpy"] is not None
