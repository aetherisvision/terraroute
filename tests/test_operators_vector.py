"""Wave-1 vector wind rotation and diagnostics tests.

Verifies exact meridian-convergence rotation (``uvRelativeToGrid = 1``),
3-D Cartesian tangent transport, deterministic refusal of unrotated scalar
averaging, synthetic pure-zonal and Williamson et al. (1992) solid-body
rotation fields, and every vector diagnostic metric + runtime/RSS telemetry.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from terraroute.study.operators.diagnostics import (
    DEFAULT_ANGLE_SPEED_THRESHOLD_MS,
    circular_angular_error_deg,
    compute_vector_diagnostics,
    evaluate_vector_regrid,
    jacobian_distortion,
    kinetic_energy_ratio,
    measure_execution,
    speed_bias,
    vector_rmse,
    vorticity_and_divergence,
    vorticity_divergence_rmse,
)
from terraroute.study.operators.geographic import GeoGrid
from terraroute.study.operators.projected import (
    NCEP_SPHERE_RADIUS_M,
    ProjectedGrid,
    regrid_projected,
)
from terraroute.study.operators.vector import (
    UnrotatedVectorError,
    VectorField,
    cartesian_3d_to_earth,
    earth_to_cartesian_3d,
    lcc_meridian_convergence_deg,
    meridian_convergence_deg,
    polar_stereographic_meridian_convergence_deg,
    regrid_vector,
    regrid_vector_timed,
    rotate_earth_to_grid,
    rotate_grid_to_earth,
    scalar_average_vector,
    synthetic_pure_zonal_wind,
    synthetic_solid_body_wind,
)


@pytest.fixture(scope="module")
def pyproj_mod():
    return pytest.importorskip("pyproj")


@pytest.fixture(scope="module")
def engine():
    pytest.importorskip("pyproj")
    return pytest.importorskip("xesmf")


def test_meridian_convergence_matches_pyproj_for_lcc_and_polar_stereographic(pyproj_mod):
    # Western CONUS HRRR LCC (far west of lon_0 = -97.5 -> ~-15 deg convergence).
    hrrr_w = ProjectedGrid.hrrr_lcc(10, 10, i_start=50, j_start=100)
    lon_w, _ = hrrr_w.lon_lat_centers()
    conv_pyproj_w = hrrr_w.meridian_convergence_deg()
    conv_analytic_w = lcc_meridian_convergence_deg(lon_w, lon_0_deg=-97.5, lat_1_deg=38.5)
    np.testing.assert_allclose(conv_pyproj_w, conv_analytic_w, rtol=0.0, atol=1e-9)
    assert float(conv_pyproj_w.mean()) < -10.0

    # Eastern CONUS HRRR LCC (east of lon_0 = -97.5 -> positive convergence).
    hrrr_e = ProjectedGrid.hrrr_lcc(10, 10, i_start=1500, j_start=500)
    lon_e, _ = hrrr_e.lon_lat_centers()
    conv_pyproj_e = hrrr_e.meridian_convergence_deg()
    conv_analytic_e = lcc_meridian_convergence_deg(lon_e, lon_0_deg=-97.5, lat_1_deg=38.5)
    np.testing.assert_allclose(conv_pyproj_e, conv_analytic_e, rtol=0.0, atol=1e-9)
    assert float(conv_pyproj_e.mean()) > 10.0

    # Stage IV HRAP North Polar Stereographic (lon_0 = -105.0).
    stage4 = ProjectedGrid.stage4_polar_stereographic(10, 10, i_start=100, j_start=200)
    lon_s4, _ = stage4.lon_lat_centers()
    conv_s4 = stage4.meridian_convergence_deg()
    conv_s4_ref = polar_stereographic_meridian_convergence_deg(
        lon_s4, lon_0_deg=-105.0, lat_0_deg=90.0
    )
    np.testing.assert_allclose(conv_s4, conv_s4_ref, rtol=0.0, atol=1e-9)

    # South Polar Stereographic flips sign.
    south_conv = polar_stereographic_meridian_convergence_deg(
        np.array([30.0]), lon_0_deg=0.0, lat_0_deg=-90.0
    )
    np.testing.assert_allclose(south_conv, [-30.0], atol=1e-12)

    # GeoGrid has identically zero meridian convergence.
    geo = GeoGrid(np.linspace(-100.0, -95.0, 6), np.linspace(35.0, 40.0, 6))
    np.testing.assert_array_equal(meridian_convergence_deg(geo), np.zeros((5, 5)))


def test_rotation_and_cartesian_3d_are_exact_orthogonal_inverses():
    rng = np.random.default_rng(42)
    u_e = rng.uniform(-30.0, 30.0, size=(8, 9))
    v_n = rng.uniform(-30.0, 30.0, size=(8, 9))
    conv = rng.uniform(-45.0, 45.0, size=(8, 9))
    lon = rng.uniform(-180.0, 180.0, size=(8, 9))
    lat = rng.uniform(-80.0, 80.0, size=(8, 9))

    u_g, v_g = rotate_earth_to_grid(u_e, v_n, conv)
    u_e2, v_n2 = rotate_grid_to_earth(u_g, v_g, conv)
    np.testing.assert_allclose(u_e2, u_e, atol=1e-13)
    np.testing.assert_allclose(v_n2, v_n, atol=1e-13)
    np.testing.assert_allclose(np.hypot(u_g, v_g), np.hypot(u_e, v_n), atol=1e-13)

    vx, vy, vz = earth_to_cartesian_3d(u_e, v_n, lon, lat)
    u_e3, v_n3 = cartesian_3d_to_earth(vx, vy, vz, lon, lat)
    np.testing.assert_allclose(u_e3, u_e, atol=1e-13)
    np.testing.assert_allclose(v_n3, v_n, atol=1e-13)
    np.testing.assert_allclose(np.sqrt(vx**2 + vy**2 + vz**2), np.hypot(u_e, v_n), atol=1e-13)


def test_unrotated_scalar_averaging_of_grid_relative_winds_is_refused(pyproj_mod):
    hrrr = ProjectedGrid.hrrr_lcc(8, 8, i_start=100, j_start=200)
    target = GeoGrid(np.linspace(-118.0, -117.0, 5), np.linspace(28.0, 29.0, 5))
    u_g, v_g = synthetic_pure_zonal_wind(hrrr, u0_ms=15.0, frame="grid_relative")

    # 1. Explicit rotate=False on uvRelativeToGrid=1 grid.
    with pytest.raises(UnrotatedVectorError, match="unrotated"):
        regrid_vector_timed("bilinear", u_g, v_g, hrrr, target, rotate=False)

    # 2. Contradictory metadata claiming grid-relative winds are already Earth-relative.
    with pytest.raises(UnrotatedVectorError, match="uvRelativeToGrid=1"):
        regrid_vector_timed(
            "bilinear",
            u_g,
            v_g,
            hrrr,
            target,
            source_frame="earth_relative",
            uv_relative_to_grid=True,
        )

    # 3. Direct scalar averaging helper refuses grid-relative winds deterministically.
    with pytest.raises(UnrotatedVectorError, match="unrotated"):
        scalar_average_vector("conservative", u_g, v_g, hrrr, target)

    # 4. VectorField constructor rejects contradictory uv_relative_to_grid=True + earth_relative.
    with pytest.raises(UnrotatedVectorError, match="uvRelativeToGrid=1"):
        VectorField(u_g, v_g, hrrr, frame="earth_relative", uv_relative_to_grid=True)


def test_pure_zonal_wind_rotation_eliminates_grid_convergence_error(engine):
    # Far-west HRRR patch (~-15 deg meridian convergence) -> interior GeoGrid.
    hrrr = ProjectedGrid.hrrr_lcc(28, 28, i_start=60, j_start=150)
    lon_h, lat_h = hrrr.lon_lat_centers()
    target = GeoGrid(
        np.linspace(float(lon_h[5:-5, 5:-5].min()), float(lon_h[5:-5, 5:-5].max()), 10),
        np.linspace(float(lat_h[5:-5, 5:-5].min()), float(lat_h[5:-5, 5:-5].max()), 10),
    )

    u_grid, v_grid = synthetic_pure_zonal_wind(hrrr, u0_ms=15.0, frame="grid_relative")
    u_ref, v_ref = synthetic_pure_zonal_wind(target, u0_ms=15.0, frame="earth_relative")

    # Sanity check: grid-relative v_grid is non-zero (~ -4 m/s) because meridians tilt ~-15 deg.
    assert float(np.abs(v_grid).mean()) > 3.0

    for transport in ("cartesian_3d", "earth_components"):
        result, diag = evaluate_vector_regrid(
            "bilinear",
            u_grid,
            v_grid,
            u_ref,
            v_ref,
            hrrr,
            target,
            source_frame="grid_relative",
            transport=transport,
        )
        assert result.frame == "earth_relative"
        assert diag.vector_rmse < 1e-3
        assert abs(diag.speed_bias) < 1e-3
        assert diag.circular_angular_error_deg < 1e-2
        assert diag.ke_ratio == pytest.approx(1.0, abs=1e-4)
        assert diag.wall_time_ms >= 0.0
        assert diag.peak_rss_mb > 0.0

    # Demonstrate why unrotated scalar remapping fails badly (~15 deg angular error, ~4 m/s VRMSE).
    u_bad = regrid_projected("bilinear", u_grid, hrrr, target)
    v_bad = regrid_projected("bilinear", v_grid, hrrr, target)
    bad_diag = compute_vector_diagnostics(u_bad, v_bad, u_ref, v_ref, target)
    assert bad_diag.vector_rmse > 3.5
    assert bad_diag.circular_angular_error_deg > 13.0


@pytest.mark.parametrize("alpha_deg", [0.0, 35.0])
def test_solid_body_rotation_wind_on_hrrr_and_stage4_preserves_dynamics(engine, alpha_deg):
    # Stage IV Polar Stereographic (off central meridian, strong convergence) -> GeoGrid.
    stage4 = ProjectedGrid.stage4_polar_stereographic(28, 28, i_start=720, j_start=380)
    lon_s4, lat_s4 = stage4.lon_lat_centers()
    target = GeoGrid(
        np.linspace(float(lon_s4[5:-5, 5:-5].min()), float(lon_s4[5:-5, 5:-5].max()), 10),
        np.linspace(float(lat_s4[5:-5, 5:-5].min()), float(lat_s4[5:-5, 5:-5].max()), 10),
    )

    u_grid, v_grid = synthetic_solid_body_wind(
        stage4, u0_ms=20.0, alpha_deg=alpha_deg, frame="grid_relative"
    )
    u_ref, v_ref = synthetic_solid_body_wind(
        target, u0_ms=20.0, alpha_deg=alpha_deg, frame="earth_relative"
    )

    _, diag_bilin = evaluate_vector_regrid(
        "bilinear", u_grid, v_grid, u_ref, v_ref, stage4, target
    )
    _, diag_patch = evaluate_vector_regrid("patch", u_grid, v_grid, u_ref, v_ref, stage4, target)

    assert diag_bilin.vector_rmse < 0.02
    assert diag_patch.vector_rmse < 0.01
    assert diag_patch.circular_angular_error_deg < 0.05
    assert diag_patch.ke_ratio == pytest.approx(1.0, abs=1e-3)
    assert diag_patch.vorticity_rmse < 5e-7
    assert diag_patch.divergence_rmse < 5e-7

    # Also test target_frame='grid_relative' round-trip across projections (HRRR -> Stage IV).
    hrrr_wide = ProjectedGrid.hrrr_lcc(45, 45, i_start=877, j_start=396)
    stage4_sub = ProjectedGrid.stage4_polar_stereographic(12, 12, i_start=561, j_start=319)
    u_h, v_h = synthetic_solid_body_wind(
        hrrr_wide, u0_ms=20.0, alpha_deg=alpha_deg, frame="grid_relative"
    )
    u_s4_g, v_s4_g = regrid_vector(
        "bilinear", u_h, v_h, hrrr_wide, stage4_sub, target_frame="grid_relative"
    )
    u_s4_e, v_s4_e = rotate_grid_to_earth(u_s4_g, v_s4_g, stage4_sub.meridian_convergence_deg())
    u_s4_ref, v_s4_ref = synthetic_solid_body_wind(
        stage4_sub, u0_ms=20.0, alpha_deg=alpha_deg, frame="earth_relative"
    )
    assert vector_rmse(u_s4_e, v_s4_e, u_s4_ref, v_s4_ref) < 0.02


def test_vorticity_and_divergence_match_analytic_solid_body_on_geo_and_projected(pyproj_mod):
    u0 = 20.0
    alpha_deg = 25.0
    alpha = math.radians(alpha_deg)

    # 1. Geographic grid (0.25 deg spacing).
    geo = GeoGrid(np.arange(-100.0, -94.0 + 0.01, 0.25), np.arange(35.0, 41.0 + 0.01, 0.25))
    u_geo, v_geo = synthetic_solid_body_wind(geo, u0_ms=u0, alpha_deg=alpha_deg)
    vort_g, div_g = vorticity_and_divergence(u_geo, v_geo, geo)
    glon, glat = np.meshgrid(np.deg2rad(geo.lon_centers), np.deg2rad(geo.lat_centers))
    radius_geo = 6371.0088 * 1000.0
    vort_exact_g = (2.0 * u0 / radius_geo) * (
        np.sin(glat) * math.cos(alpha) - np.cos(glat) * np.cos(glon) * math.sin(alpha)
    )
    sl = (slice(2, -2), slice(2, -2))
    np.testing.assert_allclose(vort_g[sl], vort_exact_g[sl], rtol=1e-3, atol=1e-9)
    np.testing.assert_allclose(div_g[sl], 0.0, atol=1e-9)

    # 2. Conformal ProjectedGrid (HRRR 3 km LCC, using conformal map-scale identity).
    hrrr = ProjectedGrid.hrrr_lcc(20, 20, i_start=700, j_start=450)
    u_h, v_h = synthetic_solid_body_wind(
        hrrr, u0_ms=u0, alpha_deg=alpha_deg, frame="earth_relative"
    )
    vort_h, div_h = vorticity_and_divergence(u_h, v_h, hrrr)
    hlon, hlat = hrrr.lon_lat_centers()
    hlon_r, hlat_r = np.deg2rad(hlon), np.deg2rad(hlat)
    vort_exact_h = (2.0 * u0 / NCEP_SPHERE_RADIUS_M) * (
        np.sin(hlat_r) * math.cos(alpha) - np.cos(hlat_r) * np.cos(hlon_r) * math.sin(alpha)
    )
    np.testing.assert_allclose(vort_h[sl], vort_exact_h[sl], rtol=1e-3, atol=1e-9)
    np.testing.assert_allclose(div_h[sl], 0.0, atol=1e-9)


def test_vector_diagnostics_metrics_calm_mask_branch_cut_jacobian_and_telemetry(pyproj_mod):
    # Branch-cut wrap-around (+179 deg vs -179 deg = 2 deg error) and calm mask (speed <= 1 m/s).
    ang_ref = np.deg2rad(np.array([[179.0, 0.0], [90.0, 45.0]]))
    ang_pred = np.deg2rad(np.array([[-179.0, 10.0], [90.0, 135.0]]))
    speeds = np.array([[10.0, 5.0], [0.8, 0.5]])  # bottom row is calm (<= 1.0 m/s) -> masked!
    u_ref = speeds * np.cos(ang_ref)
    v_ref = speeds * np.sin(ang_ref)
    u_pred = speeds * np.cos(ang_pred)
    v_pred = speeds * np.sin(ang_pred)

    mean_ang, rmse_ang, count = circular_angular_error_deg(
        u_pred, v_pred, u_ref, v_ref, speed_threshold_ms=DEFAULT_ANGLE_SPEED_THRESHOLD_MS
    )
    assert count == 2
    assert mean_ang == pytest.approx(6.0, abs=1e-12)  # mean(|2|, |10|) = 6 deg
    assert rmse_ang == pytest.approx(math.sqrt((4.0 + 100.0) / 2.0), abs=1e-12)

    # Speed bias and KE ratio on exact scaling by 1.2x.
    assert speed_bias(1.2 * u_ref, 1.2 * v_ref, u_ref, v_ref) == pytest.approx(
        0.2 * float(np.mean(speeds)), abs=1e-12
    )
    assert kinetic_energy_ratio(1.2 * u_ref, 1.2 * v_ref, u_ref, v_ref) == pytest.approx(
        1.44, abs=1e-12
    )
    assert vector_rmse(u_ref, v_ref, u_ref, v_ref) == 0.0

    # Zero vorticity/divergence RMSE on identical fields.
    geo = GeoGrid(np.linspace(-100.0, -96.0, 6), np.linspace(35.0, 39.0, 6))
    u_z, v_z = synthetic_pure_zonal_wind(geo, u0_ms=10.0)
    vort_r, div_r = vorticity_divergence_rmse(u_z, v_z, u_z, v_z, geo)
    assert vort_r == 0.0 and div_r == 0.0

    # Jacobian distortion on HRRR LCC vs Stage IV Polar Stereographic.
    hrrr_center = ProjectedGrid.hrrr_lcc(10, 10, i_start=895, j_start=525)
    j_hrrr = jacobian_distortion(hrrr_center)
    assert j_hrrr.min <= j_hrrr.p50 <= j_hrrr.p95 <= j_hrrr.max
    assert j_hrrr.ratio_max_min >= 1.0
    # Near tangent parallel 38.5 N, LCC areal scale is close to 1.0.
    assert j_hrrr.p50 == pytest.approx(1.0, abs=0.05)

    stage4_south = ProjectedGrid.stage4_polar_stereographic(10, 10, i_start=450, j_start=50)
    j_s4 = jacobian_distortion(stage4_south)
    # South of true-scale 60 N, Polar Stereographic inflates map area: J > 1.
    assert j_s4.min > 1.5
    # North of 60 N toward the pole, Polar Stereographic shrinks map area: J < 1.
    stage4_polar = ProjectedGrid.stage4_polar_stereographic(10, 10, i_start=500, j_start=1100)
    j_s4_polar = jacobian_distortion(stage4_polar)
    assert j_s4_polar.max < 1.0

    # Telemetry captures finite positive wall_time_ms and peak_rss_mb.
    val, tel = measure_execution(lambda x: x + 1, 41)
    assert val == 42
    assert tel.wall_time_ms >= 0.0
    assert tel.peak_rss_mb > 0.0
