"""Wave-1 projected operator tests: HRRR LCC, Stage IV Polar Stereographic, and NCEP datum policy.

All reference checks use closed-form Snyder (1987) spherical projection
equations and deterministic fixture sub-domains (zero live GRIB2 fetching).
"""

from __future__ import annotations

import numpy as np
import pytest

from terraroute.study.operators import projected as proj_mod
from terraroute.study.operators.geographic import (
    EXTENDED_METHODS,
    EngineUnavailable,
    GeoGrid,
)
from terraroute.study.operators.projected import (
    DEFAULT_DATUM_TOLERANCE_M,
    HRAP_SPHERE_RADIUS_M,
    NCEP_SPHERE_RADIUS_M,
    DatumMismatchError,
    ProjectedGrid,
    clear_projected_regridder_cache,
    detect_sphere_wgs84_datum_shift,
    regrid_projected,
    regrid_projected_timed,
    regrid_projected_weights,
    validate_datum_policy,
)


def _snyder_spherical_lcc_inverse(
    x_m: np.ndarray,
    y_m: np.ndarray,
    *,
    lat_1_deg: float = 38.5,
    lat_0_deg: float = 38.5,
    lon_0_deg: float = -97.5,
    radius_m: float = NCEP_SPHERE_RADIUS_M,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent Snyder (1987) tangent-cone spherical LCC inverse equations."""
    lat1 = np.deg2rad(lat_1_deg)
    lat0 = np.deg2rad(lat_0_deg)
    lon0 = np.deg2rad(lon_0_deg)
    n = np.sin(lat1)
    f_val = np.cos(lat1) * np.tan(0.25 * np.pi + 0.5 * lat1) ** n / n
    rho0 = radius_m * f_val / np.tan(0.25 * np.pi + 0.5 * lat0) ** n
    rho = np.sign(n) * np.hypot(x_m, rho0 - y_m)
    theta = np.arctan2(x_m, rho0 - y_m)
    lat = 2.0 * np.arctan((radius_m * f_val / rho) ** (1.0 / n)) - 0.5 * np.pi
    lon = lon0 + theta / n
    return np.rad2deg(lon), np.rad2deg(lat)


def _snyder_spherical_stere_inverse(
    x_m: np.ndarray,
    y_m: np.ndarray,
    *,
    lat_ts_deg: float = 60.0,
    lon_0_deg: float = -105.0,
    radius_m: float = HRAP_SPHERE_RADIUS_M,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent Snyder (1987) North Polar Stereographic spherical inverse equations."""
    lat_ts = np.deg2rad(lat_ts_deg)
    lon0 = np.deg2rad(lon_0_deg)
    k0 = 0.5 * (1.0 + np.sin(lat_ts))
    rho = np.hypot(x_m, y_m)
    c = 2.0 * np.arctan2(rho, 2.0 * radius_m * k0)
    lat = 0.5 * np.pi - c
    lon = lon0 + np.arctan2(x_m, -y_m)
    return np.rad2deg(lon), np.rad2deg(lat)


def _haversine_m(
    lon1_deg: np.ndarray,
    lat1_deg: np.ndarray,
    lon2_deg: np.ndarray,
    lat2_deg: np.ndarray,
    *,
    radius_m: float,
) -> np.ndarray:
    lon1, lat1 = np.deg2rad(lon1_deg), np.deg2rad(lat1_deg)
    lon2, lat2 = np.deg2rad(lon2_deg), np.deg2rad(lat2_deg)
    half = (
        np.sin(0.5 * (lat2 - lat1)) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(0.5 * (lon2 - lon1)) ** 2
    )
    return 2.0 * radius_m * np.arcsin(np.sqrt(np.clip(half, 0.0, 1.0)))


@pytest.fixture(scope="module")
def pyproj_mod():
    return pytest.importorskip("pyproj")


@pytest.fixture(scope="module")
def engine():
    pytest.importorskip("pyproj")
    return pytest.importorskip("xesmf")


def test_hrrr_lcc_matches_ncep_spherical_reference_within_one_meter(pyproj_mod):
    # Sample across the CONUS HRRR domain (coarse stride over full 1799x1059 extent).
    grid = ProjectedGrid.hrrr_lcc(18, 11, dx_m=300_000.0, dy_m=300_000.0)
    assert "+nadgrids=@null" in grid.proj4
    assert grid.earth_radius_m == NCEP_SPHERE_RADIUS_M
    assert grid.uv_relative_to_grid is True

    lon_c, lat_c = grid.lon_lat_centers()
    xc, yc = np.meshgrid(grid.x_centers, grid.y_centers)
    lon_ref, lat_ref = _snyder_spherical_lcc_inverse(xc, yc)

    err_m = _haversine_m(lon_c, lat_c, lon_ref, lat_ref, radius_m=NCEP_SPHERE_RADIUS_M)
    assert float(err_m.max()) < DEFAULT_DATUM_TOLERANCE_M
    assert float(err_m.max()) < 1e-5
    # Verify exact SW corner centre (La1=21.138123, Lo1=-122.719528) for native 3 km grid.
    sw_grid = ProjectedGrid.hrrr_lcc(4, 4)
    sw_lon, sw_lat = sw_grid.lon_lat_centers()
    sw_err_m = float(
        _haversine_m(
            np.array([sw_lon[0, 0]]),
            np.array([sw_lat[0, 0]]),
            np.array([-122.719528]),
            np.array([21.138123]),
            radius_m=NCEP_SPHERE_RADIUS_M,
        )[0]
    )
    assert sw_err_m < DEFAULT_DATUM_TOLERANCE_M


@pytest.mark.parametrize("radius_m", [HRAP_SPHERE_RADIUS_M, NCEP_SPHERE_RADIUS_M])
def test_stage4_polar_stereographic_matches_reference_within_one_meter(pyproj_mod, radius_m):
    grid = ProjectedGrid.stage4_polar_stereographic(
        14, 10, dx_m=476_250.0, dy_m=476_250.0, earth_radius_m=radius_m
    )
    assert "+nadgrids=@null" in grid.proj4
    assert grid.earth_radius_m == radius_m
    assert grid.projection_family == "polar_stereographic"

    lon_c, lat_c = grid.lon_lat_centers()
    xc, yc = np.meshgrid(grid.x_centers, grid.y_centers)
    lon_ref, lat_ref = _snyder_spherical_stere_inverse(xc, yc, radius_m=radius_m)

    err_m = _haversine_m(lon_c, lat_c, lon_ref, lat_ref, radius_m=radius_m)
    assert float(err_m.max()) < DEFAULT_DATUM_TOLERANCE_M
    assert float(err_m.max()) < 1e-5

    # Native 4.7625 km SW corner matches Stage IV La1=23.117, Lo1=-119.023.
    sw = ProjectedGrid.stage4_polar_stereographic(4, 4, earth_radius_m=radius_m)
    sw_lon, sw_lat = sw.lon_lat_centers()
    sw_err_m = float(
        _haversine_m(
            np.array([sw_lon[0, 0]]),
            np.array([sw_lat[0, 0]]),
            np.array([-119.023]),
            np.array([23.117]),
            radius_m=radius_m,
        )[0]
    )
    assert sw_err_m < DEFAULT_DATUM_TOLERANCE_M


def test_naive_sphere_to_wgs84_triggers_18km_shift_detection_and_refusal(pyproj_mod):
    hrrr = ProjectedGrid.hrrr_lcc(8, 8, i_start=800, j_start=500)
    report_60n = detect_sphere_wgs84_datum_shift(hrrr, lon_deg=-97.5, lat_deg=60.0)
    assert report_60n.shift_detected is True
    assert 17_500.0 < report_60n.max_shift_m < 19_500.0
    assert 0.155 < report_60n.max_lat_shift_deg < 0.175

    stage4 = ProjectedGrid.stage4_polar_stereographic(8, 8, i_start=400, j_start=400)
    report_stage4 = detect_sphere_wgs84_datum_shift(stage4, lon_deg=-105.0, lat_deg=60.0)
    assert report_stage4.shift_detected is True
    assert 17_500.0 < report_stage4.max_shift_m < 19_500.0

    # Spherical PROJ.4 strings without +nadgrids=@null or with +towgs84=0,0,0 are refused.
    naive_towgs84 = (
        "+proj=lcc +lat_1=38.5 +lat_2=38.5 +lat_0=38.5 +lon_0=-97.5 "
        "+a=6371229 +b=6371229 +towgs84=0,0,0 +units=m +no_defs"
    )
    missing_null = (
        "+proj=lcc +lat_1=38.5 +lat_2=38.5 +lat_0=38.5 +lon_0=-97.5 "
        "+a=6371229 +b=6371229 +units=m +no_defs"
    )
    with pytest.raises(DatumMismatchError, match="18 km|nadgrids"):
        ProjectedGrid(np.array([0.0, 3000.0]), np.array([0.0, 3000.0]), naive_towgs84)
    with pytest.raises(DatumMismatchError, match="nadgrids=@null"):
        ProjectedGrid(np.array([0.0, 3000.0]), np.array([0.0, 3000.0]), missing_null)
    with pytest.raises(DatumMismatchError, match="datum conflation"):
        validate_datum_policy(naive_towgs84, datum_policy="refuse")
    with pytest.raises(DatumMismatchError, match="datum conflation"):
        validate_datum_policy(missing_null, datum_policy="refuse")

    # Explicitly authorizing the transform bypasses the refusal cleanly.
    explicit_grid = ProjectedGrid(
        np.array([0.0, 3000.0]),
        np.array([0.0, 3000.0]),
        naive_towgs84,
        datum_policy="explicit_transform",
    )
    assert explicit_grid.datum_policy == "explicit_transform"
    ok_report = validate_datum_policy(hrrr.proj4, datum_policy="refuse")
    assert ok_report.shift_detected is True


def test_projected_grid_validation_and_engine_unavailable(monkeypatch):
    with pytest.raises(ValueError, match="strictly increasing"):
        ProjectedGrid(
            np.array([0.0, 0.0]),
            np.array([0.0, 3000.0]),
            "+proj=lcc +lat_1=38.5 +lat_2=38.5 +lat_0=38.5 +lon_0=-97.5 "
            "+a=6371229 +b=6371229 +nadgrids=@null +units=m +no_defs",
        )

    def no_pyproj(name):
        raise ImportError(name)

    monkeypatch.setattr(proj_mod, "import_module", no_pyproj)
    with pytest.raises(EngineUnavailable):
        ProjectedGrid.hrrr_lcc(4, 4)


def test_projected_cell_areas_match_esmf_polygon_areas(engine):
    hrrr = ProjectedGrid.hrrr_lcc(12, 10, i_start=700, j_start=450)
    stage4 = ProjectedGrid.stage4_polar_stereographic(12, 10, i_start=450, j_start=350)
    for grid, radius_km in (
        (hrrr, NCEP_SPHERE_RADIUS_M * 1e-3),
        (stage4, HRAP_SPHERE_RADIUS_M * 1e-3),
    ):
        esmf_areas = np.asarray(engine.util.cell_area(grid.to_dataset(), earth_radius=radius_km))
        rel_err = np.max(np.abs(grid.cell_areas_km2 - esmf_areas) / esmf_areas)
        assert rel_err < 1e-4


def test_hrrr_and_stage4_curvilinear_regridding_across_all_methods(engine):
    clear_projected_regridder_cache()
    hrrr = ProjectedGrid.hrrr_lcc(24, 24, i_start=750, j_start=450)
    lon_h, lat_h = hrrr.lon_lat_centers()

    # Interior geographic target strictly inside the HRRR patch.
    target_geo = GeoGrid(
        np.linspace(float(lon_h[4:-4, 4:-4].min()), float(lon_h[4:-4, 4:-4].max()), 11),
        np.linspace(float(lat_h[4:-4, 4:-4].min()), float(lat_h[4:-4, 4:-4].max()), 11),
    )

    # Smooth synthetic field evaluated analytically on both source and target.
    def smooth_field(lon_deg: np.ndarray, lat_deg: np.ndarray) -> np.ndarray:
        lon_r, lat_r = np.deg2rad(lon_deg), np.deg2rad(lat_deg)
        return 280.0 + 15.0 * np.cos(8.0 * lat_r) * np.sin(8.0 * lon_r)

    ones = np.full(hrrr.shape, 42.0)
    src_smooth = smooth_field(lon_h, lat_h)
    tlon, tlat = np.meshgrid(target_geo.lon_centers, target_geo.lat_centers)
    ref_smooth = smooth_field(tlon, tlat)

    rmses: dict[str, float] = {}
    for method in EXTENDED_METHODS:
        out_const = regrid_projected(method, ones, hrrr, target_geo)
        assert out_const.shape == target_geo.shape
        np.testing.assert_allclose(out_const, 42.0, rtol=0.0, atol=1e-12)

        res = regrid_projected_timed(method, src_smooth, hrrr, target_geo)
        assert res.cached is True
        rmses[method] = float(np.sqrt(np.mean((res.values - ref_smooth) ** 2)))

    # Higher-order patch/bicubic matches identically and both smooth interpolators beat nearest.
    assert rmses["patch"] == pytest.approx(rmses["bicubic"], abs=1e-15)
    assert rmses["patch"] < rmses["nearest"]
    assert rmses["bilinear"] < rmses["nearest"]

    # Cross-projection: HRRR LCC -> Stage IV Polar Stereographic over central Oklahoma (~35.5 N).
    hrrr_wide = ProjectedGrid.hrrr_lcc(45, 45, i_start=877, j_start=396)
    stage4 = ProjectedGrid.stage4_polar_stereographic(12, 12, i_start=561, j_start=319)
    lon_s4, lat_s4 = stage4.lon_lat_centers()
    lon_w, lat_w = hrrr_wide.lon_lat_centers()
    out_s4 = regrid_projected("bilinear", smooth_field(lon_w, lat_w), hrrr_wide, stage4)
    mapped = np.isfinite(out_s4)
    assert mapped.all()
    ref_s4 = smooth_field(lon_s4, lat_s4)
    assert float(np.sqrt(np.mean((out_s4[mapped] - ref_s4[mapped]) ** 2))) < 0.05

    # Sparse weights match direct regridder response on projected pair.
    rows, cols, vals, mask_mapped = regrid_projected_weights("bilinear", hrrr, target_geo)
    assert mask_mapped.all()
    w_mat = np.zeros((target_geo.shape[0] * target_geo.shape[1], hrrr.shape[0] * hrrr.shape[1]))
    w_mat[rows, cols] = vals
    np.testing.assert_allclose(
        (w_mat @ src_smooth.ravel()).reshape(target_geo.shape),
        regrid_projected("bilinear", src_smooth, hrrr, target_geo),
        atol=1e-12,
    )


def test_projected_coastal_masks_separate_fracarea_and_destarea(engine):
    # Fine HRRR coastal patch -> coarser padded Stage IV target centered on (-97.5, 35.5).
    hrrr = ProjectedGrid.hrrr_lcc(20, 20, i_start=889, j_start=408)
    stage4 = ProjectedGrid.stage4_polar_stereographic(24, 24, i_start=555, j_start=313)
    ocean_mask = np.ones(hrrr.shape, dtype=bool)
    ocean_mask[:, 10:] = False  # coastline splits target cells along middle of patch

    sst = np.full(hrrr.shape, 292.0)
    out_frac = regrid_projected(
        "conservative", sst, hrrr, stage4, mask_policy="fracarea", src_mask=ocean_mask
    )
    out_dest = regrid_projected(
        "conservative", sst, hrrr, stage4, mask_policy="destarea", src_mask=ocean_mask
    )

    mapped_f = np.isfinite(out_frac)
    assert mapped_f.any()
    np.testing.assert_allclose(out_frac[mapped_f], 292.0, rtol=0.0, atol=1e-12)

    # Under DESTAREA, masked integral is conserved to machine precision on ESMF polygon areas.
    esmpy = pytest.importorskip("esmpy")
    gs = engine.frontend.ds_to_ESMFgrid(hrrr.to_dataset(mask=ocean_mask), need_bounds=True)[0]
    gd = engine.frontend.ds_to_ESMFgrid(stage4.to_dataset(), need_bounds=True)[0]
    fs, fd = esmpy.Field(gs), esmpy.Field(gd)
    fs.get_area()
    fd.get_area()
    src_int = float(np.sum(sst * ocean_mask * fs.data.T))
    dst_int_dest = float(np.nansum(out_dest * fd.data.T))
    dst_int_frac = float(np.nansum(out_frac * fd.data.T))
    assert abs(dst_int_dest - src_int) / src_int < 1e-12
    assert abs(dst_int_frac - src_int) / src_int > 0.05
