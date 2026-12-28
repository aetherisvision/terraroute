"""Phase 1 geographic operators: the grid contract, areas, tie rules and ESMF's declared policies.

The engine tests pin what xESMF 0.9 and ESMF 8.9 do on the behaviour probe's
cases (plan sections 2.2, 3.2, 3.3) so a library upgrade that changes a
policy fails here first. They skip where the engines are not installed.
"""

from __future__ import annotations

import numpy as np
import pytest

from terraroute.manufactured import RectilinearGrid
from terraroute.study.operators import geographic as geo
from terraroute.study.operators.geographic import (
    EARTH_RADIUS_KM,
    METHODS,
    OPERATORS,
    EngineUnavailable,
    GeoGrid,
    engine_versions,
    nearest_tie_fraction,
    regrid_timed,
    spherical_cell_areas,
)


def global_grid(step: float, *, periodic: bool = True) -> GeoGrid:
    """The grid ``xesmf.util.grid_global(step, step)`` builds, as a GeoGrid."""
    return GeoGrid(
        np.arange(-180.0, 180.0 + step / 2, step),
        np.arange(-90.0, 90.0 + step / 2, step),
        periodic=periodic,
    )


def window(lon0: float, lon1: float, lat0: float, lat1: float, step: float) -> GeoGrid:
    return GeoGrid(np.arange(lon0, lon1 + step / 2, step), np.arange(lat0, lat1 + step / 2, step))


def test_geogrid_rejects_edges_that_cannot_be_a_lon_lat_grid():
    with pytest.raises(ValueError, match="strictly increasing"):
        GeoGrid(np.array([0.0, 1.0, 1.0]), np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match=r"\[-90, 90\]"):
        GeoGrid(np.array([0.0, 1.0]), np.array([80.0, 91.0]))
    with pytest.raises(ValueError, match="at most 360"):
        GeoGrid(np.array([-180.0, 190.0]), np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="periodic grid must span"):
        GeoGrid(np.array([0.0, 180.0]), np.array([0.0, 1.0]), periodic=True)


def test_geogrid_keeps_the_september_layout():
    rect = RectilinearGrid(np.array([-122.0, -121.0, -120.0]), np.array([45.0, 46.0, 47.0, 48.0]))
    grid = GeoGrid.from_rectilinear(rect)
    assert grid.shape == rect.shape == (3, 2)
    np.testing.assert_array_equal(grid.lon_centers, rect.x_centers)
    np.testing.assert_array_equal(grid.lat_centers, rect.y_centers)
    dataset = grid.to_dataset()
    assert set(dataset.coords) == {"lon", "lat", "lon_b", "lat_b"}
    assert dataset.sizes["lon_b"] == 3 and dataset.sizes["lat_b"] == 4


def test_grid_key_follows_edges_and_periodicity():
    a = global_grid(10.0)
    assert a.key == global_grid(10.0).key
    assert a.key != global_grid(10.0, periodic=False).key
    assert a.key != global_grid(5.0).key


def test_spherical_cell_areas_tile_the_sphere_and_shrink_poleward():
    areas = spherical_cell_areas(global_grid(10.0))
    assert areas.shape == (18, 36)
    assert areas.sum() == pytest.approx(4.0 * np.pi * EARTH_RADIUS_KM**2, rel=1e-12)
    equator, polar = areas[9, 0], areas[17, 0]
    assert polar < 0.1 * equator
    expected = EARTH_RADIUS_KM**2 * np.deg2rad(10.0) * (np.sin(np.deg2rad(10.0)) - 0.0)
    assert equator == pytest.approx(expected, rel=1e-12)
    assert global_grid(10.0).cell_areas_km2[9, 0] == pytest.approx(expected, rel=1e-12)


def test_tie_rules_differ_on_a_half_cell_shift_and_agree_on_nesting():
    source = window(0.0, 10.0, 0.0, 10.0, 1.0)
    shifted = window(0.5, 10.5, 0.5, 10.5, 1.0)
    # Nine of ten target columns sit on source edges, and so do nine of ten rows.
    assert nearest_tie_fraction(source, shifted) == pytest.approx(0.99)
    # By great-circle distance the row tie breaks (the poleward row is nearer), the column
    # tie survives: only the one untied column loses its tie.
    assert nearest_tie_fraction(source, shifted, rule="great_circle") == pytest.approx(0.90)
    nested = window(0.0, 10.0, 0.0, 10.0, 0.5)
    assert nearest_tie_fraction(source, nested) == 0.0
    assert nearest_tie_fraction(source, nested, rule="great_circle") == 0.0
    with pytest.raises(ValueError, match="unknown tie rule"):
        nearest_tie_fraction(source, nested, rule="chord")  # type: ignore[arg-type]


def test_tie_search_wraps_on_a_periodic_source():
    source = global_grid(10.0)
    target = GeoGrid(np.array([175.0, 185.0]), np.array([0.0, 10.0]))
    # The target centre at 180 E sits between the 175 E and -175 E source centres.
    assert nearest_tie_fraction(source, target) == 1.0
    bounded = global_grid(10.0, periodic=False)
    assert nearest_tie_fraction(bounded, target) == 0.0


def test_registry_has_the_writer_shape_and_fails_closed_without_the_engine(monkeypatch):
    assert tuple(OPERATORS) == METHODS
    geo.clear_regridder_cache()

    def no_xesmf(name):
        raise ImportError(name)

    monkeypatch.setattr(geo, "import_module", no_xesmf)
    grid = window(0.0, 2.0, 0.0, 2.0, 1.0)
    with pytest.raises(EngineUnavailable):
        OPERATORS["nearest"](np.ones(grid.shape), grid, grid)
    with pytest.raises(ValueError, match="shape"):
        regrid_timed("nearest", np.ones((3, 3)), grid, grid)


@pytest.fixture(scope="module")
def engine():
    return pytest.importorskip("xesmf")


def test_engine_versions_are_recorded(engine):
    versions = engine_versions()
    assert set(versions) == {"xesmf", "esmpy", "pyresample"}
    assert versions["xesmf"] != "absent" and versions["esmpy"] != "absent"


def test_constant_preserved_and_bilinear_leaves_the_outer_ring(engine):
    source = window(-100.0, -90.0, 30.0, 40.0, 1.0)
    target = window(-100.0, -90.0, 30.0, 40.0, 0.5)
    ones = np.ones(source.shape)
    for method in ("nearest", "conservative"):
        out = OPERATORS[method](ones, source, target)
        assert out.shape == target.shape
        np.testing.assert_allclose(out, 1.0, rtol=0.0, atol=1e-12)
    out = OPERATORS["bilinear"](ones, source, target)
    unmapped = np.isnan(out)
    assert unmapped.sum() == 20 * 20 - 18 * 18
    assert unmapped[0].all() and unmapped[-1].all() and unmapped[:, 0].all()
    np.testing.assert_allclose(out[~unmapped], 1.0, rtol=0.0, atol=1e-12)


def test_nan_propagates_through_the_stencil_without_skipna(engine):
    source, target = global_grid(10.0), global_grid(4.0)
    lon, lat = np.meshgrid(np.deg2rad(source.lon_centers), np.deg2rad(source.lat_centers))
    field = 2.0 + np.cos(lat) * np.cos(lon)
    field[9, 18] = np.nan
    nearest_out = OPERATORS["nearest"](field, source, target)
    nearest_nan = np.isnan(nearest_out)
    # source[9, 18] sits at (5 deg N, 5 deg E). Target cells at (4/8 deg N, 2/6 deg E) are
    # strictly inside it; the 4 boundary cells (0 deg N, 2/6 E and 4/8 N, 10 E) are exact 5 deg
    # spherical distance ties whose assignment varies between x86_64 and arm64 ESMF builds.
    allowed = {(23, 45), (23, 46), (24, 45), (24, 46), (22, 45), (22, 46), (23, 47), (24, 47)}
    interior = {(23, 45), (23, 46), (24, 45), (24, 46)}
    coords = set(zip(*np.where(nearest_nan), strict=True))
    assert interior <= coords <= allowed
    assert 4 <= int(nearest_nan.sum()) <= 8
    assert int(np.isnan(OPERATORS["bilinear"](field, source, target)).sum()) == 25
    assert int(np.isnan(OPERATORS["conservative"](field, source, target)).sum()) == 12


def test_seam_and_pole_policy_on_the_global_refinement(engine):
    source, target = global_grid(10.0), global_grid(4.0)

    def continuous(grid: GeoGrid) -> np.ndarray:
        lon, lat = np.meshgrid(np.deg2rad(grid.lon_centers), np.deg2rad(grid.lat_centers))
        return np.cos(lat) * np.cos(lon)

    seam = np.abs(np.abs(target.lon_centers) - 180.0) < 5.0
    pole = np.abs(target.lat_centers) > 85.0
    interior = ~pole[:, None] & ~seam[None, :]

    # periodic=True: the seam is interpolated across the dateline and the rows beyond the
    # outermost source centres are filled from ESMF's artificial pole, which is exact to
    # 1e-3 on a field that has a value at the pole.
    out = OPERATORS["bilinear"](continuous(source), source, target)
    assert not np.isnan(out).any()
    error = np.abs(out - continuous(target))
    assert error[~pole][:, seam].max() < 1e-2
    assert error[interior].max() < 1e-2
    assert error[pole].max() < 1e-3

    # cos(lon) has no value at the pole, so the pole average is 0 and the pole rows are
    # off by 0.6 of the amplitude: the field's fault, kept here as the ill-posed case.
    ill_posed = np.broadcast_to(np.cos(np.deg2rad(source.lon_centers)), source.shape)
    truth = np.broadcast_to(np.cos(np.deg2rad(target.lon_centers)), target.shape)
    pole_error = np.abs(OPERATORS["bilinear"](ill_posed, source, target) - truth)[pole]
    assert 0.5 < pole_error.max() < 0.7

    # periodic=False: the seam columns and the pole rows come back as NaN (266 cells,
    # the 4 corner cells counted once), which is why unmapped_to_nan stays on.
    bounded = OPERATORS["bilinear"](continuous(source), global_grid(10.0, periodic=False), target)
    unmapped = np.isnan(bounded)
    assert unmapped[:, seam].sum() == 90
    assert unmapped[pole].sum() == 180
    assert unmapped.sum() == 266

    for method in ("nearest", "conservative"):
        assert not np.isnan(OPERATORS[method](continuous(source), source, target)).any()


@pytest.mark.parametrize(("step", "bound"), [(0.01, 1e-4), (1.0, 1e-2)])
def test_conservative_leak_on_a_nested_refinement_is_bounded(engine, step, bound):
    lat = 46.9 + step * np.arange(21)
    lon = -122.8 + step * np.arange(21)
    source = GeoGrid(lon[::2], lat[::2])
    target = GeoGrid(lon, lat)
    coarse = np.arange(100, dtype=float).reshape(10, 10)
    injected = np.repeat(np.repeat(coarse, 2, axis=0), 2, axis=1)
    out = OPERATORS["conservative"](coarse, source, target)
    assert not np.isnan(out).any()
    # Great-circle edges make the fine cells overlap two coarse cells slightly, so the
    # exact nested injection is reproduced only to a leak that grows with cell size.
    assert np.abs(out - injected).max() / 99.0 < bound
    constant = OPERATORS["conservative"](np.ones((10, 10)), source, target)
    np.testing.assert_allclose(constant, 1.0, rtol=0.0, atol=1e-12)


def test_weights_are_built_once_per_grid_pair(engine):
    geo.clear_regridder_cache()
    source = window(0.0, 5.0, 0.0, 5.0, 1.0)
    target = window(0.0, 5.0, 0.0, 5.0, 0.5)
    values = np.arange(25, dtype=float).reshape(5, 5)
    first = regrid_timed("nearest", values, source, target)
    second = regrid_timed("nearest", values, source, target)
    assert not first.cached and first.build_s > 0.0
    assert second.cached and second.build_s == 0.0
    assert second.apply_s >= 0.0
    np.testing.assert_array_equal(first.values, second.values)


# Library equivalents, measured 2026-11-08 (ATBD Section 3.2, "Library equivalents").


def dense_axis_ties(source_centers, target_centers, periodic):
    """The target-by-source distance matrix the module used before the sorted search."""
    distances = np.abs(source_centers[None, :] - target_centers[:, None])
    if periodic:
        distances = np.minimum(distances, 360.0 - distances)
    order = np.argsort(distances, axis=1, kind="stable")[:, :2]
    first = np.take_along_axis(distances, order[:, :1], axis=1)[:, 0]
    second = np.take_along_axis(distances, order[:, 1:2], axis=1)[:, 0]
    return second <= first * (1.0 + geo.NEAREST_TIE_REL_TOL), order


def test_sorted_axis_tie_search_matches_the_dense_search():
    rng = np.random.default_rng(0)
    for _ in range(200):
        count = int(rng.integers(2, 40))
        periodic = bool(rng.integers(0, 2))
        if periodic:
            step = 360.0 / count
            source = -180.0 + step / 2 + step * np.arange(count)
        else:
            source = np.sort(rng.uniform(-100.0, 100.0, count))
        target = rng.uniform(-170.0, 170.0, int(rng.integers(1, 50)))
        # Exact midpoints, exact hits and targets beyond both ends.
        beyond = [source[0] - 7.0, source[-1] + 7.0]
        target = np.concatenate([target, 0.5 * (source[:-1] + source[1:]), source[:2], beyond])
        tied, nearest = geo._axis_ties(source, target, periodic)
        dense_tied, dense_nearest = dense_axis_ties(source, target, periodic)
        np.testing.assert_array_equal(tied, dense_tied)
        # The pair's distances agree; which of two equidistant second
        # neighbours is named is not part of the contract.
        separation = np.abs(source[nearest] - target[:, None])
        dense_separation = np.abs(source[dense_nearest] - target[:, None])
        if periodic:
            separation = np.minimum(separation, 360.0 - separation)
            dense_separation = np.minimum(dense_separation, 360.0 - dense_separation)
        np.testing.assert_allclose(np.sort(separation, axis=1), np.sort(dense_separation, axis=1))
        assert np.all(nearest[:, 0] != nearest[:, 1])


def test_periodic_tie_search_is_independent_of_the_longitude_convention():
    # A 0 to 360 target against a -180 to 180 source. The dense search's
    # min(d, 360 - d) wrap went negative here because |d| exceeded 360.
    source = global_grid(10.0)
    # Centres 230 E and 240 E are -130 E and -120 E, source edges.
    on_edges = GeoGrid(np.array([225.0, 235.0, 245.0]), np.array([0.0, 10.0]))
    assert nearest_tie_fraction(source, on_edges) == 1.0
    # Centres 235 E and 245 E are -125 E and -115 E, source centres.
    on_centers = GeoGrid(np.array([230.0, 240.0, 250.0]), np.array([0.0, 10.0]))
    assert nearest_tie_fraction(source, on_centers) == 0.0
    _, nearest = geo._axis_ties(source.lon_centers, np.array([235.0]), True)
    assert nearest[0, 0] == 5 and nearest[0, 1] in (4, 6)


def test_great_circle_rule_matches_a_kd_tree_on_unit_vectors():
    cKDTree = pytest.importorskip("scipy.spatial").cKDTree

    def unit_vectors(lat_deg, lon_deg):
        lat, lon = np.deg2rad(lat_deg), np.deg2rad(lon_deg)
        parts = [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
        return np.stack(parts, axis=-1)

    def kd_tie_fraction(source: GeoGrid, target: GeoGrid) -> float:
        slat, slon = np.meshgrid(source.lat_centers, source.lon_centers, indexing="ij")
        tlat, tlon = np.meshgrid(target.lat_centers, target.lon_centers, indexing="ij")
        chord, _ = cKDTree(unit_vectors(slat.ravel(), slon.ravel())).query(
            unit_vectors(tlat.ravel(), tlon.ravel()), k=2
        )
        return float((chord[:, 1] <= chord[:, 0] * (1.0 + geo.NEAREST_TIE_REL_TOL)).mean())

    cases = [
        (window(0.0, 10.0, 0.0, 10.0, 1.0), window(0.5, 10.5, 0.5, 10.5, 1.0)),
        (window(0.0, 10.0, 0.0, 10.0, 1.0), window(0.0, 10.0, 0.0, 10.0, 0.5)),
        (global_grid(10.0), global_grid(4.0)),
        (window(0.0, 40.0, 80.0, 90.0, 1.0), window(0.5, 39.5, 80.5, 89.5, 1.0)),
    ]
    for source, target in cases:
        hand = nearest_tie_fraction(source, target, rule="great_circle")
        assert hand == pytest.approx(kd_tie_fraction(source, target), abs=1e-12)


def test_spherical_cell_areas_match_esmf_polygon_areas_at_estate_resolution(engine):
    # ESMF joins cell corners by great-circle arcs, the formula by parallels.
    # At 0.01 degrees the two agree to 1e-8; at 10 degrees they differ by
    # 5e-3, which is the model difference, not an error in either.
    fine = window(-123.0, -121.0, 45.0, 47.0, 0.01)
    esmf = np.asarray(engine.util.cell_area(fine.to_dataset(), earth_radius=EARTH_RADIUS_KM))
    assert np.max(np.abs(esmf - spherical_cell_areas(fine)) / spherical_cell_areas(fine)) < 1e-8
    coarse = global_grid(10.0)
    esmf = np.asarray(engine.util.cell_area(coarse.to_dataset(), earth_radius=EARTH_RADIUS_KM))
    divergence = np.max(np.abs(esmf - spherical_cell_areas(coarse)) / spherical_cell_areas(coarse))
    assert 1e-3 < divergence < 1e-2


def test_weights_round_trip_through_a_file_bit_identically(engine, tmp_path):
    geo.clear_regridder_cache()
    source, target = global_grid(10.0), global_grid(4.0)
    lon, lat = np.meshgrid(np.deg2rad(source.lon_centers), np.deg2rad(source.lat_centers))
    field = 2.0 + np.cos(lat) * np.cos(lon)
    fresh = regrid_timed("bilinear", field, source, target)
    path = tmp_path / "bilinear.nc"
    geo._REGRIDDERS[("bilinear", source.key, target.key)].to_netcdf(path)
    reloaded = engine.Regridder(
        source.to_dataset(),
        target.to_dataset(),
        geo.ESMF_METHODS["bilinear"],
        periodic=True,
        unmapped_to_nan=True,
        extrap_method=None,
        filename=str(path),
        reuse_weights=True,
    )
    np.testing.assert_array_equal(np.asarray(reloaded(field), dtype=float), fresh.values)


@pytest.mark.parametrize("method", METHODS)
def test_regrid_weights_are_the_response_to_every_basis_field(engine, method):
    """The target leaves the source on the east side. Bilinear and conservative
    leave cells unmapped there, and nearest maps every cell.
    """
    source = window(-100.0, -99.2, 39.6, 40.4, 0.1)
    target = GeoGrid(np.linspace(-99.9, -99.0, 12), np.linspace(39.7, 40.3, 8))
    rows, cols, values, mapped = geo.regrid_weights(method, source, target)
    np.testing.assert_array_equal(
        mapped, np.isfinite(OPERATORS[method](np.ones(source.shape), source, target))
    )
    assert mapped.any() and mapped.all() == (method == "nearest")
    matrix = np.zeros((mapped.size, source.shape[0] * source.shape[1]))
    matrix[rows, cols] = values
    assert not matrix[~mapped.ravel()].any()
    for cell in range(matrix.shape[1]):
        basis = np.zeros(source.shape)
        basis.flat[cell] = 1.0
        response = OPERATORS[method](basis, source, target)
        np.testing.assert_array_equal(matrix[mapped.ravel(), cell], response[mapped])


def test_patch_and_bicubic_preserve_constants_and_beat_bilinear_on_smooth_sst(engine):
    assert set(geo.EXTENDED_OPERATORS) == set(geo.EXTENDED_METHODS)
    source = window(-100.0, -90.0, 30.0, 40.0, 1.0)
    target = window(-98.0, -92.0, 32.0, 38.0, 0.5)
    ones = np.ones(source.shape)
    patch_ones = geo.patch_regrid(ones, source, target)
    bicubic_ones = geo.bicubic_regrid(ones, source, target)
    np.testing.assert_allclose(patch_ones, 1.0, rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(patch_ones, bicubic_ones)
    patch_sst = geo.patch_regrid(ones * 295.0, source, target)
    np.testing.assert_allclose(patch_sst, 295.0, rtol=1e-12, atol=0.0)

    # Smooth quadratic-like SST gradient where higher-order patch beats bilinear.
    slon, slat = np.meshgrid(np.deg2rad(source.lon_centers), np.deg2rad(source.lat_centers))
    tlon, tlat = np.meshgrid(np.deg2rad(target.lon_centers), np.deg2rad(target.lat_centers))
    src_sst = 290.0 + 8.0 * np.cos(4.0 * slat) * np.cos(4.0 * slon)
    ref_sst = 290.0 + 8.0 * np.cos(4.0 * tlat) * np.cos(4.0 * tlon)
    rmse_bilin = float(
        np.sqrt(np.mean((geo.bilinear_regrid(src_sst, source, target) - ref_sst) ** 2))
    )
    rmse_patch = float(
        np.sqrt(np.mean((geo.patch_regrid(src_sst, source, target) - ref_sst) ** 2))
    )
    assert rmse_patch < rmse_bilin


def test_coastal_mask_fracarea_preserves_constant_sst_and_destarea_conserves_integral(engine):
    # 1 deg source -> 2 deg padded target with a vertical coastline cutting target column 3 in half.
    source = window(-100.0, -90.0, 30.0, 40.0, 1.0)
    target = window(-102.0, -88.0, 28.0, 42.0, 2.0)
    ocean_mask = np.ones(source.shape, dtype=bool)
    ocean_mask[:, 5:] = False  # lon >= -95 is land; splits target cell [-96, -94] 50/50.

    sst = np.full(source.shape, 295.0)
    out_frac = geo.conservative_regrid(
        sst, source, target, mask_policy="fracarea", src_mask=ocean_mask
    )
    out_dest = geo.conservative_regrid(
        sst, source, target, mask_policy="destarea", src_mask=ocean_mask
    )

    # FRACAREA preserves constant coastal SST to 1e-12 on every mapped (including partial) cell.
    mapped_frac = np.isfinite(out_frac)
    assert mapped_frac.any()
    np.testing.assert_allclose(out_frac[mapped_frac], 295.0, rtol=0.0, atol=1e-12)
    # All-land target columns east of -94 stay NaN.
    assert np.isnan(out_frac[:, 4:]).all()

    # Coastal column 3 ([-96, -94]) is half covered: DESTAREA ~147.5 K, FRACAREA stays 295 K.
    assert out_frac[2, 3] == pytest.approx(295.0, abs=1e-12)
    assert out_dest[2, 3] == pytest.approx(147.5, abs=1e-2)

    # DESTAREA conserves the masked integral to machine precision against ESMF cell areas.
    esmpy = pytest.importorskip("esmpy")
    grid_s = engine.frontend.ds_to_ESMFgrid(source.to_dataset(mask=ocean_mask), need_bounds=True)[0]
    grid_d = engine.frontend.ds_to_ESMFgrid(target.to_dataset(), need_bounds=True)[0]
    field_s = esmpy.Field(grid_s)
    field_d = esmpy.Field(grid_d)
    field_s.get_area()
    field_d.get_area()
    area_s = field_s.data.T
    area_d = field_d.data.T

    src_integral = float(np.sum(sst * ocean_mask * area_s))
    dst_integral_dest = float(np.nansum(out_dest * area_d))
    dst_integral_frac = float(np.nansum(out_frac * area_d))
    assert abs(dst_integral_dest - src_integral) / src_integral < 1e-12
    # FRACAREA inflates the masked integral across partially covered coastal cells.
    assert abs(dst_integral_frac - src_integral) / src_integral > 0.05


def test_dst_mask_and_mask_validation_work_across_methods(engine):
    source = window(-100.0, -90.0, 30.0, 40.0, 1.0)
    target = window(-98.0, -92.0, 32.0, 38.0, 2.0)
    dst_mask = np.ones(target.shape, dtype=bool)
    dst_mask[0, 0] = False
    field = np.full(source.shape, 12.5)
    for method in geo.EXTENDED_METHODS:
        out = geo.regrid_timed(method, field, source, target, dst_mask=dst_mask).values
        assert np.isnan(out[0, 0])
        assert np.isfinite(out[1, 1])

    with pytest.raises(ValueError, match="src_mask"):
        geo.regrid_timed("conservative", field, source, target, src_mask=np.ones((2, 2)))
    with pytest.raises(ValueError, match="0/1"):
        geo.regrid_timed("conservative", field, source, target, src_mask=np.full(source.shape, 2.0))
    with pytest.raises(ValueError, match="mask_policy"):
        geo.regrid_timed("conservative", field, source, target, mask_policy="bad")  # type: ignore[arg-type]

