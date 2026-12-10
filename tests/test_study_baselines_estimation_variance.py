"""Tests of the Phase 3 estimation-variance baseline.

Expected values are written from the requirement. The dense nugget check takes
the plan weights as its input. The tests that call a library operator skip
where the engines are not installed.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from terraroute.study.baselines import estimation_variance as ev
from terraroute.study.estates.cases import axis_overlap_weights
from terraroute.study.operators import geographic
from terraroute.study.operators.geographic import EARTH_RADIUS_KM, METHODS, GeoGrid

FAMILIES = ("exponential", "gaussian")

SELF_CORRELATION = {
    "exponential": lambda u: 2.0 * (u - 1.0 + math.exp(-u)) / u**2,
    "gaussian": lambda u: (math.sqrt(math.pi) * u * math.erf(u) + math.exp(-u * u) - 1.0) / u**2,
}
"""Mean correlation of an interval with itself, by hand, at u = width / range."""


@pytest.fixture(scope="module")
def engine():
    return pytest.importorskip("xesmf")


def square(
    cells: int,
    lat_centre: float,
    span: float,
    *,
    lon_scale: float = 1.0,
    lon0: float = 10.0,
) -> GeoGrid:
    """``cells`` by ``cells`` over ``span`` degrees of latitude, centred on ``lat_centre``."""
    steps = np.linspace(0.0, span, cells + 1)
    return GeoGrid(lon0 + lon_scale * steps, lat_centre - 0.5 * span + steps)


def dense(weights) -> np.ndarray:
    matrix = np.zeros((weights.mapped.size, weights.source.shape[0] * weights.source.shape[1]))
    matrix[weights.rows, weights.cols] = weights.values
    return matrix


@pytest.mark.parametrize("name", FAMILIES)
def test_block_correlation_matches_quadrature_of_the_family(name):
    family = ev.COVARIANCES[name]
    range_ = 1.7
    first, second = np.array([0.3, 1.1]), np.array([1.6, 4.0])
    nodes, node_weights = np.polynomial.legendre.leggauss(40)
    x = 0.5 * (first[1] + first[0]) + 0.5 * (first[1] - first[0]) * nodes
    y = 0.5 * (second[1] + second[0]) + 0.5 * (second[1] - second[0]) * nodes
    integrand = family.g(np.abs(x[:, None] - y[None, :]) / range_)
    expected = 0.25 * node_weights @ integrand @ node_weights
    edges = np.concatenate((first, second))
    got = ev.block_correlation(edges, edges, range_, family)
    assert got.shape == (3, 3)
    assert got[0, 2] == pytest.approx(expected, abs=1e-10)
    assert got[2, 0] == pytest.approx(expected, abs=1e-10)
    for index, width in ((0, 0.8), (2, 2.4)):
        assert got[index, index] == pytest.approx(SELF_CORRELATION[name](width / range_), rel=1e-12)


@pytest.mark.parametrize("name", FAMILIES)
def test_block_correlation_of_overlapping_intervals_matches_quadrature(name):
    """``[0, 1]`` against ``[0.4, 1.9]``, cut at the shared edges. The piece common
    to both is the hand-written self correlation, and every other pair of pieces
    is smooth, so Gauss-Legendre quadrature of the family's ``g`` is exact there.
    """
    family = ev.COVARIANCES[name]
    range_ = 0.9
    nodes, node_weights = np.polynomial.legendre.leggauss(40)

    def integral(first: tuple[float, float], second: tuple[float, float]) -> float:
        if first == second:
            width = first[1] - first[0]
            return SELF_CORRELATION[name](width / range_) * width**2
        x = 0.5 * (first[1] + first[0]) + 0.5 * (first[1] - first[0]) * nodes
        y = 0.5 * (second[1] + second[0]) + 0.5 * (second[1] - second[0]) * nodes
        mean = (
            0.25 * node_weights @ family.g(np.abs(x[:, None] - y[None, :]) / range_) @ node_weights
        )
        return mean * (first[1] - first[0]) * (second[1] - second[0])

    low, shared, high = (0.0, 0.4), (0.4, 1.0), (1.0, 1.9)
    expected = sum(integral(i, j) for i in (low, shared) for j in (shared, high)) / (1.0 * 1.5)
    got = ev.block_correlation(np.array([0.0, 1.0]), np.array([0.4, 1.9]), range_, family)
    assert got[0, 0] == pytest.approx(expected, abs=1e-10)


def test_exponential_block_correlation_holds_for_cells_far_below_the_range():
    width, range_ = 0.5, 1000.0
    u = width / range_
    got = ev.block_correlation(
        np.array([0.0, width]),
        np.array([0.0, width]),
        range_,
        ev.COVARIANCES["exponential"],
    )
    assert got[0, 0] == pytest.approx(1.0 - u / 3.0 + u * u / 12.0 - u**3 / 60.0, rel=1e-13)


@pytest.mark.parametrize("method", METHODS)
def test_weights_reproduce_the_operator_on_a_random_field(engine, method):
    source, target = square(8, 40.0, 0.8), square(13, 40.0, 0.8)
    weights = ev.operator_weights(method, source, target)
    field = np.random.default_rng(20261114).standard_normal(source.shape)
    out = geographic.OPERATORS[method](field, source, target)
    assert weights.mapped.shape == target.shape
    np.testing.assert_array_equal(weights.mapped, np.isfinite(out))
    assert weights.mapped.any()
    matrix = dense(weights)
    mapped = weights.mapped.ravel()
    np.testing.assert_allclose((matrix @ field.ravel())[mapped], out.ravel()[mapped], atol=1e-12)
    np.testing.assert_allclose(matrix[mapped].sum(axis=1), 1.0, atol=1e-12)
    assert not matrix[~mapped].any()


def test_weights_whose_rows_do_not_sum_to_one_are_refused(monkeypatch):
    source, target = square(4, 0.0, 0.4), square(8, 0.0, 0.4)
    rows = np.arange(64)
    cols = 4 * (rows // 16) + (rows % 8) // 2

    def block_repeat(scale: float):
        return lambda method, source, target: (
            rows,
            cols,
            np.full(64, scale),
            np.ones(target.shape, dtype=bool),
        )

    monkeypatch.setattr(geographic, "regrid_weights", block_repeat(1.0), raising=False)
    weights = ev.operator_weights("nearest", source, target)
    assert weights.mapped.all() and weights.values.size == 64
    monkeypatch.setattr(geographic, "regrid_weights", block_repeat(0.5), raising=False)
    with pytest.raises(ValueError, match="sum to one"):
        ev.operator_weights("nearest", source, target)


def test_a_periodic_grid_is_refused():
    lat_edges = np.linspace(-10.0, 10.0, 5)
    periodic = GeoGrid(np.linspace(-180.0, 180.0, 9), lat_edges, periodic=True)
    bounded = GeoGrid(np.linspace(0.0, 20.0, 5), lat_edges)
    with pytest.raises(ValueError, match="planar"):
        ev.operator_weights("nearest", periodic, bounded)
    with pytest.raises(ValueError, match="planar"):
        ev.operator_weights("nearest", bounded, periodic)


def test_grids_written_in_two_longitude_conventions_are_refused():
    """ESMF maps -100 E onto 260 E, and the planar lags would be 360 degrees long."""
    lat_edges = np.linspace(39.0, 40.0, 5)
    west = GeoGrid(np.linspace(-100.0, -99.0, 5), lat_edges)
    east = GeoGrid(np.linspace(260.0, 261.0, 9), lat_edges)
    with pytest.raises(ValueError, match="longitude"):
        ev.operator_weights("nearest", west, east)


@pytest.mark.parametrize(("sigma2", "range_km"), [(1.0, 0.0), (1.0, -2.0), (-1.0, 2.0)])
def test_a_model_that_is_not_a_covariance_is_refused(sigma2, range_km):
    with pytest.raises(ValueError, match="covariance model"):
        ev.CovarianceModel(ev.COVARIANCES["exponential"], sigma2, range_km)


def ground_km(grid: GeoGrid, lat0: float) -> tuple[np.ndarray, np.ndarray]:
    """Cell edges in km on the tangent plane at ``lat0``, the documented convention."""
    y = EARTH_RADIUS_KM * np.deg2rad(grid.lat_edges)
    x = EARTH_RADIUS_KM * np.cos(np.deg2rad(lat0)) * np.deg2rad(grid.lon_edges)
    return y, x


def interval_means(edges: np.ndarray, k: float) -> tuple[np.ndarray, np.ndarray]:
    """Means of ``cos(k x)`` and ``sin(k x)`` over each interval of ``edges``."""
    low, high = edges[:-1], edges[1:]
    width = k * (high - low)
    return (np.sin(k * high) - np.sin(k * low)) / width, (
        np.cos(k * low) - np.cos(k * high)
    ) / width


def wave_cell_means(y: np.ndarray, x: np.ndarray, k: float, sign: int, phase: float) -> np.ndarray:
    """Cell means of ``cos(k (x + sign y) + phase)`` on rectangles, indexed ``[y, x]``."""
    cos_x, sin_x = interval_means(x, k)
    cos_y, sin_y = interval_means(y, sign * k)
    even = np.outer(cos_y, cos_x) - np.outer(sin_y, sin_x)
    odd = np.outer(cos_y, sin_x) + np.outer(sin_y, cos_x)
    return np.cos(phase) * even - np.sin(phase) * odd


INNER_TARGET = GeoGrid(np.linspace(10.1, 10.7, 8), np.linspace(39.65, 40.05, 6))
"""A target inside the source window whose centre latitude is not the source's."""


@pytest.mark.parametrize("target", [square(13, 40.0, 0.8), INNER_TARGET], ids=["same", "inner"])
@pytest.mark.parametrize("method", METHODS)
def test_phase_mean_error_of_a_two_wave_field_equals_the_map(engine, method, target):
    """``cos(k (x + y) + p1) + cos(k (x - y) + p2)`` with uniform phases has the
    covariance ``cos(k hx) cos(k hy)``. The squared error is a second-degree
    trigonometric polynomial in each phase, so four equally spaced phases per
    wave give its exact expectation. Both grids are laid on the plane tangent
    at the source's centre latitude, which the inner target does not share.
    """
    source = square(8, 40.0, 0.8)
    k = 2.0 * np.pi / 40.0
    source_km, target_km = ground_km(source, 40.0), ground_km(target, 40.0)
    phases = 2.0 * np.pi * np.arange(4) / 4
    total = np.zeros(target.shape)
    for p1 in phases:
        for p2 in phases:
            coarse = wave_cell_means(*source_km, k, 1, p1) + wave_cell_means(*source_km, k, -1, p2)
            truth = wave_cell_means(*target_km, k, 1, p1) + wave_cell_means(*target_km, k, -1, p2)
            total += (geographic.OPERATORS[method](coarse, source, target) - truth) ** 2
    expected = total / 16
    cosine = ev.CovarianceFamily(g=np.cos, f=lambda u: 1.0 - np.cos(u))
    model = ev.CovarianceModel(cosine, sigma2=1.0, range_km=1.0 / k)
    got = ev.estimation_variance(ev.operator_weights(method, source, target), model)
    assert got.shape == target.shape
    np.testing.assert_array_equal(np.isnan(got), np.isnan(expected))
    assert np.isfinite(got).any()
    finite = np.isfinite(expected)
    np.testing.assert_allclose(got[finite], expected[finite], rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("name", FAMILIES)
@pytest.mark.parametrize(("method", "rel"), [("nearest", 1e-12), ("conservative", 1e-6)])
def test_factor_two_nesting_gives_kriges_relation(engine, name, method, rel):
    """Each target cell is a quarter of the source cell that predicts it, so the
    map is ``sigma2 (F(Ly / 2) F(Lx / 2) - F(Ly) F(Lx))`` everywhere. ESMF's
    conservative weights use great-circle edges and leave it by 8e-8 at most on
    this window at the equator, and by 7e-5 on the same window at 40 N.
    """
    window = {"lon_scale": 1.5, "lon0": -0.09}
    source, target = square(6, 0.0, 0.12, **window), square(12, 0.0, 0.12, **window)
    sigma2, range_km = 2.5, 3.0
    length_y = EARTH_RADIUS_KM * np.deg2rad(0.02)
    length_x = 1.5 * length_y
    self_correlation = SELF_CORRELATION[name]

    def cell(scale: float) -> float:
        return self_correlation(scale * length_y / range_km) * self_correlation(
            scale * length_x / range_km
        )

    model = ev.CovarianceModel(ev.COVARIANCES[name], sigma2, range_km)
    got = ev.estimation_variance(ev.operator_weights(method, source, target), model)
    np.testing.assert_allclose(got, sigma2 * (cell(0.5) - cell(1.0)), rtol=rel, atol=0.0)


@pytest.mark.parametrize("name", FAMILIES)
def test_longitude_lags_are_measured_on_the_ground(engine, name):
    """At 60 N a degree of longitude is half as long as at the equator, so a
    window there with twice the longitude step has the same cells in km. The
    window is 0.07 degrees of latitude, small enough that the nearest source
    cell of every target cell is the same in both.
    """
    model = ev.CovarianceModel(ev.COVARIANCES[name], sigma2=1.0, range_km=1.5)
    maps = []
    for lat_centre, lon_scale in ((0.0, 1.0), (60.0, 2.0)):
        source = square(7, lat_centre, 0.07, lon_scale=lon_scale)
        target = square(12, lat_centre, 0.07, lon_scale=lon_scale)
        maps.append(ev.estimation_variance(ev.operator_weights("nearest", source, target), model))
    assert np.ptp(maps[0]) > 0.01
    np.testing.assert_allclose(maps[1], maps[0], rtol=1e-9, atol=0.0)


# The ``continuous`` values of selfcheck.monte_carlo.rows for the geometry "8 -> 12, fine 240"
# in notes/worked-examples/results/geostat_baseline.json, by (family, a, method).
RECORDED_SMOOTH = [
    ("exponential", 0.08, "nearest", 0.2151758081161681),
    ("exponential", 0.08, "conservative", 0.13970808006947477),
    ("gaussian", 0.3, "nearest", 0.06393275295640222),
    ("gaussian", 0.3, "conservative", 0.01690199573373696),
]


@pytest.mark.parametrize(("name", "a", "method", "recorded"), RECORDED_SMOOTH)
def test_map_mean_matches_the_prototype_on_the_unit_square(engine, name, a, method, recorded):
    """Bilinear is not compared, because the library leaves the ring outside the
    source centres unmapped where the September operator clamps, which moves
    the mean by 6 to 9 percent on this geometry.
    """
    span = 0.08
    source, target = square(8, 0.0, span), square(12, 0.0, span)
    span_km = EARTH_RADIUS_KM * np.deg2rad(span)
    model = ev.CovarianceModel(ev.COVARIANCES[name], sigma2=1.0, range_km=a * span_km)
    got = ev.estimation_variance(ev.operator_weights(method, source, target), model)
    assert np.nanmean(got) == pytest.approx(recorded, rel=1e-12 if method == "nearest" else 1e-6)


@pytest.mark.parametrize("factor", [2, 3])
def test_nugget_on_block_reconstruction_is_the_closed_form(engine, factor):
    """The nearest source cell of a native cell is the block that holds it, a
    mean of ``factor`` squared native cells, so the noise error has variance
    ``tau2 (1 - 1 / factor**2)``. The native cells of a block are equal in area
    to about 1e-9 on this window, and the map leaves the closed form by 5e-10.
    """
    native = square(12, 0.0, 0.012)
    source = GeoGrid(native.lon_edges[::factor], native.lat_edges[::factor])
    weights = ev.operator_weights("nearest", source, native)
    got = ev.nugget_variance(weights, native, 0.5)
    np.testing.assert_allclose(got, 0.5 * (1.0 - 1.0 / factor**2), rtol=1e-8, atol=0.0)


def shifted(edges: np.ndarray) -> np.ndarray:
    out = edges.copy()
    out[1:-1] += 0.5 * np.diff(edges)[1:]
    return out


def brute_force_geometries() -> dict[str, tuple[GeoGrid, GeoGrid, GeoGrid]]:
    """(native, source, target) for three source cells over every four native cells, and
    for a target whose interior edges sit half a native cell off the source."""
    native = square(12, 40.0, 0.6)
    coarse = square(9, 40.0, 0.6)
    moved = GeoGrid(shifted(native.lon_edges), shifted(native.lat_edges))
    return {"unnested": (native, coarse, native), "shifted": (native, native, moved)}


@pytest.mark.parametrize("geometry", ["unnested", "shifted"])
@pytest.mark.parametrize("method", METHODS)
def test_nugget_matches_dense_linear_algebra(engine, geometry, method):
    """The noise error of a target cell is row j of ``W A_s - A_t`` applied to the native noise."""
    native, source, target = brute_force_geometries()[geometry]
    weights = ev.operator_weights(method, source, target)

    def shares(grid: GeoGrid) -> np.ndarray:
        return np.kron(
            axis_overlap_weights(native.lat_edges, grid.lat_edges, sine=True),
            axis_overlap_weights(native.lon_edges, grid.lon_edges, sine=False),
        )

    tau2 = 0.7
    residual = dense(weights) @ shares(source) - shares(target)
    expected = tau2 * (residual**2).sum(axis=1).reshape(target.shape)
    got = ev.nugget_variance(weights, native, tau2)
    assert weights.mapped.any()
    np.testing.assert_array_equal(np.isnan(got), ~weights.mapped)
    np.testing.assert_allclose(got[weights.mapped], expected[weights.mapped], rtol=0.0, atol=1e-12)


def test_nugget_needs_a_native_grid_that_covers_the_plan(engine):
    source, target = square(4, 0.0, 0.4), square(8, 0.0, 0.4)
    weights = ev.operator_weights("nearest", source, target)
    with pytest.raises(ValueError, match="covered"):
        ev.nugget_variance(weights, square(4, 0.0, 0.2), 0.5)


@pytest.mark.parametrize("method", ["nearest", "conservative"])
def test_smooth_part_and_nugget_match_the_prototype(engine, method):
    """Both methods are one operator on factor-2 blocks, so one recorded value serves both."""
    # ``continuous`` of selfcheck.nugget_exact_support.rows for (exponential, a 3.0, tau2 0.5)
    # in notes/worked-examples/results/geostat_baseline.json.
    recorded = 0.5239094587793858
    step = 0.01
    native = square(48, 0.0, 48 * step)
    source = GeoGrid(native.lon_edges[::2], native.lat_edges[::2])
    weights = ev.operator_weights(method, source, native)
    range_km = 3.0 * EARTH_RADIUS_KM * np.deg2rad(step)
    model = ev.CovarianceModel(ev.COVARIANCES["exponential"], sigma2=1.0, range_km=range_km)
    total = ev.estimation_variance(weights, model) + ev.nugget_variance(weights, native, 0.5)
    assert np.nanmean(total) == pytest.approx(recorded, rel=1e-6)
