"""The covariance fit on the source field alone, and the predicted RMSE of a plan.

The fit is GSTools' variogram estimate and fit; these tests hold what the module adds to
it, which is lags in km on the ground, the nugget per native cell, and named failures.
"""

from __future__ import annotations

import gstools as gs
import numpy as np
import pytest

from terraroute.study.baselines import covariance_fit as cf
from terraroute.study.baselines import estimation_variance as ev
from terraroute.study.operators.geographic import EARTH_RADIUS_KM, GeoGrid


def square(cells: int, lat_centre: float, span: float, *, lon_scale: float = 1.0) -> GeoGrid:
    """``cells`` by ``cells`` over ``span`` degrees of latitude, centred on ``lat_centre``."""
    steps = np.linspace(0.0, span, cells + 1)
    return GeoGrid(10.0 + lon_scale * steps, lat_centre - 0.5 * span + steps)


def blocks(native: GeoGrid) -> GeoGrid:
    """The grid whose cells are two by two blocks of ``native`` cells."""
    return GeoGrid(native.lon_edges[::2], native.lat_edges[::2])


NATIVE = square(48, 0.0, 0.48)
SOURCE = blocks(NATIVE)
KM_PER_UNIT = EARTH_RADIUS_KM * np.deg2rad(0.01)
"""One index unit of the seeded fields is a native cell, 0.01 degrees at the equator."""


def seeded_field(
    seed: int, name: str, a: float, tau2: float, a_lon: float | None = None
) -> np.ndarray:
    """One draw of the 24 by 24 source cell means under the model, in index units.

    Source cells are two units wide. The nugget is white noise per unit cell,
    of which a source cell averages four. ``a_lon`` is the range along the
    columns when it differs from the range ``a`` along the rows.
    """
    n = 24
    edges = np.arange(0.0, 2.0 * n + 1.0, 2.0)
    by_lat = ev.block_correlation(edges, edges, a, ev.COVARIANCES[name])
    by_lon = ev.block_correlation(edges, edges, a_lon or a, ev.COVARIANCES[name])
    cov = np.kron(by_lat, by_lon) + (tau2 / 4.0) * np.eye(n * n)
    root = np.linalg.cholesky(cov + 1e-10 * np.eye(n * n))
    return (root @ np.random.default_rng(seed).standard_normal(n * n)).reshape(n, n)


def test_fit_recovers_the_model_a_smooth_field_was_drawn_from():
    """One draw of a Gaussian field of range 5 units. The fit reads cell means as
    points, so its variance is below the field's 1.0.
    """
    fit = cf.fit_covariance(seeded_field(20261115, "gaussian", 5.0, 0.0), SOURCE)
    assert fit.failure is None
    assert fit.family == "gaussian" and fit.model.family is ev.COVARIANCES["gaussian"]
    assert fit.model.range_km / KM_PER_UNIT == pytest.approx(5.0, rel=0.15)
    assert fit.model.sigma2 == pytest.approx(1.0, rel=0.25)
    assert fit.tau2 == 0.0
    assert set(fit.scores) == set(ev.COVARIANCES)
    assert fit.r2 == max(fit.scores.values())


def test_fit_with_a_native_grid_recovers_the_noise_per_native_cell():
    fit = cf.fit_covariance(seeded_field(20261118, "gaussian", 6.0, 0.5), SOURCE, NATIVE)
    assert fit.failure is None
    assert fit.tau2 == pytest.approx(0.5, rel=0.25)
    assert fit.model.range_km / KM_PER_UNIT == pytest.approx(6.0, rel=0.25)
    assert fit.native is NATIVE
    smooth = cf.fit_covariance(seeded_field(20261118, "gaussian", 6.0, 0.5), SOURCE)
    assert smooth.native is None and smooth.tau2 == 0.0
    assert smooth.model.sigma2 > 1.05 * fit.model.sigma2


def test_nugget_is_scaled_by_the_native_cells_a_source_cell_averages():
    """A source cell averages 4 cells of ``NATIVE`` and 16 of a grid twice as fine,
    so the same field gives four times the noise per native cell on the finer grid.
    """
    field = seeded_field(20261118, "gaussian", 6.0, 0.5)
    coarse = cf.fit_covariance(field, SOURCE, NATIVE)
    fine = cf.fit_covariance(field, SOURCE, square(96, 0.0, 0.48))
    assert fine.tau2 == pytest.approx(4.0 * coarse.tau2, rel=1e-9)
    assert fine.model == coarse.model


@pytest.mark.parametrize("value", [3.5, np.nan])
def test_a_constant_field_is_a_named_failure(value):
    fit = cf.fit_covariance(np.full(SOURCE.shape, value), SOURCE)
    assert fit.failure == "constant source field"
    assert fit.family is None and fit.model is None


def test_a_field_no_family_fits_is_a_named_failure(monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("no step")

    monkeypatch.setattr(gs.CovModel, "fit_variogram", refuse)
    fit = cf.fit_covariance(seeded_field(20261115, "gaussian", 5.0, 0.0), SOURCE)
    assert fit.failure.startswith("no covariance family converged")
    assert "no step" in fit.failure
    assert fit.family is None and fit.model is None and fit.scores == {}


def test_fit_measures_longitude_lags_on_the_ground():
    """At 60 N a degree of longitude is half as long as at the equator, so a
    source there with twice the longitude step has the same cells in km.
    """
    field = seeded_field(20261115, "gaussian", 5.0, 0.0)
    equator = cf.fit_covariance(field, SOURCE)
    north = cf.fit_covariance(field, blocks(square(48, 60.0, 0.48, lon_scale=2.0)))
    assert north.family == equator.family
    assert north.model.sigma2 == pytest.approx(equator.model.sigma2, rel=1e-6)
    assert north.model.range_km == pytest.approx(equator.model.range_km, rel=1e-6)


def test_fit_reads_rows_as_latitude_and_columns_as_longitude():
    """Source cells twice as long in longitude, under a field whose range is 12 units
    on the ground along both axes, so 6 units along the columns in index units.
    Read the right way round the two axes agree and the fit finds the range.
    """
    field = seeded_field(20261121, "gaussian", 12.0, 0.0, a_lon=6.0)
    steps = np.linspace(0.0, 0.48, 25)
    wide = GeoGrid(10.0 + 2.0 * steps, -0.24 + steps)
    fit = cf.fit_covariance(field, wide)
    assert fit.model.range_km / KM_PER_UNIT == pytest.approx(12.0, rel=0.25)
    turned = cf.fit_covariance(field.T, wide)
    assert abs(turned.model.range_km / fit.model.range_km - 1.0) > 0.25


@pytest.mark.parametrize("factor", [1e-6, 1e4])
def test_fit_does_not_depend_on_the_units_of_the_field(factor):
    field = seeded_field(20261118, "gaussian", 6.0, 0.5)
    fit = cf.fit_covariance(field, SOURCE, NATIVE)
    scaled = cf.fit_covariance(factor * field, SOURCE, NATIVE)
    assert scaled.family == fit.family
    assert scaled.model.range_km == pytest.approx(fit.model.range_km, rel=1e-6)
    assert scaled.model.sigma2 == pytest.approx(factor**2 * fit.model.sigma2, rel=1e-6)
    assert scaled.tau2 == pytest.approx(factor**2 * fit.tau2, rel=1e-6)


def test_white_noise_is_a_named_failure():
    """Cells with no covariance between them leave no family that explains a lag."""
    field = np.random.default_rng(20261117).standard_normal(SOURCE.shape)
    fit = cf.fit_covariance(field, SOURCE)
    assert fit.model is None
    assert "explains no lag" in fit.failure


def test_a_trend_is_a_named_failure():
    """A plane has a semivariogram that never levels off, so the range runs away."""
    rows, cols = np.indices(SOURCE.shape)
    fit = cf.fit_covariance(rows + 0.5 * cols, SOURCE)
    assert fit.model is None
    assert "range" in fit.failure


def test_a_source_with_too_few_lags_is_a_named_failure():
    tiny = GeoGrid(np.array([10.0, 10.02, 10.04]), np.array([0.0, 0.02, 0.04]))
    fit = cf.fit_covariance(np.array([[1.0, 2.0], [4.0, 3.0]]), tiny)
    assert fit.failure == "2 lags are too few to fit"


def test_missing_cells_are_left_out_of_the_pairs():
    """With the last four columns missing, every pair that is left lies in the first
    twenty, so the fit is the fit of those columns alone. A mask is read as NaN.
    """
    field = 100.0 + seeded_field(20261115, "gaussian", 5.0, 0.0)
    part = GeoGrid(SOURCE.lon_edges[:21], SOURCE.lat_edges)
    alone = cf.fit_covariance(field[:, :20], part)
    holed = field.copy()
    holed[:, 20:] = np.nan
    masked = np.ma.masked_array(np.where(np.isnan(holed), -9999.0, holed), np.isnan(holed))
    for given in (holed, masked):
        fit = cf.fit_covariance(given, SOURCE)
        assert fit.model.sigma2 == pytest.approx(alone.model.sigma2, rel=1e-6)
        assert fit.model.range_km == pytest.approx(alone.model.range_km, rel=1e-6)


@pytest.mark.parametrize("native", [None, NATIVE], ids=["smooth", "nugget"])
def test_a_field_with_missing_cells_still_fits(native):
    """Four of 576 cells are missing, which moves the fit by about one percent."""
    field = seeded_field(20261118, "gaussian", 6.0, 0.5)
    whole = cf.fit_covariance(field, SOURCE, native)
    field[[3, 10, 11, 23], [4, 0, 12, 23]] = np.nan
    fit = cf.fit_covariance(field, SOURCE, native)
    assert fit.failure is None and fit.family == whole.family
    assert np.isfinite([fit.model.sigma2, fit.model.range_km, fit.tau2, fit.r2]).all()
    assert fit.model.sigma2 == pytest.approx(whole.model.sigma2, rel=0.05)
    assert fit.model.range_km == pytest.approx(whole.model.range_km, rel=0.05)


def test_a_field_of_another_shape_than_the_source_is_refused():
    with pytest.raises(ValueError, match="shape"):
        cf.fit_covariance(np.zeros((24, 23)), SOURCE)


@pytest.fixture(scope="module")
def engine():
    return pytest.importorskip("xesmf")


def plans() -> dict[str, tuple[GeoGrid, GeoGrid, GeoGrid | None]]:
    """(source, target, native) at 40 N, where cell area falls by 3 percent across the rows."""
    native = square(12, 40.0, 2.0)
    return {
        "smooth": (square(8, 40.0, 2.0), square(13, 40.0, 2.0), None),
        "nugget": (blocks(native), native, native),
    }


@pytest.mark.parametrize("plan", ["smooth", "nugget"])
def test_predicted_rmse_is_the_area_weighted_root_mean_of_the_maps(engine, plan):
    """Bilinear leaves the ring outside the source centres unmapped. The unweighted
    mean over mapped cells is 8e-7 away in relative terms without the nugget
    and 4e-8 with it.
    """
    source, target, native = plans()[plan]
    weights = ev.operator_weights("bilinear", source, target)
    model = ev.CovarianceModel(ev.COVARIANCES["exponential"], sigma2=2.0, range_km=30.0)
    fit = cf.CovarianceFit("exponential", model, 0.4, 1.0, {"exponential": 1.0}, None, native)
    mse = ev.estimation_variance(weights, model)
    if native is not None:
        mse = mse + ev.nugget_variance(weights, native, 0.4)
    mapped = weights.mapped
    assert mapped.any() and not mapped.all()
    area = target.cell_areas_km2[mapped]
    expected = np.sqrt((area * mse[mapped]).sum() / area.sum())
    assert cf.predicted_rmse(weights, fit) == pytest.approx(expected, rel=1e-12)
    assert abs(np.sqrt(mse[mapped].mean()) - expected) > 1e-9 * expected


def test_predicted_rmse_refuses_a_failed_fit(engine):
    source, target, _ = plans()["smooth"]
    weights = ev.operator_weights("bilinear", source, target)
    fit = cf.fit_covariance(np.full(source.shape, 3.5), source)
    with pytest.raises(ValueError, match="constant source field"):
        cf.predicted_rmse(weights, fit)
