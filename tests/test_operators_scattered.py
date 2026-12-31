"""TDD, BDD, integration, and regression tests for scattered PointList operators.

Covers ``src/terraroute/study/operators/scattered.py``:
* ``extract_grid_to_pointlist`` (``bilinear`` and ``nearest``)
* ``pointlist_to_grid`` (``idw``, ``cressman``, ``barnes``, ``ordinary_kriging``, ``rbf``)
* ``ScatteredRemapResult`` dataclass and structured JSON logging
* Fail-closed input validation, NaN observation filtering, and antimeridian safety
"""

from __future__ import annotations

import io
import json
import logging

import numpy as np
import pytest

from terraroute.logging_utils import configure_structured_logging
from terraroute.study.operators.scattered import (
    OBJECTIVE_ANALYSIS_METHODS,
    ScatteredOperatorError,
    ScatteredRemapResult,
    extract_grid_to_pointlist,
    pointlist_to_grid,
)


def _sample_station_network() -> tuple[np.ndarray, np.ndarray]:
    """Return a deterministic 25-station network spanning [32, 38]N x [-101, -95]E."""
    lats = np.linspace(32.5, 37.5, 5)
    lons = np.linspace(-100.5, -95.5, 5)
    lon2d, lat2d = np.meshgrid(lons, lats)
    # Deterministic small jitter so stations are genuinely scattered (not a regular grid)
    rng = np.random.default_rng(42)
    obs_lats = lat2d.ravel() + rng.uniform(-0.15, 0.15, size=lat2d.size)
    obs_lons = lon2d.ravel() + rng.uniform(-0.15, 0.15, size=lon2d.size)
    return obs_lats, obs_lons


def _interior_target_grid() -> tuple[np.ndarray, np.ndarray]:
    """Return a 1-D target grid strictly inside the station network hull."""
    return np.linspace(33.5, 36.5, 7), np.linspace(-99.5, -96.5, 7)


# ---------------------------------------------------------------------------
# Unit tests: Grid -> PointList extraction
# ---------------------------------------------------------------------------


class TestExtractGridToPointlist:
    """Unit tests for ``extract_grid_to_pointlist``."""

    def test_bilinear_recovers_linear_field_exactly(self) -> None:
        grid_lats = np.linspace(30.0, 40.0, 11)
        grid_lons = np.linspace(-105.0, -95.0, 11)
        lon2d, lat2d = np.meshgrid(grid_lons, grid_lats)
        grid_values = 270.0 + 1.5 * (lat2d - 30.0) - 0.8 * (lon2d + 105.0)

        pt_lats = np.array([30.0, 32.3, 35.75, 40.0])
        pt_lons = np.array([-105.0, -101.4, -97.25, -95.0])
        expected = 270.0 + 1.5 * (pt_lats - 30.0) - 0.8 * (pt_lons + 105.0)

        extracted = extract_grid_to_pointlist(
            grid_values, grid_lats, grid_lons, pt_lats, pt_lons, method="bilinear"
        )
        np.testing.assert_allclose(extracted, expected, atol=1e-12)

    def test_nearest_selects_closest_grid_cell(self) -> None:
        grid_lats = np.array([30.0, 31.0, 32.0])
        grid_lons = np.array([-100.0, -99.0, -98.0])
        grid_values = np.arange(9, dtype=np.float64).reshape(3, 3)

        pt_lats = np.array([30.2, 31.8, 31.1])
        pt_lons = np.array([-99.8, -98.2, -98.9])

        extracted = extract_grid_to_pointlist(
            grid_values, grid_lats, grid_lons, pt_lats, pt_lons, method="nearest"
        )
        # (30.2, -99.8) -> (0, 0)=0; (31.8, -98.2) -> (2, 2)=8; (31.1, -98.9) -> (1, 1)=4
        np.testing.assert_allclose(extracted, np.array([0.0, 8.0, 4.0]), atol=1e-12)

    def test_descending_latitudes_handled_identically(self) -> None:
        grid_lats_asc = np.linspace(30.0, 34.0, 5)
        grid_lons = np.linspace(-100.0, -96.0, 5)
        lon2d, lat2d = np.meshgrid(grid_lons, grid_lats_asc)
        field_asc = 2.0 * lat2d + 0.5 * lon2d

        grid_lats_desc = grid_lats_asc[::-1].copy()
        field_desc = field_asc[::-1, :].copy()

        pt_lats = np.array([30.4, 32.6, 33.9])
        pt_lons = np.array([-99.3, -97.1, -96.2])

        res_asc = extract_grid_to_pointlist(
            field_asc, grid_lats_asc, grid_lons, pt_lats, pt_lons, method="bilinear"
        )
        res_desc = extract_grid_to_pointlist(
            field_desc, grid_lats_desc, grid_lons, pt_lats, pt_lons, method="bilinear"
        )
        np.testing.assert_allclose(res_desc, res_asc, atol=1e-12)

    def test_out_of_domain_and_nan_cells_masked(self) -> None:
        grid_lats = np.array([30.0, 31.0, 32.0])
        grid_lons = np.array([-100.0, -99.0, -98.0])
        grid_values = np.ones((3, 3), dtype=np.float64) * 10.0
        grid_values[0, 0] = np.nan

        pt_lats = np.array([29.5, 32.5, 30.5, 31.5, np.nan, 31.0])
        pt_lons = np.array([-99.5, -99.5, -99.5, -98.5, -99.0, -99.0])

        bilinear = extract_grid_to_pointlist(
            grid_values, grid_lats, grid_lons, pt_lats, pt_lons, method="bilinear"
        )
        assert np.isnan(bilinear[0])  # out-of-domain south
        assert np.isnan(bilinear[1])  # out-of-domain north
        assert np.isnan(bilinear[2])  # touches NaN corner (0, 0)
        assert bilinear[3] == pytest.approx(10.0)  # valid interior cell
        assert np.isnan(bilinear[4])  # NaN point coord
        assert bilinear[5] == pytest.approx(10.0)  # exact valid node

    def test_invalid_method_and_bad_shapes_fail_closed(self) -> None:
        grid = np.ones((3, 3))
        lats = np.array([30.0, 31.0, 32.0])
        lons = np.array([-100.0, -99.0, -98.0])
        with pytest.raises(ScatteredOperatorError, match="method"):
            extract_grid_to_pointlist(grid, lats, lons, [31.0], [-99.0], method="cubic")  # type: ignore[arg-type]
        with pytest.raises(ScatteredOperatorError, match="shape"):
            extract_grid_to_pointlist(grid, lats[:2], lons, [31.0], [-99.0], method="bilinear")
        with pytest.raises(ScatteredOperatorError, match="length"):
            extract_grid_to_pointlist(grid, lats, lons, [31.0, 31.5], [-99.0], method="nearest")


# ---------------------------------------------------------------------------
# Unit tests: PointList -> Grid objective analysis methods
# ---------------------------------------------------------------------------


class TestPointlistToGrid:
    """Unit tests covering all 5 objective analysis methods."""

    @pytest.mark.parametrize("method", OBJECTIVE_ANALYSIS_METHODS)
    def test_exact_constant_field_recovery(self, method: str) -> None:
        obs_lats, obs_lons = _sample_station_network()
        obs_vals = np.full(obs_lats.shape, 288.15, dtype=np.float64)
        dst_lats, dst_lons = _interior_target_grid()

        result = pointlist_to_grid(obs_vals, obs_lats, obs_lons, dst_lats, dst_lons, method=method)

        assert isinstance(result, ScatteredRemapResult)
        assert result.method == method
        assert result.values.shape == (dst_lats.size, dst_lons.size)
        assert result.nan_count == 0
        np.testing.assert_allclose(result.values, 288.15, atol=1e-9)

    @pytest.mark.parametrize("method", OBJECTIVE_ANALYSIS_METHODS)
    def test_linear_field_recovery(self, method: str) -> None:
        obs_lats, obs_lons = _sample_station_network()
        obs_vals = 280.0 + 2.0 * (obs_lats - 35.0) - 1.2 * (obs_lons + 98.0)
        dst_lats, dst_lons = _interior_target_grid()
        lon2d, lat2d = np.meshgrid(dst_lons, dst_lats)
        truth = 280.0 + 2.0 * (lat2d - 35.0) - 1.2 * (lon2d + 98.0)

        kwargs: dict[str, object] = {}
        if method == "cressman":
            kwargs = {"radii_km": (600.0, 350.0, 200.0, 120.0)}
        elif method == "barnes":
            kwargs = {"kappa_km2": 20_000.0, "gamma": 0.3, "n_passes": 3}
        elif method == "ordinary_kriging":
            kwargs = {"variogram_model": "spherical", "range_km": 600.0, "nugget": 0.0}

        result = pointlist_to_grid(
            obs_vals, obs_lats, obs_lons, dst_lats, dst_lons, method=method, **kwargs
        )
        rmse = float(np.sqrt(np.mean((result.values - truth) ** 2)))

        if method == "rbf":
            # Thin-plate spline with degree=1 polynomial reproduces linear planes on tangent plane
            assert rmse < 0.05
        elif method == "ordinary_kriging":
            assert rmse < 0.25
        else:
            # IDW, Cressman, Barnes recover interior linear trends accurately
            assert rmse < 0.75

    def test_idw_radius_k_neighbors_and_bullseye_diagnostic(self) -> None:
        obs_lats = np.array([35.0, 35.0, 36.0, 36.0])
        obs_lons = np.array([-98.0, -97.0, -98.0, -97.0])
        obs_vals = np.array([10.0, 20.0, 30.0, 40.0])

        # Target includes an exact observation site (35.0, -98.0) and a far-away point (45.0, -85.0)
        dst_lats = np.array([[35.0, 35.5], [45.0, 35.05]])
        dst_lons = np.array([[-98.0, -97.5], [-85.0, -97.98]])

        result = pointlist_to_grid(
            obs_vals,
            obs_lats,
            obs_lons,
            dst_lats,
            dst_lons,
            method="idw",
            p=3.0,
            radius_km=200.0,
            k_neighbors=3,
        )
        assert result.values[0, 0] == pytest.approx(10.0, abs=1e-12)
        assert np.isnan(result.values[1, 0])
        assert result.nan_count == 1
        assert result.kriging_variance is None
        assert "bullseye_ratio" in result.diagnostics
        assert 0.0 <= result.diagnostics["bullseye_ratio"] <= 1.0
        # Near-station target (35.05, -97.98) with p=3 should trigger bullseye dominance
        assert result.diagnostics["bullseye_ratio"] > 0.0

    def test_cressman_multipass_refines_linear_gradient(self) -> None:
        obs_lats, obs_lons = _sample_station_network()
        obs_vals = 10.0 + 3.0 * (obs_lats - 35.0)
        dst_lats, dst_lons = _interior_target_grid()
        _, lat2d = np.meshgrid(dst_lons, dst_lats)
        truth = 10.0 + 3.0 * (lat2d - 35.0)

        one_pass = pointlist_to_grid(
            obs_vals, obs_lats, obs_lons, dst_lats, dst_lons, method="cressman", radii_km=(500.0,)
        )
        multi_pass = pointlist_to_grid(
            obs_vals,
            obs_lats,
            obs_lons,
            dst_lats,
            dst_lons,
            method="cressman",
            radii_km=(500.0, 250.0, 150.0),
        )
        err_one = float(np.sqrt(np.mean((one_pass.values - truth) ** 2)))
        err_multi = float(np.sqrt(np.mean((multi_pass.values - truth) ** 2)))
        assert err_multi < err_one
        assert multi_pass.diagnostics["passes"] == 3

    def test_barnes_multipass_converges_and_avoids_underflow(self) -> None:
        obs_lats, obs_lons = _sample_station_network()
        obs_vals = 20.0 + 2.5 * (obs_lats - 35.0) - 1.5 * (obs_lons + 98.0)
        dst_lats, dst_lons = _interior_target_grid()
        lon2d, lat2d = np.meshgrid(dst_lons, dst_lats)
        truth = 20.0 + 2.5 * (lat2d - 35.0) - 1.5 * (lon2d + 98.0)

        pass1 = pointlist_to_grid(
            obs_vals,
            obs_lats,
            obs_lons,
            dst_lats,
            dst_lons,
            method="barnes",
            kappa_km2=30_000.0,
            gamma=0.3,
            n_passes=1,
        )
        pass2 = pointlist_to_grid(
            obs_vals,
            obs_lats,
            obs_lons,
            dst_lats,
            dst_lons,
            method="barnes",
            kappa_km2=30_000.0,
            gamma=0.3,
            n_passes=2,
        )
        err1 = float(np.sqrt(np.mean((pass1.values - truth) ** 2)))
        err2 = float(np.sqrt(np.mean((pass2.values - truth) ** 2)))
        assert err2 < err1

        # Far-away target must remain finite (log-sum-exp stability)
        far_res = pointlist_to_grid(
            obs_vals,
            obs_lats,
            obs_lons,
            np.array([0.0]),
            np.array([0.0]),
            method="barnes",
            kappa_km2=500.0,
            gamma=0.3,
            n_passes=2,
        )
        assert np.all(np.isfinite(far_res.values))

    @pytest.mark.parametrize("variogram_model", ("spherical", "exponential"))
    def test_ordinary_kriging_zero_variance_at_sites_and_grows_away(
        self, variogram_model: str
    ) -> None:
        obs_lats = np.array([34.0, 34.0, 36.0, 36.0, 35.0])
        obs_lons = np.array([-99.0, -97.0, -99.0, -97.0, -98.0])
        obs_vals = np.array([15.0, 17.0, 19.0, 21.0, 18.0])

        # Target points: exact station (35, -98), near (35.1, -98), mid (35.5, -98), far (40, -90)
        dst_lats = np.array([[35.0, 35.1], [35.5, 40.0]])
        dst_lons = np.array([[-98.0, -98.0], [-98.0, -90.0]])

        result = pointlist_to_grid(
            obs_vals,
            obs_lats,
            obs_lons,
            dst_lats,
            dst_lons,
            method="ordinary_kriging",
            variogram_model=variogram_model,
            sill=4.0,
            range_km=300.0,
            nugget=0.0,
        )
        assert result.kriging_variance is not None
        assert result.kriging_variance.shape == dst_lats.shape
        # Exact site recovery and zero variance
        assert result.values[0, 0] == pytest.approx(18.0, abs=1e-9)
        assert result.kriging_variance[0, 0] == pytest.approx(0.0, abs=1e-9)
        # Variance grows monotonically with distance from stations
        assert result.kriging_variance[0, 0] < result.kriging_variance[0, 1]
        assert result.kriging_variance[0, 1] < result.kriging_variance[1, 0]
        assert result.kriging_variance[1, 0] < result.kriging_variance[1, 1]

    @pytest.mark.parametrize("kernel", ("thin_plate_spline", "multiquadric", "gaussian"))
    def test_rbf_kernels_and_convex_hull_flag(self, kernel: str) -> None:
        obs_lats, obs_lons = _sample_station_network()
        obs_vals = 285.0 + 1.5 * (obs_lats - 35.0) - 0.5 * (obs_lons + 98.0)

        # Target grid extends well outside station hull [32.5, 37.5] x [-100.5, -95.5]
        dst_lats = np.linspace(30.0, 40.0, 6)
        dst_lons = np.linspace(-103.0, -93.0, 6)

        unmasked = pointlist_to_grid(
            obs_vals,
            obs_lats,
            obs_lons,
            dst_lats,
            dst_lons,
            method="rbf",
            kernel=kernel,
            smoothing=1e-4,
            mask_outside_hull=False,
        )
        assert unmasked.outside_hull_frac > 0.3
        assert unmasked.nan_count == 0
        assert unmasked.diagnostics["extrapolated_count"] > 0

        masked = pointlist_to_grid(
            obs_vals,
            obs_lats,
            obs_lons,
            dst_lats,
            dst_lons,
            method="rbf",
            kernel=kernel,
            smoothing=1e-4,
            mask_outside_hull=True,
        )
        assert masked.outside_hull_frac == pytest.approx(unmasked.outside_hull_frac)
        assert masked.nan_count == masked.diagnostics["extrapolated_count"]
        assert masked.nan_count > 0

    def test_nan_observation_filtering(self) -> None:
        obs_lats, obs_lons = _sample_station_network()
        obs_vals = np.full(obs_lats.shape, 290.0, dtype=np.float64)
        obs_vals[0] = np.nan
        obs_vals[5] = np.inf
        obs_lats[10] = np.nan

        dst_lats, dst_lons = _interior_target_grid()
        result = pointlist_to_grid(obs_vals, obs_lats, obs_lons, dst_lats, dst_lons, method="idw")

        assert result.diagnostics["dropped_obs_count"] == 3
        assert result.diagnostics["valid_obs_count"] == obs_vals.size - 3
        np.testing.assert_allclose(result.values, 290.0, atol=1e-12)

    def test_fail_closed_invalid_inputs(self) -> None:
        dst_lats = np.array([35.0, 36.0])
        dst_lons = np.array([-98.0, -97.0])

        with pytest.raises(ScatteredOperatorError, match="method"):
            pointlist_to_grid([1.0], [35.0], [-98.0], dst_lats, dst_lons, method="unknown")

        with pytest.raises(ScatteredOperatorError, match="empty|valid"):
            pointlist_to_grid([], [], [], dst_lats, dst_lons, method="idw")

        with pytest.raises(ScatteredOperatorError, match="valid"):
            pointlist_to_grid([np.nan, np.nan], [35.0, 36.0], [-98.0, -97.0], dst_lats, dst_lons)

        with pytest.raises(ScatteredOperatorError, match="length"):
            pointlist_to_grid([1.0, 2.0], [35.0], [-98.0], dst_lats, dst_lons)

        with pytest.raises(ScatteredOperatorError, match="p"):
            pointlist_to_grid([1.0], [35.0], [-98.0], dst_lats, dst_lons, method="idw", p=0.0)

        with pytest.raises(ScatteredOperatorError, match="variogram_model"):
            pointlist_to_grid(
                [1.0, 2.0],
                [35.0, 36.0],
                [-98.0, -97.0],
                dst_lats,
                dst_lons,
                method="ordinary_kriging",
                variogram_model="matern",
            )


# ---------------------------------------------------------------------------
# BDD behavioral specs & integration tests
# ---------------------------------------------------------------------------


class TestScatteredBehavioralAndIntegration:
    """BDD Given/When/Then and round-trip integration tests."""

    def test_bdd_synoptic_kriging_with_structured_json_logging(self) -> None:
        # Given a synoptic station network with 2 faulty NaN sensors and structured JSON logging
        obs_lats, obs_lons = _sample_station_network()
        obs_vals = 285.0 + 1.2 * (obs_lats - 35.0) - 0.6 * (obs_lons + 98.0)
        obs_vals[3] = np.nan
        obs_vals[12] = np.nan
        dst_lats = np.linspace(32.0, 38.0, 7)
        dst_lons = np.linspace(-101.0, -95.0, 7)

        log_stream = io.StringIO()
        configure_structured_logging(
            "terraroute.study.operators.scattered",
            level=logging.INFO,
            stream=log_stream,
            trace_id="test-wave2c",
        )

        # When running Ordinary Kriging objective analysis
        result = pointlist_to_grid(
            obs_vals,
            obs_lats,
            obs_lons,
            dst_lats,
            dst_lons,
            method="ordinary_kriging",
            variogram_model="spherical",
            range_km=400.0,
        )

        # Then predictions and uncertainty are finite and a structured JSON log line is emitted
        assert result.kriging_variance is not None
        assert np.all(np.isfinite(result.values))
        assert np.all(result.kriging_variance >= 0.0)
        assert result.diagnostics["dropped_obs_count"] == 2

        lines = [line for line in log_stream.getvalue().splitlines() if line.strip()]
        assert len(lines) >= 1
        record = json.loads(lines[-1])
        assert record["event"] == "scattered.pointlist_to_grid"
        assert record["trace_id"] == "test-wave2c"
        assert record["context"]["method"] == "ordinary_kriging"
        assert record["context"]["dropped_obs_count"] == 2

    @pytest.mark.parametrize("method", OBJECTIVE_ANALYSIS_METHODS)
    def test_integration_grid_to_pointlist_to_grid_roundtrip(self, method: str) -> None:
        src_lats = np.linspace(32.0, 38.0, 13)
        src_lons = np.linspace(-101.0, -95.0, 13)
        lon2d, lat2d = np.meshgrid(src_lons, src_lats)
        analytic = 290.0 + 1.5 * np.sin(np.deg2rad((lat2d - 32.0) * 15.0)) + 0.5 * (lon2d + 98.0)

        obs_lats, obs_lons = _sample_station_network()
        station_obs = extract_grid_to_pointlist(
            analytic, src_lats, src_lons, obs_lats, obs_lons, method="bilinear"
        )
        assert np.all(np.isfinite(station_obs))

        dst_lats, dst_lons = _interior_target_grid()
        dst_lon2d, dst_lat2d = np.meshgrid(dst_lons, dst_lats)
        truth = (
            290.0
            + 1.5 * np.sin(np.deg2rad((dst_lat2d - 32.0) * 15.0))
            + 0.5 * (dst_lon2d + 98.0)
        )

        reconstructed = pointlist_to_grid(
            station_obs, obs_lats, obs_lons, dst_lats, dst_lons, method=method
        )
        rmse = float(np.sqrt(np.mean((reconstructed.values - truth) ** 2)))
        assert np.isfinite(rmse)
        assert rmse < 1.0


# ---------------------------------------------------------------------------
# Regression tests
# ---------------------------------------------------------------------------


class TestScatteredRegressions:
    """Regression tests for antimeridian wrapping and co-located stations."""

    def test_antimeridian_stations_use_short_great_circle_distance(self) -> None:
        obs_lats = np.array([10.0, 10.0, 11.0])
        obs_lons = np.array([179.5, -179.5, 179.8])
        obs_vals = np.array([300.0, 302.0, 301.0])

        # Target right on the antimeridian (10.0, 180.0): equidistant (~55 km) from 179.5 and -179.5
        result = pointlist_to_grid(
            obs_vals,
            obs_lats,
            obs_lons,
            np.array([10.0]),
            np.array([180.0]),
            method="idw",
            radius_km=80.0,
        )
        assert result.nan_count == 0
        # Must include both 179.5 and -179.5 within 80 km radius -> mean ~301.0
        assert result.values[0, 0] == pytest.approx(301.0, abs=0.1)

    def test_colocated_duplicate_stations_do_not_crash_kriging_or_idw(self) -> None:
        obs_lats = np.array([35.0, 35.0, 36.0, 34.0])
        obs_lons = np.array([-98.0, -98.0, -97.0, -99.0])
        obs_vals = np.array([10.0, 12.0, 15.0, 9.0])
        dst_lats = np.array([35.0, 35.5])
        dst_lons = np.array([-98.0, -97.5])

        idw_res = pointlist_to_grid(obs_vals, obs_lats, obs_lons, dst_lats, dst_lons, method="idw")
        assert idw_res.values[0, 0] == pytest.approx(11.0, abs=1e-12)
        assert np.all(np.isfinite(idw_res.values))

        ok_res = pointlist_to_grid(
            obs_vals,
            obs_lats,
            obs_lons,
            dst_lats,
            dst_lons,
            method="ordinary_kriging",
            range_km=300.0,
        )
        assert ok_res.kriging_variance is not None
        assert np.all(np.isfinite(ok_res.values))
        assert np.all(ok_res.kriging_variance >= 0.0)
