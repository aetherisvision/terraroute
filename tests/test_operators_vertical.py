"""TDD, BDD, and integration tests for 4-D vertical column remapping operators.

Covers:
* Coordinate models (``VerticalCoordinateKind``, ``compute_hybrid_pressure_pa``,
  ``icao_flight_level_to_pressure_pa``, monotonic validation).
* Strict fail-closed closed-hull physics guard (``ClosedHullExtrapolationError``)
  with zero silent clamping or surface/top extrapolation.
* All five vertical remapping methods (``linear_log_pressure``,
  ``linear_pressure``, ``linear_height``, ``nearest_vertical``,
  ``vertical_conservative_fv``) across 1-D columns and 3-D ``(nz, ny, nx)``
  arrays along arbitrary axes.
* Exact column mass conservation (``<= 1e-12`` relative defect) across
  non-nested finite-volume interfaces.
* NaN propagation and structured JSON-compatible logging.
"""

from __future__ import annotations

import io
import json
import logging

import numpy as np
import pytest

from terraroute.logging_utils import JsonLogFormatter
from terraroute.study.operators.vertical import (
    ISA_P0_PA,
    ISA_T0_K,
    ISA_TROPOSPHERE_LAPSE_K_PER_M,
    ClosedHullExtrapolationError,
    VerticalCoordinateError,
    VerticalCoordinateKind,
    VerticalRemapMethod,
    VerticalRemapResult,
    compute_hybrid_pressure_pa,
    icao_flight_level_to_pressure_pa,
    linear_height,
    linear_log_pressure,
    linear_pressure,
    nearest_vertical,
    remap_vertical,
    validate_monotonic_coordinate,
    vertical_conservative_fv,
)

# ---------------------------------------------------------------------------
# Coordinate Models: ISA Flight Levels, Hybrid Sigma-Pressure, Monotonicity
# ---------------------------------------------------------------------------


def test_icao_flight_level_to_pressure_pa_matches_isa_standard() -> None:
    """ICAO flight levels convert to ISA pressures across troposphere and stratosphere."""
    # FL000 = 0 m -> sea-level standard pressure 101325 Pa
    assert icao_flight_level_to_pressure_pa(0.0) == pytest.approx(ISA_P0_PA, rel=1e-12)

    # FL180 = 18,000 ft = 5486.4 m -> ~50600.4 Pa in ISA troposphere
    p_fl180 = icao_flight_level_to_pressure_pa(180)
    assert isinstance(p_fl180, float)
    assert p_fl180 == pytest.approx(50600.4, rel=1e-4)

    # FL360 = 36,000 ft = 10972.8 m (just below 11 km tropopause) -> ~22733 Pa
    p_fl360 = icao_flight_level_to_pressure_pa(360)
    assert p_fl360 == pytest.approx(22733.0, rel=5e-4)

    # FL450 = 45,000 ft = 13716.0 m (isothermal lower stratosphere) -> ~14748 Pa
    p_fl450 = icao_flight_level_to_pressure_pa(450)
    assert p_fl450 == pytest.approx(14748.0, rel=5e-4)

    # FL700 = 70,000 ft = 21336.0 m (upper stratosphere positive lapse) -> ~4448 Pa
    p_fl700 = icao_flight_level_to_pressure_pa(700)
    assert p_fl700 == pytest.approx(4448.0, rel=5e-3)

    # Array input returns strictly decreasing pressures with altitude
    fls = np.array([0.0, 100.0, 240.0, 340.0, 450.0, 700.0])
    pressures = icao_flight_level_to_pressure_pa(fls)
    assert isinstance(pressures, np.ndarray)
    assert pressures.shape == fls.shape
    assert np.all(np.diff(pressures) < 0.0)


@pytest.mark.parametrize("bad_fl", [-10.0, 1100.0, float("nan"), float("inf")])
def test_icao_flight_level_rejects_out_of_range_or_non_finite(bad_fl: float) -> None:
    """Negative, above-32-km, or non-finite flight levels fail closed."""
    with pytest.raises(VerticalCoordinateError):
        icao_flight_level_to_pressure_pa(bad_fl)


def test_compute_hybrid_pressure_pa_both_conventions() -> None:
    """Hybrid sigma-pressure supports both a_k + b_k * p_s and a_k * p_0 + b_k * p_s."""
    a_pa = np.array([1000.0, 5000.0, 10000.0, 0.0])
    b = np.array([0.0, 0.1, 0.4, 1.0])
    ps_2d = np.array([[101325.0, 95000.0], [85000.0, 100000.0]])

    p_3d = compute_hybrid_pressure_pa(a_pa, b, ps_2d)
    assert p_3d.shape == (4, 2, 2)
    np.testing.assert_allclose(p_3d[0], 1000.0)
    np.testing.assert_allclose(p_3d[-1], ps_2d)
    assert np.all(np.diff(p_3d, axis=0) > 0.0)

    # Dimensionless a_k with reference p0_pa = 100000 Pa
    p0_pa = 100000.0
    a_dimless = a_pa / p0_pa
    p_3d_ref = compute_hybrid_pressure_pa(a_dimless, b, ps_2d, p0_pa=p0_pa)
    np.testing.assert_allclose(p_3d_ref, p_3d, rtol=1e-14)

    # Custom axis placement (ny, nx, nz)
    p_last = compute_hybrid_pressure_pa(a_pa, b, ps_2d, axis=-1)
    assert p_last.shape == (2, 2, 4)
    np.testing.assert_allclose(np.moveaxis(p_last, -1, 0), p_3d)


def test_compute_hybrid_pressure_pa_refuses_crossing_levels() -> None:
    """Hybrid coefficients that produce non-monotonic pressure levels fail closed."""
    a_bad = np.array([1000.0, 20000.0, 15000.0, 0.0])
    b_bad = np.array([0.0, 0.5, 0.2, 1.0])
    with pytest.raises(VerticalCoordinateError, match="monotonic"):
        compute_hybrid_pressure_pa(a_bad, b_bad, np.array([[100000.0]]))


def test_validate_monotonic_coordinate_refuses_non_monotonic_and_duplicates() -> None:
    """Non-monotonic, duplicate, or NaN source coordinates fail closed."""
    assert validate_monotonic_coordinate(np.array([100.0, 500.0, 1000.0])) == 1
    assert validate_monotonic_coordinate(np.array([1000.0, 500.0, 100.0])) == -1

    with pytest.raises(VerticalCoordinateError):
        validate_monotonic_coordinate(np.array([100.0, 500.0, 400.0]))
    with pytest.raises(VerticalCoordinateError):
        validate_monotonic_coordinate(np.array([100.0, 500.0, 500.0]))
    with pytest.raises(VerticalCoordinateError):
        validate_monotonic_coordinate(np.array([100.0, np.nan, 1000.0]))
    with pytest.raises(VerticalCoordinateError):
        validate_monotonic_coordinate(np.array([-10.0, 100.0, 500.0]), require_positive=True)


# ---------------------------------------------------------------------------
# Linear-in-log-p, Linear-in-p, Linear-in-height, Nearest-vertical
# ---------------------------------------------------------------------------


def test_linear_log_pressure_exact_recovery_isa_isothermal_profile() -> None:
    """linear_log_pressure recovers an exact linear-in-ln(p) ISA profile to machine precision."""
    # In an isothermal atmosphere, geopotential height z(p) = -H * ln(p / p0) is linear in ln(p).
    scale_height_m = 8000.0
    src_p_inc = np.array([10000.0, 25000.0, 50000.0, 70000.0, 85000.0, 100000.0])
    dst_p = np.array([15000.0, 30000.0, 60000.0, 92500.0])

    src_z = -scale_height_m * np.log(src_p_inc / ISA_P0_PA)
    expected_z = -scale_height_m * np.log(dst_p / ISA_P0_PA)

    res_inc = linear_log_pressure(src_z, src_p_inc, dst_p)
    assert isinstance(res_inc, VerticalRemapResult)
    assert res_inc.method is VerticalRemapMethod.LINEAR_LOG_PRESSURE
    assert res_inc.coord_kind is VerticalCoordinateKind.PRESSURE_PA
    assert res_inc.column_mass_defect_rel is None
    assert res_inc.nan_count == 0
    np.testing.assert_allclose(res_inc.values, expected_z, rtol=1e-12, atol=1e-12)

    # Also verify descending pressure order (surface-to-TOA) gives identical results.
    res_dec = linear_log_pressure(src_z[::-1], src_p_inc[::-1], dst_p[::-1])
    np.testing.assert_allclose(res_dec.values, expected_z[::-1], rtol=1e-12, atol=1e-12)


def test_linear_pressure_exact_recovery() -> None:
    """linear_pressure recovers a profile linear in pressure p to machine precision."""
    src_p = np.array([100000.0, 85000.0, 50000.0, 20000.0])
    dst_p = np.array([92500.0, 70000.0, 30000.0])
    src_q = 2.5e-4 * src_p + 12.0
    expected = 2.5e-4 * dst_p + 12.0

    res = linear_pressure(src_q, src_p, dst_p)
    assert res.method is VerticalRemapMethod.LINEAR_PRESSURE
    assert res.nan_count == 0
    np.testing.assert_allclose(res.values, expected, rtol=1e-13, atol=1e-12)


def test_linear_height_exact_isa_lapse_and_isentropic_theta() -> None:
    """linear_height recovers ISA constant-lapse T(z) and supports isentropic theta."""
    src_z = np.array([0.0, 2000.0, 5000.0, 8000.0, 11000.0])
    dst_z = np.array([500.0, 3500.0, 9500.0])
    src_t = ISA_T0_K - ISA_TROPOSPHERE_LAPSE_K_PER_M * src_z
    expected_t = ISA_T0_K - ISA_TROPOSPHERE_LAPSE_K_PER_M * dst_z

    res = linear_height(src_t, src_z, dst_z)
    assert res.method is VerticalRemapMethod.LINEAR_HEIGHT
    assert res.coord_kind is VerticalCoordinateKind.HEIGHT_M
    np.testing.assert_allclose(res.values, expected_t, rtol=1e-13, atol=1e-12)

    # Isentropic potential temperature theta (K) coordinate
    src_theta = np.array([290.0, 310.0, 340.0, 380.0])
    dst_theta = np.array([300.0, 325.0, 360.0])
    src_pv = 0.05 * src_theta - 10.0
    res_theta = linear_height(
        src_pv,
        src_theta,
        dst_theta,
        coord_kind=VerticalCoordinateKind.ISENTROPIC_THETA_K,
    )
    assert res_theta.coord_kind is VerticalCoordinateKind.ISENTROPIC_THETA_K
    np.testing.assert_allclose(res_theta.values, 0.05 * dst_theta - 10.0, rtol=1e-13)


def test_nearest_vertical_selects_closest_source_level() -> None:
    """nearest_vertical selects the nearest source level in increasing or decreasing coords."""
    src_p = np.array([100000.0, 85000.0, 70000.0, 50000.0])
    vals = np.array([10.0, 20.0, 30.0, 40.0])
    dst_p = np.array([98000.0, 76000.0, 55000.0])

    res = nearest_vertical(vals, src_p, dst_p)
    assert res.method is VerticalRemapMethod.NEAREST_VERTICAL
    np.testing.assert_array_equal(res.values, np.array([10.0, 30.0, 40.0]))


# ---------------------------------------------------------------------------
# Conservative Finite-Volume Vertical Remapping (Exact Mass Conservation)
# ---------------------------------------------------------------------------


def test_vertical_conservative_fv_exact_mass_conservation_non_nested() -> None:
    """vertical_conservative_fv preserves column integral int(q dp) to <= 1e-12."""
    # Non-nested pressure interfaces (TOA to surface)
    src_ifaces = np.array([10000.0, 23000.0, 41000.0, 67000.0, 89000.0, 101325.0])
    dst_ifaces = np.array([10000.0, 30000.0, 50000.0, 75000.0, 101325.0])
    src_q = np.array([0.0012, 0.0035, 0.0081, 0.0124, 0.0168])

    res = vertical_conservative_fv(src_q, src_ifaces, dst_ifaces)
    assert res.method is VerticalRemapMethod.VERTICAL_CONSERVATIVE_FV
    assert res.column_mass_defect_rel is not None
    assert res.column_mass_defect_rel <= 1e-12
    assert res.nan_count == 0

    src_integral = float(np.sum(src_q * np.abs(np.diff(src_ifaces))))
    dst_integral = float(np.sum(res.values * np.abs(np.diff(dst_ifaces))))
    assert abs(dst_integral - src_integral) / src_integral <= 1e-12

    # Descending interface order (surface to TOA) yields reversed layers with identical integral
    res_desc = vertical_conservative_fv(src_q[::-1], src_ifaces[::-1], dst_ifaces[::-1])
    assert res_desc.column_mass_defect_rel is not None
    assert res_desc.column_mass_defect_rel <= 1e-12
    np.testing.assert_allclose(res_desc.values, res.values[::-1], rtol=1e-13)


def test_vertical_conservative_fv_sub_hull_and_constant_preservation() -> None:
    """Sub-hull conservative FV preserves exact overlap integral and constant fields."""
    src_ifaces = np.array([0.0, 1000.0, 3500.0, 7000.0, 12000.0])
    dst_ifaces = np.array([500.0, 2000.0, 5000.0, 10000.0])
    src_vals = np.array([2.0, 4.0, 6.0, 8.0])

    res = vertical_conservative_fv(
        src_vals,
        src_ifaces,
        dst_ifaces,
        coord_kind=VerticalCoordinateKind.HEIGHT_M,
    )
    assert res.column_mass_defect_rel is not None
    assert res.column_mass_defect_rel <= 1e-12

    # Analytic check for layer 0: [500, 2000] = 500m of val 2.0 + 1000m of val 4.0 -> 5000/1500
    assert res.values[0] == pytest.approx((500.0 * 2.0 + 1000.0 * 4.0) / 1500.0, rel=1e-14)
    # Constant field preservation
    res_const = vertical_conservative_fv(
        np.full_like(src_vals, 3.14159),
        src_ifaces,
        dst_ifaces,
        coord_kind=VerticalCoordinateKind.HEIGHT_M,
    )
    np.testing.assert_allclose(res_const.values, 3.14159, rtol=1e-14)


# ---------------------------------------------------------------------------
# 3-D Hybrid Sigma-Pressure Integration & Axis Support
# ---------------------------------------------------------------------------


def test_hybrid_sigma_pressure_3d_column_remapping() -> None:
    """Given a 3-D (nz, ny, nx) hybrid sigma-pressure grid, each column remaps accurately."""
    a_pa = np.array([5000.0, 10000.0, 15000.0, 5000.0, 0.0])
    b = np.array([0.0, 0.15, 0.35, 0.70, 1.0])
    # Varying surface pressure across a 2x3 horizontal grid (all >= 92000 Pa)
    ps_2d = np.array(
        [
            [101325.0, 98000.0, 95000.0],
            [92000.0, 99500.0, 100500.0],
        ]
    )
    src_p_3d = compute_hybrid_pressure_pa(a_pa, b, ps_2d)

    # Exact linear-in-ln(p) temperature-like field with horizontal gradient
    horiz_offset = np.array([[0.0, 2.0, 4.0], [-1.0, 1.0, 3.0]])
    src_field = 250.0 + horiz_offset[None, :, :] + 18.0 * np.log(src_p_3d / 50000.0)

    # Target pressure levels strictly inside every column's hull [5000, 92000]
    dst_p = np.array([15000.0, 30000.0, 50000.0, 70000.0, 85000.0])
    res = linear_log_pressure(
        src_field,
        src_p_3d,
        dst_p,
        axis=0,
        coord_kind=VerticalCoordinateKind.HYBRID_SIGMA_PRESSURE,
    )
    assert res.values.shape == (5, 2, 3)
    expected = 250.0 + horiz_offset[None, :, :] + 18.0 * np.log(dst_p[:, None, None] / 50000.0)
    np.testing.assert_allclose(res.values, expected, rtol=1e-12, atol=1e-12)

    # Also verify non-zero axis (ny, nx, nz) with axis=-1
    res_last = remap_vertical(
        np.moveaxis(src_field, 0, -1),
        np.moveaxis(src_p_3d, 0, -1),
        dst_p,
        method=VerticalRemapMethod.LINEAR_LOG_PRESSURE,
        coord_kind=VerticalCoordinateKind.HYBRID_SIGMA_PRESSURE,
        axis=-1,
    )
    assert res_last.values.shape == (2, 3, 5)
    np.testing.assert_allclose(np.moveaxis(res_last.values, -1, 0), expected, rtol=1e-12)


# ---------------------------------------------------------------------------
# Fail-Closed Closed-Hull Guard (Zero Silent Clamping / Extrapolation)
# ---------------------------------------------------------------------------


def test_closed_hull_refuses_above_top_and_below_surface_targets() -> None:
    """Given targets above model top or below surface, every operator fails closed."""
    src_p = np.array([10000.0, 30000.0, 60000.0, 95000.0])
    vals = np.array([210.0, 235.0, 265.0, 290.0])

    # Above top: 5000 Pa < 10000 Pa
    for method in (
        VerticalRemapMethod.LINEAR_LOG_PRESSURE,
        VerticalRemapMethod.LINEAR_PRESSURE,
        VerticalRemapMethod.NEAREST_VERTICAL,
    ):
        with pytest.raises(ClosedHullExtrapolationError):
            remap_vertical(vals, src_p, np.array([5000.0, 50000.0]), method=method)

    # Below surface: 100000 Pa > 95000 Pa
    for method in (
        VerticalRemapMethod.LINEAR_LOG_PRESSURE,
        VerticalRemapMethod.LINEAR_PRESSURE,
        VerticalRemapMethod.NEAREST_VERTICAL,
    ):
        with pytest.raises(ClosedHullExtrapolationError):
            remap_vertical(vals, src_p, np.array([50000.0, 100000.0]), method=method)

    # Height coordinates: above top and below surface
    src_z = np.array([100.0, 1000.0, 5000.0])
    with pytest.raises(ClosedHullExtrapolationError):
        linear_height(np.array([1.0, 2.0, 3.0]), src_z, np.array([50.0, 2000.0]))
    with pytest.raises(ClosedHullExtrapolationError):
        linear_height(np.array([1.0, 2.0, 3.0]), src_z, np.array([2000.0, 6000.0]))

    # Conservative FV: target interface outside source hull fails closed
    with pytest.raises(ClosedHullExtrapolationError):
        vertical_conservative_fv(
            np.array([1.0, 2.0, 3.0]),
            src_p,
            np.array([9000.0, 50000.0, 95000.0]),
        )
    with pytest.raises(ClosedHullExtrapolationError):
        vertical_conservative_fv(
            np.array([1.0, 2.0, 3.0]),
            src_p,
            np.array([10000.0, 50000.0, 96000.0]),
        )


def test_closed_hull_refuses_single_high_terrain_column_below_surface() -> None:
    """In a 3-D hybrid grid, even a single elevated-terrain column below target fails closed."""
    a_pa = np.array([5000.0, 10000.0, 0.0])
    b = np.array([0.0, 0.4, 1.0])
    # Column (0, 1) is high terrain at 80000 Pa; target asks for 85000 Pa.
    ps_2d = np.array([[101325.0, 80000.0]])
    src_p_3d = compute_hybrid_pressure_pa(a_pa, b, ps_2d)
    src_vals = np.ones_like(src_p_3d)

    with pytest.raises(ClosedHullExtrapolationError):
        linear_log_pressure(src_vals, src_p_3d, np.array([50000.0, 85000.0]))


# ---------------------------------------------------------------------------
# NaN Propagation & Structured JSON Logging
# ---------------------------------------------------------------------------


def test_nan_propagation_across_operators() -> None:
    """NaNs propagate strictly to affected levels/layers without corrupting finite intervals."""
    src_p = np.array([10000.0, 30000.0, 60000.0, 90000.0])
    vals = np.array([1.0, np.nan, 3.0, 4.0])
    dst_p = np.array([10000.0, 20000.0, 45000.0, 75000.0])

    # Linear in log-p: 10000 exact hit (1.0), 20000 & 45000 bracket NaN -> NaN, 75000 finite
    res_logp = linear_log_pressure(vals, src_p, dst_p)
    assert res_logp.nan_count == 2
    assert res_logp.values[0] == pytest.approx(1.0)
    assert np.isnan(res_logp.values[1])
    assert np.isnan(res_logp.values[2])
    assert np.isfinite(res_logp.values[3])

    # Nearest vertical: 20000 nearest to 10000 (1.0), 31000 nearest to 30000 (NaN)
    res_nn = nearest_vertical(vals, src_p, np.array([15000.0, 31000.0, 80000.0]))
    assert res_nn.nan_count == 1
    assert res_nn.values[0] == pytest.approx(1.0)
    assert np.isnan(res_nn.values[1])
    assert res_nn.values[2] == pytest.approx(4.0)

    # Conservative FV: layer 1 [30000, 60000] is NaN;
    # target layers [10000, 25000] and [70000, 90000] stay finite.
    src_layer_vals = np.array([1.0, np.nan, 4.0])
    dst_ifaces = np.array([10000.0, 25000.0, 50000.0, 70000.0, 90000.0])
    res_fv = vertical_conservative_fv(src_layer_vals, src_p, dst_ifaces)
    assert res_fv.nan_count == 2
    assert res_fv.values[0] == pytest.approx(1.0)
    assert np.isnan(res_fv.values[1])
    assert np.isnan(res_fv.values[2])
    assert res_fv.values[3] == pytest.approx(4.0)


def test_structured_json_logging_on_success_and_closed_hull_refusal() -> None:
    """Vertical operators emit structured JSON logs on completion and on closed-hull refusal."""
    stream = io.StringIO()
    logger = logging.getLogger("terraroute.study.operators.vertical")
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonLogFormatter())
    prev_level = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        src_p = np.array([20000.0, 50000.0, 90000.0])
        vals = np.array([220.0, 255.0, 285.0])
        linear_log_pressure(vals, src_p, np.array([30000.0, 70000.0]))

        with pytest.raises(ClosedHullExtrapolationError):
            linear_log_pressure(vals, src_p, np.array([10000.0, 70000.0]))
    finally:
        logger.removeHandler(handler)
        logger.setLevel(prev_level)

    records = [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]
    events = [rec.get("event") for rec in records]
    assert "vertical_remap_completed" in events
    assert "vertical_closed_hull_refused" in events


def test_hybrid_sigma_pressure_3d_conservative_fv_and_error_contracts() -> None:
    """3-D hybrid sigma-pressure conservative FV preserves mass per column; bad inputs refuse."""
    a_ifaces = np.array([5000.0, 10000.0, 12000.0, 5000.0, 0.0])
    b_ifaces = np.array([0.0, 0.2, 0.5, 0.8, 1.0])
    ps_2d = np.array([[101325.0, 96000.0], [93000.0, 100000.0]])
    src_if_3d = compute_hybrid_pressure_pa(a_ifaces, b_ifaces, ps_2d)

    # 4 source layers across a 2x2 horizontal grid
    rng = np.random.default_rng(42)
    src_q = rng.uniform(0.001, 0.020, size=(4, 2, 2))
    dst_if = np.array([5000.0, 25000.0, 60000.0, 90000.0])

    res = vertical_conservative_fv(
        src_q,
        src_if_3d,
        dst_if,
        axis=0,
        coord_kind=VerticalCoordinateKind.HYBRID_SIGMA_PRESSURE,
    )
    assert res.values.shape == (3, 2, 2)
    assert res.column_mass_defect_rel is not None
    assert res.column_mass_defect_rel <= 1e-12
    assert res.nan_count == 0

    # Exact hull endpoints are admitted (closed hull, not open hull)
    src_p = np.array([10000.0, 50000.0, 90000.0])
    res_bounds = linear_log_pressure(np.array([1.0, 2.0, 3.0]), src_p, np.array([10000.0, 90000.0]))
    np.testing.assert_allclose(res_bounds.values, np.array([1.0, 3.0]), rtol=1e-14)

    # Interface count mismatch and unsupported method fail closed
    with pytest.raises(VerticalCoordinateError, match="src_interfaces length"):
        vertical_conservative_fv(
            np.array([1.0, 2.0]),
            np.array([100.0, 200.0]),
            np.array([100.0, 200.0]),
        )
    with pytest.raises(VerticalCoordinateError, match="Unsupported vertical remap method"):
        remap_vertical(
            np.array([1.0, 2.0]),
            np.array([100.0, 200.0]),
            np.array([150.0]),
            method="cubic_spline",
        )

