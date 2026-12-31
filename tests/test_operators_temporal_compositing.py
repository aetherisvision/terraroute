"""TDD, unit, BDD, and integration tests for 4D temporal resampling and GEO+LEO compositing.

Covers:
* ``terraroute.study.operators.temporal`` — ``nearest_time``, ``linear_time``,
  ``cubic_hermite`` (PCHIP), ``akima``, ``window_mean``, and ``window_sum`` over
  1-D shared timestamps and per-pixel satellite scan-time arrays, with strict
  fail-closed ``TemporalGapExceededError`` and monotonicity guards.
* ``terraroute.study.operators.compositing`` — ``min_zenith``, ``latest``, and
  ``windowed_min_zenith`` multi-sensor GEO+LEO compositing coupled with the CTH
  parallax uncertainty budget ``compute_parallax_uncertainty_km``.
"""

from __future__ import annotations

import numpy as np
import pytest

from terraroute.study.operators.compositing import (
    DEFAULT_MAX_ZENITH_DEG,
    CompositeResult,
    composite_multi_sensor,
    compute_parallax_uncertainty_km,
)
from terraroute.study.operators.temporal import (
    TemporalGapExceededError,
    TemporalRemapResult,
    resample_temporal,
)

# ---------------------------------------------------------------------------
# 1. Temporal Resampling: Accuracy & Conservation
# ---------------------------------------------------------------------------


def test_nearest_time_shared_timestamps_and_exact_hit_gap() -> None:
    """nearest_time selects closest source sample and reports zero gap on exact hits."""
    src_t = np.array([0.0, 300.0, 600.0, 900.0])
    vals = np.array([10.0, 20.0, 30.0, 40.0])

    # Exact hits -> zero bracket gap
    exact = resample_temporal(vals, src_t, np.array([0.0, 600.0, 900.0]), method="nearest_time")
    assert isinstance(exact, TemporalRemapResult)
    assert exact.method == "nearest_time"
    np.testing.assert_allclose(exact.values, [10.0, 30.0, 40.0])
    assert exact.max_bracket_gap_secs == 0.0
    assert exact.nan_count == 0

    # Interior targets -> nearest neighbor with 300 s bracket gap
    interior = resample_temporal(
        vals,
        src_t,
        np.array([100.0, 460.0, 800.0]),
        method="nearest_time",
        max_gap_secs=300.0,
    )
    np.testing.assert_allclose(interior.values, [10.0, 30.0, 40.0])
    assert interior.max_bracket_gap_secs == pytest.approx(300.0)
    assert interior.nan_count == 0


def test_linear_time_exact_affine_recovery_4d() -> None:
    """linear_time recovers an affine temporal signal to machine precision on 4D arrays."""
    src_t = np.array([1000.0, 1180.0, 1600.0, 2200.0])
    tgt_t = np.array([1050.0, 1300.0, 1900.0, 2200.0])

    # 4D shape: (T=4, Z=2, H=3, W=2)
    slopes = np.arange(1, 13, dtype=np.float64).reshape(2, 3, 2) * 0.01
    intercepts = np.arange(10, 22, dtype=np.float64).reshape(2, 3, 2)
    vals = intercepts[None, ...] + slopes[None, ...] * (src_t[:, None, None, None] - 1000.0)
    expected = intercepts[None, ...] + slopes[None, ...] * (tgt_t[:, None, None, None] - 1000.0)

    result = resample_temporal(vals, src_t, tgt_t, method="linear_time", max_gap_secs=600.0)
    assert result.method == "linear_time"
    assert result.values.shape == (4, 2, 3, 2)
    np.testing.assert_allclose(result.values, expected, rtol=1e-12, atol=1e-12)
    assert result.max_bracket_gap_secs == pytest.approx(600.0)
    assert result.nan_count == 0


def test_cubic_hermite_pchip_monotone_no_overshoot() -> None:
    """cubic_hermite (PCHIP) recovers smooth curves and never overshoots a monotone step."""
    src_t = np.array([0.0, 60.0, 120.0, 180.0, 240.0, 300.0])
    # Sharp step from 0 to 1 (unconstrained cubic splines overshoot [0, 1])
    step_vals = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    tgt_t = np.linspace(0.0, 300.0, 61)

    res = resample_temporal(step_vals, src_t, tgt_t, method="cubic_hermite", max_gap_secs=60.0)
    assert res.method == "cubic_hermite"
    assert np.all(res.values >= 0.0 - 1e-12)
    assert np.all(res.values <= 1.0 + 1e-12)
    assert np.all(np.diff(res.values) >= -1e-12)
    assert res.nan_count == 0

    # Exact recovery of linear polynomial
    lin_vals = 2.5 * src_t - 10.0
    lin_res = resample_temporal(lin_vals, src_t, tgt_t, method="cubic_hermite")
    np.testing.assert_allclose(lin_res.values, 2.5 * tgt_t - 10.0, rtol=1e-12, atol=1e-12)


def test_akima_smooth_polynomial_recovery() -> None:
    """akima recovers quadratic polynomials on uniform clocks and linear on non-uniform clocks."""
    # Uniform timestamps: Akima is exact for quadratic polynomials
    src_t = np.array([0.0, 200.0, 400.0, 600.0, 800.0])
    tgt_t = np.array([50.0, 250.0, 450.0, 700.0])

    a = np.array([1e-5, -2e-5])
    b = np.array([0.02, 0.05])
    c = np.array([280.0, 290.0])
    vals = a[None, :] * src_t[:, None] ** 2 + b[None, :] * src_t[:, None] + c[None, :]
    expected = a[None, :] * tgt_t[:, None] ** 2 + b[None, :] * tgt_t[:, None] + c[None, :]

    res = resample_temporal(vals, src_t, tgt_t, method="akima", max_gap_secs=200.0)
    assert res.method == "akima"
    assert res.values.shape == (4, 2)
    np.testing.assert_allclose(res.values, expected, rtol=1e-12, atol=1e-12)
    assert res.max_bracket_gap_secs == pytest.approx(200.0)
    assert res.nan_count == 0

    # Non-uniform timestamps: exact linear recovery
    nonunif_t = np.array([0.0, 100.0, 250.0, 400.0, 600.0, 800.0])
    lin_vals = b[None, :] * nonunif_t[:, None] + c[None, :]
    lin_expected = b[None, :] * tgt_t[:, None] + c[None, :]
    lin_res = resample_temporal(lin_vals, nonunif_t, tgt_t, method="akima", max_gap_secs=200.0)
    np.testing.assert_allclose(lin_res.values, lin_expected, rtol=1e-12, atol=1e-12)


def test_window_mean_and_window_sum_extensive_conservation() -> None:
    """window_sum conserves exact extensive totals across contiguous windows; window_mean avg."""
    # 12 ten-minute precipitation accumulation steps (t = 0, 600, ..., 6600 s)
    src_t = np.arange(12, dtype=np.float64) * 600.0
    precip_mm = np.array(
        [
            [1.0, 0.5],
            [2.0, 1.5],
            [0.5, 2.0],
            [3.0, 0.0],
            [1.5, 1.0],
            [0.0, 2.5],
            [4.0, 1.0],
            [2.5, 0.5],
            [1.0, 3.0],
            [0.5, 1.5],
            [2.0, 0.0],
            [1.0, 1.0],
        ]
    )

    # Two contiguous 1-hour windows: [0, 3600) and [3600, 6600]
    bounds = np.array([[0.0, 3600.0], [3600.0, 6600.0]])
    tgt_t = np.array([1800.0, 5100.0])

    sum_res = resample_temporal(
        precip_mm,
        src_t,
        tgt_t,
        method="window_sum",
        window_bounds_secs=bounds,
        max_gap_secs=600.0,
    )
    assert sum_res.method == "window_sum"
    assert sum_res.values.shape == (2, 2)
    # Exact extensive integral conservation across the partition
    np.testing.assert_allclose(sum_res.values.sum(axis=0), precip_mm.sum(axis=0), rtol=1e-12)
    np.testing.assert_allclose(sum_res.values[0], precip_mm[:6].sum(axis=0), rtol=1e-12)
    np.testing.assert_allclose(sum_res.values[1], precip_mm[6:].sum(axis=0), rtol=1e-12)

    mean_res = resample_temporal(
        precip_mm,
        src_t,
        tgt_t,
        method="window_mean",
        window_bounds_secs=bounds,
        max_gap_secs=600.0,
    )
    assert mean_res.method == "window_mean"
    np.testing.assert_allclose(mean_res.values[0], precip_mm[:6].mean(axis=0), rtol=1e-12)
    np.testing.assert_allclose(mean_res.values[1], precip_mm[6:].mean(axis=0), rtol=1e-12)


def test_per_pixel_satellite_scan_time_interpolation() -> None:
    """Per-pixel satellite scan-time arrays align staggered scanlines onto a synoptic time."""
    # 4 frames, 2x3 pixel grid where each row/col has a distinct scanline offset (0..250 s)
    base_times = np.array([0.0, 600.0, 1200.0, 1800.0])
    pixel_offsets = np.array([[0.0, 40.0, 80.0], [150.0, 200.0, 250.0]])
    src_times = base_times[:, None, None] + pixel_offsets[None, :, :]

    # True physical field is linear in time: T(t, r, c) = 280 + 0.01 * t + 2*r + c
    rr, cc = np.meshgrid(np.arange(2), np.arange(3), indexing="ij")
    vals = 280.0 + 0.01 * src_times + 2.0 * rr[None, :, :] + cc[None, :, :]

    # Target synoptic times inside every pixel's time hull [250, 1800]
    tgt_times = np.array([600.0, 1200.0, 1500.0])
    expected = 280.0 + 0.01 * tgt_times[:, None, None] + 2.0 * rr[None, :, :] + cc[None, :, :]

    for method in ("linear_time", "cubic_hermite", "akima"):
        res = resample_temporal(
            vals,
            src_times,
            tgt_times,
            method=method,
            max_gap_secs=600.0,
        )
        assert res.values.shape == (3, 2, 3)
        np.testing.assert_allclose(res.values, expected, rtol=1e-11, atol=1e-11)
        assert res.max_bracket_gap_secs == pytest.approx(600.0)
        assert res.nan_count == 0


# ---------------------------------------------------------------------------
# 2. Temporal Resampling: Fail-Closed Guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "method",
    ["nearest_time", "linear_time", "cubic_hermite", "akima"],
)
def test_fail_closed_gap_exceeded_raises(method: str) -> None:
    """Bracketing interval exceeding max_gap_secs must raise TemporalGapExceededError."""
    # Gap between t=300 and t=1500 is 1200 s > max_gap_secs=600 s
    src_t = np.array([0.0, 300.0, 1500.0, 1800.0])
    vals = np.array([1.0, 2.0, 3.0, 4.0])

    with pytest.raises(TemporalGapExceededError, match="max_gap_secs"):
        resample_temporal(vals, src_t, np.array([900.0]), method=method, max_gap_secs=600.0)


@pytest.mark.parametrize(
    "method",
    ["nearest_time", "linear_time", "cubic_hermite", "akima"],
)
def test_fail_closed_out_of_hull_refuses_extrapolation(method: str) -> None:
    """Target timestamps outside [t_min, t_max] must raise TemporalGapExceededError."""
    src_t = np.array([100.0, 200.0, 300.0, 400.0])
    vals = np.array([1.0, 2.0, 3.0, 4.0])

    with pytest.raises(TemporalGapExceededError, match="outside"):
        resample_temporal(vals, src_t, np.array([50.0]), method=method)

    with pytest.raises(TemporalGapExceededError, match="outside"):
        resample_temporal(vals, src_t, np.array([450.0]), method=method)


def test_fail_closed_per_pixel_out_of_hull_and_gap() -> None:
    """Per-pixel satellite clocks fail closed if ANY pixel's hull or max_gap is violated."""
    src_times = np.array(
        [
            [0.0, 100.0],
            [300.0, 400.0],
            [600.0, 1500.0],
        ]
    )
    vals = np.ones_like(src_times)

    # Pixel 1 starts at 100 s -> target 50 s is outside pixel 1's hull
    with pytest.raises(TemporalGapExceededError, match="outside"):
        resample_temporal(vals, src_times, np.array([50.0]), method="linear_time")

    # Pixel 1 has a 1100 s gap between 400 and 1500 -> target 500 s violates max_gap_secs=600
    with pytest.raises(TemporalGapExceededError, match="max_gap_secs"):
        resample_temporal(
            vals, src_times, np.array([500.0]), method="linear_time", max_gap_secs=600.0
        )


def test_fail_closed_non_monotonic_and_non_finite_timestamps() -> None:
    """Duplicate, decreasing, or NaN source timestamps must be refused with ValueError."""
    vals = np.array([1.0, 2.0, 3.0])

    with pytest.raises(ValueError, match="strictly increasing"):
        resample_temporal(vals, np.array([0.0, 100.0, 100.0]), np.array([50.0]))

    with pytest.raises(ValueError, match="strictly increasing"):
        resample_temporal(vals, np.array([0.0, 200.0, 150.0]), np.array([50.0]))

    with pytest.raises(ValueError, match="finite"):
        resample_temporal(vals, np.array([0.0, np.nan, 200.0]), np.array([50.0]))


def test_temporal_all_nan_pixel_propagates_cleanly() -> None:
    """An all-NaN spatial pixel propagates NaN without crashing and reports exact nan_count."""
    src_t = np.array([0.0, 300.0, 600.0])
    vals = np.array(
        [
            [10.0, np.nan],
            [20.0, np.nan],
            [30.0, np.nan],
        ]
    )
    res = resample_temporal(vals, src_t, np.array([150.0, 450.0]), method="linear_time")
    np.testing.assert_allclose(res.values[:, 0], [15.0, 25.0])
    assert np.all(np.isnan(res.values[:, 1]))
    assert res.nan_count == 2


# ---------------------------------------------------------------------------
# 3. Multi-Sensor GEO+LEO Compositing & CTH Parallax Uncertainty
# ---------------------------------------------------------------------------


def test_parallax_uncertainty_scales_with_tan_vza_and_limb_masks() -> None:
    """compute_parallax_uncertainty_km obeys Delta_s = Delta_h * tan(theta_v) with limb cap."""
    cth_km = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
    cth_unc_km = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    vza_deg = np.array([0.0, 30.0, 45.0, 60.0, 80.0])

    unc = compute_parallax_uncertainty_km(
        cth_km,
        cth_unc_km,
        vza_deg,
        max_zenith_deg=DEFAULT_MAX_ZENITH_DEG,
    )
    assert unc[0] == pytest.approx(0.0, abs=1e-12)
    assert unc[1] == pytest.approx(np.tan(np.deg2rad(30.0)), rel=1e-12)
    assert unc[2] == pytest.approx(1.0, rel=1e-12)
    assert unc[3] == pytest.approx(np.sqrt(3.0), rel=1e-12)
    # 80 deg > 75 deg default limb cap -> masked as NaN
    assert np.isnan(unc[4])


def test_parallax_uncertainty_invalid_inputs_refused() -> None:
    """Negative CTH/uncertainty/VZA or invalid limb cap must raise ValueError."""
    with pytest.raises(ValueError, match="cth_km"):
        compute_parallax_uncertainty_km(-1.0, 0.5, 30.0)
    with pytest.raises(ValueError, match="cth_uncertainty_km"):
        compute_parallax_uncertainty_km(10.0, -0.5, 30.0)
    with pytest.raises(ValueError, match="viewing_zenith_deg"):
        compute_parallax_uncertainty_km(10.0, 0.5, -5.0)
    with pytest.raises(ValueError, match="max_zenith_deg"):
        compute_parallax_uncertainty_km(10.0, 0.5, 30.0, max_zenith_deg=90.0)


def test_compositing_min_zenith_vs_latest_vs_windowed_min_zenith() -> None:
    """min_zenith, latest, and windowed_min_zenith select distinct members per physical rule."""
    # 3 members: 0=GOES-East, 1=GOES-West, 2=VIIRS-LEO over 3 pixels
    values = np.array(
        [
            [250.0, 260.0, 270.0],  # member 0 (t=1000)
            [251.0, 261.0, 271.0],  # member 1 (t=1100)
            [252.0, 262.0, 272.0],  # member 2 (t=1500, LEO nadir at pixel 1 only)
        ]
    )
    zenith_deg = np.array(
        [
            [25.0, 55.0, 65.0],  # member 0 best at pixel 0
            [60.0, 50.0, 30.0],  # member 1 best at pixel 2
            [40.0, 10.0, 70.0],  # member 2 best at pixel 1
        ]
    )
    obs_times = np.array([1000.0, 1100.0, 1500.0])

    # min_zenith: selects [0, 2, 1]
    res_mz = composite_multi_sensor(
        values,
        zenith_deg,
        obs_times,
        method="min_zenith",
        cth_km=12.0,
        cth_uncertainty_km=1.0,
    )
    assert isinstance(res_mz, CompositeResult)
    np.testing.assert_array_equal(res_mz.selected_member_index, [0, 2, 1])
    np.testing.assert_allclose(res_mz.values, [250.0, 262.0, 271.0])
    np.testing.assert_allclose(res_mz.selected_zenith_deg, [25.0, 10.0, 30.0])
    np.testing.assert_allclose(
        res_mz.parallax_uncertainty_km,
        np.tan(np.deg2rad([25.0, 10.0, 30.0])),
        rtol=1e-12,
    )
    assert res_mz.valid_fraction == pytest.approx(1.0)

    # latest: selects member 2 (t=1500) everywhere
    res_latest = composite_multi_sensor(
        values,
        zenith_deg,
        obs_times,
        method="latest",
        cth_km=12.0,
        cth_uncertainty_km=1.0,
    )
    np.testing.assert_array_equal(res_latest.selected_member_index, [2, 2, 2])
    np.testing.assert_allclose(res_latest.values, [252.0, 262.0, 272.0])

    # windowed_min_zenith around t=1050 with window_secs=100 -> excludes member 2 (t=1500)
    res_wmz = composite_multi_sensor(
        values,
        zenith_deg,
        obs_times,
        method="windowed_min_zenith",
        target_time_secs=1050.0,
        window_secs=100.0,
        cth_km=12.0,
        cth_uncertainty_km=1.0,
    )
    # Between member 0 and 1: pixel 0 -> 0 (25 deg), pixel 1 -> 1 (50 deg), pixel 2 -> 1 (30 deg)
    np.testing.assert_array_equal(res_wmz.selected_member_index, [0, 1, 1])
    np.testing.assert_allclose(res_wmz.values, [250.0, 261.0, 271.0])
    np.testing.assert_allclose(res_wmz.selected_zenith_deg, [25.0, 50.0, 30.0])


def test_compositing_all_nan_and_limb_fallback() -> None:
    """When all members are NaN or exceed max_zenith_deg, fallback is NaN and index -1."""
    values = np.array(
        [
            [np.nan, 250.0],
            [np.nan, 255.0],
        ]
    )
    zenith_deg = np.array(
        [
            [20.0, 82.0],  # pixel 1 exceeds 75 deg limb cap
            [30.0, 85.0],  # pixel 1 exceeds 75 deg limb cap
        ]
    )
    obs_times = np.array([1000.0, 1060.0])

    res = composite_multi_sensor(
        values,
        zenith_deg,
        obs_times,
        method="min_zenith",
        cth_km=10.0,
        cth_uncertainty_km=1.0,
        max_zenith_deg=75.0,
    )
    assert np.all(np.isnan(res.values))
    np.testing.assert_array_equal(res.selected_member_index, [-1, -1])
    assert np.all(np.isnan(res.selected_zenith_deg))
    assert np.all(np.isnan(res.parallax_uncertainty_km))
    assert res.valid_fraction == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 4. BDD / Integration: 4D Temporal Resample -> Multi-Sensor GEO+LEO Composite
# ---------------------------------------------------------------------------


def test_bdd_geo_leo_4d_resample_then_composite_reduces_parallax_budget() -> None:
    """Given staggered GEO scanlines and a LEO nadir overpass, resampling + compositing
    reduces parallax uncertainty in the LEO track while preserving synoptic time alignment."""
    # Given: GOES-East (55 deg) and GOES-West (45 deg) with staggered per-pixel scanline clocks
    synoptic_t = np.array([600.0])
    base_t = np.array([0.0, 600.0, 1200.0])
    east_times = base_t[:, None, None] + np.array([[[0.0, 30.0], [60.0, 90.0]]])
    west_times = base_t[:, None, None] + np.array([[[15.0, 45.0], [75.0, 105.0]]])

    east_bt = 240.0 + 0.005 * east_times
    west_bt = 240.0 + 0.005 * west_times

    # When: Resample both GEO sensors onto common synoptic time t=600 s
    east_sync = resample_temporal(
        east_bt, east_times, synoptic_t, method="linear_time", max_gap_secs=600.0
    )
    west_sync = resample_temporal(
        west_bt, west_times, synoptic_t, method="linear_time", max_gap_secs=600.0
    )

    # Combine with a LEO nadir swath valid only on the right column (t=620 s, VZA=8 deg)
    leo_bt = np.array([[np.nan, 243.1], [np.nan, 243.1]])
    leo_vza = np.array([[np.nan, 8.0], [np.nan, 8.0]])
    leo_times = np.full((2, 2), 620.0)

    stacked_vals = np.stack([east_sync.values[0], west_sync.values[0], leo_bt], axis=0)
    stacked_vza = np.stack(
        [np.full((2, 2), 55.0), np.full((2, 2), 45.0), leo_vza],
        axis=0,
    )
    stacked_times = np.stack(
        [np.full((2, 2), 600.0), np.full((2, 2), 600.0), leo_times],
        axis=0,
    )

    composite = composite_multi_sensor(
        stacked_vals,
        stacked_vza,
        stacked_times,
        method="windowed_min_zenith",
        target_time_secs=600.0,
        window_secs=60.0,
        cth_km=12.0,
        cth_uncertainty_km=1.5,
    )

    # Then: Left col picks GOES-West (45 deg), right col picks LEO (8 deg) with lower parallax unc
    np.testing.assert_array_equal(composite.selected_member_index[:, 0], [1, 1])
    np.testing.assert_array_equal(composite.selected_member_index[:, 1], [2, 2])
    assert composite.valid_fraction == pytest.approx(1.0)
    assert np.all(composite.parallax_uncertainty_km[:, 1] < composite.parallax_uncertainty_km[:, 0])


def test_window_secs_centered_and_gap_refusal() -> None:
    """Centered window_secs aggregates properly and refuses empty or sparse-gap windows."""
    src_t = np.array([0.0, 300.0, 600.0, 1800.0, 2100.0])
    vals = np.array([2.0, 4.0, 6.0, 8.0, 10.0])

    # Centered window around t=300 with width=600 -> [0, 600] contains [2, 4, 6]
    res = resample_temporal(
        vals, src_t, np.array([300.0]), method="window_mean", window_secs=600.0, max_gap_secs=300.0
    )
    np.testing.assert_allclose(res.values, [4.0], rtol=1e-12)

    # Window [900, 1500] has zero source timestamps -> fail closed
    with pytest.raises(TemporalGapExceededError, match="zero source timestamps"):
        resample_temporal(vals, src_t, np.array([1200.0]), method="window_sum", window_secs=600.0)

    # Window [0, 2100] has internal gap 1200 s > max_gap_secs=600 s -> fail closed
    with pytest.raises(TemporalGapExceededError, match="max_gap_secs"):
        resample_temporal(
            vals,
            src_t,
            np.array([1050.0]),
            method="window_sum",
            window_secs=2100.0,
            max_gap_secs=600.0,
        )


def test_compositing_per_member_cth_and_window_miss_fallback() -> None:
    """Per-member CTH/uncertainty arrays are gathered for selected member; window miss -> NaN."""
    values = np.array([[260.0, 265.0], [262.0, 268.0]])
    vza = np.array([[45.0, 45.0], [30.0, 60.0]])
    obs_times = np.array([[1000.0, 1000.0], [1020.0, 2000.0]])
    cth_km = np.array([[10.0, 10.0], [14.0, 14.0]])
    cth_unc_km = np.array([[1.0, 1.0], [2.0, 2.0]])

    # Target t=1010, window=50 -> pixel 0 picks member 1 (VZA=30, unc=2*tan(30));
    # pixel 1 only has member 0 (member 1 is outside window) -> VZA=45, unc=1*tan(45)
    res = composite_multi_sensor(
        values,
        vza,
        obs_times,
        method="windowed_min_zenith",
        target_time_secs=1010.0,
        window_secs=50.0,
        cth_km=cth_km,
        cth_uncertainty_km=cth_unc_km,
    )
    np.testing.assert_array_equal(res.selected_member_index, [1, 0])
    np.testing.assert_allclose(
        res.parallax_uncertainty_km,
        [2.0 * np.tan(np.deg2rad(30.0)), 1.0 * np.tan(np.deg2rad(45.0))],
        rtol=1e-12,
    )

    # Target t=5000, window=50 -> no member in window -> all NaN fallback
    miss = composite_multi_sensor(
        values,
        vza,
        obs_times,
        method="windowed_min_zenith",
        target_time_secs=5000.0,
        window_secs=50.0,
        cth_km=cth_km,
        cth_uncertainty_km=cth_unc_km,
    )
    assert np.all(np.isnan(miss.values))
    np.testing.assert_array_equal(miss.selected_member_index, [-1, -1])
    assert miss.valid_fraction == pytest.approx(0.0)
