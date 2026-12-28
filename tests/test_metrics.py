"""Metrics: conservation identity, basics."""

from __future__ import annotations

import numpy as np
import pytest

from terraroute.data.grid_ops import block_average
from terraroute.eval.metrics import (
    bias,
    block_aggregate,
    conservation_defect_rel,
    mae,
    nrmse,
    rmse,
    scale_src,
    source_scale,
    vector_curl,
    vector_curl_rmse,
    vector_divergence,
    vector_divergence_rmse,
    vector_nrmse,
    vector_rmse,
    vector_source_scale,
)


def test_conservation_defect_of_box_average_is_zero():
    rng = np.random.default_rng(2)
    fine = rng.standard_normal((64, 64)) * 5 + 2
    coarse = block_average(fine, 4)
    assert conservation_defect_rel(fine, coarse, 4) <= 1e-14


def test_basic_metrics_against_numpy():
    rng = np.random.default_rng(3)
    pred = rng.standard_normal((16, 16))
    truth = rng.standard_normal((16, 16))
    d = pred - truth
    np.testing.assert_allclose(rmse(pred, truth), np.sqrt((d**2).mean()))
    np.testing.assert_allclose(mae(pred, truth), np.abs(d).mean())
    np.testing.assert_allclose(bias(pred, truth), d.mean())


def test_metrics_respect_mask():
    rng = np.random.default_rng(4)
    pred = rng.standard_normal((16, 16))
    truth = pred.copy()
    truth[0, 0] = 1e6  # huge error in a masked cell
    mask = np.ones((16, 16), dtype=bool)
    mask[0, 0] = False
    assert rmse(pred, truth, mask) == 0.0
    assert mae(pred, truth, mask) == 0.0


# --- block_aggregate: weights=/mask= paths (direct tests; these were only
# exercised indirectly through tests/test_mass_fix.py, deleted in the
# 2026-09-03 repository-completion pass -- docs/ROADMAP.md/VERIFICATION_MAP.md
# §14 accounting) ---


def test_block_aggregate_fully_masked_footprint_yields_zero_weight():
    fine = np.arange(16, dtype=np.float64).reshape(4, 4)
    mask = np.ones((4, 4), dtype=bool)
    # Footprint (0, 0) at factor=2 covers rows/cols 0-1 -- mask it out entirely.
    mask[0:2, 0:2] = False

    agg, wsum = block_aggregate(fine, 2, mask=mask)

    assert wsum[0, 0] == 0.0
    assert agg[0, 0] == 0.0
    # The other three footprints are untouched and keep a positive weight.
    assert wsum[0, 1] > 0.0
    assert wsum[1, 0] > 0.0
    assert wsum[1, 1] > 0.0


def test_block_aggregate_cos_latitude_weights_change_the_aggregate():
    # A 2x2 footprint with a constant value per row: unweighted mean is the
    # simple average of the two row values. cos-latitude weighting pulls the
    # result toward the row nearer the equator (larger cos(lat), more weight).
    fine = np.array(
        [
            [10.0, 10.0],
            [20.0, 20.0],
        ]
    )
    lat = np.array([0.0, 60.0])  # degrees: row 0 near-equator, row 1 mid-latitude
    row_weight = np.cos(np.radians(lat))
    weights = np.tile(row_weight[:, None], (1, 2))

    unweighted_agg, _ = block_aggregate(fine, 2)
    weighted_agg, weighted_wsum = block_aggregate(fine, 2, weights=weights)

    expected = (row_weight[0] * 10.0 + row_weight[1] * 20.0) / (row_weight[0] + row_weight[1])
    np.testing.assert_allclose(weighted_agg[0, 0], expected)
    np.testing.assert_allclose(weighted_wsum[0, 0], 2 * (row_weight[0] + row_weight[1]))
    # cos(60deg) < cos(0deg), so the weighted mean sits closer to the
    # equatorial row's value (10.0) than the plain 15.0 average.
    assert weighted_agg[0, 0] < unweighted_agg[0, 0]


def test_block_aggregate_rejects_mismatched_weights_and_mask_shapes():
    fine = np.zeros((4, 4))

    with pytest.raises(ValueError, match="weights shape"):
        block_aggregate(fine, 2, weights=np.zeros((3, 3)))

    with pytest.raises(ValueError, match="mask shape"):
        block_aggregate(fine, 2, mask=np.ones((3, 3), dtype=bool))


def test_source_scale_is_offset_invariant_scale_proportional_and_reference_free():
    rng = np.random.default_rng(10)
    src = rng.normal(loc=15.0, scale=4.0, size=(12, 12))
    assert scale_src is source_scale

    # Additive offset (Celsius vs Kelvin) does not change source_scale of a varying field.
    s_c = source_scale(src)
    s_k = source_scale(src + 273.15)
    assert s_k == pytest.approx(s_c, rel=1e-12)

    # Multiplicative unit change scales source_scale proportionally, keeping nrmse invariant.
    pred = src + rng.normal(scale=0.5, size=src.shape)
    truth = src + rng.normal(scale=0.3, size=src.shape)
    factor = 3.6
    assert source_scale(src * factor) == pytest.approx(s_c * factor, rel=1e-12)
    assert nrmse(pred * factor, truth * factor, source_scale(src * factor)) == pytest.approx(
        nrmse(pred, truth, s_c), rel=1e-12
    )

    # Constant nonzero field falls back to RMS; all-zero field falls back to 1.0.
    assert source_scale(np.full((4, 4), 7.5)) == pytest.approx(7.5)
    assert source_scale(np.zeros((4, 4))) == 1.0
    assert source_scale(np.full((4, 4), np.nan)) == 1.0


@pytest.mark.parametrize("bad_scale", [0.0, -2.0, float("nan"), float("inf")])
def test_nrmse_and_vector_nrmse_reject_non_positive_or_non_finite_scale(bad_scale):
    a = np.ones((4, 4))
    with pytest.raises(ValueError, match="scale_src"):
        nrmse(a, a, bad_scale)
    with pytest.raises(ValueError, match="scale_src"):
        vector_nrmse(a, a, a, a, bad_scale)


def test_vector_curl_and_divergence_match_exact_analytic_identities():
    dx, dy = 1000.0, 2000.0
    ny, nx = 8, 10
    y = np.arange(ny, dtype=np.float64)[:, None] * dy
    x = np.arange(nx, dtype=np.float64)[None, :] * dx

    # Solid-body rotation: u = -omega * y, v = omega * x -> curl = 2*omega, div = 0.
    omega = 1.5e-4
    u_rot = np.broadcast_to(-omega * y, (ny, nx))
    v_rot = np.broadcast_to(omega * x, (ny, nx))
    np.testing.assert_allclose(vector_curl(u_rot, v_rot, dx, dy), 2.0 * omega, rtol=1e-12)
    np.testing.assert_allclose(vector_divergence(u_rot, v_rot, dx, dy), 0.0, atol=1e-16)

    # Pure radial expansion: u = a * x, v = a * y -> div = 2*a, curl = 0.
    alpha = 2.0e-4
    u_div = np.broadcast_to(alpha * x, (ny, nx))
    v_div = np.broadcast_to(alpha * y, (ny, nx))
    np.testing.assert_allclose(vector_divergence(u_div, v_div, dx, dy), 2.0 * alpha, rtol=1e-12)
    np.testing.assert_allclose(vector_curl(u_div, v_div, dx, dy), 0.0, atol=1e-16)

    # Also accepts 2-D metric spacing arrays and scores exact zero RMSE on identical fields.
    dx_2d = np.full((ny, nx), dx)
    dy_2d = np.full((ny, nx), dy)
    assert vector_curl_rmse(u_rot, v_rot, u_rot, v_rot, dx_2d, dy_2d) == 0.0
    assert vector_divergence_rmse(u_div, v_div, u_div, v_div, dx_2d, dy_2d) == 0.0
    assert vector_curl_rmse(u_rot, v_rot, u_div, v_div, dx_2d, dy_2d) == pytest.approx(
        2.0 * omega, rel=1e-12
    )
    assert vector_divergence_rmse(u_div, v_div, u_rot, v_rot, dx_2d, dy_2d) == pytest.approx(
        2.0 * alpha, rel=1e-12
    )


def test_vector_rmse_and_vector_source_scale_are_dimensionless_under_unit_scaling():
    rng = np.random.default_rng(21)
    u_src = rng.normal(loc=5.0, scale=2.0, size=(8, 8))
    v_src = rng.normal(loc=-3.0, scale=1.5, size=(8, 8))
    u_pred = u_src + 0.3
    v_pred = v_src - 0.4
    assert vector_rmse(u_pred, v_pred, u_src, v_src) == pytest.approx(0.5, rel=1e-12)

    s_ms = vector_source_scale(u_src, v_src)
    knots = 1.943844
    s_kt = vector_source_scale(u_src * knots, v_src * knots)
    assert s_kt == pytest.approx(s_ms * knots, rel=1e-12)
    assert vector_nrmse(
        u_pred * knots, v_pred * knots, u_src * knots, v_src * knots, s_kt
    ) == pytest.approx(vector_nrmse(u_pred, v_pred, u_src, v_src, s_ms), rel=1e-12)
