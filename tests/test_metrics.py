"""Metrics: conservation identity, basics."""

from __future__ import annotations

import numpy as np
import pytest

from terraroute.data.grid_ops import block_average
from terraroute.eval.metrics import bias, block_aggregate, conservation_defect_rel, mae, rmse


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
