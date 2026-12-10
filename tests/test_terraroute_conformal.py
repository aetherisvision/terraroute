"""Tests for the split-conformal quantile shared by every rung's model."""

from __future__ import annotations

import numpy as np
import pytest

from terraroute.conformal import finite_sample_quantile, grouped_max_radius


def _scores_equal_to_their_rank(n: int) -> np.ndarray:
    return np.random.default_rng(n).permutation(np.arange(1, n + 1, dtype=float))


def test_finite_sample_quantile_rejects_empty_scores():
    with pytest.raises(ValueError, match="at least one score"):
        finite_sample_quantile(np.array([]), 0.9)


@pytest.mark.parametrize("coverage", [0.0, 1.0, -0.5])
def test_finite_sample_quantile_rejects_coverage_outside_the_open_interval(coverage):
    with pytest.raises(ValueError, match="strictly between zero and one"):
        finite_sample_quantile(np.arange(1.0, 11.0), coverage)


def test_finite_sample_quantile_rejects_nan_scores():
    with pytest.raises(ValueError, match="must not contain NaN"):
        finite_sample_quantile(np.array([1.0, np.nan, 3.0]), 0.9)


def test_finite_sample_quantile_is_at_least_the_naive_quantile():
    scores = np.arange(1, 101, dtype=float)
    naive = float(np.quantile(scores, 0.9))
    corrected = finite_sample_quantile(scores, 0.9)
    assert corrected >= naive


@pytest.mark.parametrize(
    ("n", "coverage", "rank"),
    [(500, 0.9, 451), (100, 0.9, 91), (20, 0.95, 20), (19, 0.95, 19), (9, 0.9, 9)],
)
def test_finite_sample_quantile_returns_the_kth_order_statistic(n, coverage, rank):
    assert finite_sample_quantile(_scores_equal_to_their_rank(n), coverage) == float(rank)


@pytest.mark.parametrize(("n", "coverage"), [(18, 0.95), (8, 0.9), (3, 0.99)])
def test_finite_sample_quantile_is_unbounded_when_the_rank_exceeds_the_sample(n, coverage):
    assert finite_sample_quantile(_scores_equal_to_their_rank(n), coverage) == np.inf


def test_grouped_max_radius_is_unbounded_with_too_few_groups():
    residuals = np.arange(16, dtype=float)
    groups = np.repeat(np.arange(8), 2)
    assert grouped_max_radius(residuals, groups, 0.9) == np.inf
