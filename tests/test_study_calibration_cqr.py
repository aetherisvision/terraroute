"""Tests of one-sided CQR on the log error, its correction, its bound and its refusals.

The planted draws have a log error ``y = mu + sigma * z`` with ``z`` standard
normal, a different ``mu`` and ``sigma`` per unit, and a fitted quantile
``mu + sigma * z_70``. That quantile is exact at 70 percent, so the bound has
to come from the correction to reach 90 percent of units.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from terraroute.conformal import grouped_max_radius
from terraroute.study.calibration.cqr import CqrUpperBound, conformity_scores

COVERAGE = 0.9
EPSILON = 1e-8
ROWS_PER_UNIT = 3
CALIBRATION_UNITS = 199
TEST_UNITS = 500
SEEDS = 200
RANK = math.ceil((CALIBRATION_UNITS + 1) * COVERAGE)
# With distinct scores a new unit is covered with probability exactly RANK / (n + 1).
EXPECTED = RANK / (CALIBRATION_UNITS + 1)
SIGMAS = 4
# One seed's coverage is a Beta(RANK, n + 1 - RANK) draw plus the noise of its test units.
BETA_VARIANCE = EXPECTED * (1 - EXPECTED) / (CALIBRATION_UNITS + 2)
SEED_SD = math.sqrt(BETA_VARIANCE + EXPECTED * (1 - EXPECTED) / TEST_UNITS)
BAND = SIGMAS * SEED_SD / math.sqrt(SEEDS)

ERRORS = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
QUANTILES = np.log(np.array([2.0, 2.0, 2.0, 2.0, 2.0, 2.0]))
UNIT_IDS = np.array(["a", "a", "b", "b", "c", "c"])
ARRAYS = {"errors": ERRORS, "quantiles": QUANTILES, "unit_ids": UNIT_IDS}


def _draw(rng: np.random.Generator, units: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = np.repeat(rng.uniform(-6.0, 0.0, units), ROWS_PER_UNIT)
    sigma = np.repeat(rng.uniform(0.2, 2.0, units), ROWS_PER_UNIT)
    errors = np.exp(mu + sigma * rng.normal(size=units * ROWS_PER_UNIT))
    quantiles = mu + sigma * NormalDist().inv_cdf(0.7)
    return errors, quantiles, np.repeat(np.arange(units), ROWS_PER_UNIT)


def _calibrate(**replacements) -> CqrUpperBound:
    return CqrUpperBound.calibrate(**{**ARRAYS, **replacements}, coverage=0.5, epsilon=EPSILON)


def test_units_are_covered_at_the_nominal_level_over_many_seeds():
    covered = []
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        errors, quantiles, unit_ids = _draw(rng, CALIBRATION_UNITS)
        fitted = CqrUpperBound.calibrate(
            errors=errors,
            quantiles=quantiles,
            unit_ids=unit_ids,
            coverage=COVERAGE,
            epsilon=EPSILON,
        )
        errors, quantiles, unit_ids = _draw(rng, TEST_UNITS)
        inside = pd.Series(errors <= fitted.bound(quantiles)).groupby(unit_ids).all()
        covered.append(inside.mean())

    assert np.mean(covered) == pytest.approx(EXPECTED, abs=BAND)


def test_the_uncorrected_quantile_covers_far_fewer_units():
    errors, quantiles, unit_ids = _draw(np.random.default_rng(0), 20_000)
    scores = conformity_scores(
        errors=errors, quantiles=quantiles, unit_ids=unit_ids, epsilon=EPSILON
    )
    inside = pd.Series(scores <= 0.0).groupby(unit_ids).all()

    assert inside.mean() < 0.5


def test_the_correction_is_the_order_statistic_of_unit_maxima_of_log_scores():
    fitted = _calibrate()
    # Unit maxima of log(E + epsilon) - log 2 are log 1, log 2 and log 3. Rank ceil(4 * 0.5).
    assert fitted.correction == pytest.approx(math.log(4.0 + EPSILON) - math.log(2.0))
    assert fitted.correction == grouped_max_radius(
        np.log(ERRORS + EPSILON) - QUANTILES, UNIT_IDS, 0.5
    )


def test_the_bound_is_the_corrected_quantile_back_in_error_units():
    fitted = CqrUpperBound(correction=math.log(3.0), epsilon=0.5)

    assert fitted.bound(np.log(np.array([1.0, 2.0]))) == pytest.approx([2.5, 5.5])


def test_a_quantile_that_over_covers_gets_a_negative_correction():
    fitted = _calibrate(quantiles=np.full(6, math.log(100.0)))

    assert fitted.correction < 0.0
    assert (fitted.bound(np.full(2, math.log(100.0))) < 100.0).all()


def test_an_error_of_zero_scores_at_the_log_of_epsilon():
    scores = conformity_scores(
        errors=np.zeros(2), quantiles=np.zeros(2), unit_ids=np.arange(2), epsilon=EPSILON
    )

    assert scores == pytest.approx([math.log(EPSILON)] * 2)


def test_too_few_units_give_an_infinite_correction_and_bound():
    rng = np.random.default_rng(0)
    errors, quantiles, unit_ids = _draw(rng, 8)

    fitted = CqrUpperBound.calibrate(
        errors=errors, quantiles=quantiles, unit_ids=unit_ids, coverage=COVERAGE, epsilon=EPSILON
    )

    assert fitted.correction == math.inf
    assert (fitted.bound(quantiles) == math.inf).all()


def test_nine_units_give_a_finite_correction_at_ninety_percent():
    errors, quantiles, unit_ids = _draw(np.random.default_rng(0), 9)

    fitted = CqrUpperBound.calibrate(
        errors=errors, quantiles=quantiles, unit_ids=unit_ids, coverage=COVERAGE, epsilon=EPSILON
    )

    assert math.isfinite(fitted.correction)


def test_series_inputs_that_share_one_index_pair_like_arrays():
    index = pd.Index(range(10, 16))
    series = {
        "errors": pd.Series(ERRORS, index=index),
        "quantiles": pd.Series(QUANTILES, index=index),
        "unit_ids": pd.Series(UNIT_IDS, index=index),
    }

    assert _calibrate(**series) == _calibrate()


def test_calibrate_refuses_series_whose_indexes_differ():
    with pytest.raises(ValueError, match="index"):
        _calibrate(errors=pd.Series(ERRORS), quantiles=pd.Series(QUANTILES, index=range(1, 7)))


@pytest.mark.parametrize("value", [-1.0, np.nan, np.inf])
def test_calibrate_refuses_a_negative_or_non_finite_error(value):
    errors = ERRORS.copy()
    errors[2] = value
    with pytest.raises(ValueError, match="errors"):
        _calibrate(errors=errors)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_calibrate_and_bound_refuse_a_non_finite_quantile(value):
    quantiles = QUANTILES.copy()
    quantiles[2] = value
    with pytest.raises(ValueError, match="quantiles"):
        _calibrate(quantiles=quantiles)
    with pytest.raises(ValueError, match="quantiles"):
        _calibrate().bound(quantiles)


@pytest.mark.parametrize(
    "unit_ids",
    [
        pytest.param(np.array(["a", "a", None, "b", "c", "c"], dtype=object), id="none"),
        pytest.param(np.array([0.0, 0.0, np.nan, 1.0, 2.0, 2.0]), id="nan"),
    ],
)
def test_calibrate_refuses_a_missing_unit_id(unit_ids):
    with pytest.raises(ValueError, match="unit_ids"):
        _calibrate(unit_ids=unit_ids)


@pytest.mark.parametrize("name", list(ARRAYS))
def test_calibrate_refuses_arrays_of_unequal_length(name):
    longer = np.concatenate([ARRAYS[name], ARRAYS[name][:1]])
    with pytest.raises(ValueError, match="same length"):
        _calibrate(**{name: longer})


@pytest.mark.parametrize("name", list(ARRAYS))
def test_calibrate_refuses_arrays_that_are_not_one_dimensional(name):
    with pytest.raises(ValueError, match="one-dimensional"):
        _calibrate(**{name: np.ones((3, 2))})


def test_bound_refuses_quantiles_that_are_not_one_dimensional():
    with pytest.raises(ValueError, match="one-dimensional"):
        _calibrate().bound(np.zeros((2, 2)))


@pytest.mark.parametrize("coverage", [0.0, 1.0])
def test_calibrate_refuses_a_coverage_outside_zero_to_one(coverage):
    with pytest.raises(ValueError, match="coverage"):
        CqrUpperBound.calibrate(
            errors=ERRORS,
            quantiles=QUANTILES,
            unit_ids=UNIT_IDS,
            coverage=coverage,
            epsilon=EPSILON,
        )


def test_calibrate_refuses_no_rows():
    empty = np.array([])
    with pytest.raises(ValueError, match="at least one row"):
        _calibrate(errors=empty, quantiles=empty, unit_ids=empty)


@pytest.mark.parametrize("correction", [np.nan, -np.inf])
def test_construction_refuses_a_correction_that_is_nan_or_minus_infinity(correction):
    with pytest.raises(ValueError, match="correction"):
        CqrUpperBound(correction=correction, epsilon=EPSILON)


@pytest.mark.parametrize("epsilon", [0.0, -1.0, np.nan, np.inf])
def test_construction_and_calibration_refuse_an_epsilon_that_is_not_positive(epsilon):
    with pytest.raises(ValueError, match="epsilon"):
        CqrUpperBound(correction=0.0, epsilon=epsilon)
    with pytest.raises(ValueError, match="epsilon"):
        CqrUpperBound.calibrate(
            errors=ERRORS, quantiles=QUANTILES, unit_ids=UNIT_IDS, coverage=0.5, epsilon=epsilon
        )
