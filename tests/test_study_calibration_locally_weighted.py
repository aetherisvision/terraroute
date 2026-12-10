"""The locally weighted conformal score: its multiplier, its radius, and what it refuses."""

from __future__ import annotations

import inspect
import math

import numpy as np
import pandas as pd
import pytest

from terraroute.conformal import grouped_max_radius
from terraroute.evaluation import event_interval_coverage
from terraroute.study.calibration import locally_weighted

LocallyWeightedQuantile = locally_weighted.LocallyWeightedQuantile

COVERAGE = 0.9
SCALES = {"smooth": 1.0, "hard": 100.0}
ROWS_PER_UNIT = 3
CALIBRATION_UNITS_PER_FAMILY = 200
TEST_UNITS_PER_FAMILY = 2000

CALIBRATION_UNITS = len(SCALES) * CALIBRATION_UNITS_PER_FAMILY
RANK = math.ceil((CALIBRATION_UNITS + 1) * COVERAGE)
BETA_A, BETA_B = RANK, CALIBRATION_UNITS + 1 - RANK
CALIBRATION_SD = math.sqrt(BETA_A * BETA_B / ((BETA_A + BETA_B) ** 2 * (BETA_A + BETA_B + 1)))
TEST_SD = math.sqrt(COVERAGE * (1.0 - COVERAGE) / TEST_UNITS_PER_FAMILY)
SIGMAS = 4
COVERAGE_BAND = SIGMAS * math.hypot(CALIBRATION_SD, TEST_SD)
FAMILY_GAP = SIGMAS * math.sqrt(2.0) * TEST_SD

TIED_RAW_MAXIMUM = 100.0

RESIDUALS = np.arange(1.0, 25.0)
SPREADS = np.full(24, 2.0)
UNIT_IDS = np.repeat(np.arange(12), 2)
INVALID_SPREAD_VALUES = [0.0, -1.0, np.nan, np.inf]
ARRAY_ARGUMENTS = ["residuals", "spreads", "unit_ids"]
NOT_ONE_DIMENSIONAL = [
    pytest.param(np.full((), 2.0), id="scalar"),
    pytest.param(np.full((12, 2), 2.0), id="two-dimensional"),
]


def _two_family_draw(
    rng: np.random.Generator, units_per_family: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    residuals, spreads, unit_ids, families = [], [], [], []
    unit = 0
    for family, scale in SCALES.items():
        for _ in range(units_per_family):
            residuals.append(np.abs(rng.normal(0.0, scale, ROWS_PER_UNIT)))
            spreads.append(np.full(ROWS_PER_UNIT, scale))
            unit_ids.append(np.full(ROWS_PER_UNIT, unit))
            families.append(np.full(ROWS_PER_UNIT, family))
            unit += 1
    return tuple(np.concatenate(part) for part in (residuals, spreads, unit_ids, families))


def _coverage_by_family(
    residuals: np.ndarray, bounds: np.ndarray, unit_ids: np.ndarray, families: np.ndarray
) -> dict[str, float]:
    covered = residuals <= bounds
    return {
        family: event_interval_coverage(covered[families == family], unit_ids[families == family])
        for family in SCALES
    }


def _rows(units: int = 30) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(units)
    residuals = np.abs(rng.normal(0.0, 1.0, units * ROWS_PER_UNIT))
    spreads = rng.uniform(0.5, 2.0, units * ROWS_PER_UNIT)
    return residuals, spreads, np.repeat(np.arange(units), ROWS_PER_UNIT)


def _calibrate(**replacements: np.ndarray | pd.Series) -> LocallyWeightedQuantile:
    arguments = {"residuals": RESIDUALS, "spreads": SPREADS, "unit_ids": UNIT_IDS, **replacements}
    return LocallyWeightedQuantile.calibrate(coverage=COVERAGE, **arguments)


def _with_one_row_set(values: np.ndarray, value: float) -> np.ndarray:
    values = values.copy()
    values[5] = value
    return values


def test_weighted_radius_covers_both_families_where_the_constant_radius_misses_one():
    rng = np.random.default_rng(3)
    residuals, spreads, unit_ids, _ = _two_family_draw(rng, CALIBRATION_UNITS_PER_FAMILY)
    test_residuals, test_spreads, test_unit_ids, test_families = _two_family_draw(
        rng, TEST_UNITS_PER_FAMILY
    )

    constant = grouped_max_radius(residuals, unit_ids, COVERAGE)
    constant_coverage = _coverage_by_family(
        test_residuals, np.full_like(test_residuals, constant), test_unit_ids, test_families
    )
    assert constant_coverage["smooth"] > COVERAGE + COVERAGE_BAND
    assert constant_coverage["hard"] < COVERAGE - COVERAGE_BAND

    weighted = LocallyWeightedQuantile.calibrate(
        residuals=residuals, spreads=spreads, unit_ids=unit_ids, coverage=COVERAGE
    )
    weighted_coverage = _coverage_by_family(
        test_residuals, weighted.radius(test_spreads), test_unit_ids, test_families
    )
    assert abs(weighted_coverage["smooth"] - COVERAGE) <= COVERAGE_BAND
    assert abs(weighted_coverage["hard"] - COVERAGE) <= COVERAGE_BAND
    assert abs(weighted_coverage["smooth"] - weighted_coverage["hard"]) <= FAMILY_GAP


def test_multiplier_is_the_order_statistic_of_unit_maxima_of_scaled_residuals():
    ranks = np.random.default_rng(19).permutation(np.arange(1, 20, dtype=float))
    residuals = np.ravel(np.column_stack([np.full(19, TIED_RAW_MAXIMUM), ranks]))
    spreads = np.tile([TIED_RAW_MAXIMUM, 1.0], 19)
    unit_ids = np.repeat(np.arange(19), 2)

    quantile = LocallyWeightedQuantile.calibrate(
        residuals=residuals, spreads=spreads, unit_ids=unit_ids, coverage=COVERAGE
    )

    assert quantile.multiplier == 18.0
    np.testing.assert_array_equal(quantile.radius(np.array([0.5])), [9.0])


def test_too_few_units_give_an_infinite_multiplier_and_radius():
    quantile = LocallyWeightedQuantile.calibrate(
        residuals=np.arange(16, dtype=float),
        spreads=np.full(16, 2.0),
        unit_ids=np.repeat(np.arange(8), 2),
        coverage=COVERAGE,
    )

    assert quantile.multiplier == np.inf
    np.testing.assert_array_equal(quantile.radius(np.array([0.5, 1.0, 100.0])), np.full(3, np.inf))


def test_scaling_the_residuals_scales_the_multiplier_with_the_spreads_fixed():
    residuals, spreads, unit_ids = _rows()
    new_spreads = np.array([0.5, 1.0, 3.0])
    base = LocallyWeightedQuantile.calibrate(
        residuals=residuals, spreads=spreads, unit_ids=unit_ids, coverage=COVERAGE
    )
    scaled = LocallyWeightedQuantile.calibrate(
        residuals=7.0 * residuals, spreads=spreads, unit_ids=unit_ids, coverage=COVERAGE
    )

    assert scaled.multiplier == pytest.approx(7.0 * base.multiplier, rel=1e-12)
    np.testing.assert_allclose(
        scaled.radius(new_spreads), 7.0 * base.radius(new_spreads), rtol=1e-12
    )


def test_rescaling_the_spreads_leaves_the_radius_unchanged():
    residuals, spreads, unit_ids = _rows()
    new_spreads = np.array([0.5, 1.0, 3.0])
    base = LocallyWeightedQuantile.calibrate(
        residuals=residuals, spreads=spreads, unit_ids=unit_ids, coverage=COVERAGE
    )
    rescaled = LocallyWeightedQuantile.calibrate(
        residuals=residuals, spreads=7.0 * spreads, unit_ids=unit_ids, coverage=COVERAGE
    )

    assert rescaled.multiplier == pytest.approx(base.multiplier / 7.0, rel=1e-12)
    np.testing.assert_allclose(
        rescaled.radius(7.0 * new_spreads), base.radius(new_spreads), rtol=1e-12
    )


def test_multiplier_equals_the_constant_radius_when_every_spread_is_one():
    ranks = np.random.default_rng(20).permutation(np.arange(1, 21, dtype=float))
    residuals = np.ravel(np.column_stack([ranks, ranks - 0.5]))
    unit_ids = np.repeat(np.arange(20), 2)

    weighted = LocallyWeightedQuantile.calibrate(
        residuals=residuals, spreads=np.ones(40), unit_ids=unit_ids, coverage=COVERAGE
    )

    assert weighted.multiplier == grouped_max_radius(residuals, unit_ids, COVERAGE) == 19.0


def test_spreads_are_a_required_keyword_input():
    parameters = inspect.signature(LocallyWeightedQuantile.calibrate).parameters

    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in parameters.values())
    assert parameters["spreads"].default is inspect.Parameter.empty


def test_a_predict_site_written_for_a_float_radius_rejects_the_object():
    quantile = _calibrate()

    with pytest.raises(TypeError):
        np.zeros(3) - quantile
    with pytest.raises(TypeError):
        1.0 + quantile
    with pytest.raises(TypeError):
        float(quantile)


def test_series_inputs_that_share_one_index_pair_like_arrays():
    index = pd.RangeIndex(100, 124)
    as_series = _calibrate(
        residuals=pd.Series(RESIDUALS, index=index),
        spreads=pd.Series(SPREADS, index=index),
        unit_ids=pd.Series(UNIT_IDS, index=index),
    )

    assert as_series == _calibrate()


def test_calibrate_refuses_series_whose_indexes_differ():
    reversed_spreads = pd.Series(SPREADS, index=np.arange(24)[::-1])

    with pytest.raises(ValueError, match="share one index"):
        _calibrate(residuals=pd.Series(RESIDUALS), spreads=reversed_spreads)


@pytest.mark.parametrize("value", INVALID_SPREAD_VALUES)
def test_calibrate_refuses_a_spread_that_is_not_positive_and_finite(value):
    with pytest.raises(ValueError, match="finite and positive"):
        _calibrate(spreads=_with_one_row_set(SPREADS, value))


@pytest.mark.parametrize("value", INVALID_SPREAD_VALUES)
def test_radius_refuses_a_spread_that_is_not_positive_and_finite(value):
    with pytest.raises(ValueError, match="finite and positive"):
        _calibrate().radius(_with_one_row_set(SPREADS, value))


@pytest.mark.parametrize("values", NOT_ONE_DIMENSIONAL)
def test_radius_refuses_spreads_that_are_not_one_dimensional(values):
    with pytest.raises(ValueError, match="one-dimensional"):
        _calibrate().radius(values)


@pytest.mark.parametrize("values", NOT_ONE_DIMENSIONAL)
@pytest.mark.parametrize("name", ARRAY_ARGUMENTS)
def test_calibrate_refuses_arrays_that_are_not_one_dimensional(name, values):
    with pytest.raises(ValueError, match="one-dimensional"):
        _calibrate(**{name: values})


@pytest.mark.parametrize("name", ARRAY_ARGUMENTS)
def test_calibrate_refuses_arrays_of_unequal_length(name):
    with pytest.raises(ValueError, match="residuals, spreads and unit_ids"):
        _calibrate(**{name: np.ones(23)})


@pytest.mark.parametrize("value", [-0.5, np.nan, np.inf])
def test_calibrate_refuses_negative_or_non_finite_residuals(value):
    with pytest.raises(ValueError, match="finite absolute errors"):
        _calibrate(residuals=_with_one_row_set(RESIDUALS, value))


def _string_ids_with_none() -> np.ndarray:
    unit_ids = np.repeat([f"unit-{i:02d}" for i in range(12)], 2).astype(object)
    unit_ids[5] = None
    return unit_ids


@pytest.mark.parametrize(
    "unit_ids",
    [
        pytest.param(_string_ids_with_none(), id="none-among-strings"),
        pytest.param(_with_one_row_set(UNIT_IDS.astype(float), np.nan), id="nan-among-floats"),
    ],
)
def test_calibrate_refuses_missing_unit_ids(unit_ids):
    with pytest.raises(ValueError, match="must not be missing"):
        _calibrate(unit_ids=unit_ids)


@pytest.mark.parametrize("multiplier", [-1.0, math.nan])
def test_multiplier_refuses_negative_or_nan_on_construction(multiplier):
    with pytest.raises(ValueError, match="non-negative"):
        LocallyWeightedQuantile(multiplier)
