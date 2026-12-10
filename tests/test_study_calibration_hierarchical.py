"""Tests of family-level calibration, its equal weight per family, its ceiling and its refusals.

The planted draws give each family its own centre, so the units of a family
are alike. A family with a low centre holds 40 units and one with a high
centre holds 2, so the pooled units are mostly low scores while half of the
families are high. Units of one family are exchangeable and families are
exchangeable, which is the setting of the method.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from terraroute.conformal import finite_sample_quantile, grouped_max_radius
from terraroute.study.calibration.cqr import CqrUpperBound
from terraroute.study.calibration.hierarchical import family_quantile

COVERAGE = 0.9
FAMILIES = 19
SEEDS = 300
LARGE, SMALL = 40, 2
NEW_FAMILIES = 200
SIGMAS = 4
# One seed's coverage varies with its calibration families and with its new families.
SEED_VARIANCE = COVERAGE * (1 - COVERAGE) * (1 / (FAMILIES + 2) + 1 / NEW_FAMILIES)
BAND = SIGMAS * math.sqrt(SEED_VARIANCE / SEEDS)

# Family a holds units 1 and 2, family b holds unit 3 and family c holds units 4 and 5.
SCORES = np.array([1.0, 0.5, 2.0, 3.0, 4.0, 5.0])
UNIT_IDS = np.array(["a1", "a1", "a2", "b1", "c1", "c2"])
FAMILY_IDS = np.array(["a", "a", "a", "b", "c", "c"])
ARRAYS = {"scores": SCORES, "unit_ids": UNIT_IDS, "family_ids": FAMILY_IDS}


def _value(coverage: float = 0.5, **replacements) -> float:
    return family_quantile(**{**ARRAYS, **replacements}, coverage=coverage).value


def _family_draw(
    rng: np.random.Generator, families: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit scores of families whose centre sets their size, large when the centre is low."""
    centres = rng.normal(0.0, 3.0, families)
    sizes = np.where(centres < 0.0, LARGE, SMALL)
    family_ids = np.repeat(np.arange(families), sizes)
    scores = np.repeat(centres, sizes) + rng.normal(size=len(family_ids))
    return scores, np.arange(len(family_ids)), family_ids


def test_a_unit_of_a_new_family_is_covered_at_the_nominal_level_over_many_seeds():
    family_level, event_level = [], []
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        scores, unit_ids, family_ids = _family_draw(rng, FAMILIES)
        new_scores, _, new_families = _family_draw(rng, NEW_FAMILIES)
        first_units = new_scores[np.unique(new_families, return_index=True)[1]]
        fitted = family_quantile(
            scores=scores, unit_ids=unit_ids, family_ids=family_ids, coverage=COVERAGE
        )
        family_level.append(np.mean(first_units <= fitted.value))
        event_level.append(np.mean(first_units <= grouped_max_radius(scores, unit_ids, COVERAGE)))

    assert np.mean(family_level) >= COVERAGE - BAND
    # Pooled per event, the large families set the quantile and a high family is missed.
    assert np.mean(event_level) < 0.75


def test_the_value_is_the_weighted_quantile_of_unit_maxima():
    # Unit maxima 1, 2, 3, 4, 5 carry masses 1/2, 1/2, 1, 1/2, 1/2 in units of 1/4.
    # Unit a1 keeps the larger of its two rows, 1.0 and 0.5.
    assert _value(coverage=0.1) == 1.0
    assert _value(coverage=0.25) == 2.0
    assert _value(coverage=0.26) == 3.0
    assert _value(coverage=0.5) == 3.0
    assert _value(coverage=0.51) == 4.0
    assert _value(coverage=0.75) == 5.0
    assert _value(coverage=0.76) == math.inf


def test_repeating_the_units_of_one_family_leaves_the_value_unchanged():
    copies = 10
    scores = np.concatenate([SCORES, np.tile(SCORES[4:], copies)])
    unit_ids = np.concatenate([UNIT_IDS, [f"c{i}" for i in range(3, 3 + 2 * copies)]])
    family_ids = np.concatenate([FAMILY_IDS, np.full(2 * copies, "c")])

    for coverage in (0.25, 0.5, 0.75):
        repeated = _value(coverage, scores=scores, unit_ids=unit_ids, family_ids=family_ids)
        assert repeated == _value(coverage)
    assert grouped_max_radius(scores, unit_ids, 0.5) > grouped_max_radius(SCORES, UNIT_IDS, 0.5)


def test_one_unit_per_family_gives_the_finite_sample_order_statistic():
    rng = np.random.default_rng(0)
    for families in (9, 10, 19, 37, 250):
        scores = rng.normal(size=families)
        ids = np.arange(families)
        for coverage in (0.5, 0.8, 0.9, 0.95):
            fitted = family_quantile(scores=scores, unit_ids=ids, family_ids=ids, coverage=coverage)
            assert fitted.value == finite_sample_quantile(scores, coverage)


@pytest.mark.parametrize(("families", "finite"), [(8, False), (9, True), (10, True)])
def test_nine_families_are_the_fewest_for_a_ninety_percent_statement(families, finite):
    scores, unit_ids, family_ids = _family_draw(np.random.default_rng(1), families)

    fitted = family_quantile(
        scores=scores, unit_ids=unit_ids, family_ids=family_ids, coverage=COVERAGE
    )

    assert math.isfinite(fitted.value) is finite
    assert fitted.families == families
    assert fitted.certifiable_coverage == families / (families + 1)
    assert (fitted.certifiable_coverage >= COVERAGE) is finite
    if families == 9:
        assert fitted.value == scores.max()


def test_an_infinite_value_gives_an_infinite_bound():
    fitted = family_quantile(**ARRAYS, coverage=0.9)

    bound = CqrUpperBound(fitted.value, epsilon=1e-8).bound(np.zeros(2))

    assert (bound == math.inf).all()


def test_series_inputs_that_share_one_index_pair_like_arrays():
    index = pd.Index(range(10, 16))
    series = {name: pd.Series(values, index=index) for name, values in ARRAYS.items()}

    assert _value(**series) == _value()


def test_refuses_series_whose_indexes_differ():
    with pytest.raises(ValueError, match="index"):
        _value(scores=pd.Series(SCORES), unit_ids=pd.Series(UNIT_IDS, index=range(1, 7)))


def test_refuses_a_unit_with_rows_in_two_families():
    with pytest.raises(ValueError, match="two families"):
        _value(family_ids=np.array(["a", "b", "a", "b", "c", "c"]))


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_refuses_a_score_that_is_not_finite(value):
    scores = SCORES.copy()
    scores[1] = value
    with pytest.raises(ValueError, match="scores"):
        _value(scores=scores)


@pytest.mark.parametrize("name", ["unit_ids", "family_ids"])
def test_refuses_a_missing_unit_or_family_id(name):
    ids = ARRAYS[name].astype(object)
    ids[2] = None
    with pytest.raises(ValueError, match="missing"):
        _value(**{name: ids})


@pytest.mark.parametrize("name", list(ARRAYS))
def test_refuses_arrays_of_unequal_length(name):
    with pytest.raises(ValueError):
        _value(**{name: np.concatenate([ARRAYS[name], ARRAYS[name][:1]])})


@pytest.mark.parametrize("name", list(ARRAYS))
def test_refuses_arrays_that_are_not_one_dimensional(name):
    with pytest.raises(ValueError, match="one-dimensional"):
        _value(**{name: np.ones((3, 2))})


def test_refuses_no_rows():
    empty = np.array([])
    with pytest.raises(ValueError, match="at least one row"):
        _value(scores=empty, unit_ids=empty, family_ids=empty)


@pytest.mark.parametrize("coverage", [0.0, 1.0])
def test_refuses_a_coverage_outside_zero_to_one(coverage):
    with pytest.raises(ValueError, match="coverage"):
        _value(coverage=coverage)
