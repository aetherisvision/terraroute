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
from terraroute.study.calibration.cqr import CqrUpperBound, conformity_scores
from terraroute.study.calibration.hierarchical import (
    GLOBAL_STRATUM,
    MIN_STRATUM_FAMILIES,
    family_quantile,
    stratified_family_quantile,
)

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


def _clustered_cqr_draw(
    rng: np.random.Generator,
    families: int,
    *,
    stratum_shift: float = 0.0,
    stratum_label: str = "flux_extensive",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic clustered-family log-error draw with size-skewed intra-family correlation."""
    centres = rng.normal(stratum_shift, 1.5, size=families)
    # Low-error families carry 20 units; high-error families carry 2 units.
    sizes = np.where(centres < stratum_shift, 20, 2)
    family_ids = np.repeat(np.arange(families), sizes)
    unit_ids = np.arange(len(family_ids))
    # Under-covering base quantile (nominal 70% instead of 90%) so CQR correction must do the work.
    log_true = np.repeat(centres, sizes) + 0.7 * rng.normal(size=len(family_ids))
    errors = np.exp(log_true)
    quantiles = np.full(len(family_ids), stratum_shift + 0.5)
    strata = np.full(len(family_ids), stratum_label, dtype=object)
    return errors, quantiles, unit_ids, family_ids, strata


def test_split_family_cqr_hits_nominal_coverage_across_500_clustered_family_trials():
    trials = 500
    alpha = 0.1
    coverage = 1.0 - alpha
    k_per_stratum = 35
    new_families = 120
    epsilon = 1e-8

    stratum_a_cov = []
    stratum_b_cov = []
    naive_event_cov = []

    for trial in range(trials):
        rng = np.random.default_rng(10_000 + trial)
        e_a, q_a, u_a, f_a, s_a = _clustered_cqr_draw(
            rng, k_per_stratum, stratum_shift=-2.0, stratum_label="flux_extensive"
        )
        e_b, q_b, u_b, f_b, s_b = _clustered_cqr_draw(
            rng, k_per_stratum, stratum_shift=1.0, stratum_label="smooth_intensive"
        )
        errors = np.concatenate([e_a, e_b])
        quantiles = np.concatenate([q_a, q_b])
        unit_ids = np.concatenate([u_a, u_b + len(u_a)])
        family_ids = np.concatenate([f_a, f_b + k_per_stratum])
        strata = np.concatenate([s_a, s_b])

        scores = conformity_scores(
            errors=errors, quantiles=quantiles, unit_ids=unit_ids, epsilon=epsilon
        )
        strat = stratified_family_quantile(
            scores=scores,
            unit_ids=unit_ids,
            family_ids=family_ids,
            strata=strata,
            coverage=coverage,
            min_families=MIN_STRATUM_FAMILIES,
            on_undersized="fail_closed",
        )
        naive_a = grouped_max_radius(scores[: len(e_a)], u_a, coverage)

        te_a, tq_a, tu_a, tf_a, _ = _clustered_cqr_draw(
            rng, new_families, stratum_shift=-2.0, stratum_label="flux_extensive"
        )
        te_b, tq_b, tu_b, tf_b, _ = _clustered_cqr_draw(
            rng, new_families, stratum_shift=1.0, stratum_label="smooth_intensive"
        )
        first_a = np.unique(tf_a, return_index=True)[1]
        first_b = np.unique(tf_b, return_index=True)[1]
        ts_a = conformity_scores(
            errors=te_a[first_a], quantiles=tq_a[first_a], unit_ids=tu_a[first_a], epsilon=epsilon
        )
        ts_b = conformity_scores(
            errors=te_b[first_b], quantiles=tq_b[first_b], unit_ids=tu_b[first_b], epsilon=epsilon
        )

        stratum_a_cov.append(np.mean(ts_a <= strat.quantile_for("flux_extensive")))
        stratum_b_cov.append(np.mean(ts_b <= strat.quantile_for("smooth_intensive")))
        naive_event_cov.append(np.mean(ts_a <= naive_a))

    assert float(np.mean(stratum_a_cov)) >= coverage
    assert float(np.mean(stratum_b_cov)) >= coverage
    # Event-level pooling lets large low-error families dominate and under-covers new families.
    assert float(np.mean(naive_event_cov)) < 0.80


def test_stratified_family_quantile_fails_closed_or_coarsens_when_below_30_families():
    rng = np.random.default_rng(42)
    # Stratum A: 35 families (meets K_g >= 30)
    # Stratum B1 & B2: 18 + 16 = 34 families under shared parent "projected"
    # Stratum C: 5 families under isolated parent "rare" (falls back to global when coarsening)
    counts = [("A", "A", 35), ("B1", "projected", 18), ("B2", "projected", 16), ("C", "rare", 5)]
    scores, unit_ids, family_ids, strata, parents = [], [], [], [], []
    fid = 0
    for s_label, p_label, k in counts:
        for _ in range(k):
            scores.append(rng.normal(loc=0.0 if s_label == "A" else 2.0))
            unit_ids.append(f"u-{fid}")
            family_ids.append(f"f-{fid}")
            strata.append(s_label)
            parents.append(p_label)
            fid += 1

    fail_closed = stratified_family_quantile(
        scores=np.array(scores),
        unit_ids=np.array(unit_ids),
        family_ids=np.array(family_ids),
        strata=np.array(strata),
        coverage=0.9,
        min_families=MIN_STRATUM_FAMILIES,
        coarsen_to=np.array(parents),
        on_undersized="fail_closed",
    )
    assert math.isfinite(fail_closed.quantile_for("A"))
    assert not fail_closed.strata["A"].fail_closed
    for small in ("B1", "B2", "C"):
        assert fail_closed.quantile_for(small) == math.inf
        assert fail_closed.strata[small].fail_closed
    assert fail_closed.quantile_for("unseen_stratum") == math.inf

    coarsened = stratified_family_quantile(
        scores=np.array(scores),
        unit_ids=np.array(unit_ids),
        family_ids=np.array(family_ids),
        strata=np.array(strata),
        coverage=0.9,
        min_families=MIN_STRATUM_FAMILIES,
        coarsen_to=np.array(parents),
        on_undersized="coarsen",
    )
    assert coarsened.strata["A"].coarsened_to is None
    assert coarsened.strata["B1"].coarsened_to == "projected"
    assert coarsened.strata["B2"].coarsened_to == "projected"
    assert coarsened.strata["B1"].effective_families == 34
    assert coarsened.quantile_for("B1") == coarsened.quantile_for("B2")
    assert coarsened.strata["C"].coarsened_to == GLOBAL_STRATUM
    assert coarsened.strata["C"].effective_families == 74
    assert coarsened.quantile_for("C") == coarsened.global_quantile.value
    assert coarsened.quantiles_for(np.array(["A", "B1", "unseen"])).tolist() == [
        coarsened.quantile_for("A"),
        coarsened.quantile_for("B1"),
        math.inf,
    ]


def test_stratified_family_quantile_refuses_inconsistent_units_or_parents():
    scores = np.array([1.0, 2.0, 3.0])
    units = np.array(["u1", "u1", "u2"])
    fams = np.array(["f1", "f1", "f2"])
    strata = np.array(["s1", "s2", "s2"])

    with pytest.raises(ValueError, match="two strata"):
        stratified_family_quantile(
            scores=scores, unit_ids=units, family_ids=fams, strata=strata, coverage=0.5
        )
    with pytest.raises(ValueError, match="more than one parent"):
        stratified_family_quantile(
            scores=scores,
            unit_ids=np.array(["u1", "u2", "u3"]),
            family_ids=np.array(["f1", "f2", "f3"]),
            strata=np.array(["s1", "s1", "s2"]),
            coarsen_to=np.array(["p1", "p2", "p2"]),
            coverage=0.5,
        )
    with pytest.raises(ValueError, match="min_families"):
        stratified_family_quantile(
            scores=scores,
            unit_ids=np.array(["u1", "u2", "u3"]),
            family_ids=np.array(["f1", "f2", "f3"]),
            strata=np.array(["s1", "s1", "s1"]),
            coverage=0.5,
            min_families=0,
        )
