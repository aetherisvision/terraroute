"""Tests of the confirmatory statistics (seam a): H1 to H3, Holm over them, H4 recorded.

Planted data only. Each estate is built in the test from a short list of configs, and the
Phase 4 record is a planted dict. The frozen preregistration is loaded read-only with
``preregistration.load_frozen``. The expected p-values come from a loop that rebuilds every
resample by concatenating the configs of the drawn families, with repeats, from a generator
the test draws by hand; the code under test uses ``counts @ family_sum / counts @ family_n``.

The planted errors are multiples of ``U = 2 ** -10``, so sums and means of them are exact and a
gap that is meant to be zero is zero.

Three kinds of config, on the estates that score with CQR (the quantile ``q`` is what the
score and the headroom of the decision rule both read):

* ``good``: ``q = log(error + epsilon)``, so every row scores 0 (covered) and the cheapest
  row is supported and does not break: the loss is 0.
* ``validate``: ``q`` is high, so no row is supported (nothing is executed) and every row is
  covered.
* ``broken``: the conservative row has an error of 10 and a low ``q``. It is the one row
  supported, it breaks every tolerance, and it is not covered. Its other rows are not supported.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from terraroute.study import confirmatory_statistics as cs
from terraroute.study import preregistration
from terraroute.study.calibration import risk_control
from terraroute.study.confirmatory_statistics import EstateInputs
from terraroute.study.features.frame import LadderFrame

REPO_PREREG = Path(__file__).resolve().parents[1] / "data" / "preregistration"
DOCUMENT = preregistration.load_frozen(REPO_PREREG)
B = DOCUMENT.analysis.bootstrap_resamples
SEED = DOCUMENT.analysis.bootstrap_seed
ESTATES = [score.estate for score in DOCUMENT.scores.per_estate]
CHOSEN = {score.estate: score.chosen for score in DOCUMENT.scores.per_estate}
RUNGS = {rung.name: rung for rung in DOCUMENT.ladder.rungs}
SEEDS = {e: RUNGS[name].seeds for e, name in DOCUMENT.confirmatory_tests.h1_rungs.items()}
LEVELS = {t.estate: t.levels for t in DOCUMENT.tolerances if t.outcome == "rmse"}
EPS = DOCUMENT.metrics["rmse"]
REAL_RNG = np.random.default_rng

METHODS = ("nearest", "bilinear", "conservative")
NO_CONSERVATIVE = ("nearest", "bilinear")  # a config with these rows is not complete
U = 2.0**-10
DEFAULT_ERRORS = {"nearest": U, "bilinear": 2 * U, "conservative": 3 * U}
BROKEN_ERROR = 10.0
EVENT = {"cqr": 2.0, "locally_weighted": 0.5}
P_BEST = 1 / (B + 1)


# --- planted estates ---------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Cfg:
    family: str
    kind: str = "good"  # good, validate or broken
    methods: tuple[str, ...] = METHODS  # a config without "conservative" is not complete
    errors: dict = dataclasses.field(default_factory=dict)  # method to rmse
    q: dict = dataclasses.field(default_factory=dict)  # method to the fitted quantile
    stratum: str = "a"
    excess: float = 0.0  # error minus prediction on the first row (the signed score, spread 1)


def families(count: int) -> list[str]:
    return [f"f{i:02d}" for i in range(count)]


def uniform(count: int, per: int = 2, **options) -> list[Cfg]:
    return [Cfg(family, **options) for family in families(count) for _ in range(per)]


def with_broken(count: int, broken: int, per: int = 2) -> list[Cfg]:
    """``count`` families of ``per`` configs; the first config of the first ``broken`` is broken."""
    configs = uniform(count, per)
    for family in range(broken):
        configs[family * per] = dataclasses.replace(configs[family * per], kind="broken")
    return configs


def _error(cfg: Cfg, method: str) -> float:
    if method in cfg.errors:
        return cfg.errors[method]
    if cfg.kind == "broken" and method == "conservative":
        return BROKEN_ERROR
    return DEFAULT_ERRORS[method]


def _quantile(estate: str, cfg: Cfg, method: str, error: float) -> float:
    if method in cfg.q:
        return cfg.q[method]
    if cfg.kind == "good":
        return math.log(error + EPS)
    if cfg.kind == "broken" and method == "conservative":
        return math.log(LEVELS[estate][0] + EPS) - 2.0
    return 2.3


def _pick(want, number: int, cfg: Cfg) -> str:
    if callable(want):
        return want(number, cfg)
    return want if want in cfg.methods else "bilinear"


def make_estate(
    name: str,
    configs: list[Cfg],
    *,
    routes: dict | None = None,
    margins: tuple = (0.1, 0.1, 0.1),
    event: float | None = None,
) -> EstateInputs:
    rows, ids = [], []
    for number, cfg in enumerate(configs):
        ids.append(f"{name}-{number:04d}")
        for position, method in enumerate(cfg.methods):
            error = _error(cfg, method)
            rows.append(
                {
                    "config_id": ids[-1],
                    "family": cfg.family,
                    "split": "test",
                    "method": method,
                    "semantics": "intensive",
                    "rmse": error,
                    "conservation_defect_rel": 0.0,
                    "q": _quantile(name, cfg, method, error),
                    "stratum": cfg.stratum,
                    "prediction": error - cfg.excess if position == 0 else error,
                }
            )
    table = pd.DataFrame(rows)
    frame = LadderFrame(
        table[["config_id", "family", "split"]],
        table[["method", "semantics"]],
        table[["rmse", "conservation_defect_rel"]],
        ("test",),
    )
    routings = {}
    if name in SEEDS:
        wanted = {
            "baseline": "bilinear",
            "expected_error": "conservative",
            **{f"rung:{seed}": "nearest" for seed in SEEDS[name]},
            **(routes or {}),
        }
        index = pd.Index(ids, name="config_id")
        for key, want in wanted.items():
            chosen = [_pick(want, number, cfg) for number, cfg in enumerate(configs)]
            routings[key] = pd.Series(chosen, index=index, name="method")
    chosen_score = CHOSEN[name]
    record = {
        "corrections": {
            "0.9": {
                chosen_score: {
                    "event": EVENT[chosen_score] if event is None else event,
                    "family": 1.5,
                    "families": len({cfg.family for cfg in configs}),
                }
            }
        },
        "margins": [
            {"tolerances": {"rmse": level}, "margin": margin, "corrected_risk": 0.1, "events": 1}
            for level, margin in zip(LEVELS[name], margins, strict=True)
        ],
    }
    return EstateInputs(
        rows=frame,
        stratum=table["stratum"],
        quantiles=pd.DataFrame({"rmse": table["q"], "conservation_defect_rel": 0.0}),
        prediction=table["prediction"],
        spread=pd.Series(1.0, index=table.index),
        routings=routings,
        record=record,
    )


def world(overrides: dict | None = None) -> dict[str, EstateInputs]:
    """Three estates of 12 families and 24 good configs, with the overrides by name."""
    base = {name: make_estate(name, uniform(12)) for name in ESTATES}
    return {**base, **(overrides or {})}


def stats(given: dict) -> dict:
    return cs.statistics(DOCUMENT, given)


# --- the oracle: resamples rebuilt by concatenating the drawn families -------------------


def hand_draws(sizes: dict[str, int]) -> dict[str, np.ndarray]:
    rng = REAL_RNG(SEED)
    return {e: rng.integers(0, sizes[e], size=(B, sizes[e])) for e in ESTATES}


def tstar(draw: np.ndarray, per_family: list[list[float]]) -> list[float]:
    out = []
    for row in draw:
        pooled = [value for family in row for value in per_family[family]]
        out.append(sum(pooled) / len(pooled) if pooled else -math.inf)
    return out


def p_up(values: list[float], bound: float) -> float:
    return (1 + sum(value <= bound for value in values)) / (B + 1)


def p_down(values: list[float], bound: float) -> float:
    return (1 + sum(value >= bound for value in values)) / (B + 1)


def component(out: dict, hypothesis: str, estate: str, **match) -> dict:
    found = [
        c
        for c in out[hypothesis]["components"]
        if c["estate"] == estate and all(c.get(k) == v for k, v in match.items())
    ]
    assert len(found) == 1, (hypothesis, estate, match, found)
    return found[0]


SIZES_12 = {e: 12 for e in ESTATES}


# --- the generator -----------------------------------------------------------------------


class SpyRng:
    def __init__(self, seed):
        self.seed = seed
        self.inner = REAL_RNG(seed)
        self.draws = []

    def integers(self, *args, **kwargs):
        drawn = self.inner.integers(*args, **kwargs)
        self.draws.append((args, kwargs, drawn))
        return drawn


@pytest.fixture
def made(monkeypatch):
    """Every generator the statistics create, in order."""
    created = []

    def factory(seed):
        created.append(SpyRng(seed))
        return created[-1]

    monkeypatch.setattr(cs.np.random, "default_rng", factory)
    return created


def test_one_generator_draws_the_matrices_in_per_estate_order_for_every_estate(made):
    tier_a = uniform(11) + [Cfg("f11", methods=("nearest", "bilinear")) for _ in range(2)]
    given = world(
        {
            "tier-a": make_estate("tier-a", tier_a),  # 12 families; f11 has no complete config
            "mrms": make_estate("mrms", uniform(4)),  # fewer than min_families, still drawn
            "imerg": make_estate("imerg", uniform(11)),
        }
    )

    out = stats(given)

    assert ESTATES == ["tier-a", "mrms", "imerg"]
    assert [rng.seed for rng in made] == [SEED]
    expected = hand_draws({"tier-a": 12, "mrms": 4, "imerg": 11})
    draws = made[0].draws
    assert [(args, kwargs) for args, kwargs, _ in draws] == [
        ((0, 12), {"size": (B, 12)}),
        ((0, 4), {"size": (B, 4)}),
        ((0, 11), {"size": (B, 11)}),
    ]
    for (_, _, drawn), estate in zip(draws, ESTATES, strict=True):
        np.testing.assert_array_equal(drawn, expected[estate])
    assert out["bootstrap"]["seed"] == SEED and out["bootstrap"]["resamples"] == B
    assert [(e["estate"], e["families"], e["draw_order"]) for e in out["bootstrap"]["estates"]] == [
        ("tier-a", 12, 0),
        ("mrms", 4, 1),
        ("imerg", 11, 2),
    ]
    # K counts the family without a complete config, but min_families on H1 does not.
    assert component(out, "H1", "tier-a", comparator="baseline")[
        "families_with_a_complete_config"
    ] == 11
    assert out["H1"]["p_is_one_because"] == []
    assert any("mrms" in reason for reason in out["H2"]["p_is_one_because"])


@pytest.mark.parametrize("missing", ESTATES)
def test_a_missing_estate_raises_before_any_draw(made, missing):
    given = world()
    del given[missing]

    with pytest.raises(ValueError, match=f"lacks the estates.*{missing}"):
        stats(given)

    assert made == []


def test_an_estate_the_preregistration_does_not_name_is_refused_before_any_draw(made):
    given = {**world(), "other": make_estate("tier-a", uniform(12))}

    with pytest.raises(ValueError, match="other"):
        stats(given)

    assert made == []


# --- the bounds --------------------------------------------------------------------------


def test_the_bounds_are_computed_from_the_document_and_rounded_to_twelve_places():
    tests = DOCUMENT.confirmatory_tests
    assert DOCUMENT.alpha + tests.risk_margin != 0.15  # 0.15000000000000002
    assert cs._bounds(DOCUMENT) == (0.0, 0.85, 0.15)
    assert round(1 - DOCUMENT.alpha - tests.coverage_margin, 12) == 0.85
    assert stats(world())["bounds"] == {"H1": 0.0, "H2": 0.85, "H3": 0.15}


# --- all three hold ----------------------------------------------------------------------


def test_a_world_where_every_hypothesis_holds_is_supported_by_all_three():
    out = stats(world())

    for hypothesis in ("H1", "H2", "H3"):
        assert out[hypothesis]["label"] == "supported"
        assert out[hypothesis]["p"] == pytest.approx(P_BEST)
        assert out[hypothesis]["adjusted_p"] == pytest.approx(3 * P_BEST)
        assert out[hypothesis]["p_is_one_because"] == []
    # H1 is declared on tier-a and imerg only, with two comparators each; MRMS has none.
    assert [(c["estate"], c["comparator"]) for c in out["H1"]["components"]] == [
        ("tier-a", "baseline"),
        ("tier-a", "expected_error"),
        ("imerg", "baseline"),
        ("imerg", "expected_error"),
    ]
    assert component(out, "H1", "tier-a", comparator="baseline")["estimate"] == U
    assert component(out, "H1", "tier-a", comparator="expected_error")["estimate"] == 2 * U
    assert component(out, "H1", "tier-a", comparator="baseline")["rung"] == "rung 3"
    assert component(out, "H1", "imerg", comparator="baseline")["rung"] == "rung 4"
    assert [c["estimate"] for c in out["H2"]["components"]] == [1.0, 1.0, 1.0]
    assert [c["estimate"] for c in out["H3"]["components"]] == [0.0] * 9


# --- H1 ----------------------------------------------------------------------------------


def test_h1_not_supported_when_the_rung_is_worse_than_a_comparator():
    # tier-a: the rung routes to conservative (3U) against the baseline's bilinear (2U).
    tier_a = make_estate("tier-a", uniform(12), routes={"rung:0": "conservative"})

    out = stats(world({"tier-a": tier_a}))

    baseline = component(out, "H1", "tier-a", comparator="baseline")
    assert baseline["estimate"] == -U and not baseline["favourable"]
    assert baseline["p"] == 1.0  # every resample has a gap of -U, at or below 0
    # Expected error also routes to conservative, so that gap is exactly 0: equal is unfavourable.
    expected = component(out, "H1", "tier-a", comparator="expected_error")
    assert expected["estimate"] == 0.0 and not expected["favourable"]
    assert out["H1"]["label"] == "not supported" and out["H1"]["p"] == 1.0


def test_h1_equal_to_the_bound_is_not_supported():
    tier_a = make_estate("tier-a", uniform(12), routes={"rung:0": "bilinear"})

    out = stats(world({"tier-a": tier_a}))

    baseline = component(out, "H1", "tier-a", comparator="baseline")
    assert baseline["estimate"] == 0.0 and baseline["bound"] == 0.0
    assert not baseline["favourable"] and baseline["p"] == 1.0
    assert component(out, "H1", "tier-a", comparator="expected_error")["favourable"]
    assert out["H1"]["label"] == "not supported"


def test_h1_inconclusive_when_the_estimate_is_favourable_and_the_adjusted_p_is_above_alpha():
    # One of 12 families has a nearest rmse of 0.011, so its gaps are negative.
    bad = 5
    configs = [
        Cfg(f, errors={"nearest": 0.011} if i == bad else {})
        for i, f in enumerate(families(12))
        for _ in range(2)
    ]
    out = stats(world({"tier-a": make_estate("tier-a", configs)}))

    draw = hand_draws(SIZES_12)["tier-a"]
    baseline_gap = [[2 * U - (0.011 if i == bad else U)] * 2 for i in range(12)]
    expected_gap = [[3 * U - (0.011 if i == bad else U)] * 2 for i in range(12)]
    baseline = component(out, "H1", "tier-a", comparator="baseline")
    expected = component(out, "H1", "tier-a", comparator="expected_error")
    assert baseline["favourable"] and expected["favourable"]
    assert baseline["p"] == p_up(tstar(draw, baseline_gap), 0.0)
    assert expected["p"] == p_up(tstar(draw, expected_gap), 0.0)
    assert baseline["p"] > 0.2  # two draws of the bad family undo the gain
    assert out["H1"]["p"] == max(baseline["p"], expected["p"])
    assert out["H1"]["adjusted_p"] > DOCUMENT.confirmatory_tests.familywise_alpha
    assert out["H1"]["label"] == "inconclusive"
    assert out["H1"]["p_is_one_because"] == []


def test_h1_with_nine_families_that_have_a_complete_config_is_inconclusive_with_p_one():
    incomplete = [Cfg(f, methods=NO_CONSERVATIVE) for f in families(12)[9:] for _ in range(2)]
    imerg = make_estate("imerg", uniform(9) + incomplete)  # 12 families, 9 with a complete config

    out = stats(world({"imerg": imerg}))

    assert out["H1"]["p"] == 1.0 and out["H1"]["label"] == "inconclusive"
    assert len(out["H1"]["p_is_one_because"]) == 1
    assert "imerg" in out["H1"]["p_is_one_because"][0]
    assert "9 families" in out["H1"]["p_is_one_because"][0]
    # The components are still reported, with K counting all 12 families.
    reported = component(out, "H1", "imerg", comparator="baseline")
    assert reported["families_with_a_complete_config"] == 9
    assert reported["estimate"] == pytest.approx(U) and reported["favourable"]
    assert out["bootstrap"]["estates"][2]["families"] == 12
    assert out["holm"]["p"]["H1"] == 1.0


def test_h1_with_ten_families_that_have_a_complete_config_is_enough():
    incomplete = [Cfg(f, methods=NO_CONSERVATIVE) for f in families(12)[10:] for _ in range(2)]
    imerg = make_estate("imerg", uniform(10) + incomplete)

    out = stats(world({"imerg": imerg}))

    assert out["H1"]["p_is_one_because"] == [] and out["H1"]["label"] == "supported"


def test_a_resample_with_no_complete_config_counts_as_unfavourable_and_is_not_dropped():
    def one_complete_family(name):
        others = [Cfg(f, methods=NO_CONSERVATIVE) for f in families(12)[1:] for _ in range(2)]
        return make_estate(name, uniform(1) + others)

    given = world(
        {"tier-a": one_complete_family("tier-a"), "imerg": one_complete_family("imerg")}
    )
    out = stats(given)

    draws = hand_draws(SIZES_12)
    for estate in ("tier-a", "imerg"):
        without = int((draws[estate] != 0).all(axis=1).sum())  # f00 is the only complete one
        assert 0 < without < B
        for comparator in ("baseline", "expected_error"):
            reported = component(out, "H1", estate, comparator=comparator)
            assert reported["resamples_without_a_complete_config"] == without
            assert reported["complete_configs"] == 2
            # Every other resample has a positive gap, so those without a config are the only
            # ones at or below 0, and the denominator is still B + 1.
            assert reported["p"] == (1 + without) / (B + 1)
    # One complete family is too few; H1 is inconclusive with p = 1 and the run goes on.
    assert out["H1"]["p"] == 1.0 and len(out["H1"]["p_is_one_because"]) == 2
    assert out["H1"]["label"] == "inconclusive"


def test_rung_4_gap_is_the_mean_of_three_per_seed_gaps_on_the_same_resamples():
    # imerg, seeds 0 to 2. Families f00 to f02 have a conservative rmse of 8U. Seeds 0 and 1
    # route to nearest (gap U against the baseline's 2U). Seed 2 routes those three families to
    # conservative (gap 2U - 8U = -6U) and the others to nearest.
    def seed_two(number, cfg):
        return "conservative" if cfg.family in families(3) else "nearest"

    configs = [
        Cfg(f, errors={"conservative": 8 * U} if i < 3 else {})
        for i, f in enumerate(families(12))
        for _ in range(2)
    ]
    imerg = make_estate("imerg", configs, routes={"rung:2": seed_two})

    out = stats(world({"imerg": imerg}))

    draw = hand_draws(SIZES_12)["imerg"]
    heavy = lambda i: i < 3  # noqa: E731
    seed_gaps = {
        0: [[U] * 2 for _ in range(12)],
        1: [[U] * 2 for _ in range(12)],
        2: [[-6 * U if heavy(i) else U] * 2 for i in range(12)],
    }
    per_seed = [np.array(tstar(draw, seed_gaps[s])) for s in (0, 1, 2)]
    mean_of_seeds = list((per_seed[0] + per_seed[1] + per_seed[2]) / 3)
    baseline = component(out, "H1", "imerg", comparator="baseline")
    assert baseline["p"] == p_up(mean_of_seeds, 0.0)
    assert 0.0 < baseline["p"] < 1.0 and baseline["p"] > P_BEST
    assert baseline["per_seed_estimates"]["0"] == pytest.approx(U)
    assert baseline["per_seed_estimates"]["1"] == pytest.approx(U)
    assert baseline["per_seed_estimates"]["2"] == pytest.approx(-0.75 * U)
    assert baseline["estimate"] == pytest.approx((U + U - 0.75 * U) / 3)
    expected_gaps = {
        0: [[7 * U if heavy(i) else 2 * U] * 2 for i in range(12)],
        1: [[7 * U if heavy(i) else 2 * U] * 2 for i in range(12)],
        2: [[0.0 if heavy(i) else 2 * U] * 2 for i in range(12)],
    }
    per_seed = [np.array(tstar(draw, expected_gaps[s])) for s in (0, 1, 2)]
    expected = component(out, "H1", "imerg", comparator="expected_error")
    assert expected["p"] == p_up(list((per_seed[0] + per_seed[1] + per_seed[2]) / 3), 0.0)
    # The rung with one seed has one gap.
    one_seed = component(out, "H1", "tier-a", comparator="baseline")["per_seed_estimates"]
    assert list(one_seed) == ["0"]


# --- H2 ----------------------------------------------------------------------------------


def test_h2_not_supported_when_the_coverage_is_below_the_bound():
    tier_a = make_estate("tier-a", with_broken(10, 6))  # 14 of 20 configs are covered

    out = stats(world({"tier-a": tier_a}))

    reported = component(out, "H2", "tier-a")
    assert reported["estimate"] == pytest.approx(0.7) and not reported["favourable"]
    covered = [[0.0, 1.0] if i < 6 else [1.0, 1.0] for i in range(10)]
    sizes = {**SIZES_12, "tier-a": 10}
    assert reported["p"] == p_up(tstar(hand_draws(sizes)["tier-a"], covered), 0.85)
    assert out["H2"]["label"] == "not supported"


def test_h2_equal_to_the_bound_is_not_supported():
    tier_a = make_estate("tier-a", with_broken(10, 3))  # exactly 17 of 20 configs are covered

    out = stats(world({"tier-a": tier_a}))

    reported = component(out, "H2", "tier-a")
    assert reported["estimate"] == 0.85 and reported["bound"] == 0.85
    assert not reported["favourable"]
    assert out["H2"]["label"] == "not supported"


def test_h2_inconclusive_when_the_estimate_is_favourable_and_the_adjusted_p_is_above_alpha():
    tier_a = make_estate("tier-a", with_broken(10, 2))  # 18 of 20 configs are covered

    out = stats(world({"tier-a": tier_a}))

    reported = component(out, "H2", "tier-a")
    assert reported["estimate"] == pytest.approx(0.9) and reported["favourable"]
    covered = [[0.0, 1.0] if i < 2 else [1.0, 1.0] for i in range(10)]
    sizes = {**SIZES_12, "tier-a": 10}
    assert reported["p"] == p_up(tstar(hand_draws(sizes)["tier-a"], covered), 0.85)
    assert reported["p"] > 0.2
    assert out["H2"]["p"] == reported["p"]
    assert out["H2"]["adjusted_p"] > DOCUMENT.confirmatory_tests.familywise_alpha
    assert out["H2"]["label"] == "inconclusive" and out["H2"]["p_is_one_because"] == []


def test_h2_with_nine_families_is_inconclusive_with_p_one_and_still_reports_the_estimate():
    out = stats(world({"tier-a": make_estate("tier-a", uniform(9))}))

    assert out["H2"]["p"] == 1.0 and out["H2"]["label"] == "inconclusive"
    assert len(out["H2"]["p_is_one_because"]) == 1
    reason = out["H2"]["p_is_one_because"][0]
    assert "tier-a" in reason and "9 families" in reason
    reported = component(out, "H2", "tier-a")
    assert reported["estimate"] == 1.0 and reported["families"] == 9
    assert out["holm"]["p"]["H2"] == 1.0


def test_h2_on_mrms_tests_the_signed_reading_and_reports_the_absolute_one_without_a_p_value():
    # f00 config 0 has an error 5 below its prediction: covered when signed, not when absolute.
    # f01 config 0 has an error 5 above it: covered under neither. The calibrated value is 0.5.
    configs = uniform(12)
    configs[0] = dataclasses.replace(configs[0], excess=-5.0)
    configs[2] = dataclasses.replace(configs[2], excess=5.0)

    out = stats(world({"mrms": make_estate("mrms", configs)}))

    reported = component(out, "H2", "mrms")
    assert reported["score"] == "locally_weighted" and reported["reading"] == "signed"
    assert reported["calibrated_value"] == 0.5
    assert reported["estimate"] == pytest.approx(23 / 24)
    covered = [[1.0, 1.0], [0.0, 1.0]] + [[1.0, 1.0]] * 10
    assert reported["p"] == p_up(tstar(hand_draws(SIZES_12)["mrms"], covered), 0.85)
    absolute = out["H2"]["reported"]["mrms"]["absolute_reading"]
    assert absolute == {"estimate": pytest.approx(22 / 24), "p": None, "tested": False}
    # Only the signed reading is a component, so only it enters the maximum and Holm.
    assert [c["estate"] for c in out["H2"]["components"]] == ESTATES
    assert out["H2"]["p"] == max(c["p"] for c in out["H2"]["components"])
    assert "absolute_reading" not in out["H2"]["reported"]["tier-a"]
    assert "absolute_reading" not in out["H2"]["reported"]["imerg"]
    assert component(out, "H2", "tier-a")["score"] == "cqr"


def test_h2_reports_the_family_unit_as_read_and_computes_nothing_from_it():
    out = stats(world())

    for estate in ESTATES:
        assert out["H2"]["reported"][estate]["family_unit"] == {
            "value": 1.5,
            "families": 12,
            "tested": False,
        }


# --- H3 ----------------------------------------------------------------------------------


def levels_of(out: dict, estate: str) -> list[dict]:
    return [c for c in out["H3"]["components"] if c["estate"] == estate]


def test_h3_not_supported_when_the_rate_is_above_the_bound():
    out = stats(world({"tier-a": make_estate("tier-a", with_broken(10, 5))}))  # 5 of 20

    levels = levels_of(out, "tier-a")
    assert [c["estimate"] for c in levels] == [0.25, 0.25, 0.25]
    assert not any(c["favourable"] for c in levels)
    assert out["H3"]["label"] == "not supported"


def test_h3_equal_to_the_bound_is_not_supported():
    out = stats(world({"tier-a": make_estate("tier-a", with_broken(10, 3))}))  # 3 of 20

    levels = levels_of(out, "tier-a")
    assert [c["estimate"] for c in levels] == [0.15, 0.15, 0.15]
    assert all(c["bound"] == 0.15 and not c["favourable"] for c in levels)
    assert out["H3"]["label"] == "not supported"


def test_h3_inconclusive_when_the_rate_is_favourable_and_the_adjusted_p_is_above_alpha():
    out = stats(world({"tier-a": make_estate("tier-a", with_broken(10, 2))}))  # 2 of 20

    levels = levels_of(out, "tier-a")
    broke = [[1.0, 0.0] if i < 2 else [0.0, 0.0] for i in range(10)]
    sizes = {**SIZES_12, "tier-a": 10}
    expected = p_down(tstar(hand_draws(sizes)["tier-a"], broke), 0.15)
    assert [c["estimate"] for c in levels] == pytest.approx([0.1, 0.1, 0.1])
    assert all(c["favourable"] and c["p"] == expected for c in levels)
    assert expected > 0.2
    assert out["H3"]["adjusted_p"] > DOCUMENT.confirmatory_tests.familywise_alpha
    assert out["H3"]["label"] == "inconclusive"


def test_h3_with_nine_families_is_inconclusive_with_p_one():
    out = stats(world({"tier-a": make_estate("tier-a", uniform(9))}))

    assert out["H3"]["p"] == 1.0 and out["H3"]["label"] == "inconclusive"
    reasons = out["H3"]["p_is_one_because"]
    assert any("tier-a" in reason and "9 families" in reason for reason in reasons)


def test_h3_with_every_level_of_an_estate_vacuous_is_inconclusive_with_p_one():
    mrms = make_estate("mrms", uniform(12), margins=("inf", "inf", "inf"))

    out = stats(world({"mrms": mrms}))

    levels = levels_of(out, "mrms")
    assert all(c["vacuous"] and c["margin"] == "inf" for c in levels)
    assert all(c["estimate"] is None and c["p"] is None for c in levels)
    assert out["H3"]["p_is_one_because"] == ["mrms: every level is vacuous"]
    assert out["H3"]["p"] == 1.0 and out["H3"]["label"] == "inconclusive"
    json.dumps(out, allow_nan=False)


def test_an_infinite_margin_is_vacuous_and_leaves_the_other_levels_in_the_maximum():
    tier_a = make_estate("tier-a", uniform(12), margins=("inf", 0.1, 0.1))

    out = stats(world({"tier-a": tier_a}))

    levels = levels_of(out, "tier-a")
    assert [c["vacuous"] for c in levels] == [True, False, False]
    assert levels[0]["execution_share"] == 0.0
    assert levels[0]["vacuous_reasons"][0] == "the margin is infinite"
    assert out["H3"]["p_is_one_because"] == []
    assert out["H3"]["p"] == pytest.approx(P_BEST) and out["H3"]["label"] == "supported"


def _share(executed: int) -> list[Cfg]:
    """1000 configs in 40 families; ``executed`` of them have a supported row."""
    owners = [family for family in families(40) for _ in range(25)]
    return [Cfg(f, kind="good" if i < executed else "validate") for i, f in enumerate(owners)]


def test_an_execution_share_of_049_is_vacuous_and_005_is_not():
    below = stats(world({"tier-a": make_estate("tier-a", _share(49))}))
    at = stats(world({"tier-a": make_estate("tier-a", _share(50))}))

    assert [c["execution_share"] for c in levels_of(below, "tier-a")] == [0.049] * 3
    assert all(c["vacuous"] for c in levels_of(below, "tier-a"))
    assert below["H3"]["p_is_one_because"] == ["tier-a: every level is vacuous"]
    assert [c["execution_share"] for c in levels_of(at, "tier-a")] == [0.05] * 3
    assert not any(c["vacuous"] for c in levels_of(at, "tier-a"))
    assert at["H3"]["p_is_one_because"] == [] and at["H3"]["label"] == "supported"


def test_h3_uses_the_raw_loss_at_the_fixed_margin_and_not_the_monotone_loss():
    # f02's first config: at the fixed margin 0.1 the nearest row (headroom 0.3) is supported
    # and does not break, so the raw loss is 0. At 0.5 it is not, the bilinear row (headroom 5)
    # is executed and breaks, so the raw loss there is 1 and the monotone loss at 0.1 is 1.
    limit = math.log(LEVELS["tier-a"][0] + EPS)
    tricky = Cfg(
        "f02",
        errors={"bilinear": BROKEN_ERROR},
        q={"nearest": limit - 0.3, "bilinear": limit - 5.0, "conservative": 2.3},
    )
    configs = with_broken(10, 2)  # two broken configs: raw loss 1 at every margin
    configs[4] = tricky

    out = stats(world({"tier-a": make_estate("tier-a", configs)}))

    level_zero = levels_of(out, "tier-a")[0]
    assert level_zero["margin"] == 0.1
    assert level_zero["estimate"] == pytest.approx(2 / 20)  # raw: the two broken configs
    event = {"headroom": [0.3, 5.0, -4.0], "breaks": [False, True, False], "cost": [0, 1, 2]}
    arguments = {
        "headroom": np.array(event["headroom"]),
        "breaks": np.array(event["breaks"]),
        "cost": np.array(event["cost"]),
        "event_ids": np.array([0, 0, 0]),
        "margins": np.array([0.1, 0.5]),
    }
    assert risk_control.raw_event_losses(**arguments)[0].tolist() == [0.0, 1.0]
    assert risk_control.event_losses(**arguments)[0].tolist() == [1.0, 1.0]
    # With the monotone loss this level would read 3 of 20, which is the bound: not supported.
    assert level_zero["favourable"]


# --- Holm, labels and H4 -----------------------------------------------------------------


def test_holm_adjusts_planted_p_values_by_hand():
    # Sorted: H1 0.01 (x3 = 0.03), H3 0.03 (x2 = 0.06), H2 0.04 (x1 = 0.04, running max 0.06).
    adjusted = cs._holm({"H1": 0.01, "H2": 0.04, "H3": 0.03})

    assert adjusted == pytest.approx({"H1": 0.03, "H3": 0.06, "H2": 0.06})
    assert cs._holm({"H1": 0.5, "H2": 0.6, "H3": 1.0}) == {"H1": 1.0, "H2": 1.0, "H3": 1.0}
    # Equal p-values keep the document's order: H3 0.01 x3, then H1 0.2 x2, then H2 0.2 x1.
    assert cs._holm({"H1": 0.2, "H2": 0.2, "H3": 0.01}) == pytest.approx(
        {"H3": 0.03, "H1": 0.4, "H2": 0.4}
    )


def test_the_labels_follow_the_frozen_precedence():
    alpha = DOCUMENT.confirmatory_tests.familywise_alpha
    assert alpha == 0.05
    assert cs._label([], False, 0.03, alpha) == "supported"
    assert cs._label([], False, 0.05, alpha) == "supported"  # at most alpha
    assert cs._label([], False, 0.06, alpha) == "inconclusive"
    assert cs._label([], True, 0.001, alpha) == "not supported"
    assert cs._label(["too few families"], True, 0.001, alpha) == "inconclusive"
    assert cs._label(["too few families"], False, 0.001, alpha) == "inconclusive"


def test_h4_is_recorded_and_not_tested_and_is_outside_holm():
    out = stats(world())

    assert out["H4"]["tested"] is False and out["H4"]["in_holm_family"] is False
    assert out["H4"]["statistic"] == DOCUMENT.hypotheses[3].statistic
    assert "p" not in out["H4"] and "label" not in out["H4"] and "adjusted_p" not in out["H4"]
    assert set(out["holm"]["p"]) == {"H1", "H2", "H3"} == set(out["holm"]["adjusted_p"])
    assert out["holm"]["m"] == 3
    assert out["holm"]["familywise_alpha"] == DOCUMENT.confirmatory_tests.familywise_alpha


# --- the output --------------------------------------------------------------------------


def _striped(estate: str, broken: int | None = None) -> EstateInputs:
    """12 families of 2 configs, the odd ones in stratum b, the config ``broken`` broken."""
    configs = [
        dataclasses.replace(cfg, stratum="ab"[number % 2]) for number, cfg in enumerate(uniform(12))
    ]
    if broken is not None:
        configs[broken] = dataclasses.replace(configs[broken], kind="broken")
    return make_estate(estate, configs)


def test_the_output_is_plain_json_identical_on_a_second_call_and_holds_the_tables():
    given = world(
        {
            "tier-a": _striped("tier-a", broken=1),
            "mrms": _striped("mrms"),
            "imerg": make_estate("imerg", uniform(12), margins=(0.1, "inf", 0.1)),
        }
    )

    out = stats(given)

    text = json.dumps(out, allow_nan=False)
    assert json.loads(text) == out
    assert stats(given) == out
    table = out["descriptive"]["H1_family_table"]
    assert set(table) == {"tier-a", "imerg"}  # H1 is not declared on MRMS
    assert [row["family"] for row in table["tier-a"]] == families(12)
    assert table["tier-a"][0] == {
        "family": "f00",
        "complete_configs": 2,
        "baseline": pytest.approx(U),
        "expected_error": pytest.approx((2 * U + (BROKEN_ERROR - U)) / 2),
    }
    assert table["tier-a"][1] == {
        "family": "f01",
        "complete_configs": 2,
        "baseline": pytest.approx(U),
        "expected_error": pytest.approx(2 * U),
    }
    strata = out["descriptive"]["strata"]
    assert set(strata) == set(ESTATES)
    assert set(strata["tier-a"]) == {"a", "b"}
    assert strata["tier-a"]["a"]["configs"] == 12
    assert strata["tier-a"]["a"]["H2_coverage"] == 1.0
    assert strata["tier-a"]["a"]["H3_rates"] == {"0": 0.0, "1": 0.0, "2": 0.0}
    assert strata["tier-a"]["a"]["H1_gaps"] == {
        "complete_configs": 12,
        "baseline": pytest.approx(U),
        "expected_error": pytest.approx(2 * U),
    }
    assert strata["tier-a"]["b"]["H2_coverage"] == pytest.approx(11 / 12)
    assert strata["tier-a"]["b"]["H3_rates"] == pytest.approx({str(i): 1 / 12 for i in range(3)})
    assert strata["tier-a"]["b"]["H1_gaps"]["baseline"] == pytest.approx(U)
    assert "H1_gaps" not in strata["mrms"]["a"]
    assert strata["imerg"]["a"]["H3_rates"]["1"] is None  # the level whose margin is infinite


# --- the input is validated --------------------------------------------------------------


def _replaced(estate: str, **fields) -> dict:
    given = world()
    given[estate] = dataclasses.replace(given[estate], **fields)
    return given


def test_an_input_whose_index_is_not_aligned_is_refused_before_any_draw(made):
    stratum = world()["tier-a"].stratum.copy()
    stratum.index = stratum.index + 1

    with pytest.raises(ValueError, match="stratum is not aligned"):
        stats(_replaced("tier-a", stratum=stratum))

    assert made == []


def test_a_routing_that_names_a_method_a_config_has_no_row_for_is_refused(made):
    incomplete = [Cfg(f, methods=NO_CONSERVATIVE) for f in families(12) for _ in range(2)]
    to_conservative = {"rung:0": lambda number, cfg: "conservative"}
    tier_a = make_estate("tier-a", incomplete, routes=to_conservative)

    with pytest.raises(ValueError, match="routing 'rung:0'.*no row"):
        stats(world({"tier-a": tier_a}))

    assert made == []


def test_routings_must_hold_the_rungs_seeds():
    given = world()
    routings = dict(given["imerg"].routings)
    del routings["rung:2"]

    with pytest.raises(ValueError, match="the routings are"):
        stats(_replaced("imerg", routings=routings))


def test_routings_are_refused_where_h1_is_not_declared():
    with pytest.raises(ValueError, match="H1 is not declared"):
        stats(_replaced("mrms", routings=world()["tier-a"].routings))


def test_the_baseline_routing_must_send_every_config_to_the_fixed_method():
    tier_a = make_estate("tier-a", uniform(12), routes={"baseline": "nearest"})

    with pytest.raises(ValueError, match="baseline routing"):
        stats(world({"tier-a": tier_a}))


def test_a_phase_4_record_without_its_margins_is_refused():
    record = {"corrections": world()["tier-a"].record["corrections"]}

    with pytest.raises(ValueError, match="record lacks"):
        stats(_replaced("tier-a", record=record))


# --- the H3 losses are attached to their own configs, and the record's numbers are checked ---


def _resolved_tier_a() -> cs._Estate:
    # One broken config, in the first family: a family-specific loss.
    given = make_estate("tier-a", with_broken(12, 1))
    return cs._resolve("tier-a", given, REAL_RNG(SEED).integers(0, 12, size=(B, 12)))


def test_h3_attaches_each_loss_to_its_own_family_whatever_the_order_of_the_estates_configs():
    estate = _resolved_tier_a()
    # The same estate with its configs, families and strata listed in the opposite order.
    reversed_estate = dataclasses.replace(
        estate,
        configs=estate.configs[::-1],
        family_of=estate.family_of[::-1],
        stratum_of=estate.stratum_of[::-1],
    )

    straight = cs._h3(DOCUMENT, estate, 0.15)
    flipped = cs._h3(DOCUMENT, reversed_estate, 0.15)

    for level, other in zip(straight["losses"], flipped["losses"], strict=True):
        assert level.tolist() == other.tolist()[::-1]
    for level in straight["components"]:
        match = flipped["components"][level["level"]]
        assert match["estimate"] == level["estimate"]
        assert match["p"] == level["p"]


def test_h3_refuses_losses_whose_events_are_not_the_estates_configs():
    estate = _resolved_tier_a()
    ids = pd.Index(["x" + str(i) for i in range(len(estate.configs))])

    with pytest.raises(ValueError, match="not the estate's configs"):
        cs._h3(DOCUMENT, dataclasses.replace(estate, configs=ids), 0.15)


@pytest.mark.parametrize("field", ["family", "families"])
@pytest.mark.parametrize("bad", ["missing", "text", None, float("nan")])
def test_a_record_whose_family_correction_or_count_is_not_a_number_is_refused(field, bad):
    given = world()["tier-a"]
    corrections = json.loads(json.dumps(given.record["corrections"]))
    entry = corrections["0.9"][CHOSEN["tier-a"]]
    if bad == "missing":
        del entry[field]
    else:
        entry[field] = bad
    record = {**given.record, "corrections": corrections}

    with pytest.raises(ValueError):
        stats(_replaced("tier-a", record=record))
