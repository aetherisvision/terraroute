"""Tests for M3 rung 1: the Tier B deterministic physics-rules baseline."""

from __future__ import annotations

import pandas as pd
import pytest

from terraroute.tierb_policy import (
    TIERB_PHYSICS_RULE_METHOD,
    evaluate_tierb_fixed_method,
    evaluate_tierb_routing,
    route_with_applicability,
    tierb_oracle_best,
    tierb_physics_rule,
)


def _estate(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _config(config_id: str, resolution_ratio: float, rmses: dict[str, float]) -> list[dict]:
    return [
        {
            "config_id": config_id,
            "method": method,
            "rmse": rmse,
            "resolution_ratio": resolution_ratio,
        }
        for method, rmse in rmses.items()
    ]


def test_tierb_physics_rule_recommends_conservative():
    assert tierb_physics_rule() == "conservative" == TIERB_PHYSICS_RULE_METHOD


def test_tierb_oracle_best_picks_the_lowest_outcome_per_config():
    estate = _estate(
        [
            *_config("cfg-1", 2.0, {"nearest": 0.5, "bilinear": 0.2, "conservative": 0.5}),
            *_config("cfg-2", 2.0, {"nearest": 0.3, "bilinear": 0.4, "conservative": 0.1}),
        ]
    )

    oracle = tierb_oracle_best(estate, outcome="rmse")

    picked = dict(zip(oracle["config_id"], oracle["oracle_method"], strict=False))
    assert picked == {"cfg-1": "bilinear", "cfg-2": "conservative"}
    values = dict(zip(oracle["config_id"], oracle["oracle_rmse"], strict=False))
    assert values == {"cfg-1": 0.2, "cfg-2": 0.1}


def test_tierb_oracle_best_rejects_an_empty_estate():
    with pytest.raises(ValueError, match="non-empty"):
        tierb_oracle_best(pd.DataFrame(columns=["config_id", "method", "rmse"]))


def test_evaluate_tierb_fixed_method_scores_zero_regret_when_it_is_the_oracle():
    estate = _estate(
        [
            *_config("cfg-1", 2.0, {"nearest": 0.5, "bilinear": 0.2, "conservative": 0.9}),
            *_config("cfg-2", 2.0, {"nearest": 0.3, "bilinear": 0.1, "conservative": 0.9}),
        ]
    )

    result = evaluate_tierb_fixed_method(estate, method="bilinear", outcome="rmse")

    assert result["n_configs"] == 2
    assert result["mean_regret"] == pytest.approx(0.0)
    assert result["max_regret"] == pytest.approx(0.0)
    assert result["zero_regret_rate"] == pytest.approx(1.0)


def test_evaluate_tierb_fixed_method_scores_positive_regret_when_it_loses():
    estate = _estate(
        [
            *_config("cfg-1", 2.0, {"nearest": 0.5, "bilinear": 0.2, "conservative": 0.9}),
            *_config("cfg-2", 2.0, {"nearest": 0.3, "bilinear": 0.1, "conservative": 0.9}),
        ]
    )

    result = evaluate_tierb_fixed_method(estate, method="conservative", outcome="rmse")

    assert result["n_configs"] == 2
    assert result["mean_regret"] == pytest.approx(((0.9 - 0.2) + (0.9 - 0.1)) / 2)
    assert result["zero_regret_rate"] == pytest.approx(0.0)


def test_evaluate_tierb_fixed_method_credits_a_bit_exact_tie_with_the_oracle():
    # The real reconstruction estate's central degeneracy: conservative and
    # nearest are bit-exact identical (both provably reduce to
    # piecewise-constant injection under nested-block reconstruction; see
    # the module docstring). Rows are built nearest-first, matching the
    # real export order (_METHODS in data/products/common.py), so
    # tierb_oracle_best's idxmin labels "nearest" as oracle_method purely
    # because it sorts first among the tied minimum -- a naive
    # method-identity match rate would then score conservative as *never*
    # matching the oracle despite achieving the exact same value on every
    # config. zero_regret_rate must credit both tied winners equally.
    estate = _estate(
        [
            *_config("cfg-1", 2.0, {"nearest": 0.1, "bilinear": 0.4, "conservative": 0.1}),
            *_config("cfg-2", 2.0, {"nearest": 0.05, "bilinear": 0.2, "conservative": 0.05}),
        ]
    )

    oracle = tierb_oracle_best(estate, outcome="rmse")
    assert set(oracle["oracle_method"]) == {"nearest"}  # idxmin's tie-break, not "the" winner

    conservative_result = evaluate_tierb_fixed_method(estate, method="conservative", outcome="rmse")
    nearest_result = evaluate_tierb_fixed_method(estate, method="nearest", outcome="rmse")
    bilinear_result = evaluate_tierb_fixed_method(estate, method="bilinear", outcome="rmse")

    assert conservative_result["mean_regret"] == pytest.approx(0.0)
    assert conservative_result["zero_regret_rate"] == pytest.approx(1.0)
    assert nearest_result["zero_regret_rate"] == pytest.approx(1.0)
    assert bilinear_result["zero_regret_rate"] == pytest.approx(0.0)


def test_evaluate_tierb_fixed_method_excludes_shifted_geometry_by_default():
    estate = _estate(
        [
            *_config("shifted-cfg", 1.0, {"nearest": 0.5, "bilinear": 0.5, "conservative": 0.0001}),
            *_config("recon-cfg", 2.0, {"nearest": 0.3, "bilinear": 0.1, "conservative": 0.3}),
        ]
    )

    result = evaluate_tierb_fixed_method(estate, method="conservative", outcome="rmse")

    # Only the reconstruction-geometry config counts; the shifted config's
    # near-zero "conservative" rmse must not flatter the mean.
    assert result["n_configs"] == 1
    assert result["mean_regret"] == pytest.approx(0.3 - 0.1)


def test_evaluate_tierb_fixed_method_can_include_shifted_geometry_explicitly():
    estate = _estate(
        [
            *_config("shifted-cfg", 1.0, {"nearest": 0.5, "bilinear": 0.5, "conservative": 0.0001}),
            *_config("recon-cfg", 2.0, {"nearest": 0.3, "bilinear": 0.1, "conservative": 0.3}),
        ]
    )

    result = evaluate_tierb_fixed_method(
        estate, method="conservative", outcome="rmse", reconstruction_only=False
    )

    assert result["n_configs"] == 2


def test_evaluate_tierb_fixed_method_rejects_a_method_absent_from_the_estate():
    estate = _estate(_config("cfg-1", 2.0, {"nearest": 0.5, "bilinear": 0.2}))

    with pytest.raises(ValueError, match="conservative"):
        evaluate_tierb_fixed_method(estate, method="conservative", outcome="rmse")


def test_evaluate_tierb_fixed_method_rejects_an_incomplete_estate():
    # cfg-2 is missing its "conservative" row -- every real Tier B config
    # measures all three methods, so this must fail loud, not silently
    # drop the config from the comparison.
    estate = _estate(
        [
            *_config("cfg-1", 2.0, {"nearest": 0.5, "bilinear": 0.2, "conservative": 0.3}),
            {"config_id": "cfg-2", "method": "nearest", "rmse": 0.4, "resolution_ratio": 2.0},
            {"config_id": "cfg-2", "method": "bilinear", "rmse": 0.1, "resolution_ratio": 2.0},
        ]
    )

    with pytest.raises(ValueError, match="incomplete"):
        evaluate_tierb_fixed_method(estate, method="conservative", outcome="rmse")


def test_evaluate_tierb_routing_lets_different_configs_choose_different_methods():
    estate = _estate(
        [
            *_config("cfg-1", 2.0, {"nearest": 0.5, "bilinear": 0.2, "conservative": 0.9}),
            *_config("cfg-2", 2.0, {"nearest": 0.3, "bilinear": 0.1, "conservative": 0.05}),
        ]
    )
    chosen = pd.Series({"cfg-1": "bilinear", "cfg-2": "conservative"})

    result = evaluate_tierb_routing(estate, chosen, outcome="rmse")

    assert result["n_configs"] == 2
    assert result["mean_regret"] == pytest.approx(0.0)
    assert result["zero_regret_rate"] == pytest.approx(1.0)


def test_evaluate_tierb_routing_scores_regret_for_a_wrong_per_config_choice():
    estate = _estate(
        [
            *_config("cfg-1", 2.0, {"nearest": 0.5, "bilinear": 0.2, "conservative": 0.9}),
            *_config("cfg-2", 2.0, {"nearest": 0.3, "bilinear": 0.1, "conservative": 0.05}),
        ]
    )
    chosen = pd.Series({"cfg-1": "nearest", "cfg-2": "bilinear"})

    result = evaluate_tierb_routing(estate, chosen, outcome="rmse")

    assert result["mean_regret"] == pytest.approx(((0.5 - 0.2) + (0.1 - 0.05)) / 2)
    assert result["zero_regret_rate"] == pytest.approx(0.0)


def test_evaluate_tierb_routing_rejects_a_duplicated_config_id_in_chosen():
    estate = _estate(_config("cfg-1", 2.0, {"nearest": 0.5, "bilinear": 0.2, "conservative": 0.3}))
    chosen = pd.Series(["bilinear", "nearest"], index=["cfg-1", "cfg-1"])

    with pytest.raises(ValueError, match="exactly one method per config_id"):
        evaluate_tierb_routing(estate, chosen, outcome="rmse")


def test_evaluate_tierb_routing_rejects_chosen_pairs_absent_from_the_estate():
    estate = _estate(_config("cfg-1", 2.0, {"nearest": 0.5, "bilinear": 0.2, "conservative": 0.3}))
    chosen = pd.Series({"cfg-1": "some_method_never_measured"})

    with pytest.raises(ValueError, match="none of the chosen"):
        evaluate_tierb_routing(estate, chosen, outcome="rmse")


def test_evaluate_tierb_fixed_method_is_the_constant_special_case_of_routing():
    estate = _estate(
        [
            *_config("cfg-1", 2.0, {"nearest": 0.5, "bilinear": 0.2, "conservative": 0.9}),
            *_config("cfg-2", 2.0, {"nearest": 0.3, "bilinear": 0.1, "conservative": 0.05}),
        ]
    )
    fixed = evaluate_tierb_fixed_method(estate, method="bilinear", outcome="rmse")
    config_ids = estate["config_id"].unique()
    routed = evaluate_tierb_routing(
        estate, pd.Series("bilinear", index=pd.Index(config_ids, name="config_id")), outcome="rmse"
    )
    assert fixed == routed


def test_route_with_applicability_marks_low_configs_as_validate_first():
    chosen = pd.Series({"cfg-1": "nearest", "cfg-2": "bilinear", "cfg-3": "conservative"})
    scores = pd.DataFrame(
        {
            "config_id": ["cfg-1", "cfg-2", "cfg-3"],
            "applicability": ["high", "low", "high"],
        }
    )

    routed = route_with_applicability(chosen, scores)

    assert routed["cfg-1"] == "nearest"
    assert routed["cfg-2"] == "validate_first"
    assert routed["cfg-3"] == "conservative"


def test_route_with_applicability_leaves_configs_absent_from_scores_untouched():
    chosen = pd.Series({"cfg-1": "nearest", "cfg-2": "bilinear"})
    scores = pd.DataFrame({"config_id": ["cfg-1"], "applicability": ["low"]})

    routed = route_with_applicability(chosen, scores)

    assert routed["cfg-1"] == "validate_first"
    assert routed["cfg-2"] == "bilinear"


def test_route_with_applicability_requires_config_id_and_applicability_columns():
    chosen = pd.Series({"cfg-1": "nearest"})
    with pytest.raises(ValueError, match="applicability"):
        route_with_applicability(chosen, pd.DataFrame({"config_id": ["cfg-1"]}))


def test_evaluate_tierb_routing_excludes_abstained_configs_from_regret():
    estate = _estate(
        [
            *_config("cfg-1", 2.0, {"nearest": 0.5, "bilinear": 0.2, "conservative": 0.9}),
            *_config("cfg-2", 2.0, {"nearest": 0.3, "bilinear": 0.1, "conservative": 0.05}),
        ]
    )
    chosen = pd.Series({"cfg-1": "validate_first", "cfg-2": "bilinear"})

    result = evaluate_tierb_routing(estate, chosen, outcome="rmse")

    assert result["n_configs"] == 1
    assert result["n_routed"] == 1
    assert result["n_abstained"] == 1
    assert result["coverage"] == pytest.approx(0.5)
    # Only cfg-2 (bilinear=0.1 vs the oracle conservative=0.05) contributes.
    assert result["mean_regret"] == pytest.approx(0.1 - 0.05)
    assert result["zero_regret_rate"] == pytest.approx(0.0)


def test_evaluate_tierb_routing_all_method_input_unchanged_with_full_coverage():
    estate = _estate(
        [
            *_config("cfg-1", 2.0, {"nearest": 0.5, "bilinear": 0.2, "conservative": 0.9}),
            *_config("cfg-2", 2.0, {"nearest": 0.3, "bilinear": 0.1, "conservative": 0.05}),
        ]
    )
    chosen = pd.Series({"cfg-1": "bilinear", "cfg-2": "conservative"})

    result = evaluate_tierb_routing(estate, chosen, outcome="rmse")

    assert result["n_configs"] == 2
    assert result["n_routed"] == 2
    assert result["n_abstained"] == 0
    assert result["coverage"] == pytest.approx(1.0)
    # Identical to the pre-abstention values already asserted elsewhere.
    assert result["mean_regret"] == pytest.approx(0.0)
    assert result["zero_regret_rate"] == pytest.approx(1.0)


def test_evaluate_tierb_routing_still_rejects_a_config_missing_entirely_from_chosen():
    # cfg-2 is neither routed nor explicitly abstained -- a genuine
    # incompleteness, distinct from a deliberate "validate_first" entry.
    estate = _estate(
        [
            *_config("cfg-1", 2.0, {"nearest": 0.5, "bilinear": 0.2, "conservative": 0.9}),
            *_config("cfg-2", 2.0, {"nearest": 0.3, "bilinear": 0.1, "conservative": 0.05}),
        ]
    )
    chosen = pd.Series({"cfg-1": "bilinear"})

    with pytest.raises(ValueError, match="no matching chosen-method row"):
        evaluate_tierb_routing(estate, chosen, outcome="rmse")


# ---------------------------------------------------------------------------
# Fable review item 10, 2026-09-03: evaluate_tierb_routing and evaluate_
# tierb_violations now share one private abstention/merge helper
# (_tierb_routed_merge) -- this pins that both public functions still agree
# on n_routed/n_abstained/coverage for the identical (estate, chosen) input,
# which they would trivially do if their two independent copies ever drifted.
# ---------------------------------------------------------------------------


def test_routing_and_violations_agree_on_coverage_bookkeeping_with_abstention():
    from terraroute.tierb_budgets import (
        TierBBudgets,
        add_tierb_joint_pass,
    )
    from terraroute.tierb_policy import evaluate_tierb_violations

    estate = _estate(
        [
            *_config("cfg-1", 2.0, {"nearest": 0.5, "bilinear": 0.2, "conservative": 0.9}),
            *_config("cfg-2", 2.0, {"nearest": 0.3, "bilinear": 0.1, "conservative": 0.05}),
            *_config("cfg-3", 2.0, {"nearest": 0.4, "bilinear": 0.6, "conservative": 0.2}),
        ]
    )
    # Budget-violation columns evaluate_tierb_violations requires; rmse
    # itself as a stand-in "reference_scale" of 1.0 keeps accuracy_error ==
    # rmse, and semantics/conservation_defect_rel constant and passing.
    estate = estate.assign(
        accuracy_error=estate["rmse"],
        semantics="extensive",
        conservation_defect_rel=0.0,
    )
    scored = add_tierb_joint_pass(estate, TierBBudgets(accuracy=1.0, conservation=1.0))

    chosen = pd.Series({"cfg-1": "bilinear", "cfg-2": "validate_first", "cfg-3": "nearest"})

    routing = evaluate_tierb_routing(scored, chosen, outcome="rmse")
    violations = evaluate_tierb_violations(scored, chosen)

    assert routing["n_routed"] == violations["n_routed"] == 2
    assert routing["n_abstained"] == violations["n_abstained"] == 1
    assert routing["coverage"] == violations["coverage"] == pytest.approx(2 / 3)
