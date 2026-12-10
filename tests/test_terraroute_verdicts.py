"""Tests for the shared PASS/FAIL verdict logic (Fable review item 6,
2026-09-03). Entirely synthetic report dicts -- never touches real data,
a real model, or the test split.
"""

from __future__ import annotations

from terraroute.frozen import FrozenThresholds
from terraroute.verdicts import (
    at_least,
    h1_outcome_verdict,
    h1_pass,
    h2_verdict,
    h4_verdict,
    interval_excludes_zero_positive,
    paired_comparison_pass,
    tier_a_verdicts,
    tier_b_h1_verdicts,
    tier_b_policy_violation_summary,
    tier_b_product_verdicts,
    within_band,
)


def _interval(lower: float, upper: float = 1.0) -> dict:
    return {"lower": lower, "upper": upper, "confidence_level": 0.95}


# ---------------------------------------------------------------------------
# Primitives: band inclusive both ends, "excludes zero" means lower > 0,
# "at least" means >=.
# ---------------------------------------------------------------------------


def test_within_band_is_inclusive_at_both_ends():
    assert within_band(0.80, (0.80, 0.975)) is True
    assert within_band(0.975, (0.80, 0.975)) is True
    assert within_band(0.799, (0.80, 0.975)) is False
    assert within_band(0.976, (0.80, 0.975)) is False


def test_at_least_is_greater_or_equal():
    assert at_least(0.80, 0.80) is True
    assert at_least(0.7999, 0.80) is False


def test_interval_excludes_zero_positive_requires_strictly_positive_lower():
    assert interval_excludes_zero_positive(_interval(0.001)) is True
    assert interval_excludes_zero_positive(_interval(0.0)) is False
    assert interval_excludes_zero_positive(_interval(-0.001)) is False


def test_h1_pass_requires_skill_floor_and_interval_exclusion():
    assert h1_pass(0.36, _interval(0.01), min_relative_improvement=0.10) is True
    assert h1_pass(0.05, _interval(0.01), min_relative_improvement=0.10) is False  # skill too low
    assert h1_pass(0.36, _interval(-0.01), min_relative_improvement=0.10) is False  # includes zero
    assert h1_pass(None, _interval(0.01), min_relative_improvement=0.10) is False  # undefined skill


def test_paired_comparison_pass_requires_positive_reduction_and_interval():
    assert paired_comparison_pass(reduction=0.05, interval=_interval(0.01)) is True
    assert paired_comparison_pass(reduction=-0.01, interval=_interval(0.01)) is False
    assert paired_comparison_pass(reduction=0.05, interval=_interval(-0.01)) is False


# ---------------------------------------------------------------------------
# h1_outcome_verdict / h2_verdict / h4_verdict on hand-built report shapes.
# ---------------------------------------------------------------------------


def test_h1_outcome_verdict_pooled_and_per_family():
    outcome_report = {
        "mae_skill_vs_strongest": 0.36,
        "improvement_interval_vs_strongest": _interval(0.01),
        "by_family": {
            "affine": {"skill": -0.05, "improvement_interval": _interval(-0.01)},
            "pulse": {"skill": 0.38, "improvement_interval": _interval(0.02)},
            "no_interval": {"skill": 0.5},  # no improvement_interval key at all
        },
    }
    verdict = h1_outcome_verdict(outcome_report, min_relative_improvement=0.10)

    assert verdict["pooled_pass"] is True
    assert verdict["by_family_pass"]["affine"] is False
    assert verdict["by_family_pass"]["pulse"] is True
    assert verdict["by_family_pass"]["no_interval"] is None


def test_h2_verdict_overall_by_group_and_ece():
    h2 = {
        "interval_coverage_event": 0.945,
        "ece_joint_pass_probability": 0.020,
        "by_family_interval_coverage_detail": {
            "affine": {"interval_coverage_event": 1.000},
            "wave": {"interval_coverage_event": 0.847},
        },
    }
    verdict = h2_verdict(
        h2,
        overall_coverage_band=(0.85, 0.95),
        group_coverage_band=(0.80, 0.975),
        ece_max=0.05,
        brier_raw=0.09,
        brier_calibrated=0.08,
        applicability_pass=True,
    )

    assert verdict["overall_coverage_pass"] is True
    assert verdict["ece_pass"] is True
    assert verdict["brier_pass"] is True
    assert verdict["applicability_pass"] is True
    assert verdict["groups_pass"] is False
    assert verdict["pass"] is False
    # affine's 1.000 exceeds the 0.975 band ceiling (real over-coverage,
    # docs/VERIFICATION_MAP.md section 12.1's own finding) -- fails.
    assert verdict["by_group_coverage_pass"]["affine"] is False
    assert verdict["by_group_coverage_pass"]["wave"] is True


def test_h2_verdict_fails_overall_when_coverage_outside_band():
    h2 = {"interval_coverage_event": 0.63, "ece_joint_pass_probability": 0.02}
    verdict = h2_verdict(
        h2,
        overall_coverage_band=(0.85, 0.95),
        group_coverage_band=(0.80, 0.975),
        ece_max=0.05,
        brier_raw=0.09,
        brier_calibrated=0.08,
        applicability_pass=True,
    )
    assert verdict["overall_coverage_pass"] is False
    assert verdict["pass"] is False


def test_h2_verdict_requires_all_registered_gates():
    h2 = {
        "interval_coverage_event": 0.90,
        "ece_joint_pass_probability": 0.02,
        "by_family_interval_coverage_detail": {
            "front": {"interval_coverage_event": 0.90},
        },
    }
    verdict = h2_verdict(
        h2,
        overall_coverage_band=(0.85, 0.95),
        group_coverage_band=(0.80, 0.975),
        ece_max=0.05,
        brier_raw=0.08,
        brier_calibrated=0.08,
        applicability_pass=False,
    )
    assert verdict["groups_pass"] is True
    assert verdict["brier_pass"] is False
    assert verdict["applicability_pass"] is False
    assert verdict["pass"] is False


def test_h4_verdict_requires_coverage_floor_and_both_paired_wins():
    routing_summary = {"coverage": 0.85}
    paired_single_best = {
        "status": "paired_common_coverage_result",
        "absolute_violation_reduction": 0.05,
        "violation_reduction_interval": _interval(0.01),
    }
    paired_incumbent = {
        "status": "paired_common_coverage_result",
        "absolute_violation_reduction": 0.03,
        "violation_reduction_interval": _interval(0.005),
    }
    verdict = h4_verdict(
        routing_summary, paired_single_best, paired_incumbent, min_common_coverage=0.80
    )
    assert verdict["coverage_pass"] is True
    assert verdict["vs_single_best_pass"] is True
    assert verdict["vs_deterministic_incumbent_pass"] is True
    assert verdict["pass"] is True


def test_h4_verdict_fails_on_the_frozen_2026_09_03_numbers():
    # docs/VERIFICATION_MAP.md section 12.1's actual H4 result: coverage
    # 0.63 (floor 0.80), router worse than both fixed rules (negative
    # reduction, interval excludes zero on the "worse" side).
    routing_summary = {"coverage": 0.63}
    paired_single_best = {
        "status": "paired_common_coverage_result",
        "absolute_violation_reduction": -0.041,
        "violation_reduction_interval": {
            "lower": -0.076,
            "upper": -0.006,
            "confidence_level": 0.95,
        },
    }
    paired_incumbent = {
        "status": "paired_common_coverage_result",
        "absolute_violation_reduction": -0.073,
        "violation_reduction_interval": {
            "lower": -0.102,
            "upper": -0.044,
            "confidence_level": 0.95,
        },
    }
    verdict = h4_verdict(
        routing_summary, paired_single_best, paired_incumbent, min_common_coverage=0.80
    )
    assert verdict["coverage_pass"] is False
    assert verdict["vs_single_best_pass"] is False
    assert verdict["vs_deterministic_incumbent_pass"] is False
    assert verdict["pass"] is False


def test_h4_verdict_handles_insufficient_automatic_coverage_status():
    routing_summary = {"coverage": 0.10}
    insufficient = {"status": "insufficient_automatic_coverage"}
    verdict = h4_verdict(routing_summary, insufficient, insufficient, min_common_coverage=0.80)
    assert verdict["vs_single_best_pass"] is None
    assert verdict["vs_deterministic_incumbent_pass"] is None
    assert verdict["pass"] is False


# ---------------------------------------------------------------------------
# tier_a_verdicts on a full synthetic Tier A report shape.
# ---------------------------------------------------------------------------


def _synthetic_tier_a_report() -> dict:
    return {
        "h1_outcome_prediction": {
            "outcomes": {
                "accuracy_error": {
                    "mae_skill_vs_strongest": 0.36,
                    "improvement_interval_vs_strongest": _interval(0.01),
                    "by_family": {
                        "analytic_pulse": {"skill": 0.38, "improvement_interval": _interval(0.02)},
                    },
                }
            }
        },
        "h2": {
            "interval_coverage_event": 0.945,
            "ece_joint_pass_probability": 0.020,
            "by_family_interval_coverage_detail": {
                "analytic_pulse": {"interval_coverage_event": 0.90},
            },
        },
        "routing": {
            "coverage": 0.63,
            "candidate_brier_raw": 0.09,
            "candidate_brier_calibrated": 0.08,
            "applicability_low_events": 1,
        },
        "applicability_counts": {"low": 1},
        "paired_single_best": {
            "status": "paired_common_coverage_result",
            "absolute_violation_reduction": -0.041,
            "violation_reduction_interval": {
                "lower": -0.076,
                "upper": -0.006,
                "confidence_level": 0.95,
            },
        },
        "paired_deterministic_incumbent": {
            "status": "paired_common_coverage_result",
            "absolute_violation_reduction": -0.073,
            "violation_reduction_interval": {
                "lower": -0.102,
                "upper": -0.044,
                "confidence_level": 0.95,
            },
        },
    }


def test_tier_a_verdicts_reproduces_the_2026_09_03_headline():
    # H1 passes pooled; H2 passes every gate in this synthetic report; H4 fails.
    report = _synthetic_tier_a_report()
    verdicts = tier_a_verdicts(report, frozen=FrozenThresholds())

    assert verdicts["h1"]["pooled_pass"] is True
    assert verdicts["h2"]["pass"] is True
    assert verdicts["h4"]["pass"] is False
    assert verdicts["h4"]["coverage_pass"] is False


# ---------------------------------------------------------------------------
# Tier B verdicts.
# ---------------------------------------------------------------------------


def test_tier_b_h1_verdicts_surfaces_each_rungs_own_h1_pass():
    tier_b_h1_report = {
        "rungs": {
            "gam": {
                "h1_pass": True,
                "mae_skill_vs_strongest": 0.80,
                "improvement_interval_vs_strongest": _interval(0.01),
            },
            "gb": {
                "h1_pass": False,
                "mae_skill_vs_strongest": -0.10,
                "improvement_interval_vs_strongest": _interval(-0.01),
            },
        }
    }
    verdicts = tier_b_h1_verdicts(tier_b_h1_report)
    assert verdicts["gam"]["pass"] is True
    assert verdicts["gb"]["pass"] is False


def test_tier_b_policy_violation_summary_flags_beating_the_physics_rule():
    policy_reports = {
        "always_conservative": {
            "wired": {
                "violations": {
                    "violation_rate": 0.00,
                    "accuracy_violation_rate": 0.00,
                    "conservation_violation_rate": 0.00,
                    "oracle_pass_rate": 1.00,
                    "avoidable_violation_rate": 0.00,
                }
            },
        },
        "cnn": {
            "wired": {
                "violations": {
                    "violation_rate": 1.00,
                    "accuracy_violation_rate": 0.00,
                    "conservation_violation_rate": 1.00,
                    "oracle_pass_rate": 1.00,
                    "avoidable_violation_rate": 1.00,
                }
            },
        },
    }
    summary = tier_b_policy_violation_summary(policy_reports)
    assert summary["always_conservative"]["beats_always_conservative"] is False  # ties itself
    assert summary["cnn"]["beats_always_conservative"] is False  # 1.00 not < 0.00


def test_tier_b_product_verdicts_combines_h2_policy_and_h1():
    product_report = {
        "interval_coverage_event": {"gam": 1.0, "gb": 1.0, "cnn": 1.0},
        "policies": {
            "always_conservative": {
                "wired": {
                    "violations": {
                        "violation_rate": 0.00,
                        "accuracy_violation_rate": 0.00,
                        "conservation_violation_rate": 0.00,
                        "oracle_pass_rate": 1.00,
                        "avoidable_violation_rate": 0.00,
                    }
                },
            },
        },
    }
    h1_report = {
        "rungs": {
            "gam": {
                "h1_pass": True,
                "mae_skill_vs_strongest": 0.80,
                "improvement_interval_vs_strongest": _interval(0.01),
            }
        }
    }
    verdicts = tier_b_product_verdicts(product_report, h1_report, frozen=FrozenThresholds())
    # 1.0 exceeds the 0.975 band ceiling -- over-coverage, not a pass.
    assert verdicts["h2_by_rung"]["gam"]["coverage_pass"] is False
    assert "always_conservative" in verdicts["policy_violation_summary"]
    assert verdicts["h1_by_rung"]["gam"]["pass"] is True


def test_tier_b_product_verdicts_omits_h1_when_not_given():
    product_report = {
        "interval_coverage_event": {"gam": 0.5},
        "policies": {
            "always_conservative": {
                "wired": {
                    "violations": {
                        "violation_rate": 0.00,
                        "accuracy_violation_rate": 0.00,
                        "conservation_violation_rate": 0.00,
                        "oracle_pass_rate": 1.00,
                        "avoidable_violation_rate": 0.00,
                    }
                },
            },
        },
    }
    verdicts = tier_b_product_verdicts(product_report)
    assert "h1_by_rung" not in verdicts
    # 0.5 falls outside (0.80, 0.975) -> over/under-coverage flagged.
    assert verdicts["h2_by_rung"]["gam"]["coverage_pass"] is False
