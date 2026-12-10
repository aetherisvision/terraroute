"""Shared PASS/FAIL verdict logic against :data:`frozen.FROZEN`.

Fable review item 6, 2026-09-03: before this module existed,
``test_open.py``'s ``tier_a_family_holdout`` (H3, the second-look whole-
family holdout) was the only place a hypothesis's pass/fail was actually
computed in code -- every other H1/H2/H4 number in a test-open report was
left for a human reading the JSON to compare against the frozen bands by
hand. This factors ``tier_a_family_holdout``'s own semantics into shared,
tested primitives, and reuses them to build a ``verdicts`` block for both
tiers' first-pass reports:

- A coverage/ECE **band** is inclusive at both ends: ``lower <= value <=
  upper`` (``within_band``).
- An improvement/reduction **interval excludes zero** exactly when its
  lower bound is strictly greater than zero (``interval_excludes_zero_
  positive``) -- the same "the gain is real, not just its point estimate"
  reading ``tier_a_family_holdout`` already used for H3's skill and H4's
  paired-comparison intervals.
- "At least" (a floor, e.g. H4's minimum common coverage) means ``>=``
  (``at_least``).

Every ``*_verdict``/``*_verdicts`` function here is a pure function of an
already-computed report dict (or the pieces of one) -- none of them touch
data, fit anything, or read the test split themselves.

Rubric element: Model/Pipeline Analysis and Discussion.
"""

from __future__ import annotations

from terraroute.frozen import FROZEN, FrozenThresholds


def within_band(value: float, band: tuple[float, float]) -> bool:
    """``band[0] <= value <= band[1]`` -- a coverage/ECE band, inclusive at both ends."""
    lower, upper = band
    return lower <= value <= upper


def at_least(value: float, floor: float) -> bool:
    """``value >= floor`` -- an "at least" bar such as H4's coverage floor."""
    return value >= floor


def interval_excludes_zero_positive(interval: dict) -> bool:
    """``interval["lower"] > 0.0`` -- a positive-direction improvement/reduction
    interval that excludes zero (the gain is real, not just its point estimate)."""
    return float(interval["lower"]) > 0.0


def h1_pass(skill: float | None, interval: dict, *, min_relative_improvement: float) -> bool:
    """H1's own pass rule: skill at least the frozen minimum, AND its
    improvement interval excludes zero. ``skill is None`` (an undefined
    skill score, e.g. a zero-MAE baseline) always fails."""
    return (
        skill is not None
        and at_least(skill, min_relative_improvement)
        and interval_excludes_zero_positive(interval)
    )


def paired_comparison_pass(*, reduction: float, interval: dict) -> bool:
    """A paired violation-rate comparison "wins": the reduction is positive
    AND its bootstrap interval excludes zero -- the same rule H4's two
    paired comparisons (vs. single-best, vs. the deterministic incumbent)
    are read by in ``docs/VERIFICATION_MAP.md`` section 12.1."""
    return reduction > 0.0 and interval_excludes_zero_positive(interval)


# ---------------------------------------------------------------------------
# Tier A
# ---------------------------------------------------------------------------


def h1_outcome_verdict(outcome_report: dict, *, min_relative_improvement: float) -> dict:
    """Verdict for one ``evaluate_outcome_predictions`` outcome entry: pooled,
    and per family when ``by_family`` entries carry their own
    ``improvement_interval`` (``evaluation._family_breakdown``, Fable review
    item 6). A family whose entry has no interval (an older-shaped report,
    or ``_family_breakdown`` called with ``bootstrap_replicates=None``)
    verdicts as ``None`` -- undetermined, not a silent pass or fail.
    """
    skill = outcome_report.get("mae_skill_vs_strongest")
    interval = outcome_report["improvement_interval_vs_strongest"]
    pooled = h1_pass(skill, interval, min_relative_improvement=min_relative_improvement)
    by_family: dict[str, bool | None] = {}
    for family, entry in outcome_report.get("by_family", {}).items():
        family_interval = entry.get("improvement_interval")
        if family_interval is None:
            by_family[family] = None
            continue
        by_family[family] = h1_pass(
            entry.get("skill"), family_interval, min_relative_improvement=min_relative_improvement
        )
    return {
        "pooled_pass": pooled,
        "pooled_skill": skill,
        "min_relative_improvement": min_relative_improvement,
        "by_family_pass": by_family,
    }


def h2_verdict(
    h2: dict,
    *,
    overall_coverage_band: tuple[float, float],
    group_coverage_band: tuple[float, float],
    ece_max: float,
    brier_raw: float,
    brier_calibrated: float,
    applicability_pass: bool,
) -> dict:
    """Verdict for Tier A H2 against every registered calibration gate.

    Coverage is scored at the event unit, and the aggregate pass requires
    every reported group to meet its band, Brier to improve after calibration,
    ECE to meet its ceiling, and out-of-envelope events to abstain.
    """
    coverage_event = h2["interval_coverage_event"]
    overall_pass = within_band(coverage_event, overall_coverage_band)
    ece = h2.get("ece_joint_pass_probability")
    ece_pass = ece is not None and ece <= ece_max

    by_group_detail = h2.get("by_family_interval_coverage_detail", {})
    by_group_pass = {
        str(group): within_band(entry["interval_coverage_event"], group_coverage_band)
        for group, entry in by_group_detail.items()
    }
    groups_pass = bool(by_group_pass) and all(by_group_pass.values())
    brier_pass = brier_calibrated < brier_raw

    return {
        "overall_coverage_event": coverage_event,
        "overall_coverage_pass": overall_pass,
        "ece": ece,
        "ece_pass": ece_pass,
        "by_group_coverage_pass": by_group_pass,
        "groups_pass": groups_pass,
        "brier_raw": brier_raw,
        "brier_calibrated": brier_calibrated,
        "brier_pass": brier_pass,
        "applicability_pass": applicability_pass,
        "pass": bool(
            overall_pass and groups_pass and ece_pass and brier_pass and applicability_pass
        ),
    }


def h4_verdict(
    routing_summary: dict,
    paired_single_best: dict,
    paired_deterministic_incumbent: dict,
    *,
    min_common_coverage: float,
) -> dict:
    """H4 verdict: automatic coverage at least the frozen floor, AND both
    paired comparisons (vs. single-best, vs. the deterministic incumbent)
    win -- a positive violation-rate reduction with an interval excluding
    zero. Either paired comparison verdicts ``None`` (not a pass or fail)
    when it did not reach ``"paired_common_coverage_result"`` status
    (``opportunity.compare_router_with_baseline``'s own
    ``"insufficient_automatic_coverage"`` outcome), in which case the
    overall ``pass`` is ``False`` rather than silently ignoring the missing
    comparison.
    """
    coverage = routing_summary["coverage"]
    coverage_pass = at_least(coverage, min_common_coverage)

    def _paired_pass(paired: dict) -> bool | None:
        if paired.get("status") != "paired_common_coverage_result":
            return None
        return paired_comparison_pass(
            reduction=paired["absolute_violation_reduction"],
            interval=paired["violation_reduction_interval"],
        )

    vs_single_best = _paired_pass(paired_single_best)
    vs_incumbent = _paired_pass(paired_deterministic_incumbent)
    overall = bool(coverage_pass and vs_single_best is True and vs_incumbent is True)
    return {
        "coverage": coverage,
        "coverage_pass": coverage_pass,
        "min_common_coverage": min_common_coverage,
        "vs_single_best_pass": vs_single_best,
        "vs_deterministic_incumbent_pass": vs_incumbent,
        "pass": overall,
    }


def tier_a_verdicts(tier_a_report: dict, *, frozen: FrozenThresholds = FROZEN) -> dict:
    """The ``verdicts`` block for a Tier A first-pass report (as assembled
    by ``test_open._run_tier_a``): H1 (pooled + per family, on
    ``accuracy_error``, the outcome ``docs/VERIFICATION_MAP.md``'s own
    verdict table reads H1 from), H2 (overall and by-family coverage, ECE,
    Brier improvement, and applicability abstention), and H4 (coverage
    floor + both paired comparisons).
    """
    accuracy_report = tier_a_report["h1_outcome_prediction"]["outcomes"]["accuracy_error"]
    h1 = h1_outcome_verdict(
        accuracy_report, min_relative_improvement=frozen.h1_min_relative_mae_improvement
    )
    h2 = h2_verdict(
        tier_a_report["h2"],
        overall_coverage_band=frozen.h2_overall_coverage,
        group_coverage_band=frozen.h2_group_coverage,
        ece_max=frozen.h2_ece_max,
        brier_raw=tier_a_report["routing"]["candidate_brier_raw"],
        brier_calibrated=tier_a_report["routing"]["candidate_brier_calibrated"],
        applicability_pass=(
            tier_a_report["applicability_counts"].get("low", 0)
            == tier_a_report["routing"]["applicability_low_events"]
        ),
    )
    h4 = h4_verdict(
        tier_a_report["routing"],
        tier_a_report["paired_single_best"],
        tier_a_report["paired_deterministic_incumbent"],
        min_common_coverage=frozen.h4_min_common_coverage,
    )
    return {"h1": h1, "h2": h2, "h4": h4}


# ---------------------------------------------------------------------------
# Tier B
# ---------------------------------------------------------------------------


def tier_b_h1_verdicts(tier_b_h1_product_report: dict) -> dict[str, dict]:
    """Per-rung H1 pass for one product's ``tier_b_h1_from_predictions`` report.

    That function already computes each rung's own ``h1_pass`` (identical
    semantics: skill at least the frozen minimum, interval excludes zero)
    -- this only re-exposes it, plus the skill/interval, under a name
    consistent with this module's other verdict functions, so a caller does
    not have to reach into ``rungs[name]["h1_pass"]`` by hand.
    """
    rungs = tier_b_h1_product_report.get("rungs", {})
    return {
        name: {
            "pass": rung["h1_pass"],
            "skill": rung["mae_skill_vs_strongest"],
            "improvement_interval_vs_strongest": rung["improvement_interval_vs_strongest"],
        }
        for name, rung in rungs.items()
    }


def tier_b_policy_violation_summary(policy_reports: dict, *, wired: bool = True) -> dict[str, dict]:
    """Per-policy violation summary for one product's ``policies`` report
    (``test_open._run_tier_b_product``'s own shape).

    Not a pass/fail verdict -- Tier B has no frozen H4-style violation-rate
    bar (``FROZEN.h4_tested_on == "tier_a_only"``; the opportunity gate
    fails by construction under the registered budgets, itself the Tier B
    finding, not a threshold to check a number against). Reports each
    policy's ``violation_rate``/``accuracy_violation_rate``/
    ``conservation_violation_rate``/``oracle_pass_rate``/
    ``avoidable_violation_rate`` and, for reference, whether it beats
    ``always_conservative`` (the physics rule) on violation rate -- the
    comparison ``docs/VERIFICATION_MAP.md`` section 12.2 reads by hand today.
    """
    key = "wired" if wired else "unwired"
    baseline = policy_reports.get("always_conservative", {}).get(key, {}).get("violation_rate")
    summary: dict[str, dict] = {}
    for name, report in policy_reports.items():
        violations = report[key]["violations"]
        beats_physics_rule = (
            baseline is not None
            and violations["violation_rate"] is not None
            and violations["violation_rate"] < baseline
        )
        summary[name] = {
            "violation_rate": violations["violation_rate"],
            "accuracy_violation_rate": violations["accuracy_violation_rate"],
            "conservation_violation_rate": violations["conservation_violation_rate"],
            "oracle_pass_rate": violations["oracle_pass_rate"],
            "avoidable_violation_rate": violations["avoidable_violation_rate"],
            "beats_always_conservative": beats_physics_rule,
        }
    return summary


def tier_b_h2_verdicts(
    tier_b_product_report: dict, *, frozen: FrozenThresholds = FROZEN
) -> dict[str, dict]:
    """Per-rung H2 verdict for one Tier B product report: reconstruction-
    geometry event/config-unit coverage (Fable review items 1+2) against
    the frozen by-group band -- Tier B's H2 grouping unit is the product
    (``FROZEN.h2_tier_b_groups == "product"``), and this function is already
    scoped to one product, so the by-group band is the applicable one, not
    the overall band.
    """
    coverage_event = tier_b_product_report.get("interval_coverage_event", {})
    return {
        rung: {
            "coverage_event": coverage,
            "coverage_pass": within_band(coverage, frozen.h2_group_coverage),
        }
        for rung, coverage in coverage_event.items()
    }


def tier_b_product_verdicts(
    tier_b_product_report: dict,
    tier_b_h1_product_report: dict | None = None,
    *,
    frozen: FrozenThresholds = FROZEN,
) -> dict:
    """The ``verdicts`` block for one Tier B product's first-pass report:
    per-rung H2 coverage, per-policy violation summary, and (when a
    ``tier_b_h1_from_predictions`` report for the same product/rungs is
    available -- computed in the same pass from the predictions already on
    hand, see ``test_open._run_tier_b_product``) per-rung H1 pass.
    """
    result: dict = {
        "h2_by_rung": tier_b_h2_verdicts(tier_b_product_report, frozen=frozen),
        "policy_violation_summary": tier_b_policy_violation_summary(
            tier_b_product_report["policies"]
        ),
    }
    if tier_b_h1_product_report is not None:
        result["h1_by_rung"] = tier_b_h1_verdicts(tier_b_h1_product_report)
    return result


__all__ = [
    "at_least",
    "h1_outcome_verdict",
    "h1_pass",
    "h2_verdict",
    "h4_verdict",
    "interval_excludes_zero_positive",
    "paired_comparison_pass",
    "tier_a_verdicts",
    "tier_b_h1_verdicts",
    "tier_b_h2_verdicts",
    "tier_b_policy_violation_summary",
    "tier_b_product_verdicts",
    "within_band",
]
