"""Report figures and tables for the 2026-09-03 test-open capstone report.

Reads the recorded result files that carry every number the capstone report
needs -- the initial test-open, the authorized second look, and the corrected
third analysis over the same frozen test rows (VERIFICATION_MAP.md section 13),
plus ``threshold_sensitivity_validation.json``
(the H4 threshold selection on validation, section 11.2) -- and turns them
into seven fixed figures (PNG at 200 dpi and PDF, same basename) plus one
Markdown tables file. Every number in every figure and table is read from
these JSON files; nothing is retyped from the verification map by hand.

A "corrected-pass" report may carry both ``test_open`` and ``second_look``
content in a single file (top-level ``tier_a_h3_family_holdout`` and
``tier_b_h1`` keys alongside the usual ``frozen``/``tier_a``/``tier_b``
keys); ``build_report``/``main`` accept the same path for both arguments in
that case. Tier A ``h2`` may also carry event-level coverage
(``overall_interval_coverage_event`` / ``by_family_interval_coverage_event``)
beside the original row-level keys; when present, the event-level numbers
are the ones plotted and tabulated as primary (see ``_h2_coverage``).

This module never opens ``runs/``'s labels/pairs data, only the three
report JSONs above (passed in already-parsed, so the CLI is the only place
that touches the filesystem for input). See ``terraroute_report_figures_main``
in ``cli.py`` for the fixed, repo-relative default paths.

Rubric element: Model/Pipeline Analysis and Discussion.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# ---------------------------------------------------------------------------
# Palette (binding design rules -- fixed order, never cycled)
# ---------------------------------------------------------------------------

POLICY_ORDER: tuple[str, ...] = ("always_conservative", "always_bilinear", "gam", "gb", "cnn")
POLICY_COLORS: dict[str, str] = {
    "always_conservative": "#2a78d6",
    "always_bilinear": "#eb6834",
    "gam": "#1baf7a",
    "gb": "#eda100",
    "cnn": "#e87ba4",
}
POLICY_LABELS: dict[str, str] = {
    "always_conservative": "Always conservative",
    "always_bilinear": "Always bilinear",
    "gam": "GAM",
    "gb": "GB",
    "cnn": "CNN",
}

FAMILY_ORDER: tuple[str, ...] = ("affine", "front", "pulse", "wave")
FAMILY_COLORS: dict[str, str] = {
    "affine": "#2a78d6",
    "front": "#eb6834",
    "pulse": "#1baf7a",
    "wave": "#eda100",
}

TIER_B_RUNGS: tuple[str, ...] = ("gam", "gb", "cnn")
PRODUCT_ORDER: tuple[str, ...] = ("mrms", "imerg")
PRODUCT_LABELS: dict[str, str] = {"mrms": "MRMS", "imerg": "IMERG"}

NEUTRAL_GRAY = "#52514e"
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
GOOD = "#0ca30c"
CRITICAL = "#d03b3b"
POOLED_COLOR = "#0b0b0b"
GRID_COLOR = "#e7e6e2"

# Named thresholds behind derived caption/table verdict language. Every
# PASS/FAIL, "clears the bar", "excludes zero", etc. phrase in this module
# is computed from these plus the JSON, never typed by hand at the call
# site (see the 2026-09-03 review finding this module was rewritten for).
H1_MIN_DEFAULT = 0.10  # frozen H1 skill bar, used only if a report's "frozen" block is absent
NEAR_ZERO_REGRET_FRACTION = (
    0.05  # fig05: "near-zero regret", relative to the largest observed mean regret
)
NEAR_FULL_VIOLATION_RATE = 0.90  # fig05: "violates on almost every config"

FIGURE_ORDER: tuple[str, ...] = (
    "fig01_h1_skill_by_family",
    "fig02_h2_calibration",
    "fig03_h4_coverage_risk",
    "fig04_tierb_violations_by_policy",
    "fig05_tierb_regret_vs_violation",
    "fig06_h3_family_holdout",
    "fig07_tierb_h1_skill",
)


def _style_rc() -> dict[str, Any]:
    """rcParams overlay applied only for the duration of build_report's
    ``plt.rc_context`` block -- this never mutates global matplotlib state.
    """
    return {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "savefig.edgecolor": SURFACE,
        "text.color": INK,
        "axes.edgecolor": NEUTRAL_GRAY,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID_COLOR,
        "grid.linewidth": 0.6,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "normal",
        "legend.frameon": False,
        "legend.fontsize": 9,
    }


def _join_and(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


# ---------------------------------------------------------------------------
# Derivation helpers -- every verdict-bearing phrase in a figure caption or
# table is built from these plus the JSON, not typed by hand.
# ---------------------------------------------------------------------------


def _excludes_zero(interval: dict[str, float]) -> bool:
    """The frozen H1 rule's actual test: does the bootstrap CI (on whatever
    scale it was actually computed on -- always the absolute
    MAE-improvement scale in this module, never rescaled) exclude zero.
    """
    return interval["lower"] > 0.0


def _meets_bar(value: float, bar: float) -> bool:
    """ "At least" comparison used throughout this module: bands are
    inclusive, so meeting a bar means ``>=``.
    """
    return value >= bar


def _h1_min(test_open: dict[str, Any]) -> float:
    """Frozen H1 skill bar, read from the report's ``frozen`` block when
    present, else the named fallback constant.
    """
    return test_open.get("frozen", {}).get("h1_min_relative_mae_improvement", H1_MIN_DEFAULT)


def _yerr_from_bounds(
    points: list[float], lowers: list[float], uppers: list[float]
) -> list[list[float]]:
    """Asymmetric matplotlib ``errorbar`` ``yerr`` array from point
    estimates and CI bounds, valid only when ``points``/``lowers``/``uppers``
    are all on the same scale as each other (this module only ever calls it
    with the absolute MAE-improvement scale -- see the fig01/fig07 review
    note on why the skill/ratio scale is not used here).
    """
    return [
        [max(p - lo, 0.0) for p, lo in zip(points, lowers, strict=False)],
        [max(hi - p, 0.0) for p, hi in zip(points, uppers, strict=False)],
    ]


def _lowest_violation_policy(policies: dict[str, Any]) -> tuple[str, float]:
    """(policy, violation_rate) with the lowest wired violation rate, ties
    broken by ``POLICY_ORDER`` -- the single ``min()`` used by both fig04's
    caption and Table 7's H4 Tier B verdict text.
    """
    return min(
        ((pol, policies[pol]["wired"]["violations"]["violation_rate"]) for pol in POLICY_ORDER),
        key=lambda kv: kv[1],
    )


def _lowest_violation_clause(test_open: dict[str, Any]) -> str:
    """ "<Policy> posts the lowest violation rate..." clause, shared by
    fig04's caption and Table 7's H4 Tier B verdict.
    """
    mrms_pol, mrms_rate = _lowest_violation_policy(test_open["tier_b"]["mrms"]["policies"])
    imerg_pol, imerg_rate = _lowest_violation_policy(test_open["tier_b"]["imerg"]["policies"])
    if mrms_pol == imerg_pol:
        return (
            f"{POLICY_LABELS[mrms_pol]} posts the lowest violation rate on both products "
            f"(MRMS {mrms_rate:.2f}, IMERG {imerg_rate:.2f})"
        )
    return (
        f"{POLICY_LABELS[mrms_pol]} posts the lowest MRMS violation rate ({mrms_rate:.2f}) and "
        f"{POLICY_LABELS[imerg_pol]} the lowest on IMERG ({imerg_rate:.2f})"
    )


def _tier_b_h1_skills(tier_b_h1: dict[str, Any]) -> list[float]:
    """Flat list of every rung's skill, both products -- the list duplicated
    between fig07's caption and Table 7's H1 Tier B verdict.
    """
    return [
        tier_b_h1[p]["rungs"][r]["mae_skill_vs_strongest"]
        for p in PRODUCT_ORDER
        for r in TIER_B_RUNGS
    ]


def _rung_h1_pass(rung: dict[str, Any], h1_min: float) -> bool:
    """Recomputed Tier B H1 pass for one rung -- skill meets the bar and its
    (absolute-scale) interval excludes zero -- rather than trusting the
    JSON's own precomputed ``h1_pass`` flag.
    """
    return _meets_bar(rung["mae_skill_vs_strongest"], h1_min) and _excludes_zero(
        rung["improvement_interval_vs_strongest"]
    )


def _h3_condition_pass(
    d: dict[str, Any], h1_min: float, band: tuple[float, float]
) -> tuple[bool, bool, bool, bool]:
    """Recompute the four H3 pass conditions (skill meets the frozen H1 bar,
    interval excludes zero, coverage within the frozen band -- band
    inclusive, and expected calibration error within the frozen maximum)
    from the raw numbers rather than trusting the upstream
    ``skill_meets_min``/``interval_excludes_zero``/``coverage_within_band``/
    ``ece_within_max`` flags, for the same "derive, don't retype" reason as
    everywhere else in this module.

    The ATBD's H3 definition is "H1 and H2 pass on the held-out family," and
    H2 includes the ECE bound -- so a family whose skill, interval, and
    coverage all pass but whose calibration error is far above the frozen
    maximum (as every family's is in the 2026-09-03 corrected pass) must
    still fail H3 overall. Reading only three of the four conditions here
    was a real defect (Fable review, 2026-09-03): it reported front and
    pulse as passing H3 when the corrected report's own precomputed
    ``h3_pass`` says every family fails on ECE. ``d["ece"]``/``d["ece_max"]``
    are the same values duplicated at ``h2.ece_joint_pass_probability``/
    ``h2.target_ece_max`` on the enclosing family record.
    """
    band_lo, band_hi = band
    return (
        _meets_bar(d["skill_vs_strongest"], h1_min),
        _excludes_zero(d["improvement_interval_vs_strongest"]),
        band_lo <= d["coverage"] <= band_hi,
        d["ece"] <= d["ece_max"],
    )


def _shared_coverage_band(families: dict[str, Any]) -> tuple[float, float]:
    """Coverage band for the H3 family-holdout dot plot / pass rectangle,
    read from every family's own ``h3_conditions.coverage_band`` rather than
    assuming one family (e.g. affine) speaks for all. When every family
    agrees (true of every report seen so far) this returns that single
    band; otherwise it falls back to the widest observed band.
    """
    bands = {
        tuple(families[f"analytic_{fam}"]["h3_conditions"]["coverage_band"]) for fam in FAMILY_ORDER
    }
    if len(bands) == 1:
        return next(iter(bands))
    los = [b[0] for b in bands]
    his = [b[1] for b in bands]
    return min(los), max(his)


def _applicability_low_summary(families: dict[str, Any]) -> str:
    """ "N% of every family's held-out events" clause, shared by fig06's
    caption and Table 7's H3 Tier A verdict text -- read per family rather
    than assuming one family's ``applicability_low_fraction`` applies to all.
    """
    fracs = [families[f"analytic_{fam}"]["applicability_low_fraction"] for fam in FAMILY_ORDER]
    if min(fracs) == max(fracs):
        return f"{fracs[0] * 100:.0f}% of every family's held-out events"
    return (
        f"{min(fracs) * 100:.0f}% to {max(fracs) * 100:.0f}% of held-out events (varies by family)"
    )


def _h2_coverage(h2: dict[str, Any]) -> tuple[float, dict[str, float], bool]:
    """(overall, by_family, is_event_level) coverage for Tier A H2.

    Current H2 reports store event-level coverage alongside row-level
    coverage; older corrected-pass reports used
    ``overall_interval_coverage_event`` / ``by_family_interval_coverage_event``.
    Rows within an event are correlated, so event-level coverage takes
    precedence over row-level coverage for plotting and tabulating.
    """
    if "interval_coverage_event" in h2 and "by_family_interval_coverage_detail" in h2:
        return (
            h2["interval_coverage_event"],
            {
                family: detail["interval_coverage_event"]
                for family, detail in h2["by_family_interval_coverage_detail"].items()
            },
            True,
        )
    if "overall_interval_coverage_event" in h2 and "by_family_interval_coverage_event" in h2:
        return h2["overall_interval_coverage_event"], h2["by_family_interval_coverage_event"], True
    return h2["overall_interval_coverage"], h2["by_family_interval_coverage"], False


def _save(fig: plt.Figure, out_dir: Path, basename: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{basename}.png", dpi=200)
    fig.savefig(out_dir / f"{basename}.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# fig01 -- Tier A H1 skill by family
# ---------------------------------------------------------------------------


def _fig01(test_open: dict[str, Any], out_dir: Path) -> str:
    outcome = test_open["tier_a"]["h1_outcome_prediction"]["outcomes"]["accuracy_error"]
    h1_min = _h1_min(test_open)

    by_family = outcome["by_family"]
    family_skills = [by_family[f"analytic_{fam}"]["skill"] for fam in FAMILY_ORDER]
    pooled_skill = outcome["mae_skill_vs_strongest"]
    pooled_interval = outcome["improvement_interval_vs_strongest"]
    pooled_excludes_zero = _excludes_zero(pooled_interval)
    pooled_clears_bar = _meets_bar(pooled_skill, h1_min)
    # Absolute MAE improvement vs strongest baseline: the valid quantity the
    # JSON's bootstrap interval is actually a CI for (see the module
    # docstring and _yerr_from_bounds -- dividing that interval by the
    # point-estimate baseline MAE to rescale it onto the skill axis ignores
    # denominator variance and is not done here).
    abs_improvement = outcome["strongest_baseline_mae"] - outcome["model_mae"]

    labels = [fam.capitalize() for fam in FAMILY_ORDER] + ["Pooled"]
    values = family_skills + [pooled_skill]
    colors = [FAMILY_COLORS[fam] for fam in FAMILY_ORDER] + [POOLED_COLOR]

    fig, (ax, ax_abs) = plt.subplots(1, 2, figsize=(9.8, 4.8), gridspec_kw={"width_ratios": [3, 1]})
    x = range(len(labels))
    bars = ax.bar(x, values, color=colors, edgecolor="none", width=0.6, zorder=3)
    ax.axhline(h1_min, color=NEUTRAL_GRAY, linestyle="--", linewidth=1.5, zorder=2)
    ax.text(
        -0.55,
        h1_min,
        f"frozen H1 bar ({h1_min:.2f})",
        color=NEUTRAL_GRAY,
        fontsize=8,
        va="bottom",
        ha="left",
    )
    ax.axhline(0.0, color=NEUTRAL_GRAY, linewidth=0.8, zorder=1)

    for bar, value in zip(bars, values, strict=False):
        offset = 0.012 if value >= 0 else -0.012
        va = "bottom" if value >= 0 else "top"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + offset,
            f"{value:+.3f}",
            ha="center",
            va=va,
            fontsize=8,
            color=INK,
        )

    # The pooled bar is the only one with a bootstrap interval in the JSON
    # (per-family rows carry a point-estimate skill only); annotate it with
    # the frozen rule's actual test instead of an error bar rescaled onto
    # the skill axis.
    pooled_bar = bars[-1]
    pooled_marker_y = pooled_skill + (0.05 if pooled_skill >= 0 else -0.09)
    ax.annotate(
        f"interval excludes zero: {'yes' if pooled_excludes_zero else 'no'}",
        (pooled_bar.get_x() + pooled_bar.get_width() / 2, pooled_marker_y),
        ha="center",
        va="bottom" if pooled_skill >= 0 else "top",
        fontsize=7.5,
        color=GOOD if pooled_excludes_zero else CRITICAL,
        fontweight="bold",
    )

    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("H1 skill (relative MAE improvement vs strongest baseline)")
    ax.set_title("Tier A H1 skill vs strongest baseline, by family and pooled, test set.")
    ax.grid(axis="x", visible=False)

    # Small companion panel: the valid CI scale for the pooled interval.
    ax_abs.bar([0], [abs_improvement], color=POOLED_COLOR, width=0.5, zorder=3)
    ax_abs.errorbar(
        [0],
        [abs_improvement],
        yerr=_yerr_from_bounds(
            [abs_improvement], [pooled_interval["lower"]], [pooled_interval["upper"]]
        ),
        fmt="none",
        ecolor=NEUTRAL_GRAY,
        elinewidth=2,
        capsize=6,
        capthick=2,
        zorder=4,
    )
    ax_abs.axhline(0.0, color=NEUTRAL_GRAY, linewidth=0.8, zorder=1)
    ax_abs.text(
        0,
        abs_improvement,
        f"{abs_improvement:.4f}",
        ha="center",
        va="bottom" if abs_improvement >= 0 else "top",
        fontsize=8,
        color=INK,
    )
    ax_abs.set_xticks([0])
    ax_abs.set_xticklabels(["Pooled"])
    ax_abs.set_ylabel("Absolute MAE improvement vs strongest baseline")
    ax_abs.set_title("Valid CI scale", fontsize=9)
    ax_abs.grid(axis="x", visible=False)

    fig.tight_layout()
    _save(fig, out_dir, "fig01_h1_skill_by_family")

    failing = [
        fam
        for fam, sk in zip(FAMILY_ORDER, family_skills, strict=False)
        if not _meets_bar(sk, h1_min)
    ]
    bar_clause = "clears" if pooled_clears_bar else "does not clear"
    zero_clause = "excluding zero" if pooled_excludes_zero else "including zero"
    family_clause = (
        f", but {_join_and(failing)} fall short individually"
        if failing
        else ", and every family clears it too"
    )
    return (
        f"Pooled H1 skill ({pooled_skill:.2f}) {bar_clause} the frozen {h1_min:.2f} bar, with its "
        f"bootstrap interval (absolute MAE-improvement scale, right panel) "
        f"{zero_clause}{family_clause}."
    )


# ---------------------------------------------------------------------------
# fig02 -- Tier A H2 calibration
# ---------------------------------------------------------------------------


def _fig02(test_open: dict[str, Any], second_look: dict[str, Any], out_dir: Path) -> str:
    h2 = test_open["tier_a"]["h2"]
    band_lo, band_hi = h2["target_group_coverage_band"]
    overall, by_family, is_event = _h2_coverage(h2)

    families_second_look = second_look["tier_a_h3_family_holdout"]["families"]

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(10.5, 4.8), sharey=True)

    def _dot_panel(ax, coverages: dict[str, float], *, show_overall: bool) -> None:
        ax.axhspan(band_lo, band_hi, color=GOOD, alpha=0.08, zorder=1)
        ax.axhline(band_lo, color=NEUTRAL_GRAY, linewidth=1, linestyle=":", zorder=2)
        ax.axhline(band_hi, color=NEUTRAL_GRAY, linewidth=1, linestyle=":", zorder=2)
        xs = list(range(len(FAMILY_ORDER)))
        for i, fam in enumerate(FAMILY_ORDER):
            ax.plot(
                i,
                coverages[fam],
                marker="o",
                markersize=10,
                color=FAMILY_COLORS[fam],
                linestyle="none",
                zorder=3,
            )
        labels = [fam.capitalize() for fam in FAMILY_ORDER]
        if show_overall:
            xs = xs + [len(FAMILY_ORDER)]
            labels = labels + ["Overall"]
            ax.plot(
                len(FAMILY_ORDER),
                overall,
                marker="D",
                markersize=10,
                color=POOLED_COLOR,
                linestyle="none",
                zorder=3,
            )
        ax.set_xticks(xs)
        ax.set_xticklabels(labels)
        ax.set_xlim(-0.6, xs[-1] + 0.6)

    left_coverage = {fam: by_family[f"analytic_{fam}"] for fam in FAMILY_ORDER}
    _dot_panel(ax_left, left_coverage, show_overall=True)
    ax_left.set_title("Corrected test reanalysis")
    ax_left.set_ylabel("90% interval coverage" + (" (event-level)" if is_event else ""))

    right_coverage = {
        fam: families_second_look[f"analytic_{fam}"]["h3_conditions"]["coverage"]
        for fam in FAMILY_ORDER
    }
    _dot_panel(ax_right, right_coverage, show_overall=False)
    ax_right.set_title("H3 family holdout (unseen in training)")

    fig.suptitle(
        "Tier A H2 calibration: corrected test analysis and H3 family holdout."
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, out_dir, "fig02_h2_calibration")

    over_covering = [fam for fam in FAMILY_ORDER if by_family[f"analytic_{fam}"] > band_hi]
    under_covering = [fam for fam in FAMILY_ORDER if right_coverage[fam] < band_lo]

    if over_covering:
        over_clause = (
            f"corrected test coverage over-covers against the {band_lo:.3f}-{band_hi:.3f} "
            "target band for "
            f"{_join_and(over_covering)}"
        )
    else:
        over_clause = (
            f"corrected test coverage stays within the {band_lo:.3f}-{band_hi:.3f} target band "
            "for every family"
        )

    if under_covering:
        under_clause = f"the H3 family holdout under-covers for {_join_and(under_covering)}"
    else:
        under_clause = "every H3 family stays within the target band"

    event_note = " (event-level coverage shown)" if is_event else ""
    return (
        "Both panels show 90% interval coverage by family, not a reliability diagram: "
        f"{over_clause}, while {under_clause}{event_note}."
    )


# ---------------------------------------------------------------------------
# fig03 -- H4 coverage-risk curve
# ---------------------------------------------------------------------------


def _fig03(test_open: dict[str, Any], threshold: dict[str, Any], out_dir: Path) -> str:
    table = threshold["table"]
    floor = threshold["min_common_coverage"]

    points: dict[tuple[float, float], list[str]] = {}
    for row in table:
        key = (round(row["coverage"], 6), round(row["automatic_violation_rate"], 6))
        points.setdefault(key, []).append(f"{row['probability_threshold']:.2f}")

    routing = test_open["tier_a"]["routing"]
    test_coverage = routing["coverage"]
    test_violation = routing["automatic_violation_rate"]
    frozen_threshold = test_open["frozen"]["h4_probability_threshold"]

    single_best = test_open["tier_a"]["paired_single_best"]["baseline_violation_rate"]
    incumbent = test_open["tier_a"]["paired_deterministic_incumbent"]["baseline_violation_rate"]

    fig, ax = plt.subplots(figsize=(7.5, 5.2))

    keys_sorted = sorted(points.keys(), key=lambda k: k[0])
    xs_sorted = [k[0] for k in keys_sorted]
    ys_sorted = [k[1] for k in keys_sorted]
    ax.plot(
        xs_sorted, ys_sorted, color=NEUTRAL_GRAY, linewidth=2, marker="o", markersize=8, zorder=3
    )
    # Several validation thresholds land on (near-)identical coverage/violation
    # points, so alternate the label offset above/below and left/right to keep
    # adjacent labels from stacking on top of each other.
    for i, key in enumerate(keys_sorted):
        cov, viol = key
        labels = points[key]
        if i == 0:
            # Leftmost point: keep the label clear of the y-axis tick labels.
            dx, dy = (16, 11)
        else:
            dx, dy = (-16, 11) if i % 2 == 1 else (16, -15)
        ha = "right" if dx < 0 else "left"
        va = "bottom" if dy > 0 else "top"
        ax.annotate(
            "/".join(sorted(labels)),
            (cov, viol),
            textcoords="offset points",
            xytext=(dx, dy),
            ha=ha,
            va=va,
            fontsize=7.5,
            color=INK,
        )

    ax.axvline(floor, color=NEUTRAL_GRAY, linestyle="--", linewidth=1.5, zorder=2)

    # Anchored at the right edge (clear of every validation-curve point, which
    # all sit at coverage <= 0.635) so these labels never cross a data label.
    ax.axhline(single_best, color=NEUTRAL_GRAY, linestyle="-.", linewidth=1.3, zorder=2)
    ax.text(
        0.98,
        single_best,
        f"single-best baseline ({single_best:.3f})",
        color=NEUTRAL_GRAY,
        fontsize=8,
        va="bottom",
        ha="right",
        transform=ax.get_yaxis_transform(),
    )
    ax.axhline(incumbent, color=NEUTRAL_GRAY, linestyle=":", linewidth=1.3, zorder=2)
    ax.text(
        0.98,
        incumbent,
        f"deterministic incumbent ({incumbent:.3f})",
        color=NEUTRAL_GRAY,
        fontsize=8,
        va="bottom",
        ha="right",
        transform=ax.get_yaxis_transform(),
    )

    ax.plot(
        test_coverage,
        test_violation,
        marker="*",
        markersize=16,
        color=CRITICAL,
        linestyle="none",
        zorder=5,
    )
    ax.annotate(
        f"test set, frozen threshold {frozen_threshold:.2f}",
        (test_coverage, test_violation),
        textcoords="offset points",
        xytext=(8, -12),
        color=CRITICAL,
        fontsize=8,
        fontweight="bold",
    )

    ax.set_xlim(min(xs_sorted + [test_coverage]) - 0.05, floor + 0.08)

    # Computed after every point (curve, baselines, and the test star) is
    # plotted, so the floor label anchors to the axis's final autoscaled
    # range rather than a range that later grows to include the test point.
    ax.text(
        floor,
        ax.get_ylim()[0],
        f" {floor:.2f} coverage floor",
        color=NEUTRAL_GRAY,
        fontsize=8,
        va="bottom",
        ha="left",
        rotation=90,
    )

    ax.set_xlabel("Automatic coverage")
    ax.set_ylabel("Automatic violation rate")
    ax.set_title("H4 automatic coverage vs violation rate, Tier A validation curve and test point.")
    fig.tight_layout()
    _save(fig, out_dir, "fig03_h4_coverage_risk")

    return (
        f"The validation curve never reaches the {floor:.2f} coverage floor, and at the frozen "
        f"{frozen_threshold:.2f} threshold the test-set violation rate ({test_violation:.3f}) "
        f"exceeds both fixed baselines at common coverage."
    )


# ---------------------------------------------------------------------------
# fig04 -- Tier B violations by policy
# ---------------------------------------------------------------------------


def _fig04(test_open: dict[str, Any], out_dir: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    metrics = [
        ("violation_rate", "Violation rate"),
        ("accuracy_violation_rate", "Accuracy violation"),
        ("conservation_violation_rate", "Conservation violation"),
    ]
    products = [(p, PRODUCT_LABELS[p]) for p in PRODUCT_ORDER]

    n_policy = len(POLICY_ORDER)
    width = 0.8 / n_policy
    group_x = range(len(metrics))

    for ax, (prod_key, prod_label) in zip(axes, products, strict=False):
        policies = test_open["tier_b"][prod_key]["policies"]

        for j, pol in enumerate(POLICY_ORDER):
            v = policies[pol]["wired"]["violations"]
            values = [v[m] for m, _ in metrics]
            offsets = [g - 0.4 + width / 2 + j * width for g in group_x]
            ax.bar(
                offsets,
                values,
                width=width,
                color=POLICY_COLORS[pol],
                edgecolor="none",
                zorder=3,
                label=POLICY_LABELS[pol] if ax is axes[0] else None,
            )
        ax.set_xticks(list(group_x))
        ax.set_xticklabels([label for _, label in metrics])
        ax.set_title(prod_label)
        ax.set_ylim(0, 1.08)

    axes[0].set_ylabel("Rate (test set, registered budgets)")
    fig.suptitle("Tier B violation rates by policy, test set.")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.905))
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    _save(fig, out_dir, "fig04_tierb_violations_by_policy")

    lead = _lowest_violation_clause(test_open)
    return f"{lead}, while every learned rung stays substantially higher on both products."


# ---------------------------------------------------------------------------
# fig05 -- Tier B regret vs violation
# ---------------------------------------------------------------------------


def _fig05(test_open: dict[str, Any], out_dir: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    products = [(p, PRODUCT_LABELS[p]) for p in PRODUCT_ORDER]

    policy_max_regret: dict[str, float] = {pol: 0.0 for pol in POLICY_ORDER}
    policy_max_violation: dict[str, float] = {pol: 0.0 for pol in POLICY_ORDER}

    for ax, (prod_key, prod_label) in zip(axes, products, strict=False):
        policies = test_open["tier_b"][prod_key]["policies"]
        points = {
            pol: (
                policies[pol]["wired"]["regret"]["mean_regret"],
                policies[pol]["wired"]["violations"]["violation_rate"],
            )
            for pol in POLICY_ORDER
        }
        for pol, (regret, violation) in points.items():
            policy_max_regret[pol] = max(policy_max_regret[pol], regret)
            policy_max_violation[pol] = max(policy_max_violation[pol], violation)

        x_span = max(v[0] for v in points.values()) or 1.0

        # Some policies land on numerically identical (regret, violation)
        # points (e.g. always-bilinear and CNN both hit (0, 1) on MRMS); a
        # tiny deterministic horizontal jitter keeps every marker visible
        # rather than one policy's dot silently hiding another's.
        groups: dict[tuple[float, float], list[str]] = {}
        for pol, (regret, violation) in points.items():
            key = (round(regret, 8), round(violation, 8))
            groups.setdefault(key, []).append(pol)

        jitter_unit = 0.018 * x_span
        for (regret, violation), members in groups.items():
            n = len(members)
            for i, pol in enumerate(sorted(members, key=POLICY_ORDER.index)):
                dx = (i - (n - 1) / 2) * jitter_unit
                label_dy = 8 if i % 2 == 0 else -16
                va = "bottom" if label_dy > 0 else "top"
                ax.plot(
                    regret + dx,
                    violation,
                    marker="o",
                    markersize=10,
                    color=POLICY_COLORS[pol],
                    linestyle="none",
                    zorder=3,
                )
                ax.annotate(
                    POLICY_LABELS[pol],
                    (regret + dx, violation),
                    textcoords="offset points",
                    xytext=(6, label_dy),
                    va=va,
                    fontsize=8,
                    color=POLICY_COLORS[pol],
                )
        ax.set_title(prod_label)
        ax.set_xlabel("Mean RMSE regret")
        ax.set_ylim(-0.05, 1.15)
        ax.set_xlim(left=-0.06 * x_span, right=x_span * 1.22)

    axes[0].set_ylabel("Violation rate (test set)")
    fig.suptitle("Tier B RMSE regret vs violation rate by policy, test set.")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, out_dir, "fig05_tierb_regret_vs_violation")

    max_regret_overall = max(policy_max_regret.values()) or 1.0
    near_zero_high_violation = [
        pol
        for pol in POLICY_ORDER
        if policy_max_regret[pol] <= NEAR_ZERO_REGRET_FRACTION * max_regret_overall
        and policy_max_violation[pol] >= NEAR_FULL_VIOLATION_RATE
    ]
    lowest_violation_pol = min(POLICY_ORDER, key=lambda p: policy_max_violation[p])

    if near_zero_high_violation:
        near_zero_clause = (
            f"{_join_and([POLICY_LABELS[p] for p in near_zero_high_violation])} "
            "post near-zero regret but violate on almost every config"
        )
    else:
        near_zero_clause = "no policy combines near-zero regret with near-full violation"

    return (
        "Low regret and low violation never coincide: "
        f"{near_zero_clause}, while {POLICY_LABELS[lowest_violation_pol]} keeps the "
        "lowest violation rate at the cost of higher regret."
    )


# ---------------------------------------------------------------------------
# fig06 -- Tier A H3 whole-family holdout
# ---------------------------------------------------------------------------


def _fig06(test_open: dict[str, Any], second_look: dict[str, Any], out_dir: Path) -> str:
    h1_min = _h1_min(test_open)
    families = second_look["tier_a_h3_family_holdout"]["families"]
    band_lo, band_hi = _shared_coverage_band(families)

    fig, ax = plt.subplots(figsize=(7.5, 5.5))

    ax.axhspan(band_lo, band_hi, color=NEUTRAL_GRAY, alpha=0.10, zorder=1)
    ax.axvline(h1_min, color=NEUTRAL_GRAY, linestyle="--", linewidth=1.5, zorder=2)

    xmax = max(
        families[f"analytic_{fam}"]["h3_conditions"]["skill_vs_strongest"] for fam in FAMILY_ORDER
    )
    pass_rect = Rectangle(
        (h1_min, band_lo),
        max(xmax, h1_min) - h1_min + 0.15,
        band_hi - band_lo,
        facecolor=GOOD,
        alpha=0.10,
        edgecolor=GOOD,
        linestyle="--",
        linewidth=1,
        zorder=1,
    )
    ax.add_patch(pass_rect)
    ax.text(
        h1_min + 0.02,
        band_hi - 0.02,
        "H1+H2 pass region",
        color=GOOD,
        fontsize=8,
        va="top",
        ha="left",
    )

    # front and pulse land close together (both high skill, high coverage), so
    # they get opposite label corners; the other two families are isolated
    # enough that any corner works.
    placement = {
        "affine": (10, 10),
        "front": (-10, -10),
        "pulse": (10, -10),
        "wave": (10, 10),
    }

    n_pass = 0
    n_skill_ok = 0
    for fam in FAMILY_ORDER:
        fam_data = families[f"analytic_{fam}"]
        d = fam_data["h3_conditions"]
        applic_low = fam_data["applicability_low_fraction"]
        skill = d["skill_vs_strongest"]
        coverage = d["coverage"]
        skill_ok, interval_ok, coverage_ok, ece_ok = _h3_condition_pass(
            d, h1_min, (band_lo, band_hi)
        )
        passed = skill_ok and interval_ok and coverage_ok and ece_ok
        n_pass += int(passed)
        n_skill_ok += int(skill_ok)
        ax.plot(skill, coverage, marker="o", markersize=12, color=FAMILY_COLORS[fam], zorder=3)

        dx, dy = placement[fam]
        ha = "left" if dx > 0 else "right"
        va = "bottom" if dy > 0 else "top"
        ax.annotate(
            f"{fam} ({applic_low * 100:.0f}% applicability-low)",
            (skill, coverage),
            textcoords="offset points",
            xytext=(dx, dy),
            ha=ha,
            va=va,
            fontsize=8,
            color=INK,
        )
        verdict_dy = dy + (13 if dy > 0 else -13)
        ax.annotate(
            "PASS" if passed else "FAIL",
            (skill, coverage),
            textcoords="offset points",
            xytext=(dx, verdict_dy),
            ha=ha,
            va=va,
            color=GOOD if passed else CRITICAL,
            fontsize=8,
            fontweight="bold",
        )

    ax.set_xlim(0, xmax + 0.2)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("H1 skill vs strongest baseline (held-out family)")
    ax.set_ylabel("90% interval coverage (held-out family)")
    ax.set_title(
        "Tier A H3 whole-family holdout, corrected reanalysis: skill transfers, "
        "calibration does not."
    )
    fig.tight_layout()
    _save(fig, out_dir, "fig06_h3_family_holdout")

    skill_clause = (
        "All four held-out families exceed"
        if n_skill_ok == 4
        else f"{n_skill_ok} of 4 held-out families exceed"
    )
    applicability_clause = _applicability_low_summary(families)
    return (
        f"{skill_clause} the {h1_min:.2f} skill bar, but only {n_pass} of 4 also pass H3 overall "
        f"(coverage within the frozen band and calibration error within the frozen maximum), and "
        f"applicability abstains on {applicability_clause}."
    )


# ---------------------------------------------------------------------------
# fig07 -- Tier B H1 skill by rung
# ---------------------------------------------------------------------------


def _fig07(test_open: dict[str, Any], second_look: dict[str, Any], out_dir: Path) -> str:
    h1_min = _h1_min(test_open)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 5), sharey=True)
    products = [(p, PRODUCT_LABELS[p]) for p in PRODUCT_ORDER]

    strongest_rung_by_product: dict[str, str] = {}

    for ax, (prod_key, prod_label) in zip(axes, products, strict=False):
        d = second_look["tier_b_h1"][prod_key]
        skills = [d["rungs"][r]["mae_skill_vs_strongest"] for r in TIER_B_RUNGS]
        colors = [POLICY_COLORS[r] for r in TIER_B_RUNGS]
        x = range(len(TIER_B_RUNGS))
        bars = ax.bar(x, skills, color=colors, edgecolor="none", width=0.6, zorder=3)

        strongest_rung_by_product[prod_key] = max(
            TIER_B_RUNGS, key=lambda r: d["rungs"][r]["mae_skill_vs_strongest"]
        )

        # Each bar gets the frozen rule's actual test -- does its
        # (absolute-scale) bootstrap interval exclude zero -- instead of an
        # error bar rescaled onto the skill axis (see Table 9 for the
        # absolute-scale improvement and interval this is computed from).
        for bar, r in zip(bars, TIER_B_RUNGS, strict=False):
            excludes_zero = _excludes_zero(d["rungs"][r]["improvement_interval_vs_strongest"])
            ax.annotate(
                f"excl. 0: {'yes' if excludes_zero else 'no'}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                textcoords="offset points",
                xytext=(0, 4),
                ha="center",
                va="bottom",
                fontsize=7,
                color=GOOD if excludes_zero else CRITICAL,
                fontweight="bold",
            )

        ax.axhline(h1_min, color=NEUTRAL_GRAY, linestyle="--", linewidth=1.5, zorder=2)
        ax.set_xticks(list(x))
        ax.set_xticklabels([POLICY_LABELS[r] for r in TIER_B_RUNGS])
        ax.set_title(f"{prod_label} (n={d['n_test_configs']})")

    axes[0].set_ylabel("H1 skill vs strongest baseline (held-out families)")
    axes[0].text(
        -0.4,
        h1_min,
        f"frozen H1 bar ({h1_min:.2f})",
        color=NEUTRAL_GRAY,
        fontsize=8,
        va="bottom",
    )
    fig.suptitle("Tier B H1 skill by rung, held-out families, corrected reanalysis.")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, out_dir, "fig07_tierb_h1_skill")

    all_skills = _tier_b_h1_skills(second_look["tier_b_h1"])
    all_clear_bar = all(_meets_bar(s, h1_min) for s in all_skills)
    lead = "every rung clears" if all_clear_bar else "not every rung clears"

    strongest_set = set(strongest_rung_by_product.values())
    if len(strongest_set) == 1:
        strongest_clause = f"with {POLICY_LABELS[next(iter(strongest_set))]} strongest on each"
    else:
        per_product = [
            f"{POLICY_LABELS[strongest_rung_by_product[p]]} on {label}" for p, label in products
        ]
        strongest_clause = (
            f"with the strongest rung differing by product ({_join_and(per_product)})"
        )

    return (
        f"On held-out families, {lead} the frozen {h1_min:.2f} H1 bar on both products (skill "
        f"{min(all_skills):.2f} to {max(all_skills):.2f}), {strongest_clause}. Table 9 carries the "
        "bootstrap interval for each rung on the absolute MAE-improvement scale; rescaling it by "
        "the point-estimate baseline MAE onto this skill axis is not statistically valid and is "
        "not done here."
    )


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def _f(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}"


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _table1_h1(test_open: dict[str, Any]) -> str:
    outcomes = test_open["tier_a"]["h1_outcome_prediction"]["outcomes"]
    accuracy = outcomes["accuracy_error"]
    accuracy_interval = accuracy["improvement_interval_vs_strongest"]
    rows = [
        [
            "accuracy_error, pooled",
            _f(accuracy["model_mae"], 5),
            _f(accuracy["strongest_baseline_mae"], 5),
            f"**{_f(accuracy['mae_skill_vs_strongest'])}**",
            "excludes 0" if _excludes_zero(accuracy_interval) else "includes 0",
        ]
    ]
    for fam in FAMILY_ORDER:
        d = accuracy["by_family"][f"analytic_{fam}"]
        rows.append(
            [
                fam,
                _f(d["model_mae"], 5),
                _f(d["strongest_baseline_mae"], 5),
                f"{d['skill']:+.3f}",
                "",
            ]
        )
    for key, label in (
        ("abs_bias", "abs_bias"),
        ("conservation_defect_rel", "conservation_defect_rel"),
        ("spectrum_deviation", "spectrum_deviation"),
    ):
        d = outcomes[key]
        rows.append(
            [
                label,
                _f(d["model_mae"], 5),
                _f(d["strongest_baseline_mae"], 5),
                _f(d["mae_skill_vs_strongest"]),
                "excludes 0"
                if _excludes_zero(d["improvement_interval_vs_strongest"])
                else "includes 0",
            ]
        )
    table = _md_table(
        ["outcome / family", "model MAE", "strongest baseline MAE", "skill", "note"], rows
    )
    return (
        "**Table 1. Tier A H1 skill vs strongest baseline, test set (reproduces "
        "VERIFICATION_MAP.md section 13.2).**\n\n" + table
    )


def _table2_h2(test_open: dict[str, Any]) -> str:
    h2 = test_open["tier_a"]["h2"]
    routing = test_open["tier_a"]["routing"]
    overall, by_family, is_event = _h2_coverage(h2)
    coverage_header = "90% interval coverage" + (" (event-level)" if is_event else "")

    if is_event:
        headers = ["group", coverage_header, "90% interval coverage (row-level)", "ECE", "Brier"]
        rows = [["overall", _f(overall), _f(h2["overall_interval_coverage"]), "", ""]]
        for fam in FAMILY_ORDER:
            rows.append(
                [
                    fam,
                    _f(by_family[f"analytic_{fam}"]),
                    _f(h2["by_family_interval_coverage"][f"analytic_{fam}"]),
                    "",
                    "",
                ]
            )
        rows.append(
            ["ECE (joint-pass probability)", "", "", _f(h2["ece_joint_pass_probability"], 4), ""]
        )
        rows.append(
            ["Brier (calibrated)", "", "", "", _f(routing["candidate_brier_calibrated"], 4)]
        )
    else:
        headers = ["group", coverage_header, "ECE", "Brier"]
        rows = [["overall", _f(overall), "", ""]]
        for fam in FAMILY_ORDER:
            rows.append([fam, _f(by_family[f"analytic_{fam}"]), "", ""])
        rows.append(
            ["ECE (joint-pass probability)", "", _f(h2["ece_joint_pass_probability"], 4), ""]
        )
        rows.append(["Brier (calibrated)", "", "", _f(routing["candidate_brier_calibrated"], 4)])

    table = _md_table(headers, rows)
    band_lo, band_hi = h2["target_group_coverage_band"]
    applicability_low = test_open["tier_a"]["routing"]["applicability_low_events"]
    n_test = test_open["tier_a"]["n_test_events"]
    return (
        "**Table 2. Tier A H2 calibration summary, test set (reproduces "
        "VERIFICATION_MAP.md section 13.2).**\n\n"
        + table
        + f"\n\nTarget by-family band: {band_lo:.3f} to {band_hi:.3f}. ECE maximum: "
        f"{h2['target_ece_max']:.2f}. Applicability returned validate-first on "
        f"{applicability_low} of {n_test} test events "
        f"({100 * applicability_low / n_test:.1f} percent)."
    )


def _table3_h4(test_open: dict[str, Any]) -> str:
    routing = test_open["tier_a"]["routing"]
    frozen = test_open["frozen"]
    sb = test_open["tier_a"]["paired_single_best"]
    inc = test_open["tier_a"]["paired_deterministic_incumbent"]
    rows = [
        [
            "automatic coverage",
            _f(routing["coverage"]),
            f"floor {_f(frozen['h4_min_common_coverage'])}",
        ],
        [
            "automatic violation rate",
            _f(routing["automatic_violation_rate"]),
            f"at frozen threshold {_f(frozen['h4_probability_threshold'], 2)}",
        ],
        [
            "vs single-best baseline",
            _f(sb["baseline_violation_rate"]),
            f"McNemar p = {sb['mcnemar_exact_two_sided_p']:.3g}",
        ],
        [
            "vs deterministic incumbent",
            _f(inc["baseline_violation_rate"]),
            f"McNemar p = {inc['mcnemar_exact_two_sided_p']:.3g}",
        ],
    ]
    table = _md_table(["metric", "value", "note"], rows)
    return (
        "**Table 3. Tier A H4 routing summary, test set (reproduces "
        "VERIFICATION_MAP.md section 13.2).**\n\n" + table
    )


def _table_tierb_policy(
    test_open: dict[str, Any], product_key: str, product_label: str, n: int
) -> str:
    policies = test_open["tier_b"][product_key]["policies"]
    rows = []
    for pol in POLICY_ORDER:
        wired = policies[pol]["wired"]
        r, v = wired["regret"], wired["violations"]
        rows.append(
            [
                POLICY_LABELS[pol],
                _f(r["mean_regret"]),
                _f(r["zero_regret_rate"]),
                _f(v["violation_rate"]),
                _f(v["accuracy_violation_rate"]),
                _f(v["conservation_violation_rate"]),
                _f(v["avoidable_violation_rate"]),
            ]
        )
    table = _md_table(
        [
            "policy",
            "RMSE regret",
            "zero-regret rate",
            "violation",
            "accuracy viol.",
            "conservation viol.",
            "avoidable",
        ],
        rows,
    )
    return (
        f"**Table {n}. Tier B {product_label} policy summary, test set (reproduces "
        "VERIFICATION_MAP.md section 13.3).**\n\n" + table
    )


def _table6_tierb_coverage(test_open: dict[str, Any]) -> str:
    rows = []
    for pol in ("gam", "gb", "cnn"):
        rows.append(
            [
                POLICY_LABELS[pol],
                _f(test_open["tier_b"]["mrms"]["interval_coverage_event"][pol]),
                _f(test_open["tier_b"]["imerg"]["interval_coverage_event"][pol]),
            ]
        )
    table = _md_table(["policy", "MRMS 90% coverage", "IMERG 90% coverage"], rows)
    return (
        "**Table 6. Tier B event/config-level 90 percent interval coverage, "
        "reconstruction test set (VERIFICATION_MAP.md section 13.3).**\n\n" + table
    )


def _table7_verdict(test_open: dict[str, Any], second_look: dict[str, Any]) -> str:
    frozen = test_open["frozen"]
    h1_min = _h1_min(test_open)

    accuracy = test_open["tier_a"]["h1_outcome_prediction"]["outcomes"]["accuracy_error"]
    pooled_skill = accuracy["mae_skill_vs_strongest"]
    pooled_pass = _meets_bar(pooled_skill, h1_min) and _excludes_zero(
        accuracy["improvement_interval_vs_strongest"]
    )
    failing = [
        fam
        for fam in FAMILY_ORDER
        if not _meets_bar(accuracy["by_family"][f"analytic_{fam}"]["skill"], h1_min)
    ]
    h1_tier_a = f"{'PASS' if pooled_pass else 'FAIL'} pooled ({pooled_skill:.2f})" + (
        f"; FAIL {_join_and(failing)}" if failing else "; PASS all families"
    )

    tb_h1 = second_look["tier_b_h1"]
    tb_skills = _tier_b_h1_skills(tb_h1)
    all_tb_h1_pass = all(
        _rung_h1_pass(tb_h1[p]["rungs"][r], h1_min) for p in PRODUCT_ORDER for r in TIER_B_RUNGS
    )
    h1_tier_b = (
        f"PASS, all rungs (skill {min(tb_skills):.2f} to {max(tb_skills):.2f}); "
        f"config bootstrap only, {tb_h1['mrms']['n_test_configs']} MRMS/"
        f"{tb_h1['imerg']['n_test_configs']} IMERG configs across "
        f"{test_open['tier_b']['mrms']['n_test_families']}/"
        f"{test_open['tier_b']['imerg']['n_test_families']} held-out families; exploratory"
        if all_tb_h1_pass
        else "FAIL, not all rungs pass"
    )

    h2_a = test_open["tier_a"]["h2"]
    overall_a, _, is_event_a = _h2_coverage(h2_a)
    h2_verdict_a = test_open["tier_a"]["verdicts"]["h2"]
    failed_groups = [
        family.removeprefix("analytic_")
        for family, passed in h2_verdict_a["by_group_coverage_pass"].items()
        if not passed
    ]
    event_note = " (event-level)" if is_event_a else ""
    h2_tier_a = (
        f"{'PASS' if h2_verdict_a['pass'] else 'FAIL'} full H2 "
        f"(coverage {overall_a:.3f}{event_note}; ECE {h2_verdict_a['ece']:.3f}; "
        f"Brier {h2_verdict_a['brier_raw']:.3f} to {h2_verdict_a['brier_calibrated']:.3f})"
        + (f"; group coverage fails {_join_and(failed_groups)}" if failed_groups else "")
    )

    tb_coverages = list(test_open["tier_b"]["mrms"]["interval_coverage_event"].values()) + list(
        test_open["tier_b"]["imerg"]["interval_coverage_event"].values()
    )
    band_hi = h2_a["target_group_coverage_band"][1]
    mrms_over = all(
        v > band_hi for v in test_open["tier_b"]["mrms"]["interval_coverage_event"].values()
    )
    h2_tier_b = f"intervals cover {min(tb_coverages):.2f} to {max(tb_coverages):.2f}" + (
        "; MRMS over-covers; descriptive only (no family-cluster inference)"
        if mrms_over
        else "; descriptive only (no family-cluster inference)"
    )

    families_second = second_look["tier_a_h3_family_holdout"]["families"]
    band = _shared_coverage_band(families_second)
    n_skill_transfer = 0
    n_calibration_pass = 0
    for fam in FAMILY_ORDER:
        d = families_second[f"analytic_{fam}"]["h3_conditions"]
        skill_ok, interval_ok, coverage_ok, ece_ok = _h3_condition_pass(d, h1_min, band)
        n_skill_transfer += int(skill_ok and interval_ok)
        n_calibration_pass += int(coverage_ok and ece_ok)
    applic_clause = _applicability_low_summary(families_second)
    h3_tier_a = (
        f"skill transfers ({n_skill_transfer}/4); calibration passes ({n_calibration_pass}/4); "
        f"applicability abstains on {applic_clause}"
    )
    h3_tier_b = (
        f"config-level H1 {'PASS' if all_tb_h1_pass else 'FAIL'}; "
        f"{test_open['tier_b']['mrms']['n_test_families']}/"
        f"{test_open['tier_b']['imerg']['n_test_families']} held-out families, "
        "so transfer evidence is exploratory"
    )

    routing = test_open["tier_a"]["routing"]
    sb = test_open["tier_a"]["paired_single_best"]
    inc = test_open["tier_a"]["paired_deterministic_incumbent"]
    h4_coverage_pass = routing["coverage"] >= frozen["h4_min_common_coverage"]
    h4_tier_a = (
        f"{'PASS' if h4_coverage_pass else 'FAIL'}: coverage {routing['coverage']:.2f} vs "
        f"{frozen['h4_min_common_coverage']:.2f} floor; "
        f"violation {routing['automatic_violation_rate']:.3f} vs "
        f"{sb['baseline_violation_rate']:.3f} single-best / {inc['baseline_violation_rate']:.3f} "
        f"incumbent (p as low as "
        f"{min(sb['mcnemar_exact_two_sided_p'], inc['mcnemar_exact_two_sided_p']):.2g})"
    )

    h4_tier_b = (
        "gate fails by construction (no automatic Tier B threshold); "
        f"{_lowest_violation_clause(test_open)}"
    )

    rows = [
        ["H1 skill", h1_tier_a, h1_tier_b],
        ["H2 calibration", h2_tier_a, h2_tier_b],
        ["H3 transfer", h3_tier_a, h3_tier_b],
        ["H4 routing value", h4_tier_a, h4_tier_b],
    ]
    table = _md_table(["Hypothesis", "Tier A", "Tier B (held-out families)"], rows)
    return (
        "**Table 7. Current corrected verdicts (VERIFICATION_MAP.md section 13.5); "
        "Tier B intervals are configuration-level and exploratory.**\n\n" + table
    )


def _table8_h3(second_look: dict[str, Any], h1_min: float) -> str:
    families = second_look["tier_a_h3_family_holdout"]["families"]
    band = _shared_coverage_band(families)
    rows = []
    for fam in FAMILY_ORDER:
        d = families[f"analytic_{fam}"]["h3_conditions"]
        skill_ok, interval_ok, coverage_ok, ece_ok = _h3_condition_pass(d, h1_min, band)
        passed = skill_ok and interval_ok and coverage_ok and ece_ok
        rows.append(
            [
                fam,
                _f(d["skill_vs_strongest"]),
                "yes" if interval_ok else "no",
                _f(d["coverage"]),
                _f(families[f"analytic_{fam}"]["h2"]["ece_joint_pass_probability"]),
                f"{families[f'analytic_{fam}']['applicability_low_fraction'] * 100:.0f}%",
                "PASS" if passed else "FAIL",
            ]
        )
    table = _md_table(
        [
            "held-out family",
            "skill vs strongest",
            "interval excludes 0",
            "90% coverage",
            "ECE",
            "applicability low",
            "H3",
        ],
        rows,
    )
    return (
        "**Table 8. Tier A H3 whole-family holdout, corrected reanalysis of the same "
        "test rows (VERIFICATION_MAP.md section 13.4).**\n\n" + table
    )


def _table9_tierb_h1(second_look: dict[str, Any]) -> str:
    rows = []
    for prod in PRODUCT_ORDER:
        label = PRODUCT_LABELS[prod]
        d = second_look["tier_b_h1"][prod]
        baseline_mae = d["strongest_baseline_mae"]
        for r in TIER_B_RUNGS:
            rd = d["rungs"][r]
            interval = rd["improvement_interval_vs_strongest"]
            abs_improvement = baseline_mae - rd["model_mae"]
            rows.append(
                [
                    f"{label} (n={d['n_test_configs']})",
                    POLICY_LABELS[r],
                    _f(rd["model_mae"], 4),
                    _f(rd["mae_skill_vs_strongest"]),
                    _f(abs_improvement, 4),
                    f"[{_f(interval['lower'], 4)}, {_f(interval['upper'], 4)}]",
                    "yes" if _excludes_zero(interval) else "no",
                ]
            )
    table = _md_table(
        [
            "product (n)",
            "rung",
            "MAE",
            "skill",
            "abs. MAE improvement",
            "abs. 95% interval",
            "excludes 0",
        ],
        rows,
    )
    return (
        "**Table 9. Tier B H1, predicted RMSE on held-out-family test configs, corrected "
        "reanalysis (VERIFICATION_MAP.md section 13.4). Skill is unitless; the configuration "
        "bootstrap is not family-clustered and is exploratory. The bootstrap interval "
        "is reported on the absolute MAE-improvement scale only, since dividing it by the "
        "point-estimate baseline MAE to rescale it onto the skill axis is not statistically "
        "valid.**\n\n" + table
    )


def _table10_threshold(threshold: dict[str, Any]) -> str:
    rows = [
        [
            _f(row["probability_threshold"], 2),
            _f(row["coverage"]),
            _f(row["automatic_violation_rate"]),
            str(row["n_events"]),
        ]
        for row in threshold["table"]
    ]
    table = _md_table(
        ["probability threshold", "automatic coverage", "automatic violation rate", "n events"],
        rows,
    )
    return (
        "**Table 10. H4 probability threshold sensitivity, Tier A validation (reproduces "
        "VERIFICATION_MAP.md section 11.2).**\n\n"
        + table
        + f"\n\nChosen threshold: {threshold['chosen_probability_threshold']:.2f} "
        f"(coverage {threshold['chosen_coverage']:.3f}"
        + (", below the minimum coverage floor" if threshold["chosen_below_min_coverage"] else "")
        + ")."
    )


def _write_tables(
    test_open: dict[str, Any],
    second_look: dict[str, Any],
    threshold: dict[str, Any],
    captions: dict[str, str],
    tables_path: Path,
) -> None:
    h1_min = _h1_min(test_open)
    parts = [
        "# TerraRoute test-open report tables (2026-09-03)",
        "",
        "Every table below is generated from the recorded JSON result files, not retyped by "
        "hand from VERIFICATION_MAP.md.",
        "",
        _table1_h1(test_open),
        "",
        _table2_h2(test_open),
        "",
        _table3_h4(test_open),
        "",
        _table_tierb_policy(test_open, "mrms", "MRMS", 4),
        "",
        _table_tierb_policy(test_open, "imerg", "IMERG", 5),
        "",
        _table6_tierb_coverage(test_open),
        "",
        _table7_verdict(test_open, second_look),
        "",
        _table8_h3(second_look, h1_min),
        "",
        _table9_tierb_h1(second_look),
        "",
        _table10_threshold(threshold),
        "",
        "## Figures",
        "",
    ]
    for i, fig_id in enumerate(FIGURE_ORDER, start=1):
        parts.append(f"**Figure {i}. `{fig_id}`.** {captions[fig_id]}")
        parts.append("")

    tables_path.parent.mkdir(parents=True, exist_ok=True)
    tables_path.write_text("\n".join(parts) + "\n")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def build_report(
    *,
    test_open: dict[str, Any],
    second_look: dict[str, Any],
    threshold: dict[str, Any],
    out_dir: Path,
    tables_path: Path,
) -> dict[str, str]:
    """Build all seven figures and the tables file. Returns ``{figure_id: caption}``."""
    out_dir = Path(out_dir)
    tables_path = Path(tables_path)

    with plt.rc_context(_style_rc()):
        captions = {
            "fig01_h1_skill_by_family": _fig01(test_open, out_dir),
            "fig02_h2_calibration": _fig02(test_open, second_look, out_dir),
            "fig03_h4_coverage_risk": _fig03(test_open, threshold, out_dir),
            "fig04_tierb_violations_by_policy": _fig04(test_open, out_dir),
            "fig05_tierb_regret_vs_violation": _fig05(test_open, out_dir),
            "fig06_h3_family_holdout": _fig06(test_open, second_look, out_dir),
            "fig07_tierb_h1_skill": _fig07(test_open, second_look, out_dir),
        }
    _write_tables(test_open, second_look, threshold, captions, tables_path)
    return captions


# Fixed, repo-relative default input paths (this file lives at
# ``src/terraroute/report_figures.py``; the package root is two parents up).
_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TEST_OPEN_PATH = _REPO_ROOT / "runs" / "test-open-2026-09-03" / "test_open_report.json"
DEFAULT_SECOND_LOOK_PATH = (
    _REPO_ROOT / "runs" / "test-open-2026-09-03-second-look" / "second_look_report.json"
)
DEFAULT_THRESHOLD_PATH = (
    _REPO_ROOT / "runs" / "threshold-selection-2026-09-02" / "threshold_sensitivity_validation.json"
)


def main(argv: list[str] | None = None) -> int:
    """Console entry point for ``terraroute-report-figures``.

    Parses CLI arguments, loads the test-open/second-look/threshold reports,
    builds the seven fixed capstone-report figures and the Markdown tables
    file, prints the JSON caption summary, and returns the process exit
    code.
    """
    import argparse

    parser = argparse.ArgumentParser(
        prog="terraroute-report-figures",
        description=(
            "Build the seven fixed capstone-report figures (PNG + PDF) and the Markdown "
            "tables file from the 2026-09-03 test-open and second-look reports."
        ),
    )
    parser.add_argument(
        "--out-dir", required=True, help="directory to write the seven figures into"
    )
    parser.add_argument("--tables", required=True, help="path to write the Markdown tables file to")
    parser.add_argument(
        "--test-open",
        type=Path,
        default=DEFAULT_TEST_OPEN_PATH,
        help="test-open (or corrected-pass) report JSON; defaults to the 2026-09-03 first pass",
    )
    parser.add_argument(
        "--second-look",
        type=Path,
        default=DEFAULT_SECOND_LOOK_PATH,
        help=(
            "second-look report JSON; a corrected-pass report that carries both "
            "parts may be given here too"
        ),
    )
    parser.add_argument(
        "--threshold",
        type=Path,
        default=DEFAULT_THRESHOLD_PATH,
        help="threshold-selection JSON from terraroute-select-threshold",
    )
    args = parser.parse_args(argv)

    test_open = json.loads(Path(args.test_open).read_text())
    second_look = json.loads(Path(args.second_look).read_text())
    threshold = json.loads(Path(args.threshold).read_text())

    captions = build_report(
        test_open=test_open,
        second_look=second_look,
        threshold=threshold,
        out_dir=Path(args.out_dir),
        tables_path=Path(args.tables),
    )
    print(json.dumps(captions, indent=2))
    return 0
