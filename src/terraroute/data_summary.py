"""Data-quality and exploratory-analysis helpers for the Module 3 data summary.

Rubric elements: Data Cleaning and Exploratory Data Analysis.

Every function here is pure analysis over frames that the caller has already
restricted to non-test rows. Nothing in this module reads a ``split == "test"``
row, opens ``results/``, changes a frozen record, or alters a threshold, split,
or budget. Heavy-tailed precipitation errors are real weather, not data
errors, so the outlier helper only *counts* outliers; it never drops them.

The notebooks (``notebooks/01_data_cleaning.ipynb`` and
``notebooks/02_exploratory_data_analysis.ipynb``) call these functions, and
``main`` regenerates the five report figures plus the numbers table, so every
number in the report is reproducible with one command::

    uv run --locked python -m terraroute.data_summary

AI-tool use (course disclosure): Marston Ward drafted the idea for this
analysis; Claude (Anthropic), through Claude Code, helped write this module
and its tests; Marston Ward reviewed the code and checked its output against
the data.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from terraroute import manufactured as mf
from terraroute.benchmark_store import load_manufactured_benchmark
from terraroute.budgets import OUTCOME_TO_BUDGET
from terraroute.course_sample import course_sample_paths
from terraroute.data.family_split import read_event_index, read_split_assignments
from terraroute.model import NUMERIC_FEATURES
from terraroute.split import split_by_event
from terraroute.tierb_data import TIERB_NUMERIC_FEATURES, load_tierb_estate

# Shared colours (same values as notebook 02 and report_figures.py).
METHOD_COLORS = {
    "conservative": "#2d78d6",
    "bilinear": "#eb6834",
    "nearest": "#9b8f86",
}
FAMILY_COLORS = {
    "affine": "#2d78d6",
    "front": "#eb6834",
    "pulse": "#1baf7a",
    "wave": "#eda100",
}
METHOD_ORDER = ("nearest", "bilinear", "conservative")
STRONG_RHO = 0.8

# Plain-language names for figure titles, axes, and heatmap ticks. Wording follows
# the code's real definitions (ATBD sections 5 and 6): accuracy_error is mean
# absolute error divided by the field's reference scale; value_discreteness is
# 1 - (distinct values / cells), i.e. the share of repeated values.
LABELS: dict[str, str] = {
    "accuracy_error": "Normalized error",
    "rmse": "RMSE",
    "src_resolution_km": "Source cell size",
    "dst_resolution_km": "Target cell size",
    "resolution_ratio": "Refinement ratio",
    "gradient_p50": "Median gradient",
    "gradient_p95": "95th-pct gradient",
    "intermittency": "Intermittency",
    "feature_scale_km": "Pattern size",
    "src_res_deg": "Source cell size",
    "dst_res_deg": "Target cell size",
    "lat_min": "South edge",
    "lat_max": "North edge",
    "lon_min": "West edge",
    "lon_max": "East edge",
    "variogram_range_km": "Pattern size (variogram)",
    "zero_fraction": "Dry share",
    "value_discreteness": "Repeated-value share",
    "cells_per_feature": "Grid cells per pattern",
}

# Per-product outcome units (MRMS QPE 01H hourly accumulation, units "mm"; IMERG daily,
# units "mm/day"; both confirmed from the `units` label column).
TIER_TITLES = {
    "A": "Tier A (analytic)",
    "MRMS": "Tier B MRMS (radar)",
    "IMERG": "Tier B IMERG (satellite)",
}
PRODUCT_UNITS = {"MRMS": "mm", "IMERG": "mm/day"}
# The same units for figure axes, in exponent form (matplotlib mathtext).
AXIS_UNITS = {"MRMS": "mm", "IMERG": r"mm day$^{-1}$"}


def plain(name: str) -> str:
    """Plain-language label for a column name (falls back to the column name)."""
    return LABELS.get(name, name)


TIER_A_OUTCOME = "accuracy_error"
TIER_B_OUTCOME = "rmse"


# ---------------------------------------------------------------------------
# Data-quality checks
# ---------------------------------------------------------------------------


def missing_summary(frame: pd.DataFrame, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """Per-column counts of missing (NaN/None), non-finite (+/-inf), and exact-zero values.

    Zeros are reported separately because for precipitation a zero is a valid
    "dry" observation, not a missing one; they are counted so the reader can
    see them, never treated as missing.
    """
    rows = []
    for column in columns if columns is not None else list(frame.columns):
        series = frame[column]
        n_missing = int(series.isna().sum())
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            values = series.to_numpy(dtype=float, na_value=np.nan)
            n_nonfinite = int(np.isinf(values).sum())
            n_zero = int((values == 0).sum())
        else:
            n_nonfinite = 0
            n_zero = 0
        rows.append(
            {
                "column": column,
                "n_rows": len(series),
                "n_missing": n_missing,
                "n_nonfinite": n_nonfinite,
                "n_zero": n_zero,
            }
        )
    return pd.DataFrame(rows)


def duplicate_key_report(frame: pd.DataFrame, key: Sequence[str]) -> dict[str, int]:
    """Count rows whose ``key`` combination appears more than once.

    ``n_duplicate_rows`` counts every row beyond the first for each repeated
    key, i.e. the number of rows a de-duplication would remove.
    """
    n_duplicate_rows = int(frame.duplicated(subset=list(key), keep="first").sum())
    return {
        "n_rows": len(frame),
        "n_unique_keys": int(len(frame) - n_duplicate_rows),
        "n_duplicate_rows": n_duplicate_rows,
    }


def constant_columns(frame: pd.DataFrame, columns: Iterable[str]) -> list[str]:
    """Columns that are constant, up to floating-point noise (zero variance).

    Rule: a column is constant when ``max - min <= 1e-9 * max(1, |median|)``
    over its non-missing values (or it has no non-missing value). The tolerance
    is needed because a value such as a 0.1-degree cell size, recomputed per
    config from grid coordinates, differs in the 14th decimal place; exact
    equality would call it variable and Spearman would then rank that noise.
    Boolean columns are compared as 0/1. Missing values are ignored, so a
    column that is one value plus NaN is still constant.
    """
    result = []
    for column in columns:
        values = frame[column].dropna().astype(float)
        if values.empty:
            result.append(column)
            continue
        spread = values.max() - values.min()
        if spread <= 1e-9 * max(1.0, abs(float(values.median()))):
            result.append(column)
    return result


@dataclass(frozen=True)
class RangeRule:
    """One physical-range rule: ``low <= value <= high`` (``low < value`` if ``strict_low``)."""

    column: str
    low: float | None = None
    high: float | None = None
    strict_low: bool = False

    def describe(self) -> str:
        lo = "-inf" if self.low is None else f"{self.low:g}"
        hi = "inf" if self.high is None else f"{self.high:g}"
        left = "(" if self.strict_low else "["
        return f"{self.column} in {left}{lo}, {hi}]"


def range_check(frame: pd.DataFrame, rules: Sequence[RangeRule]) -> pd.DataFrame:
    """Count values violating each rule. Missing values are not violations.

    NaN is reported by ``missing_summary``; here only non-missing values that
    fall outside the physical range count. Infinite values are violations of
    any finite bound.
    """
    rows = []
    for rule in rules:
        values = frame[rule.column].astype(float)
        present = values.notna()
        bad = pd.Series(False, index=values.index)
        if rule.low is not None:
            bad |= (values <= rule.low) if rule.strict_low else (values < rule.low)
        if rule.high is not None:
            bad |= values > rule.high
        bad &= present
        rows.append(
            {
                "rule": rule.describe(),
                "n_checked": int(present.sum()),
                "n_violations": int(bad.sum()),
            }
        )
    return pd.DataFrame(rows)


TIER_A_RANGE_RULES: tuple[RangeRule, ...] = (
    RangeRule("intermittency", 0.0, 1.0),
    RangeRule("missing_fraction", 0.0, 1.0),
    RangeRule("src_resolution_km", strict_low=True, low=0.0),
    RangeRule("dst_resolution_km", strict_low=True, low=0.0),
    RangeRule("resolution_ratio", strict_low=True, low=0.0),
    RangeRule("feature_scale_km", strict_low=True, low=0.0),
    RangeRule("domain_area_km2", strict_low=True, low=0.0),
    RangeRule("gradient_p50", low=0.0),
    RangeRule("gradient_p95", low=0.0),
    RangeRule("latitude_center", -90.0, 90.0),
    RangeRule("accuracy_error", low=0.0),
    RangeRule("abs_bias", low=0.0),
    RangeRule("conservation_defect_rel", low=0.0),
    RangeRule("spectrum_deviation", low=0.0),
    RangeRule("cold_latency_s", strict_low=True, low=0.0),
    RangeRule("peak_mem_mb", strict_low=True, low=0.0),
)

TIER_B_RANGE_RULES: tuple[RangeRule, ...] = (
    RangeRule("mask_fraction", 0.0, 1.0),
    RangeRule("zero_fraction", 0.0, 1.0),
    RangeRule("value_discreteness", 0.0, 1.0),
    RangeRule("unmapped_target_frac", 0.0, 1.0),
    RangeRule("src_res_deg", strict_low=True, low=0.0),
    RangeRule("dst_res_deg", strict_low=True, low=0.0),
    RangeRule("resolution_ratio", strict_low=True, low=0.0),
    RangeRule("lat_min", -90.0, 90.0),
    RangeRule("lat_max", -90.0, 90.0),
    RangeRule("lon_min", -180.0, 180.0),
    RangeRule("lon_max", -180.0, 180.0),
    RangeRule("gradient_p50", low=0.0),
    RangeRule("gradient_p95", low=0.0),
    RangeRule("variogram_range_km", strict_low=True, low=0.0),
    RangeRule("rmse", low=0.0),
    RangeRule("mae", low=0.0),
    RangeRule("conservation_defect_rel", low=0.0),
    RangeRule("variance_ratio", low=0.0),
    RangeRule("nan_bleed_count", low=0.0),
)


def iqr_outlier_summary(frame: pd.DataFrame, value: str, by: str = "method") -> pd.DataFrame:
    """Per-group Tukey-fence outlier counts for ``value`` (not removed, only counted).

    The fences are Q1 - 1.5 IQR and Q3 + 1.5 IQR within each group. For a
    right-skewed error such as RMSE the upper tail is expected; a count there
    describes the tail, it is not a cleaning instruction.
    """
    rows = []
    for key, group in frame.groupby(by, sort=True):
        values = group[value].astype(float).dropna()
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        low_fence, high_fence = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        rows.append(
            {
                by: key,
                "n": len(values),
                "median": float(values.median()),
                "q1": float(q1),
                "q3": float(q3),
                "upper_fence": float(high_fence),
                "max": float(values.max()),
                "n_high_outliers": int((values > high_fence).sum()),
                "n_low_outliers": int((values < low_fence).sum()),
                "pct_high_outliers": float(100.0 * (values > high_fence).mean()),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Correlation helpers
# ---------------------------------------------------------------------------


def pass_balance(
    frame: pd.DataFrame, label: str = "joint_pass", by: Sequence[str] = ()
) -> pd.DataFrame:
    """Class balance of a boolean pass/fail label, overall and within each grouping.

    One row for all rows (``grouping == "all"``), then one row per value of
    each column in ``by``. A strongly unbalanced label, overall or in one
    group, changes how a classifier must be trained and scored.
    """
    rows = []
    passed = frame[label].astype(bool)
    rows.append({"grouping": "all", "group": "all", "n": len(frame),
                 "n_pass": int(passed.sum()), "pass_rate": float(passed.mean())})
    for column in by:
        for value, sub in frame.groupby(column, sort=True):
            sub_pass = sub[label].astype(bool)
            rows.append({"grouping": column, "group": value, "n": len(sub),
                         "n_pass": int(sub_pass.sum()), "pass_rate": float(sub_pass.mean())})
    return pd.DataFrame(rows)


def spearman_matrix(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Spearman rank-correlation matrix of the non-constant numeric ``columns``.

    Constant columns are dropped first (their correlation is undefined).
    Boolean columns are cast to float.
    """
    keep = [c for c in columns if c not in constant_columns(frame, columns)]
    return frame[keep].astype(float).corr(method="spearman")


def strong_pairs(corr: pd.DataFrame, threshold: float = STRONG_RHO) -> pd.DataFrame:
    """Unordered feature pairs with ``|rho| >= threshold``, strongest first."""
    rows = []
    names = list(corr.columns)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            rho = float(corr.loc[first, second])
            if np.isfinite(rho) and abs(rho) >= threshold:
                rows.append({"feature_a": first, "feature_b": second, "rho": rho})
    result = pd.DataFrame(rows, columns=["feature_a", "feature_b", "rho"])
    return result.reindex(result["rho"].abs().sort_values(ascending=False).index).reset_index(
        drop=True
    )


def feature_outcome_spearman(
    frame: pd.DataFrame,
    features: Sequence[str],
    outcome: str,
    by: str | None = None,
) -> pd.DataFrame:
    """Spearman correlation of each non-constant feature with ``outcome``.

    With ``by`` (for example ``"method"``) the correlation is computed within
    each group and returned in long form; otherwise over all rows. Features
    that are constant within the analysed rows are omitted.
    """
    groups = [(None, frame)] if by is None else list(frame.groupby(by, sort=True))
    rows = []
    for key, group in groups:
        for feature in features:
            if feature in constant_columns(group, [feature]):
                continue
            rho = group[feature].astype(float).corr(group[outcome].astype(float), method="spearman")
            rows.append({"group": key, "feature": feature, "rho": float(rho), "n": len(group)})
    return pd.DataFrame(rows, columns=["group", "feature", "rho", "n"])


# ---------------------------------------------------------------------------
# Loading (non-test rows only)
# ---------------------------------------------------------------------------


def load_nontest_frames(sample_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Tier A train+calibration rows, and Tier B MRMS and IMERG non-test rows.

    Tier A applies the same ``split_by_event(seed=0)`` split notebook 02 uses
    and discards the test partition immediately. Tier B uses
    ``load_tierb_estate``, which drops the frozen test split by default and
    removes vacuous rows.
    """
    paths = course_sample_paths(sample_root)
    tier_a_all = load_manufactured_benchmark(paths["tier_a_benchmark"])
    train, calibration, _test = split_by_event(tier_a_all, seed=0)
    tier_a = pd.concat([train, calibration], ignore_index=True)
    mrms = load_tierb_estate(paths["tier_b_mrms_dir"], require_pairs=False)
    imerg = load_tierb_estate(paths["tier_b_imerg_dir"], require_pairs=False)
    return tier_a, mrms, imerg


def tierb_nontest_config_counts(product_dir: Path) -> dict[str, int]:
    """Non-test config counts by geometry, from the event index and split file only.

    No label row is read. The vacuous-row rule drops exactly one row (the
    conservative candidate) per shifted-geometry config, so ``n_shifted`` is
    the number of label rows that rule is expected to remove.
    """
    event_index = read_event_index(product_dir)
    splits = read_split_assignments(product_dir / "split_assignments.csv").set_index("config_id")[
        "split"
    ]
    kept = {cid: meta for cid, meta in event_index.items() if splits.get(cid) != "test"}
    n_shifted = sum(1 for meta in kept.values() if meta["geometry"] == "shifted")
    return {
        "n_configs": len(kept),
        "n_shifted": n_shifted,
        "n_reconstruction": len(kept) - n_shifted,
    }


def reconstruction_rows(estate: pd.DataFrame) -> pd.DataFrame:
    """Decision-bearing Tier B rows (resolution_ratio != 1, i.e. reconstruction geometry)."""
    return estate.loc[estate["resolution_ratio"] != 1.0]


def add_cells_per_feature(tier_a: pd.DataFrame) -> pd.DataFrame:
    """Add ``cells_per_feature``: measured feature scale divided by source resolution.

    Both inputs are pre-execution features the user holds (September
    leakage fix: ``feature_scale_km`` is measured from the coarse field), so
    the ratio is a legitimate resolvability index: below about 2 cells per
    feature the pattern is not resolved by the source grid.
    """
    result = tier_a.copy()
    result["cells_per_feature"] = result["feature_scale_km"] / result["src_resolution_km"]
    return result


def tier_a_event_table(tier_a: pd.DataFrame) -> pd.DataFrame:
    """One row per event (features are constant across the three method rows)."""
    return tier_a.drop_duplicates(subset="event_id").reset_index(drop=True)


def tier_b_config_table(estate: pd.DataFrame) -> pd.DataFrame:
    """One row per config (features are constant across the method rows)."""
    return estate.drop_duplicates(subset="config_id").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Figures (PDF, sized for a single column ~3.3 in or full width ~6.9 in)
# ---------------------------------------------------------------------------

_RC = {
    "font.size": 7,
    "axes.titlesize": 8,
    "axes.labelsize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
}


def _finish(fig: plt.Figure, path: Path | None) -> plt.Figure | None:
    """Save and close ``fig`` when ``path`` is given; otherwise return it for inline display."""
    if path is None:
        return fig
    fig.savefig(path)
    plt.close(fig)
    return None


def _family(tier_a: pd.DataFrame) -> pd.Series:
    return tier_a["field_family"]


def fig_outcome_distribution(
    tier_a: pd.DataFrame, mrms: pd.DataFrame, imerg: pd.DataFrame, path: Path | None = None
) -> plt.Figure | None:
    """Three panels: the modelled outcome per method on a log axis, outliers shown."""
    recon = {"MRMS": reconstruction_rows(mrms), "IMERG": reconstruction_rows(imerg)}
    panels = [(TIER_TITLES["A"], tier_a, TIER_A_OUTCOME, f"{plain(TIER_A_OUTCOME)} (unitless)")]
    panels += [
        (
            TIER_TITLES[name],
            frame,
            TIER_B_OUTCOME,
            f"{plain(TIER_B_OUTCOME)} ({AXIS_UNITS[name]})",
        )
        for name, frame in recon.items()
    ]
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.5))
        for ax, (title, frame, outcome, ylabel) in zip(axes, panels, strict=True):
            methods = [m for m in METHOD_ORDER if m in set(frame["method"])]
            data = [frame.loc[frame["method"] == m, outcome].astype(float) for m in methods]
            box = ax.boxplot(
                data,
                tick_labels=methods,
                patch_artist=True,
                widths=0.6,
                flierprops={"marker": "o", "markersize": 2, "markerfacecolor": "none"},
                medianprops={"color": "black"},
            )
            for patch, method in zip(box["boxes"], methods, strict=True):
                patch.set_facecolor(METHOD_COLORS[method])
                patch.set_alpha(0.8)
            ax.set_yscale("log")
            ax.set_title(title)
            ax.set_ylabel(ylabel)
            ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        return _finish(fig, path)


def _heatmap(ax: plt.Axes, corr: pd.DataFrame, title: str, annotate: bool = True) -> object:
    image = ax.imshow(corr.to_numpy(), vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(corr)), [plain(c) for c in corr.columns], rotation=60, ha="right")
    ax.set_yticks(range(len(corr)), [plain(c) for c in corr.index])
    ax.set_title(title)
    ax.spines[:].set_visible(False)
    if annotate:
        for i in range(len(corr)):
            for j in range(len(corr)):
                value = corr.iloc[i, j]
                ax.text(
                    j,
                    i,
                    f"{value:.1f}".replace("-0.0", "0.0"),
                    ha="center",
                    va="center",
                    fontsize=5,
                    color="white" if abs(value) > 0.6 else "black",
                )
    return image


def tier_a_correlation(tier_a_events: pd.DataFrame) -> pd.DataFrame:
    """Spearman matrix of Tier A's non-constant numeric model features (one row per event)."""
    return spearman_matrix(tier_a_events, NUMERIC_FEATURES)


def tier_b_correlations(
    mrms_configs: pd.DataFrame, imerg_configs: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """Spearman matrices of Tier B's non-constant numeric features, one per product."""
    return {
        "MRMS": spearman_matrix(mrms_configs, TIERB_NUMERIC_FEATURES),
        "IMERG": spearman_matrix(imerg_configs, TIERB_NUMERIC_FEATURES),
    }


def fig_tier_a_correlation(corr: pd.DataFrame, path: Path | None = None) -> plt.Figure | None:
    """Single-column Tier A Spearman heatmap (``corr`` from ``tier_a_correlation``)."""
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(3.3, 3.2))
        image = _heatmap(ax, corr, f"{TIER_TITLES['A']}: input correlation")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03, label="Spearman rho")
        fig.tight_layout()
        return _finish(fig, path)


def fig_tier_b_correlation(
    corrs: dict[str, pd.DataFrame], path: Path | None = None
) -> plt.Figure | None:
    """Full-width Tier B Spearman heatmaps, one panel per product (``tier_b_correlations``)."""
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.6), layout="constrained")
        image = None
        for ax, (name, corr) in zip(axes, corrs.items(), strict=True):
            image = _heatmap(ax, corr, TIER_TITLES[name])
        fig.colorbar(image, ax=axes, fraction=0.04, pad=0.02, label="Spearman rho")
        fig.suptitle("Tier B input correlation (Spearman rank)", fontsize=8)
        return _finish(fig, path)


def fig_feature_vs_outcome(
    tier_a: pd.DataFrame, mrms: pd.DataFrame, imerg: pd.DataFrame, path: Path | None = None
) -> plt.Figure | None:
    """Error versus a key feature: Tier A resolvability by family, Tier B gradient by method.

    Tier B panels use ``gradient_p95`` on log-log axes; exact zeros (the all-dry MRMS
    scene) cannot be drawn on a log axis and are omitted from the panel.
    """
    a = add_cells_per_feature(tier_a)
    a = a.loc[a["method"] == "bilinear"]
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.6))
        ax = axes[0]
        for family, color in FAMILY_COLORS.items():
            sub = a.loc[_family(a) == family]
            ax.scatter(
                sub["cells_per_feature"],
                sub[TIER_A_OUTCOME],
                s=3,
                alpha=0.4,
                color=color,
                label=family.capitalize(),
                linewidths=0,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(f"{plain('cells_per_feature')} (pattern size / cell size)")
        ax.set_ylabel(f"{plain(TIER_A_OUTCOME)} (unitless)")
        ax.set_title(f"{TIER_TITLES['A']}, bilinear")
        ax.legend(markerscale=2.5, frameon=False)
        for ax, (name, estate) in zip(
            axes[1:], {"MRMS": mrms, "IMERG": imerg}.items(), strict=True
        ):
            recon = reconstruction_rows(estate)
            for method in ("nearest", "bilinear"):
                sub = recon.loc[recon["method"] == method]
                ax.scatter(
                    sub["gradient_p95"],
                    sub[TIER_B_OUTCOME],
                    s=5,
                    alpha=0.6,
                    color=METHOD_COLORS[method],
                    label=method.capitalize(),
                    linewidths=0,
                )
            ax.set_yscale("log")
            ax.set_xscale("log")
            ax.set_xlabel(f"{plain('gradient_p95')} ({AXIS_UNITS[name]} cell$^{{-1}}$)")
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_ylabel(f"{plain(TIER_B_OUTCOME)} ({AXIS_UNITS[name]})")
            ax.set_title(TIER_TITLES[name])
            ax.legend(markerscale=2, frameon=False)
        fig.tight_layout()
        return _finish(fig, path)


# ---------------------------------------------------------------------------
# Idealized examples (one field per Tier A family)
# ---------------------------------------------------------------------------

# One representative field per family, each inside the generator's sampling
# ranges (manufactured._sample_field), on a 16-cell source grid regridded to a
# 24-cell target grid (refinement ratio 1.5; the estate uses 8 to 32 source
# cells and ratios of about 1.5 to 4). A non-integer ratio keeps the target
# cells from nesting inside source cells, so nearest and conservative differ.
# These are illustrations built from the generator's exact cell means; they
# read no estate row, test or otherwise.
IDEALIZED_CASES = {
    "affine": mf.ManufacturedField("affine", base=4.0, amplitude=0.0, p1=1.2, p2=-0.6),
    "front": mf.ManufacturedField("front", base=0.5, amplitude=2.0, p1=0.43, p2=0.0),
    "pulse": mf.ManufacturedField(
        "pulse", base=0.2, amplitude=4.0, p1=0.30, p2=0.52, p3=0.35, p4=0.60
    ),
    "wave": mf.ManufacturedField("wave", base=2.5, amplitude=1.2, p1=2, p2=1, p3=0.7, p4=1.9),
}
IDEALIZED_N_SOURCE = 16
IDEALIZED_N_TARGET = 24


def idealized_examples(
    n_source: int = IDEALIZED_N_SOURCE, n_target: int = IDEALIZED_N_TARGET
) -> dict[str, dict[str, object]]:
    """Source means, exact target means, each method's result and its error, per family.

    The error is the Tier A accuracy outcome: mean absolute error divided by
    the exact field's range of values (floored at 5% of its mean), the same
    scale ``manufactured.make_manufactured_plan_outcomes`` uses.
    """
    src = mf.RectilinearGrid.unit_square(n_source)
    tgt = mf.RectilinearGrid.unit_square(n_target)
    operators = {
        "nearest": mf.nearest_regrid,
        "bilinear": mf.bilinear_regrid,
        "conservative": mf.conservative_regrid,
    }
    cases: dict[str, dict[str, object]] = {}
    for family, field in IDEALIZED_CASES.items():
        source = field.cell_means(src)
        exact = field.cell_means(tgt)
        scale = max(float(np.ptp(exact)), abs(float(exact.mean())) * 0.05, 1e-12)
        results = {name: op(source, src, tgt) for name, op in operators.items()}
        errors = {name: float(np.mean(np.abs(r - exact)) / scale) for name, r in results.items()}
        cases[family] = {"source": source, "exact": exact, "results": results, "error": errors}
    return cases


def fig_idealized_examples(path: Path | None = None) -> plt.Figure | None:
    """Three rows per family: the coarse source, the exact target, bilinear minus exact."""
    cases = idealized_examples()
    extent = (0.0, 1.0, 0.0, 1.0)
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(3, 4, figsize=(6.9, 4.7), layout="constrained")
        for col, (family, case) in enumerate(cases.items()):
            lo = float(min(case["source"].min(), case["exact"].min()))
            hi = float(max(case["source"].max(), case["exact"].max()))
            for row, key in enumerate(("source", "exact")):
                image = axes[row, col].imshow(
                    case[key], origin="lower", extent=extent, cmap="viridis",
                    vmin=lo, vmax=hi, interpolation="nearest",
                )
            bar = fig.colorbar(image, ax=axes[:2, col], location="right", shrink=0.6, aspect=25)
            bar.ax.tick_params(labelsize=5.5)
            diff = case["results"]["bilinear"] - case["exact"]
            limit = max(float(np.abs(diff).max()), 1e-9)
            image = axes[2, col].imshow(
                diff, origin="lower", extent=extent, cmap="RdBu_r",
                vmin=-limit, vmax=limit, interpolation="nearest",
            )
            bar = fig.colorbar(image, ax=axes[2, col], location="right", shrink=0.9, aspect=12)
            bar.ax.tick_params(labelsize=5.5)
            err = case["error"]
            axes[0, col].set_title(family.capitalize())
            axes[2, col].set_xlabel(
                "normalized error\n"
                f"nearest {err['nearest']:.3f}, bilinear {err['bilinear']:.3f}\n"
                f"conservative {err['conservative']:.3f}",
                fontsize=6,
            )
        for ax in axes.flat:
            ax.set_xticks([])
            ax.set_yticks([])
        times = r"$\times$"
        axes[0, 0].set_ylabel(f"Source, {IDEALIZED_N_SOURCE}{times}{IDEALIZED_N_SOURCE}")
        axes[1, 0].set_ylabel(f"Exact, {IDEALIZED_N_TARGET}{times}{IDEALIZED_N_TARGET}")
        axes[2, 0].set_ylabel("Bilinear $-$ exact")
        return _finish(fig, path)


# ---------------------------------------------------------------------------
# Numbers table
# ---------------------------------------------------------------------------


def _md_table(frame: pd.DataFrame, floatfmt: str = ".4g") -> str:
    """Render a frame as a GitHub-flavoured Markdown table."""
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = []
    for _, row in frame.iterrows():
        cells = [format(v, floatfmt) if isinstance(v, float) else str(v) for v in row]
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, rule, *body])


def build_summary(sample_root: Path, fig_dir: Path, out_md: Path) -> dict[str, object]:
    """Compute every reported number, write the four figures and the Markdown table."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    tier_a, mrms, imerg = load_nontest_frames(sample_root)
    paths = course_sample_paths(sample_root)
    tier_a = add_cells_per_feature(tier_a)
    events_a = tier_a_event_table(tier_a)
    mrms_cfg, imerg_cfg = tier_b_config_table(mrms), tier_b_config_table(imerg)
    cfg_counts = {
        "MRMS": tierb_nontest_config_counts(paths["tier_b_mrms_dir"]),
        "IMERG": tierb_nontest_config_counts(paths["tier_b_imerg_dir"]),
    }

    fig_idealized_examples(fig_dir / "fig_ds0_idealized_examples.pdf")
    fig_outcome_distribution(tier_a, mrms, imerg, fig_dir / "fig_ds1_outcome_distribution.pdf")
    corr_a = tier_a_correlation(events_a)
    fig_tier_a_correlation(corr_a, fig_dir / "fig_ds2_tier_a_correlation.pdf")
    corrs_b = tier_b_correlations(mrms_cfg, imerg_cfg)
    fig_tier_b_correlation(corrs_b, fig_dir / "fig_ds3_tier_b_correlation.pdf")
    fig_feature_vs_outcome(tier_a, mrms, imerg, fig_dir / "fig_ds4_feature_vs_outcome.pdf")

    # ---- numbers
    a_cols = [
        *NUMERIC_FEATURES,
        TIER_A_OUTCOME,
        "abs_bias",
        "conservation_defect_rel",
        "spectrum_deviation",
        "cold_latency_s",
        "peak_mem_mb",
    ]
    b_cols = [
        *TIERB_NUMERIC_FEATURES,
        "rmse",
        "mae",
        "bias",
        "conservation_defect_rel",
        "variance_ratio",
        "unmapped_target_frac",
        "nan_bleed_count",
    ]
    out: dict[str, object] = {}
    lines: list[str] = []
    w = lines.append
    w("# Module 3 data summary: cleaning and exploratory-analysis numbers")
    w("")
    w(
        "Every number below is computed by "
        "`terraroute/src/terraroute/data_summary.py` "
        "(`uv run --locked python -m terraroute.data_summary` from `terraroute/`) "
        "and is the same code the executed notebooks 01 and 02 call. Generated 2026-11-04."
    )
    w("")
    w("## Rows used (non-test only)")
    w("")
    w(
        f"- Tier A: {len(tier_a)} method rows = {len(events_a)} events (train + calibration of "
        f"`split_by_event(seed=0)`; the test partition was discarded unread; the other "
        f"{2500 - len(events_a)} of 2,500 events are test). Methods per event: "
        f"{', '.join(METHOD_ORDER)}."
    )
    for name, estate, cfg in (("MRMS", mrms, mrms_cfg), ("IMERG", imerg, imerg_cfg)):
        w(
            f"- Tier B {name}: {len(estate)} label rows over {len(cfg)} configs "
            f"(`load_tierb_estate`, `include_test=False`, vacuous rows removed)."
        )
    w("- Nothing under `results/` was opened. Heavy-tailed errors were not removed.")
    w("")
    w("## Outcomes the models predict")
    w("")
    w(
        "Tier A models (`model.OUTCOMES`) predict `accuracy_error` among other outcomes and the "
        "`joint_pass` label; this summary analyses `accuracy_error` (the accuracy outcome). "
        "Tier B GAM/GB/CNN rungs predict `rmse` (`TIERB_GAM_OUTCOME`, `TIERB_GB_OUTCOME`); "
        "outcome analyses use reconstruction-geometry rows, the decision-bearing layer."
    )
    w("")

    w("## Missing, non-finite, and zero values")
    w("")
    for label, frame, cols in (
        ("Tier A", tier_a, a_cols),
        ("Tier B MRMS", mrms, b_cols),
        ("Tier B IMERG", imerg, b_cols),
    ):
        ms = missing_summary(frame, cols)
        flagged = ms.loc[(ms["n_missing"] > 0) | (ms["n_nonfinite"] > 0)]
        out[f"missing_{label}"] = flagged
        w(
            f"**{label}** ({len(frame)} rows, {len(cols)} numeric columns checked): "
            f"{int(ms['n_missing'].sum())} missing, {int(ms['n_nonfinite'].sum())} "
            f"non-finite cells in {len(flagged)} column(s)."
        )
        if len(flagged):
            w("")
            w(_md_table(flagged))
        w("")
    intensive_missing = (
        tier_a.loc[tier_a["semantics"] == "intensive", "conservation_budget"].isna().sum()
    )
    w(
        'Tier A `conservation_budget` is missing exactly where `semantics == "intensive"` '
        f"({int(tier_a['conservation_budget'].isna().sum())} rows, "
        f"{int(intensive_missing)} of them intensive): mass conservation does not apply to "
        "an intensive field, so this is "
        "by-design structural missingness, not a data error."
    )
    w("")

    w("## Exact zeros in outcome and flat-field columns")
    w("")
    zero_cols = [
        "accuracy_error", "abs_bias", "conservation_defect_rel", "rmse", "mae",
        "variogram_range_km", "gradient_p50", "gradient_p95", "zero_fraction",
    ]  # fmt: skip
    for label, frame in (("Tier A", tier_a), ("Tier B MRMS", mrms), ("Tier B IMERG", imerg)):
        cols = [c for c in zero_cols if c in frame.columns]
        zs = missing_summary(frame, cols)
        zs = zs.loc[zs["n_zero"] > 0, ["column", "n_rows", "n_zero"]]
        out[f"zeros_{label}"] = zs
        found = "; ".join(f"{r.column} {r.n_zero}/{r.n_rows}" for r in zs.itertuples())
        w(f"**{label}**: " + (found or "no exact zeros in these columns") + ".")
        w("")
    flat = mrms_cfg.loc[mrms_cfg["variogram_range_km"] <= 0, ["config_id", "zero_fraction"]]
    out["flat_mrms"] = flat
    flat_ids = ", ".join(f"`{c}` (zero_fraction {z:g})" for c, z in flat.itertuples(index=False))
    w(
        f"MRMS configs with a degenerate (zero) variogram range: {len(flat)} ({flat_ids}). "
        "A field that is entirely zero has no spatial structure to fit; the code records 0.0 for "
        "the range, and every method reproduces it exactly (rmse 0). The range check flags these "
        "rows because a range of 0 km is not a physical correlation length. They are kept: a dry "
        "scene is a real event the router must handle."
    )
    w("")

    w("## Duplicates")
    w("")
    dup_a = duplicate_key_report(tier_a, ["event_id", "method"])
    dup_a_event = duplicate_key_report(events_a, ["event_id"])
    out["dup_a"] = dup_a
    w(
        f"- Tier A (event_id, method): {dup_a['n_rows']} rows, "
        f"{dup_a['n_duplicate_rows']} duplicates. "
        f"One row per event after collapsing methods: {dup_a_event['n_rows']} events, "
        f"{dup_a_event['n_duplicate_rows']} duplicates."
    )
    for name, estate in (("MRMS", mrms), ("IMERG", imerg)):
        d = duplicate_key_report(estate, ["config_id", "method"])
        w(
            f"- Tier B {name} (config_id, method): {d['n_rows']} rows, "
            f"{d['n_duplicate_rows']} duplicates."
        )
    w("")

    w("## Vacuous-row rule (Tier B)")
    w("")
    for name, estate in (("MRMS", mrms), ("IMERG", imerg)):
        c = cfg_counts[name]
        expected = 3 * c["n_configs"] - c["n_shifted"]
        w(
            f"- {name}: {c['n_configs']} non-test configs ({c['n_shifted']} shifted, "
            f"{c['n_reconstruction']} reconstruction). Three methods per config would be "
            f"{3 * c['n_configs']} rows; the rule removes one conservative row per shifted config "
            f"({c['n_shifted']}), leaving {expected} expected and {len(estate)} observed "
            f"({'match' if expected == len(estate) else 'MISMATCH'}). All remaining rows are "
            f'`accuracy_discrimination == "discriminating"`: '
            f"{bool((estate['accuracy_discrimination'] == 'discriminating').all())}."
        )
    w("")
    w(
        "Units: MRMS units after decode = "
        f"{sorted(set(mrms['units']))}; IMERG units = {sorted(set(imerg['units']))}."
    )
    w("")

    w("## Constant (zero-variance) numeric features")
    w("")
    const_a = constant_columns(tier_a, NUMERIC_FEATURES)
    const_m = constant_columns(mrms, TIERB_NUMERIC_FEATURES)
    const_i = constant_columns(imerg, TIERB_NUMERIC_FEATURES)
    out.update(const_a=const_a, const_m=const_m, const_i=const_i)
    w(
        f"- Tier A ({len(NUMERIC_FEATURES)} model numeric features): {len(const_a)} constant: "
        f"{', '.join(f'`{c}`' for c in const_a)}."
    )
    w(
        f"- Tier B MRMS ({len(TIERB_NUMERIC_FEATURES)} features): {len(const_m)} constant: "
        f"{', '.join(f'`{c}`' for c in const_m) or 'none'}."
    )
    w(f"- Tier B IMERG: {len(const_i)} constant: {', '.join(f'`{c}`' for c in const_i) or 'none'}.")
    w("")
    w(
        "Constant means `max - min <= 1e-9 * max(1, |median|)` (`constant_columns`). Target cell "
        "size (`dst_res_deg`) is constant by design in Tier B: each product is regridded back "
        "onto its own native grid (0.01 degree for MRMS, 0.1 degree for IMERG). It is not "
        "exactly equal across rows (it differs by about 1e-14 from float rounding), and an "
        "earlier exact-equality check let that noise through, which produced a spurious "
        "IMERG correlation of -0.85 between `dst_res_deg` and the window latitude edges. "
        "Tolerance-based detection removes it from the constant-feature-free analyses below."
    )
    w("")

    w("## Range checks")
    w("")
    for label, frame, rules in (
        ("Tier A", tier_a, TIER_A_RANGE_RULES),
        ("Tier B MRMS", mrms, TIER_B_RANGE_RULES),
        ("Tier B IMERG", imerg, TIER_B_RANGE_RULES),
    ):
        rc = range_check(frame, rules)
        out[f"range_{label}"] = rc
        w(
            f"**{label}**: {len(rc)} rules, {int(rc['n_violations'].sum())} total violations "
            f"({'all pass' if rc['n_violations'].sum() == 0 else 'see table'})."
        )
        w("")
        w(_md_table(rc))
        w("")

    w("## Outliers (Tukey 1.5 x IQR, counted not removed)")
    w("")
    ol_a = iqr_outlier_summary(tier_a, TIER_A_OUTCOME)
    w(f"Tier A `{TIER_A_OUTCOME}` by method (events x method rows):")
    w("")
    w(_md_table(ol_a))
    w("")
    for name, estate in (("MRMS", mrms), ("IMERG", imerg)):
        ol = iqr_outlier_summary(reconstruction_rows(estate), TIER_B_OUTCOME)
        out[f"outliers_{name}"] = ol
        w(f"Tier B {name} `rmse` by method, reconstruction rows:")
        w("")
        w(_md_table(ol))
        w("")
    out["outliers_A"] = ol_a

    w("## Dry cells (Tier B `zero_fraction`, one row per config)")
    w("")
    dry_rows = []
    for name, cfg in (("MRMS", mrms_cfg), ("IMERG", imerg_cfg)):
        z = cfg["zero_fraction"]
        dry_rows.append(
            {
                "product": name,
                "configs": len(z),
                "mean": float(z.mean()),
                "median": float(z.median()),
                "share_all_wet_(=0)": float((z == 0).mean()),
                "share_over_half_dry": float((z > 0.5).mean()),
                "share_all_dry_(=1)": float((z == 1).mean()),
            }
        )
    out["dry"] = pd.DataFrame(dry_rows)
    w(_md_table(out["dry"]))
    w("")

    w("## Pass/fail balance (Tier A `joint_pass`)")
    w("")
    balance = pass_balance(tier_a, "joint_pass", by=["method", "semantics", "field_family"])
    out["balance"] = balance
    w(
        f"`joint_pass` is True when a row meets every registered limit that applies to it "
        f"(`budgets.add_joint_pass`). Tier A, {len(tier_a)} non-test rows:"
    )
    w("")
    w(_md_table(balance, floatfmt=".3f"))
    w("")
    limit_rows = []
    for outcome, budget in OUTCOME_TO_BUDGET.items():
        applicable = tier_a[budget].notna()
        fails = applicable & (tier_a[outcome] > tier_a[budget])
        limit_rows.append(
            {"limit": budget, "rows_applicable": int(applicable.sum()),
             "share_of_all_rows_failing": float(fails.mean())}
        )
    out["limit_failures"] = pd.DataFrame(limit_rows)
    w("Which limit a failing row breaks (a row can break more than one):")
    w("")
    w(_md_table(out["limit_failures"], floatfmt=".3f"))
    w("")
    w(
        "Tier B's pass label is computed from each pair's full-resolution reference field "
        "(`tierb_budgets.add_tierb_accuracy_scale`), which the course sample omits (no "
        "`pairs/`), so its balance on non-test rows is not computed here. The September "
        "record reports Tier B pass rates on test rows only, which this analysis does not use."
    )
    w("")

    w("## Strongly correlated feature pairs (|rho| >= 0.8, Spearman)")
    w("")
    pairs_a = strong_pairs(corr_a)
    out["pairs_a"] = pairs_a
    w(f"**Tier A** ({len(corr_a)} non-constant features, {len(events_a)} events):")
    w("")
    w(_md_table(pairs_a) if len(pairs_a) else "none")
    off = corr_a.where(~np.eye(len(corr_a), dtype=bool)).abs().stack()
    (top_a, top_b) = off.idxmax()
    out["max_pair_a"] = (top_a, top_b, float(corr_a.loc[top_a, top_b]))
    w("")
    w(
        f"Largest Tier A off-diagonal |rho|: `{top_a}` / `{top_b}` = "
        f"{corr_a.loc[top_a, top_b]:+.2f}."
    )
    w("")
    for name, corr in corrs_b.items():
        pairs_b = strong_pairs(corr)
        out[f"pairs_{name}"] = pairs_b
        n_cfg = len(mrms_cfg) if name == "MRMS" else len(imerg_cfg)
        w(f"**Tier B {name}** ({len(corr)} non-constant features, {n_cfg} configs):")
        w("")
        w(_md_table(pairs_b) if len(pairs_b) else "none")
        w("")

    w("## Feature-outcome Spearman correlations (top 6 by |rho|, per method)")
    w("")
    fo_a = feature_outcome_spearman(
        tier_a, NUMERIC_FEATURES + ["cells_per_feature"], TIER_A_OUTCOME, by="method"
    )
    out["fo_a"] = fo_a
    w(f"**Tier A**, outcome `{TIER_A_OUTCOME}` (each method {len(events_a)} events):")
    w("")
    for method, group in fo_a.groupby("group"):
        top = group.reindex(group["rho"].abs().sort_values(ascending=False).index).head(6)
        w(f"`{method}`: " + "; ".join(f"{r.feature} {r.rho:+.2f}" for r in top.itertuples()))
        w("")
    fam_rows = []
    for family, sub in tier_a.loc[tier_a["method"] == "bilinear"].groupby("field_family"):
        fam_rows.append(
            {
                "family": family,
                "n_events": len(sub),
                "rho(cells_per_feature, accuracy_error), bilinear": float(
                    sub["cells_per_feature"].corr(sub[TIER_A_OUTCOME], method="spearman")
                ),
                "median cells_per_feature": float(sub["cells_per_feature"].median()),
                "median accuracy_error": float(sub[TIER_A_OUTCOME].median()),
            }
        )
    fam = pd.DataFrame(fam_rows)
    out["fam"] = fam
    w("Tier A resolvability by family (bilinear rows):")
    w("")
    w(_md_table(fam))
    w("")
    for name, estate in (("MRMS", mrms), ("IMERG", imerg)):
        recon = reconstruction_rows(estate)
        fo = feature_outcome_spearman(recon, TIERB_NUMERIC_FEATURES, TIER_B_OUTCOME, by="method")
        out[f"fo_{name}"] = fo
        w(f"**Tier B {name}**, outcome `rmse`, reconstruction rows:")
        w("")
        for method, group in fo.groupby("group"):
            top = group.reindex(group["rho"].abs().sort_values(ascending=False).index).head(6)
            w(
                f"`{method}` (n={int(group['n'].iloc[0])}): "
                + "; ".join(f"{r.feature} {r.rho:+.2f}" for r in top.itertuples())
            )
            w("")

    w("## Figures")
    w("")
    w("Files are in `report/figures/`. Takeaways are filled from the numbers above.")
    w("")
    out["lines"] = lines
    out["tier_a"], out["mrms"], out["imerg"] = tier_a, mrms, imerg
    out["w"] = w
    out["out_md"] = out_md
    return out


def figure_takeaways(out: dict[str, object]) -> list[str]:
    """One data-driven sentence per figure."""
    ol_a, ol_m, ol_i = out["outliers_A"], out["outliers_MRMS"], out["outliers_IMERG"]
    fo_a = out["fo_a"]
    fam = out["fam"]

    def med(frame, m):
        return float(frame.loc[frame["method"] == m, "median"].iloc[0])

    s1 = (
        f"fig_ds1_outcome_distribution.pdf: observed median accuracy_error "
        f"nearest {med(ol_a, 'nearest'):.4f}, bilinear {med(ol_a, 'bilinear'):.4f}, "
        f"conservative {med(ol_a, 'conservative'):.4f}; MRMS rmse medians nearest "
        f"{med(ol_m, 'nearest'):.3f} vs bilinear {med(ol_m, 'bilinear'):.3f}, IMERG "
        f"{med(ol_i, 'nearest'):.3f} vs {med(ol_i, 'bilinear'):.3f}; errors span orders of "
        f"magnitude (log axis) and the high-outlier counts are "
        f"Tier A {int(ol_a['n_high_outliers'].sum())}, MRMS {int(ol_m['n_high_outliers'].sum())}, "
        f"IMERG {int(ol_i['n_high_outliers'].sum())} rows. Rows with rmse exactly 0 "
        f"(MRMS {int((out['mrms']['rmse'] == 0).sum())}) cannot be drawn on a log axis and are "
        f"omitted from the boxes only."
    )
    pa = out["pairs_a"]
    s2 = (
        f"fig_ds2_tier_a_correlation.pdf: {len(pa)} feature pair(s) reach |rho| >= 0.8"
        + (
            ": " + ", ".join(f"{r.feature_a}/{r.feature_b} ({r.rho:+.2f})" for r in pa.itertuples())
            if len(pa)
            else ""
        )
        + "."
    )
    pm, pi = out["pairs_MRMS"], out["pairs_IMERG"]
    s3 = (
        f"fig_ds3_tier_b_correlation.pdf: MRMS has {len(pm)} and IMERG {len(pi)} feature pairs "
        f"at |rho| >= 0.8 (listed above)."
    )
    cf = fo_a.loc[(fo_a["feature"] == "cells_per_feature") & (fo_a["group"] == "bilinear"), "rho"]
    s4 = (
        f"fig_ds4_feature_vs_outcome.pdf: Tier A bilinear accuracy_error versus cells per "
        f"feature scale has Spearman rho {float(cf.iloc[0]):+.2f} overall, and per family "
        + ", ".join(f"{r.family} {r._3:+.2f}" for r in fam.itertuples())
        + "; Tier B panels "
        "show rmse versus gradient_p95 (conservative coincides with nearest and is not drawn); "
        "their Spearman rho values are listed above."
    )
    return [s1, s2, s3, s4]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    repo = Path(__file__).resolve().parents[2]
    parser.add_argument("--sample-root", type=Path, default=repo / "data/course_sample")
    parser.add_argument("--fig-dir", type=Path, default=repo / "report/figures")
    parser.add_argument(
        "--out-md", type=Path, default=repo / "report/tables/data-summary-eda-2026-11-04.md"
    )
    args = parser.parse_args(argv)
    plt.switch_backend("Agg")  # file output only; notebooks keep their inline backend
    out = build_summary(args.sample_root, args.fig_dir, args.out_md)
    write = out["w"]
    for sentence in figure_takeaways(out):
        write(f"- {sentence}")
    write("")
    args.out_md.write_text("\n".join(out["lines"]) + "\n")
    print(f"wrote {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
