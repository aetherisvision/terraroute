"""Optional ``eda-toolkit`` adapter with TerraRoute scientific and split-safety guardrails.

Wraps ``eda_toolkit.flex_corr_matrix`` and ``eda_toolkit.stacked_crosstab_plot``
behind fail-closed checks so exploratory significance plots never:

1. leak ``calibration`` or ``test`` rows (only ``train`` and ``validation`` are admitted),
2. inflate effective sample size across repeated method rows (deduplicates to ``config_id``
   or aggregates to ``family`` level before pairwise significance tests),
3. rank floating-point noise on constant features (strips via
   :func:`terraroute.data_summary.constant_columns`),
4. mix outcome columns into pre-execution input correlations unless requested, or
5. leave open Matplotlib figures under headless ``Agg`` execution.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import pandas as pd

from terraroute import data_summary as ds
from terraroute.study import eda
from terraroute.study.features.frame import DEFAULT_SPLITS, LADDER_OUTCOMES

CorrMethod = Literal["spearman", "pearson", "kendall"]
DedupUnit = Literal["config_id", "family"]
PAdjustMethod = Literal["fdr_bh", "bonferroni"]
SigMethod = Literal["stars", "mask"]

_INSTALL_HINT = "eda-toolkit is optional; install with `pip install 'terraroute[eda]'`"


class EdaToolkitUnavailable(ImportError):
    """Raised when an optional ``eda-toolkit`` helper is called without ``eda-toolkit``."""


@dataclass(frozen=True)
class CorrelationSignificanceResult:
    """Correlation, adjusted p-value, and sample-size matrices from ``eda-toolkit``."""

    corr: pd.DataFrame
    pvalues: pd.DataFrame
    sample_sizes: pd.DataFrame
    unit: DedupUnit
    n_units: int
    corr_method: CorrMethod
    p_adjust: PAdjustMethod | None
    columns: tuple[str, ...]
    saved_paths: tuple[Path, ...]


def is_eda_toolkit_available() -> bool:
    """Return True when ``eda_toolkit`` is importable in the current environment."""
    return importlib.util.find_spec("eda_toolkit") is not None


def _load_eda_toolkit() -> Any:
    try:
        return importlib.import_module("eda_toolkit")
    except ImportError as err:
        raise EdaToolkitUnavailable(_INSTALL_HINT) from err


def _require_dev_splits(frame: pd.DataFrame) -> None:
    if frame.empty:
        raise ValueError("input frame is empty")
    if "split" in frame.columns:
        present = set(frame["split"].dropna().astype(str).unique())
        disallowed = sorted(present - set(DEFAULT_SPLITS))
        if disallowed:
            raise ValueError(
                f"EDA refuses non-development split(s) {disallowed}; allowed: {DEFAULT_SPLITS}"
            )


def prepare_correlation_frame(
    frame: pd.DataFrame,
    *,
    cols: Sequence[str] | None = None,
    dedup_unit: DedupUnit = "config_id",
    include_outcomes: bool = False,
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Validate, deduplicate to ``dedup_unit``, and select varying numeric inputs."""
    _require_dev_splits(frame)

    if cols is None:
        selected = [col for col in eda.NUMERIC if col in frame.columns]
    else:
        selected = list(dict.fromkeys(cols))
        missing = [col for col in selected if col not in frame.columns]
        if missing:
            raise ValueError(f"requested correlation column(s) missing: {missing}")

    if not include_outcomes:
        leaked_outcomes = sorted(set(selected) & set(LADDER_OUTCOMES))
        if leaked_outcomes:
            raise ValueError(
                f"outcome column(s) {leaked_outcomes} require include_outcomes=True"
            )

    if dedup_unit == "config_id":
        if "config_id" not in frame.columns:
            raise ValueError("dedup_unit='config_id' requires a 'config_id' column")
        deduped = frame.drop_duplicates("config_id", keep="first").reset_index(drop=True)
    elif dedup_unit == "family":
        if "family" not in frame.columns:
            raise ValueError("dedup_unit='family' requires a 'family' column")
        base = (
            frame.drop_duplicates("config_id", keep="first")
            if "config_id" in frame.columns
            else frame
        )
        deduped = base.groupby("family", sort=True, as_index=False)[selected].mean()
    else:
        raise ValueError(f"unknown dedup_unit {dedup_unit!r}; expected 'config_id' or 'family'")

    const = set(ds.constant_columns(deduped, selected))
    varying = tuple(col for col in selected if col not in const)
    if len(varying) < 2:
        raise ValueError(
            f"correlation analysis requires >= 2 varying numeric columns; got {list(varying)}"
        )
    return deduped.loc[:, list(varying)].astype(float), varying


def _resolve_output_targets(
    save_png: str | Path | None,
    save_svg: str | Path | None,
) -> tuple[Path | None, Path | None, str | None]:
    png_path = Path(save_png) if save_png is not None else None
    svg_path = Path(save_svg) if save_svg is not None else None
    if png_path is not None and svg_path is not None and png_path.stem != svg_path.stem:
        raise ValueError(
            f"save_png stem ({png_path.stem!r}) must match save_svg stem ({svg_path.stem!r})"
        )
    stem = (png_path or svg_path).stem if (png_path or svg_path) else None
    if png_path is not None:
        png_path.parent.mkdir(parents=True, exist_ok=True)
    if svg_path is not None:
        svg_path.parent.mkdir(parents=True, exist_ok=True)
    return png_path, svg_path, stem


def _close_new_figures(before: set[int]) -> None:
    for fig_num in set(plt.get_fignums()) - before:
        plt.close(fig_num)


def correlation_with_significance(
    frame: pd.DataFrame,
    *,
    cols: Sequence[str] | None = None,
    dedup_unit: DedupUnit = "config_id",
    corr_method: CorrMethod = "spearman",
    p_adjust: PAdjustMethod | None = "fdr_bh",
    significance_level: float = 0.05,
    significance_method: SigMethod = "stars",
    filter_significance: float | None = None,
    corr_threshold: float | None = None,
    triangular: bool = True,
    include_outcomes: bool = False,
    use_plain_labels: bool = True,
    save_png: str | Path | None = None,
    save_svg: str | Path | None = None,
    title: str | None = None,
    figsize: tuple[int, int] = (10, 8),
    cbar_label: str | None = None,
) -> CorrelationSignificanceResult:
    """Compute correlation and adjusted significance overlays via ``eda_toolkit``."""
    prepared, active_cols = prepare_correlation_frame(
        frame,
        cols=cols,
        dedup_unit=dedup_unit,
        include_outcomes=include_outcomes,
    )
    toolkit = _load_eda_toolkit()
    png_path, svg_path, stem = _resolve_output_targets(save_png, save_svg)
    wants_plot = stem is not None
    label_names = {col: ds.plain(col) for col in active_cols} if use_plain_labels else None

    resolved_title = title or (
        f"{corr_method.title()} correlation ({dedup_unit}, n={len(prepared)})"
    )
    before_figs = set(plt.get_fignums())
    if wants_plot:
        plt.switch_backend("Agg")

    try:
        result = toolkit.flex_corr_matrix(
            df=prepared,
            cols=list(active_cols),
            annot=True,
            cmap="coolwarm",
            save_plots=wants_plot,
            image_path_png=str(png_path.parent) if png_path is not None else None,
            image_path_svg=str(svg_path.parent) if svg_path is not None else None,
            image_filename=stem,
            figsize=figsize,
            title=resolved_title,
            triangular=triangular,
            label_names=label_names,
            cbar_label=cbar_label or f"{corr_method.title()} correlation",
            corr_method=corr_method,
            show_significance=True,
            significance_level=significance_level,
            significance_method=significance_method,
            p_adjust=p_adjust,
            filter_significance=filter_significance,
            corr_threshold=corr_threshold,
            return_corr=True,
            return_sig=True,
            return_n=True,
            show_plot=wants_plot,
        )
    finally:
        _close_new_figures(before_figs)

    corr_df, sig_df, n_df = result
    saved = tuple(p for p in (png_path, svg_path) if p is not None and p.is_file())
    return CorrelationSignificanceResult(
        corr=corr_df,
        pvalues=sig_df,
        sample_sizes=n_df,
        unit=dedup_unit,
        n_units=int(len(prepared)),
        corr_method=corr_method,
        p_adjust=p_adjust,
        columns=tuple(str(col) for col in corr_df.columns),
        saved_paths=saved,
    )


def routing_crosstab_report(
    frame: pd.DataFrame,
    *,
    row_col: str,
    col_col: str,
    save_png: str | Path | None = None,
    save_svg: str | Path | None = None,
    title: str | None = None,
    figsize: tuple[int, int] = (10, 6),
) -> dict[str, pd.DataFrame]:
    """Build normalized and count crosstabs for categorical/routing diagnostics."""
    _require_dev_splits(frame)
    for required in (row_col, col_col):
        if required not in frame.columns:
            raise ValueError(f"missing crosstab column {required!r}")

    toolkit = _load_eda_toolkit()
    png_path, svg_path, stem = _resolve_output_targets(save_png, save_svg)
    wants_plot = stem is not None
    levels = sorted(frame[col_col].dropna().astype(str).unique().tolist())

    save_formats: list[str] = []
    if png_path is not None:
        save_formats.append("png")
    if svg_path is not None:
        save_formats.append("svg")

    before_figs = set(plt.get_fignums())
    if wants_plot:
        plt.switch_backend("Agg")

    try:
        out = toolkit.stacked_crosstab_plot(
            df=frame.assign(
                **{
                    row_col: frame[row_col].astype(str),
                    col_col: frame[col_col].astype(str),
                }
            ),
            col=row_col,
            func_col=[col_col],
            legend_labels_list=[levels],
            title=[title or f"{col_col} by {row_col}"],
            image_path_png=str(png_path.parent) if png_path is not None else None,
            image_path_svg=str(svg_path.parent) if svg_path is not None else None,
            save_formats=save_formats or None,
            file_prefix=stem,
            output="plots_only" if wants_plot else "crosstabs_only",
            return_dict=True,
            figsize=figsize,
        )
    finally:
        _close_new_figures(before_figs)

    # stacked_crosstab_plot writes `<file_prefix>_<col_col>.<ext>`; align to exact caller path.
    if stem is not None:
        for target_path, ext in ((png_path, "png"), (svg_path, "svg")):
            if target_path is not None:
                produced = target_path.parent / f"{stem}_{col_col}.{ext}"
                if produced.is_file() and produced != target_path:
                    produced.replace(target_path)
    return dict(out)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="terraroute-eda-significance",
        description="Generate deduplicated EDA correlation significance matrices via eda-toolkit.",
    )
    parser.add_argument("--export", type=Path, required=True, help="sweep export directory")
    parser.add_argument("--out-dir", type=Path, required=True, help="directory for outputs")
    parser.add_argument("--dedup-unit", choices=("config_id", "family"), default="config_id")
    parser.add_argument(
        "--corr-method", choices=("spearman", "pearson", "kendall"), default="spearman"
    )
    parser.add_argument(
        "--p-adjust", choices=("fdr_bh", "bonferroni", "none"), default="fdr_bh"
    )
    args = parser.parse_args(argv)

    p_adjust: PAdjustMethod | None = None if args.p_adjust == "none" else args.p_adjust
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Keep matplotlib non-interactive for CLI runs even on headless runners.
    os.environ.setdefault("MPLBACKEND", "Agg")
    estate_df = eda.load_estate([args.export])
    stem = f"corr_sig_{args.dedup_unit}_{args.corr_method}"
    res = correlation_with_significance(
        estate_df,
        dedup_unit=args.dedup_unit,
        corr_method=args.corr_method,
        p_adjust=p_adjust,
        save_png=args.out_dir / f"{stem}.png",
        save_svg=args.out_dir / f"{stem}.svg",
    )
    res.corr.to_csv(args.out_dir / f"{stem}_corr.csv")
    res.pvalues.to_csv(args.out_dir / f"{stem}_pvalues.csv")
    res.sample_sizes.to_csv(args.out_dir / f"{stem}_sample_sizes.csv")
    summary = {
        "unit": res.unit,
        "n_units": res.n_units,
        "corr_method": res.corr_method,
        "p_adjust": res.p_adjust,
        "columns": list(res.columns),
        "saved_paths": [str(p) for p in res.saved_paths],
    }
    (args.out_dir / f"{stem}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


__all__ = [
    "CorrelationSignificanceResult",
    "EdaToolkitUnavailable",
    "correlation_with_significance",
    "is_eda_toolkit_available",
    "prepare_correlation_frame",
    "routing_crosstab_report",
]


if __name__ == "__main__":
    raise SystemExit(main())
