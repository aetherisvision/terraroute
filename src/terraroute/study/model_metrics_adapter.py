"""Optional ``model-metrics`` adapter with TerraRoute scientific and split guardrails.

Wraps selected evaluation, residual heteroskedasticity, OOD ROC/DeLong heatmap,
calibration summary, subgroup forest, class-separation, overlap, risk-adjusted
funnel, feature-Pareto, and 2D PDP helpers from ``model_metrics`` (>=0.0.7a5,
MIT license, ``https://lshpaner.github.io/model_metrics_docs/``) behind
fail-closed checks so exploratory diagnostics never:

1. leak ``calibration`` or ``test`` rows (only ``train`` and ``validation`` are admitted),
2. allow ``import model_metrics`` to overwrite ``builtins.help`` (fixed upstream in
   ``0.0.7a5``; kept as a defensive backstop),
3. skip stripping constant predictors before Breusch-Pagan / White tests,
4. mistake i.i.d. Fast DeLong or parametric residual p-values for family-clustered
   confirmatory hypothesis tests in :mod:`terraroute.study.confirmatory_statistics`, or
5. leave open Matplotlib figures or block on ``plt.show()`` under headless runs.

Explicit exclusions by design:
- ``model_metrics.model_registry`` (uses pickle/joblib ``_TolerantUnpickler`` shims
  and local MLflow conventions instead of SHA-256 verified manifests).
- ``model_metrics.align_features`` (silently fills missing predictors, violating
  fail-closed schema validation in :mod:`terraroute.data.contract`).
"""

from __future__ import annotations

import argparse
import builtins
import importlib
import importlib.util
import json
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from terraroute import data_summary as ds
from terraroute.study.features.frame import DEFAULT_SPLITS

DedupUnit = Literal["family", "config_id", "case"]

EXPLORATORY_NOTE = (
    "Exploratory validation diagnostic only; does not replace family-clustered "
    "block-bootstrap or Holm-Bonferroni confirmatory inference."
)

_INSTALL_HINT = (
    "model-metrics is optional; install with `pip install 'terraroute[eval]'` "
    "or `uv sync --extra eval`."
)


class ModelMetricsUnavailable(ImportError):
    """Raised when an optional ``model-metrics`` helper is called without it installed."""


def _to_builtin(value: Any) -> Any:
    """Recursively convert NumPy/Path scalars into JSON-safe Python builtins."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return [_to_builtin(v) for v in value.tolist()]
    if isinstance(value, dict):
        return {str(k): _to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(v) for v in value]
    return value


@dataclass(frozen=True)
class ResidualDiagnosticsResult:
    """Residual and heteroskedasticity diagnostics computed on dev splits."""

    model_name: str
    dedup_unit: DedupUnit
    n_units: int
    usable_features: tuple[str, ...]
    diagnostics: dict[str, Any]
    heteroskedasticity: dict[str, Any]
    saved_paths: tuple[Path, ...]
    exploratory_only: bool = True
    note: str = EXPLORATORY_NOTE

    def to_dict(self) -> dict[str, Any]:
        return _to_builtin(
            {
                "model_name": self.model_name,
                "dedup_unit": self.dedup_unit,
                "n_units": self.n_units,
                "usable_features": list(self.usable_features),
                "diagnostics": self.diagnostics,
                "heteroskedasticity": self.heteroskedasticity,
                "saved_paths": [str(p) for p in self.saved_paths],
                "exploratory_only": self.exploratory_only,
                "note": self.note,
            }
        )


@dataclass(frozen=True)
class DeLongComparisonResult:
    """Correlated ROC AUC comparison between two binary detectors on dev splits."""

    model_names: tuple[str, str]
    dedup_unit: DedupUnit
    n_units: int
    auc1: float
    auc2: float
    auc_diff: float
    se_diff: float
    z: float
    p_value: float
    ci_lower: float
    ci_upper: float
    alpha: float
    saved_paths: tuple[Path, ...]
    exploratory_only: bool = True
    note: str = EXPLORATORY_NOTE

    def to_dict(self) -> dict[str, Any]:
        return _to_builtin(
            {
                "model_names": list(self.model_names),
                "dedup_unit": self.dedup_unit,
                "n_units": self.n_units,
                "auc1": self.auc1,
                "auc2": self.auc2,
                "auc_diff": self.auc_diff,
                "se_diff": self.se_diff,
                "z": self.z,
                "p_value": self.p_value,
                "ci_lower": self.ci_lower,
                "ci_upper": self.ci_upper,
                "alpha": self.alpha,
                "saved_paths": [str(p) for p in self.saved_paths],
                "exploratory_only": self.exploratory_only,
                "note": self.note,
            }
        )


@dataclass(frozen=True)
class OverlapComparisonResult:
    """Agreement and overlap crosstab between two binary routers."""

    label_a: str
    label_b: str
    dedup_unit: DedupUnit
    n_units: int
    table: pd.DataFrame
    saved_paths: tuple[Path, ...]
    exploratory_only: bool = True
    note: str = EXPLORATORY_NOTE


@dataclass(frozen=True)
class ViolationFunnelResult:
    """Group-level observed/expected risk-adjusted funnel summary."""

    group_col: str
    unit_label: str
    outcome_label: str
    min_volume: int
    overdispersion: bool
    group_table: pd.DataFrame
    saved_paths: tuple[Path, ...]
    exploratory_only: bool = True
    note: str = EXPLORATORY_NOTE


@dataclass(frozen=True)
class FeatureImportanceResult:
    """Feature Pareto ranking and optional 2D PDP plots for fitted estimators."""

    threshold: float
    importance_df: pd.DataFrame
    saved_paths: tuple[Path, ...]
    exploratory_only: bool = True
    note: str = EXPLORATORY_NOTE


@dataclass(frozen=True)
class CalibrationSummaryResult:
    """Binary calibration summary (CITL, slope, ICI, E50, E90, Emax) on dev splits."""

    model_names: tuple[str, ...]
    dedup_unit: DedupUnit
    n_units: int
    ci_level: float
    table: pd.DataFrame
    exploratory_only: bool = True
    note: str = EXPLORATORY_NOTE


@dataclass(frozen=True)
class SubgroupForestResult:
    """Subgroup AUC or calibration-slope forest table and optional plot."""

    model_names: tuple[str, ...]
    group_col: str
    metric: Literal["auc", "calibration_slope"]
    ci_level: float
    n_units: int
    table: pd.DataFrame
    saved_paths: tuple[Path, ...]
    exploratory_only: bool = True
    note: str = EXPLORATORY_NOTE


@dataclass(frozen=True)
class DeLongHeatmapResult:
    """Pairwise Fast DeLong comparison table and optional heatmap across models."""

    model_names: tuple[str, ...]
    dedup_unit: DedupUnit
    n_units: int
    value: Literal["p_value", "auc_diff"]
    p_adjust: Literal["holm", "bonferroni", "fdr_bh"] | None
    table: pd.DataFrame
    saved_paths: tuple[Path, ...]
    exploratory_only: bool = True
    note: str = EXPLORATORY_NOTE


@dataclass(frozen=True)
class ClassSeparationResult:
    """Event/non-event separation statistics (Yates slope, KS) and density plots."""

    model_names: tuple[str, ...]
    dedup_unit: DedupUnit
    n_units: int
    plot_type: Literal["kde", "hist"]
    table: pd.DataFrame
    saved_paths: tuple[Path, ...]
    exploratory_only: bool = True
    note: str = EXPLORATORY_NOTE


def is_model_metrics_available() -> bool:
    """Return True when ``model_metrics`` is importable in the current environment."""
    return importlib.util.find_spec("model_metrics") is not None


def _load_model_metrics() -> Any:
    """Import ``model_metrics`` while neutralizing its ``builtins.help`` override."""
    saved_help = builtins.help
    try:
        return importlib.import_module("model_metrics")
    except ImportError as err:
        raise ModelMetricsUnavailable(_INSTALL_HINT) from err
    finally:
        builtins.help = saved_help


@contextmanager
def _headless_matplotlib() -> Iterator[None]:
    """Suppress interactive ``plt.show()`` calls and close all newly created figures."""
    before = set(plt.get_fignums())
    plt.switch_backend("Agg")
    with patch.object(plt, "show", lambda *_args, **_kwargs: None):
        try:
            yield
        finally:
            for fig_num in set(plt.get_fignums()) - before:
                plt.close(fig_num)


def _require_dev_splits(frame: pd.DataFrame) -> None:
    if frame.empty:
        raise ValueError("input frame is empty")
    if "split" in frame.columns:
        if frame["split"].isna().any():
            raise ValueError("diagnostics refuse null/missing split values")
        present = set(frame["split"].astype(str).unique())
        disallowed = sorted(present - set(DEFAULT_SPLITS))
        if disallowed:
            raise ValueError(
                f"diagnostics refuse non-development split(s) {disallowed}; "
                f"allowed: {DEFAULT_SPLITS}"
            )


def prepare_diagnostic_frame(
    frame: pd.DataFrame,
    *,
    required_cols: Sequence[str],
    numeric_cols: Sequence[str] = (),
    dedup_unit: DedupUnit = "family",
) -> pd.DataFrame:
    """Enforce dev splits, finite numeric inputs, and unit deduplication."""
    _require_dev_splits(frame)
    selected = list(dict.fromkeys([*required_cols, *numeric_cols]))
    missing = [col for col in selected if col not in frame.columns]
    if missing:
        raise ValueError(f"required column(s) missing: {missing}")

    work = frame.copy()
    for col in numeric_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    if numeric_cols:
        finite_mask = np.isfinite(work.loc[:, list(numeric_cols)].to_numpy(dtype=float)).all(axis=1)
        work = work.loc[finite_mask].copy()
    if work.empty:
        raise ValueError("no finite rows remain after filtering required numeric columns")

    if dedup_unit == "case":
        return work.reset_index(drop=True)

    if dedup_unit == "config_id":
        if "config_id" not in work.columns:
            raise ValueError("dedup_unit='config_id' requires a 'config_id' column")
        group_col = "config_id"
    elif dedup_unit == "family":
        if "family" not in work.columns:
            raise ValueError("dedup_unit='family' requires a 'family' column")
        group_col = "family"
    else:
        raise ValueError(
            f"unknown dedup_unit {dedup_unit!r}; expected 'family', 'config_id', or 'case'"
        )

    agg_spec: dict[str, str] = {}
    numeric_set = set(numeric_cols)
    for col in selected:
        if col == group_col:
            continue
        agg_spec[col] = "mean" if col in numeric_set else "first"

    if not agg_spec:
        return work.drop_duplicates(group_col, keep="first").reset_index(drop=True)

    grouped = work.groupby(group_col, sort=True, as_index=False).agg(agg_spec)
    if grouped.empty:
        raise ValueError(f"aggregation by {group_col!r} produced an empty table")
    return grouped.reset_index(drop=True)


def _validate_binary_array(
    values: pd.Series | np.ndarray, name: str, *, require_both: bool
) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError(f"{name!r} contains non-finite values")
    unique = set(np.unique(arr).tolist())
    if not unique.issubset({0.0, 1.0}):
        raise ValueError(
            f"{name!r} must contain strict binary values {{0, 1}}; got {sorted(unique)}"
        )
    out = arr.astype(int)
    if require_both and len(np.unique(out)) < 2:
        raise ValueError(f"{name!r} must contain both classes 0 and 1")
    return out


def _snapshot_files(directory: Path | None) -> set[Path]:
    if directory is None or not directory.exists():
        return set()
    return {p.resolve() for p in directory.iterdir() if p.is_file()}


def _new_files(directory: Path | None, before: set[Path]) -> tuple[Path, ...]:
    if directory is None or not directory.exists():
        return ()
    after = {p.resolve() for p in directory.iterdir() if p.is_file()}
    return tuple(sorted(after - before))


def diagnose_regression_residuals(
    frame: pd.DataFrame,
    *,
    y_true_col: str,
    y_pred_col: str,
    feature_cols: Sequence[str] | None = None,
    dedup_unit: DedupUnit = "family",
    model_name: str = "Model",
    heteroskedasticity_test: str = "all",
    out_dir: str | Path | None = None,
    plot_type: str | Sequence[str] = "all",
    stem: str = "residual_diagnostics",
) -> ResidualDiagnosticsResult:
    """Compute regression residual diagnostics and heteroskedasticity tests."""
    features = list(dict.fromkeys(feature_cols or ()))
    required = [y_true_col, y_pred_col, *features]
    numeric = [y_true_col, y_pred_col, *features]
    prepared = prepare_diagnostic_frame(
        frame,
        required_cols=required,
        numeric_cols=numeric,
        dedup_unit=dedup_unit,
    )
    if len(prepared) < 5:
        raise ValueError(
            f"residual diagnostics require at least 5 units; got {len(prepared)}"
        )

    const_cols = set(ds.constant_columns(prepared, features)) if features else set()
    usable = tuple(col for col in features if col not in const_cols)
    if len(prepared) <= len(usable) + 2:
        usable = ()

    y_true = prepared[y_true_col].to_numpy(dtype=float)
    y_pred = prepared[y_pred_col].to_numpy(dtype=float)
    residuals = y_true - y_pred
    X_df = prepared.loc[:, list(usable)] if usable else None

    mm = _load_model_metrics()
    n_features = len(usable) if usable else None
    diagnostics = mm.compute_residual_diagnostics(
        residuals=residuals,
        y_true=y_true,
        y_pred=y_pred,
        n_features=n_features,
        model_name=model_name,
    )
    het_results = mm.check_heteroskedasticity(
        residuals=residuals,
        X=X_df.to_numpy(dtype=float) if X_df is not None else None,
        y_pred=y_pred,
        test_type=heteroskedasticity_test,
    )

    out_path = Path(out_dir) if out_dir is not None else None
    saved_paths: tuple[Path, ...] = ()
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        before = _snapshot_files(out_path)
        with _headless_matplotlib():
            mm.show_residual_diagnostics(
                X=X_df,
                y=y_true,
                y_pred=y_pred,
                model_title=model_name,
                plot_type=plot_type,
                save_plot=True,
                image_path_png=str(out_path),
                image_filename=stem,
                show_plots=True,
                show_diagnostics_table=False,
                return_diagnostics=False,
            )
        saved_paths = _new_files(out_path, before)

    return ResidualDiagnosticsResult(
        model_name=model_name,
        dedup_unit=dedup_unit,
        n_units=int(len(prepared)),
        usable_features=usable,
        diagnostics=_to_builtin(diagnostics),
        heteroskedasticity=_to_builtin(het_results),
        saved_paths=saved_paths,
    )


def compare_binary_detectors_delong(
    frame: pd.DataFrame,
    *,
    y_true_col: str,
    score_a_col: str,
    score_b_col: str,
    model_names: tuple[str, str] = ("Model A", "Model B"),
    dedup_unit: DedupUnit = "family",
    alpha: float = 0.05,
    out_dir: str | Path | None = None,
    stem: str = "ood_roc_comparison",
) -> DeLongComparisonResult:
    """Compare two continuous detectors against a binary target via Fast DeLong."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1); got {alpha}")
    prepared = prepare_diagnostic_frame(
        frame,
        required_cols=[y_true_col, score_a_col, score_b_col],
        numeric_cols=[y_true_col, score_a_col, score_b_col],
        dedup_unit=dedup_unit,
    )
    y_true = _validate_binary_array(prepared[y_true_col], y_true_col, require_both=True)
    score_a = prepared[score_a_col].to_numpy(dtype=float)
    score_b = prepared[score_b_col].to_numpy(dtype=float)
    for col_name, arr in ((score_a_col, score_a), (score_b_col, score_b)):
        if np.any(arr < 0.0) or np.any(arr > 1.0):
            raise ValueError(f"{col_name!r} probabilities must lie within [0, 1]")

    mm = _load_model_metrics()
    res = mm.delong_roc_test(
        y_true,
        score_a,
        score_b,
        model_names=model_names,
        verbose=False,
        return_dict=True,
        alpha=alpha,
    )

    out_path = Path(out_dir) if out_dir is not None else None
    saved_paths: tuple[Path, ...] = ()
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        before = _snapshot_files(out_path)
        titles = list(model_names)
        probs = [score_a, score_b]
        with _headless_matplotlib():
            mm.show_roc_curve(
                y=y_true,
                y_prob=probs,
                model_title=titles,
                overlay=True,
                save_plot=True,
                image_path_png=str(out_path),
                image_filename=f"{stem}_roc",
            )
            mm.show_pr_curve(
                y=y_true,
                y_prob=probs,
                model_title=titles,
                overlay=True,
                save_plot=True,
                image_path_png=str(out_path),
                image_filename=f"{stem}_pr",
            )
            mm.show_calibration_curve(
                y=y_true,
                y_prob=probs,
                model_title=titles,
                overlay=True,
                save_plot=True,
                image_path_png=str(out_path),
                image_filename=f"{stem}_calibration",
            )
        saved_paths = _new_files(out_path, before)

    return DeLongComparisonResult(
        model_names=model_names,
        dedup_unit=dedup_unit,
        n_units=int(len(prepared)),
        auc1=float(res["auc1"]),
        auc2=float(res["auc2"]),
        auc_diff=float(res["auc_diff"]),
        se_diff=float(res["se_diff"]),
        z=float(res["z"]),
        p_value=float(res["p_value"]),
        ci_lower=float(res["ci_lower"]),
        ci_upper=float(res["ci_upper"]),
        alpha=float(res["alpha"]),
        saved_paths=saved_paths,
    )


def compare_router_overlap(
    frame: pd.DataFrame,
    *,
    y_true_col: str,
    pred_a_col: str,
    pred_b_col: str,
    label_a: str = "Model A",
    label_b: str = "Model B",
    dedup_unit: DedupUnit = "case",
    normalize: bool = False,
    out_dir: str | Path | None = None,
    stem: str = "router_overlap",
) -> OverlapComparisonResult:
    """Build agreement/error overlap crosstab for two binary classification decisions."""
    prepared = prepare_diagnostic_frame(
        frame,
        required_cols=[y_true_col, pred_a_col, pred_b_col],
        numeric_cols=[y_true_col, pred_a_col, pred_b_col],
        dedup_unit=dedup_unit,
    )
    y_true = _validate_binary_array(prepared[y_true_col], y_true_col, require_both=False)
    pred_a = _validate_binary_array(prepared[pred_a_col], pred_a_col, require_both=False)
    pred_b = _validate_binary_array(prepared[pred_b_col], pred_b_col, require_both=False)

    mm = _load_model_metrics()
    table = mm.overlap_crosstab(
        y_true,
        y_pred_a=pred_a,
        y_pred_b=pred_b,
        label_a=label_a,
        label_b=label_b,
        normalize=normalize,
        verbose=False,
    )

    out_path = Path(out_dir) if out_dir is not None else None
    saved_paths: tuple[Path, ...] = ()
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        before = _snapshot_files(out_path)
        with _headless_matplotlib():
            mm.plot_overlap_crosstab(
                y_true,
                y_pred_a=pred_a,
                y_pred_b=pred_b,
                label_a=label_a,
                label_b=label_b,
                save_plot=True,
                image_path_png=str(out_path),
                image_filename=stem,
            )
        saved_paths = _new_files(out_path, before)

    return OverlapComparisonResult(
        label_a=label_a,
        label_b=label_b,
        dedup_unit=dedup_unit,
        n_units=int(len(prepared)),
        table=table,
        saved_paths=saved_paths,
    )


def evaluate_group_violation_funnel(
    frame: pd.DataFrame,
    *,
    group_col: str,
    y_col: str,
    p_col: str,
    unit_label: str = "estate",
    outcome_label: str = "tolerance_violation",
    min_volume: int = 5,
    overdispersion: bool = True,
    out_dir: str | Path | None = None,
    stem: str = "violation_funnel",
) -> ViolationFunnelResult:
    """Compute risk-adjusted group O/E table and optional Poisson funnel plot."""
    if min_volume < 1:
        raise ValueError(f"min_volume must be >= 1; got {min_volume}")

    prepared = prepare_diagnostic_frame(
        frame,
        required_cols=[group_col, y_col, p_col],
        numeric_cols=[y_col, p_col],
        dedup_unit="case",
    )
    _validate_binary_array(prepared[y_col], y_col, require_both=False)
    probs = prepared[p_col].to_numpy(dtype=float)
    if np.any(probs <= 0.0) or np.any(probs > 1.0):
        raise ValueError(f"{p_col!r} expected probabilities must lie in (0, 1]")

    mm = _load_model_metrics()
    out_path = Path(out_dir) if out_dir is not None else None
    saved_paths: tuple[Path, ...] = ()

    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        before = _snapshot_files(out_path)
        with _headless_matplotlib():
            group_table = mm.funnel_plot(
                prepared,
                group_col=group_col,
                y_col=y_col,
                p_col=p_col,
                unit_label=unit_label,
                outcome_label=outcome_label,
                min_volume=min_volume,
                overdispersion=overdispersion,
                save_plot=True,
                image_path_png=str(out_path),
                image_filename=stem,
                show_plot=False,
            )
        saved_paths = _new_files(out_path, before)
    else:
        group_table = mm.group_oe(
            prepared,
            group_col=group_col,
            y_col=y_col,
            p_col=p_col,
            min_volume=min_volume,
        )

    if group_table.empty:
        raise ValueError(f"no groups in {group_col!r} met min_volume={min_volume}")

    return ViolationFunnelResult(
        group_col=group_col,
        unit_label=unit_label,
        outcome_label=outcome_label,
        min_volume=min_volume,
        overdispersion=overdispersion,
        group_table=group_table,
        saved_paths=saved_paths,
    )


def export_feature_importance_pareto(
    model: Any,
    feature_names: Sequence[str],
    *,
    threshold: float = 0.80,
    top_n: int | None = None,
    out_dir: str | Path | None = None,
    stem: str = "feature_pareto",
    X_train: pd.DataFrame | np.ndarray | None = None,
    pdp_features: Sequence[str] | None = None,
) -> FeatureImportanceResult:
    """Extract feature importance Pareto ranking and optional 2D PDP diagnostics."""
    if not 0.0 < threshold <= 1.0:
        raise ValueError(f"threshold must lie in (0, 1]; got {threshold}")
    names = list(feature_names)
    if not names:
        raise ValueError("feature_names must not be empty")

    mm = _load_model_metrics()
    if not (mm.has_feature_importances(model) or hasattr(model, "coef_")):
        raise ValueError(
            f"estimator {type(model).__name__!r} does not expose feature_importances_ or coef_"
        )

    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
    before = _snapshot_files(out_path)

    with _headless_matplotlib():
        importance_df = mm.show_feature_pareto(
            model=model,
            threshold=threshold,
            top_n=top_n,
            feature_names=names,
            save_plot=out_path is not None,
            image_path_png=str(out_path) if out_path is not None else None,
            image_filename=stem if out_path is not None else None,
            return_df=True,
        )
        if out_path is not None and X_train is not None and pdp_features:
            pdp_list = list(pdp_features)
            mm.plot_2d_pdp(
                model=model,
                X_train=X_train,
                feature_names=names,
                features=pdp_list,
                plot_type="grid",
                save_plots="grid",
                image_path_png=str(out_path),
                file_prefix=f"{stem}_pdp",
            )

    saved_paths = _new_files(out_path, before)
    return FeatureImportanceResult(
        threshold=float(threshold),
        importance_df=importance_df,
        saved_paths=saved_paths,
    )


def _prepare_binary_prob_inputs(
    frame: pd.DataFrame,
    *,
    y_true_col: str,
    score_cols: Sequence[str],
    model_names: Sequence[str] | None,
    dedup_unit: DedupUnit,
    extra_cols: Sequence[str] = (),
) -> tuple[pd.DataFrame, np.ndarray, list[np.ndarray], list[str]]:
    scores = list(dict.fromkeys(score_cols))
    if not scores:
        raise ValueError("score_cols must not be empty")
    if model_names is None:
        titles = list(scores)
    else:
        titles = list(model_names)
        if len(titles) != len(scores):
            raise ValueError(
                f"model_names length ({len(titles)}) must match score_cols ({len(scores)})"
            )

    prepared = prepare_diagnostic_frame(
        frame,
        required_cols=[y_true_col, *scores, *extra_cols],
        numeric_cols=[y_true_col, *scores],
        dedup_unit=dedup_unit,
    )
    y_true = _validate_binary_array(prepared[y_true_col], y_true_col, require_both=True)
    probs: list[np.ndarray] = []
    for col in scores:
        arr = prepared[col].to_numpy(dtype=float)
        if np.any(arr < 0.0) or np.any(arr > 1.0):
            raise ValueError(f"{col!r} probabilities must lie within [0, 1]")
        probs.append(arr)
    return prepared, y_true, probs, titles


def summarize_binary_calibration(
    frame: pd.DataFrame,
    *,
    y_true_col: str,
    score_cols: Sequence[str],
    model_names: Sequence[str] | None = None,
    dedup_unit: DedupUnit = "family",
    ci_level: float = 0.95,
    smoother_frac: float = 2.0 / 3.0,
    decimal_places: int = 3,
) -> CalibrationSummaryResult:
    """Compute binary calibration summary metrics (CITL, slope, ICI, E50/E90/Emax)."""
    if not 0.0 < ci_level < 1.0:
        raise ValueError(f"ci_level must lie in (0, 1); got {ci_level}")

    prepared, y_true, probs, titles = _prepare_binary_prob_inputs(
        frame,
        y_true_col=y_true_col,
        score_cols=score_cols,
        model_names=model_names,
        dedup_unit=dedup_unit,
    )
    probs_arg: Any = probs[0] if len(probs) == 1 else probs
    titles_arg: Any = titles[0] if len(titles) == 1 else titles

    mm = _load_model_metrics()
    table = mm.calibration_metrics(
        y=y_true,
        y_prob=probs_arg,
        model_title=titles_arg,
        ci_level=ci_level,
        smoother_frac=smoother_frac,
        decimal_places=decimal_places,
        return_df=True,
    )
    return CalibrationSummaryResult(
        model_names=tuple(titles),
        dedup_unit=dedup_unit,
        n_units=int(len(prepared)),
        ci_level=float(ci_level),
        table=table,
    )


def evaluate_subgroup_forest(
    frame: pd.DataFrame,
    *,
    y_true_col: str,
    score_cols: Sequence[str],
    group_col: str,
    model_names: Sequence[str] | None = None,
    metric: Literal["auc", "calibration_slope"] = "auc",
    ci_level: float = 0.95,
    show_overall: bool = True,
    decimal_places: int = 2,
    out_dir: str | Path | None = None,
    stem: str = "subgroup_forest",
) -> SubgroupForestResult:
    """Evaluate subgroup AUC or calibration slope with CIs via forest plot diagnostics."""
    if metric not in ("auc", "calibration_slope"):
        raise ValueError(f"metric must be 'auc' or 'calibration_slope'; got {metric!r}")
    if not 0.0 < ci_level < 1.0:
        raise ValueError(f"ci_level must lie in (0, 1); got {ci_level}")

    prepared, y_true, probs, titles = _prepare_binary_prob_inputs(
        frame,
        y_true_col=y_true_col,
        score_cols=score_cols,
        model_names=model_names,
        dedup_unit="case",
        extra_cols=[group_col],
    )
    if prepared[group_col].isna().any():
        raise ValueError(f"{group_col!r} contains null group labels")
    groups = prepared[group_col].astype(str).to_numpy()
    probs_arg: Any = probs[0] if len(probs) == 1 else probs
    titles_arg: Any = titles[0] if len(titles) == 1 else titles

    mm = _load_model_metrics()
    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
    before = _snapshot_files(out_path)

    with _headless_matplotlib():
        table = mm.show_subgroup_forest(
            y=y_true,
            y_prob=probs_arg,
            model_title=titles_arg,
            group_category=groups,
            metric=metric,
            ci_level=ci_level,
            show_overall=show_overall,
            decimal_places=decimal_places,
            save_plot=out_path is not None,
            image_path_png=str(out_path) if out_path is not None else None,
            image_filename=stem if out_path is not None else None,
            return_df=True,
        )

    return SubgroupForestResult(
        model_names=tuple(titles),
        group_col=group_col,
        metric=metric,
        ci_level=float(ci_level),
        n_units=int(len(prepared)),
        table=table,
        saved_paths=_new_files(out_path, before),
    )


def compare_models_delong_heatmap(
    frame: pd.DataFrame,
    *,
    y_true_col: str,
    score_cols: Sequence[str],
    model_names: Sequence[str] | None = None,
    dedup_unit: DedupUnit = "family",
    value: Literal["p_value", "auc_diff"] = "p_value",
    p_adjust: Literal["holm", "bonferroni", "fdr_bh"] | None = "holm",
    decimal_places: int = 3,
    out_dir: str | Path | None = None,
    stem: str = "delong_heatmap",
) -> DeLongHeatmapResult:
    """Compute pairwise Fast DeLong AUC comparisons across >= 2 models."""
    if value not in ("p_value", "auc_diff"):
        raise ValueError(f"value must be 'p_value' or 'auc_diff'; got {value!r}")
    if p_adjust not in (None, "holm", "bonferroni", "fdr_bh"):
        raise ValueError(
            f"p_adjust must be None, 'holm', 'bonferroni', or 'fdr_bh'; got {p_adjust!r}"
        )

    prepared, y_true, probs, titles = _prepare_binary_prob_inputs(
        frame,
        y_true_col=y_true_col,
        score_cols=score_cols,
        model_names=model_names,
        dedup_unit=dedup_unit,
    )
    if len(probs) < 2:
        raise ValueError("compare_models_delong_heatmap requires at least 2 score columns")

    mm = _load_model_metrics()
    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
    before = _snapshot_files(out_path)

    with _headless_matplotlib():
        table = mm.show_delong_heatmap(
            y=y_true,
            y_prob=probs,
            model_title=titles,
            value=value,
            p_adjust=p_adjust,
            decimal_places=decimal_places,
            save_plot=out_path is not None,
            image_path_png=str(out_path) if out_path is not None else None,
            image_filename=stem if out_path is not None else None,
            return_df=True,
        )

    return DeLongHeatmapResult(
        model_names=tuple(titles),
        dedup_unit=dedup_unit,
        n_units=int(len(prepared)),
        value=value,
        p_adjust=p_adjust,
        table=table,
        saved_paths=_new_files(out_path, before),
    )


def evaluate_class_separation(
    frame: pd.DataFrame,
    *,
    y_true_col: str,
    score_cols: Sequence[str],
    model_names: Sequence[str] | None = None,
    dedup_unit: DedupUnit = "family",
    plot_type: Literal["kde", "hist"] = "kde",
    threshold: float | None = None,
    decimal_places: int = 3,
    out_dir: str | Path | None = None,
    stem: str = "class_separation",
) -> ClassSeparationResult:
    """Evaluate event/non-event discrimination slope, KS statistic, and separation plots."""
    if plot_type not in ("kde", "hist"):
        raise ValueError(f"plot_type must be 'kde' or 'hist'; got {plot_type!r}")

    prepared, y_true, probs, titles = _prepare_binary_prob_inputs(
        frame,
        y_true_col=y_true_col,
        score_cols=score_cols,
        model_names=model_names,
        dedup_unit=dedup_unit,
    )
    probs_arg: Any = probs[0] if len(probs) == 1 else probs
    titles_arg: Any = titles[0] if len(titles) == 1 else titles

    mm = _load_model_metrics()
    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
    before = _snapshot_files(out_path)

    with _headless_matplotlib():
        table = mm.show_class_separation(
            y=y_true,
            y_prob=probs_arg,
            model_title=titles_arg,
            plot_type=plot_type,
            threshold=threshold,
            decimal_places=decimal_places,
            subplots=len(probs) > 1,
            save_plot=out_path is not None,
            image_path_png=str(out_path) if out_path is not None else None,
            image_filename=stem if out_path is not None else None,
            return_df=True,
        )

    return ClassSeparationResult(
        model_names=tuple(titles),
        dedup_unit=dedup_unit,
        n_units=int(len(prepared)),
        plot_type=plot_type,
        table=table,
        saved_paths=_new_files(out_path, before),
    )


def _load_tabular(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"unsupported table format {path.suffix!r}; expected .parquet or .csv")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="terraroute-model-metrics",
        description="Run dev-only model-metrics diagnostics without leaking holdout splits.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_res = sub.add_parser("residuals", help="Residual and heteroskedasticity diagnostics")
    p_res.add_argument("--input", type=Path, required=True, help="Parquet or CSV table")
    p_res.add_argument("--y-true", required=True, help="Observed numeric outcome column")
    p_res.add_argument("--y-pred", required=True, help="Predicted numeric column")
    p_res.add_argument("--features", nargs="*", default=[], help="Optional predictor columns")
    p_res.add_argument(
        "--dedup-unit", choices=("family", "config_id", "case"), default="family"
    )
    p_res.add_argument("--model-name", default="Model")
    p_res.add_argument("--out-dir", type=Path, default=None)

    p_fun = sub.add_parser("funnel", help="Risk-adjusted group O/E funnel diagnostic")
    p_fun.add_argument("--input", type=Path, required=True, help="Parquet or CSV table")
    p_fun.add_argument("--group-col", required=True)
    p_fun.add_argument("--y-col", required=True)
    p_fun.add_argument("--p-col", required=True)
    p_fun.add_argument("--min-volume", type=int, default=5)
    p_fun.add_argument("--out-dir", type=Path, default=None)

    args = parser.parse_args(argv)
    os.environ.setdefault("MPLBACKEND", "Agg")
    frame = _load_tabular(args.input)

    if args.command == "residuals":
        res = diagnose_regression_residuals(
            frame,
            y_true_col=args.y_true,
            y_pred_col=args.y_pred,
            feature_cols=args.features,
            dedup_unit=args.dedup_unit,
            model_name=args.model_name,
            out_dir=args.out_dir,
        )
        payload = res.to_dict()
        if args.out_dir is not None:
            (args.out_dir / "residual_diagnostics_summary.json").write_text(
                json.dumps(payload, indent=2) + "\n", encoding="utf-8"
            )
        print(json.dumps(payload, indent=2))
        return 0

    fun = evaluate_group_violation_funnel(
        frame,
        group_col=args.group_col,
        y_col=args.y_col,
        p_col=args.p_col,
        min_volume=args.min_volume,
        out_dir=args.out_dir,
    )
    if args.out_dir is not None:
        fun.group_table.to_csv(args.out_dir / "violation_funnel_groups.csv")
    funnel_payload = _to_builtin(
        {
            "group_col": fun.group_col,
            "unit_label": fun.unit_label,
            "outcome_label": fun.outcome_label,
            "min_volume": fun.min_volume,
            "overdispersion": fun.overdispersion,
            "saved_paths": [str(p) for p in fun.saved_paths],
            "exploratory_only": fun.exploratory_only,
            "note": fun.note,
            "groups": fun.group_table.reset_index().to_dict("records"),
        }
    )
    if args.out_dir is not None:
        (args.out_dir / "violation_funnel_summary.json").write_text(
            json.dumps(funnel_payload, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(funnel_payload, indent=2))
    return 0


__all__ = [
    "CalibrationSummaryResult",
    "ClassSeparationResult",
    "DeLongComparisonResult",
    "DeLongHeatmapResult",
    "EXPLORATORY_NOTE",
    "FeatureImportanceResult",
    "ModelMetricsUnavailable",
    "OverlapComparisonResult",
    "ResidualDiagnosticsResult",
    "SubgroupForestResult",
    "ViolationFunnelResult",
    "compare_binary_detectors_delong",
    "compare_models_delong_heatmap",
    "compare_router_overlap",
    "diagnose_regression_residuals",
    "evaluate_class_separation",
    "evaluate_group_violation_funnel",
    "evaluate_subgroup_forest",
    "export_feature_importance_pareto",
    "is_model_metrics_available",
    "prepare_diagnostic_frame",
    "summarize_binary_calibration",
]


if __name__ == "__main__":
    raise SystemExit(main())
