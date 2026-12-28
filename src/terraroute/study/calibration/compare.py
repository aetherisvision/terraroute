"""Phase 4: the three scores compared on validation rows (Section 4.6).

Section 4.6 gives validation the choice between the scores. This command
compares, on one estate, the upper end ``U`` of each score's bound on an
outcome (``rmse`` in Study 1; scale-normalized ``nrmse`` in Wave 1).

* ``cqr`` is the primary score, with ``U = exp(q + correction) - epsilon``.
* ``locally_weighted`` is the secondary score, calibrated with strictly
  one-sided signed upper excess ``(E - y_hat) / spread`` via
  :class:`~terraroute.study.calibration.cqr.OneSidedResidualBound`, where
  ``spread`` is a second rung 3 model fitted on the absolute train residuals
  of the first, floored at ``epsilon``.
* ``constant_radius`` is the comparison score, calibrated with strictly
  one-sided signed upper excess ``E - y_hat``.

Every model is fitted on train rows. The validation families are halved by
a hash of their names. Each score is calibrated per config on one half and
scored on the other, then the halves swap, and the two scored halves are
pooled. Coverage is the share of scored configs whose every row has an
error at or below ``U``, read as the row's score against the calibrated
value. Width is ``U`` in error units, as the median and the 90th percentile
over rows, with infinite values kept.

For Wave 1 (AMS *AIES*), score selection replaces Study 1's brittle
``0.90`` validation coverage cliff with strictly proper upper-quantile
scoring rules (:func:`pinball_loss` and one-sided :func:`winkler_score`,
which are affine equivalents for fixed realized errors ``E`` and level
``alpha``) while reporting both marginal risk and conditional selective
risk. A legacy ``coverage``-cliff fallback remains available only when
:func:`choose` is handed a summary table lacking proper-score columns or
invoked with ``method="cliff"``.

Run it on the exports of one estate::

    python -m terraroute.study.calibration.compare --alpha 0.1 EXPORT [EXPORT ...]

Rubric element: Model Optimization.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
import pandas as pd

from terraroute.study.baselines.gradient_boosting import BoostedModel
from terraroute.study.baselines.physics_rule import pool_frames
from terraroute.study.calibration.cqr import (
    CqrUpperBound,
    OneSidedResidualBound,
    conformity_scores,
)
from terraroute.study.calibration.locally_weighted import (
    _as_one_dimensional,
    _require_one_index,
)
from terraroute.study.calibration.risk_control import clopper_pearson_upper
from terraroute.study.calibration.upper_quantile import (
    UpperQuantile,
    resolve_epsilon,
)
from terraroute.study.features.frame import LadderFrame, load_ladder_frame

SCORES = ("cqr", "locally_weighted", "constant_radius")
OUTCOME = "rmse"
WAVE1_OUTCOME = "nrmse"
HALF_SALT = "terraroute-score-comparison-v1"
SelectionMethod = Literal["auto", "winkler", "pinball", "cliff"]


def family_half(family: str) -> int:
    """The half of a validation family, 0 or 1, a fixed function of its name."""
    return hashlib.sha256(f"{HALF_SALT}:{family}".encode()).digest()[0] % 2


def pinball_loss(
    errors: np.ndarray | pd.Series,
    upper_bounds: np.ndarray | pd.Series,
    alpha: float,
) -> np.ndarray:
    """One-sided pinball (check) loss at level ``tau = 1 - alpha`` per row.

    For finite ``U`` and realized error ``E >= 0``:
    ``(1 - alpha) * (E - U)`` when ``E > U`` and ``alpha * (U - E)`` when
    ``E <= U``. Infinite bounds (``U = +inf``) receive ``+inf`` cleanly
    without NaN.
    """
    if isinstance(alpha, bool) or not (math.isfinite(alpha) and 0.0 < alpha < 1.0):
        raise ValueError("alpha must be strictly between zero and one")
    _require_one_index(errors, upper_bounds)
    err = _as_one_dimensional(errors, "errors", dtype=float)
    bounds = _as_one_dimensional(upper_bounds, "upper_bounds", dtype=float)
    if len(err) != len(bounds):
        raise ValueError("errors and upper_bounds must be the same length")
    if not (np.isfinite(err) & (err >= 0.0)).all():
        raise ValueError("errors must be finite and never negative")
    if np.isnan(bounds).any() or np.isneginf(bounds).any():
        raise ValueError("upper_bounds must be finite or +inf")

    out = np.full(len(err), np.inf, dtype=float)
    finite = np.isfinite(bounds)
    diff = err[finite] - bounds[finite]
    out[finite] = np.where(diff > 0.0, (1.0 - alpha) * diff, alpha * (-diff))
    return out


def winkler_score(
    errors: np.ndarray | pd.Series,
    upper_bounds: np.ndarray | pd.Series,
    alpha: float,
) -> np.ndarray:
    """One-sided upper Winkler interval score ``U + max(E - U, 0) / alpha``.

    Strictly proper for the ``1 - alpha`` upper quantile and affine-equivalent
    to :func:`pinball_loss` (``W_alpha = pinball / alpha + E``). Infinite
    bounds (``U = +inf``) receive ``+inf`` cleanly without NaN.
    """
    if isinstance(alpha, bool) or not (math.isfinite(alpha) and 0.0 < alpha < 1.0):
        raise ValueError("alpha must be strictly between zero and one")
    _require_one_index(errors, upper_bounds)
    err = _as_one_dimensional(errors, "errors", dtype=float)
    bounds = _as_one_dimensional(upper_bounds, "upper_bounds", dtype=float)
    if len(err) != len(bounds):
        raise ValueError("errors and upper_bounds must be the same length")
    if not (np.isfinite(err) & (err >= 0.0)).all():
        raise ValueError("errors must be finite and never negative")
    if np.isnan(bounds).any() or np.isneginf(bounds).any():
        raise ValueError("upper_bounds must be finite or +inf")

    out = np.full(len(err), np.inf, dtype=float)
    finite = np.isfinite(bounds)
    excess = np.maximum(err[finite] - bounds[finite], 0.0)
    out[finite] = bounds[finite] + excess / alpha
    return out


class ScoreModels(NamedTuple):
    """The models the three scores read, each fitted on train rows."""

    quantile: UpperQuantile
    point: BoostedModel
    spread: BoostedModel


def fit_score_models(
    train: LadderFrame,
    *,
    alpha: float,
    outcome: str = OUTCOME,
    epsilon: float | None = None,
    epsilons: Mapping[str, float] | None = None,
    unit: str | None = None,
    **settings,
) -> ScoreModels:
    """Fit the upper quantile, rung 3 and the spread of its absolute train residuals.

    ``settings`` are rung 3's fit settings and reach all three fits.
    """
    quantile = UpperQuantile.fit(
        train,
        outcome=outcome,
        alpha=alpha,
        epsilon=epsilon,
        epsilons=epsilons,
        unit=unit,
        **settings,
    )
    point = BoostedModel.fit(train, outcome=outcome, **settings)
    residual = (train.outcomes[outcome] - point.predict(train)).abs()
    with_residual = train.outcomes.assign(abs_residual=residual)
    spread = BoostedModel.fit(
        LadderFrame(train.keys, train.inputs, with_residual, train.splits),
        outcome="abs_residual",
        **settings,
    )
    return ScoreModels(quantile, point, spread)


def table_of(
    models: ScoreModels, frame: LadderFrame, *, outcome: str | None = None
) -> pd.DataFrame:
    """One row per plan row of ``frame``, with what each score reads.

    The columns are ``config``, ``family``, ``half``, ``error``, ``quantile`` (log units),
    ``prediction`` and ``spread`` (error units).
    """
    target = models.quantile.outcome if outcome is None else outcome
    return pd.DataFrame(
        {
            "config": frame.keys["config_id"],
            "family": frame.keys["family"],
            "half": frame.keys["family"].map(family_half),
            "error": frame.outcomes[target].astype(float),
            "quantile": models.quantile.predict(frame),
            "prediction": models.point.predict(frame),
            "spread": np.maximum(models.spread.predict(frame), models.quantile.epsilon),
        }
    )


def score_table(
    pooled: LadderFrame,
    *,
    alpha: float,
    outcome: str = OUTCOME,
    epsilon: float | None = None,
    epsilons: Mapping[str, float] | None = None,
    unit: str | None = None,
) -> pd.DataFrame:
    """The table of the validation rows, from models fitted on the train rows."""
    models = fit_score_models(
        pooled.rows("train"),
        alpha=alpha,
        outcome=outcome,
        epsilon=epsilon,
        epsilons=epsilons,
        unit=unit,
    )
    return table_of(models, pooled.rows("validation"), outcome=outcome)


def score_fold(
    calibration: pd.DataFrame, scored: pd.DataFrame, *, coverage: float, epsilon: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per score, the upper end ``U`` on the scored rows and whether each row is inside it.

    Every score is calibrated on ``calibration`` using strictly one-sided
    signed upper conformity scores (never unsigned ``|error - prediction|``).
    A row is inside when its own score is at or below the calibrated value,
    which is ``error <= U`` without the round-off of taking the score back to
    error units.
    """
    cqr = CqrUpperBound.calibrate(
        errors=calibration["error"],
        quantiles=calibration["quantile"],
        unit_ids=calibration["config"],
        coverage=coverage,
        epsilon=epsilon,
    )
    weighted = OneSidedResidualBound.calibrate(
        errors=calibration["error"],
        predictions=calibration["prediction"],
        spreads=calibration["spread"],
        unit_ids=calibration["config"],
        coverage=coverage,
    )
    constant = OneSidedResidualBound.calibrate(
        errors=calibration["error"],
        predictions=calibration["prediction"],
        unit_ids=calibration["config"],
        coverage=coverage,
    )
    log_scores = conformity_scores(
        errors=scored["error"],
        quantiles=scored["quantile"],
        unit_ids=scored["config"],
        epsilon=epsilon,
    )
    bounds = {
        "cqr": cqr.bound(scored["quantile"]),
        "locally_weighted": weighted.bound(scored["prediction"], spreads=scored["spread"]),
        "constant_radius": constant.bound(scored["prediction"]),
    }
    inside = {
        "cqr": log_scores <= cqr.correction,
        "locally_weighted": weighted.covers(
            errors=scored["error"],
            predictions=scored["prediction"],
            spreads=scored["spread"],
            unit_ids=scored["config"],
        ),
        "constant_radius": constant.covers(
            errors=scored["error"],
            predictions=scored["prediction"],
            unit_ids=scored["config"],
        ),
    }
    return pd.DataFrame(bounds, index=scored.index), pd.DataFrame(inside, index=scored.index)


def _risk_metrics_for_bounds(
    table: pd.DataFrame,
    bounds: pd.DataFrame,
    inside: pd.DataFrame,
    *,
    tolerance: float | None,
    delta: float,
) -> dict[str, dict[str, float]]:
    """Compute marginal risk, conditional selective risk and execution rate per score."""
    aligned = table.loc[bounds.index]
    configs = aligned["config"].to_numpy()
    errors = aligned["error"].to_numpy(dtype=float)
    has_family = "family" in aligned.columns
    families = aligned["family"].to_numpy() if has_family else None
    costs = (
        aligned["cost"].to_numpy(dtype=float)
        if "cost" in aligned.columns
        else np.arange(len(aligned), dtype=float)
    )

    metrics: dict[str, dict[str, float]] = {
        "execution_rate": {},
        "marginal_risk": {},
        "selective_risk": {},
    }
    if has_family:
        metrics["family_selective_risk"] = {}
        metrics["clopper_pearson_upper"] = {}

    if tolerance is None:
        covered = inside.groupby(aligned["config"]).all()
        finite_cfg = pd.DataFrame(
            {col: np.isfinite(bounds[col].to_numpy(dtype=float)) for col in SCORES},
            index=bounds.index,
        ).groupby(aligned["config"]).all()
        cfg_families = aligned.groupby("config")["family"].first() if has_family else None

        for name in SCORES:
            exec_cfg = finite_cfg[name].to_numpy(dtype=bool)
            viol_cfg = exec_cfg & (~covered[name].to_numpy(dtype=bool))
            n_exec = int(exec_cfg.sum())
            metrics["execution_rate"][name] = float(exec_cfg.mean())
            metrics["marginal_risk"][name] = float(viol_cfg.mean())
            metrics["selective_risk"][name] = (
                float(viol_cfg.sum() / n_exec) if n_exec > 0 else math.nan
            )
            if has_family and cfg_families is not None:
                fam_exec = pd.Series(exec_cfg, index=covered.index).groupby(cfg_families).any()
                fam_viol = pd.Series(viol_cfg, index=covered.index).groupby(cfg_families).any()
                k_exec = int(fam_exec.sum())
                v_exec = int(fam_viol.sum())
                metrics["family_selective_risk"][name] = (
                    float(v_exec / k_exec) if k_exec > 0 else math.nan
                )
                metrics["clopper_pearson_upper"][name] = clopper_pearson_upper(
                    v_exec, k_exec, delta
                )
        return metrics

    if isinstance(tolerance, bool) or not (math.isfinite(tolerance) and tolerance > 0.0):
        raise ValueError("tolerance must be positive and finite")
    cfg_codes, _ = pd.factorize(configs)
    order = np.lexsort((costs, cfg_codes))
    starts = np.flatnonzero(np.diff(cfg_codes[order], prepend=-1))
    position = np.arange(len(order)) - np.repeat(starts, np.diff(np.append(starts, len(order))))
    none = len(order)
    ordered_errors = errors[order]
    ordered_families = families[order][starts] if has_family and families is not None else None

    for name in SCORES:
        ordered_bounds = bounds[name].to_numpy(dtype=float)[order]
        supported = ordered_bounds <= tolerance
        cheapest = np.minimum.reduceat(np.where(supported, position, none), starts)
        exec_cfg = cheapest < none
        chosen_err = ordered_errors[starts + np.where(exec_cfg, cheapest, 0)]
        viol_cfg = exec_cfg & (chosen_err > tolerance)
        n_exec = int(exec_cfg.sum())
        metrics["execution_rate"][name] = float(exec_cfg.mean())
        metrics["marginal_risk"][name] = float(viol_cfg.mean())
        metrics["selective_risk"][name] = (
            float(viol_cfg.sum() / n_exec) if n_exec > 0 else math.nan
        )
        if has_family and ordered_families is not None:
            fam_exec = pd.Series(exec_cfg).groupby(ordered_families).any()
            fam_viol = pd.Series(viol_cfg).groupby(ordered_families).any()
            k_exec = int(fam_exec.sum())
            v_exec = int(fam_viol.sum())
            metrics["family_selective_risk"][name] = (
                float(v_exec / k_exec) if k_exec > 0 else math.nan
            )
            metrics["clopper_pearson_upper"][name] = clopper_pearson_upper(v_exec, k_exec, delta)
    return metrics


def compare_scores(
    table: pd.DataFrame,
    *,
    coverage: float,
    epsilon: float,
    tolerance: float | None = None,
    delta: float = 0.05,
) -> pd.DataFrame:
    """Per score, coverage, width, proper quantile scores, and marginal/selective risk."""
    if not 0.0 < coverage < 1.0:
        raise ValueError("coverage must be strictly between zero and one")
    if isinstance(delta, bool) or not (math.isfinite(delta) and 0.0 < delta < 1.0):
        raise ValueError("delta must be strictly between zero and one")
    halves = [table[table["half"] == half] for half in (0, 1)]
    if any(half.empty for half in halves):
        raise ValueError("a half of the validation families is empty, so no fold can be scored")
    folds = [
        score_fold(calibration, scored, coverage=coverage, epsilon=epsilon)
        for calibration, scored in (halves, halves[::-1])
    ]
    bounds = pd.concat(fold[0] for fold in folds)
    inside = pd.concat(fold[1] for fold in folds)
    covered = inside.groupby(table["config"].loc[inside.index]).all()

    alpha = 1.0 - coverage
    scored_errors = table["error"].loc[bounds.index].to_numpy(dtype=float)
    pinball = {
        name: float(np.mean(pinball_loss(scored_errors, bounds[name].to_numpy(), alpha)))
        for name in SCORES
    }
    winkler = {
        name: float(np.mean(winkler_score(scored_errors, bounds[name].to_numpy(), alpha)))
        for name in SCORES
    }
    risk = _risk_metrics_for_bounds(table, bounds, inside, tolerance=tolerance, delta=delta)

    summary = pd.DataFrame(
        {
            "configs": len(covered),
            "coverage": covered.mean(),
            "median_width": bounds.quantile(0.5, interpolation="higher"),
            "p90_width": bounds.quantile(0.9, interpolation="higher"),
            "pinball_loss": pd.Series(pinball),
            "winkler_score": pd.Series(winkler),
            **{key: pd.Series(vals) for key, vals in risk.items()},
        }
    )
    return summary.loc[list(SCORES)]


def choose(
    summary: pd.DataFrame,
    *,
    coverage: float | None = None,
    method: SelectionMethod = "auto",
) -> str:
    """Choose the best conformity score without a brittle validation-coverage cliff.

    With ``method="auto"`` (default), minimizes the strictly proper one-sided
    ``winkler_score`` (or ``pinball_loss`` when present; ties go in row order
    of ``summary``, and all-infinite scores fall back to highest ``coverage``).
    When a legacy summary table carries only ``coverage`` and ``median_width``
    (or ``method="cliff"`` is explicitly requested), applies Study 1's
    eligibility-cliff rule.
    """
    if method not in ("auto", "winkler", "pinball", "cliff"):
        raise ValueError("method must be 'auto', 'winkler', 'pinball', or 'cliff'")

    if method == "winkler" or (method == "auto" and "winkler_score" in summary.columns):
        if "winkler_score" not in summary.columns:
            raise ValueError("summary is missing 'winkler_score'")
        scores = summary["winkler_score"].astype(float)
        if np.isfinite(scores).any():
            return str(scores.idxmin())
        return str(summary["coverage"].idxmax())

    if method == "pinball" or (method == "auto" and "pinball_loss" in summary.columns):
        if "pinball_loss" not in summary.columns:
            raise ValueError("summary is missing 'pinball_loss'")
        scores = summary["pinball_loss"].astype(float)
        if np.isfinite(scores).any():
            return str(scores.idxmin())
        return str(summary["coverage"].idxmax())

    if coverage is None:
        raise ValueError("coverage is required for legacy cliff selection")
    eligible = summary[summary["coverage"] >= coverage]
    if eligible.empty:
        return str(summary["coverage"].idxmax())
    return str(eligible["median_width"].idxmin())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare the three scores on the validation rows of one estate's exports, "
        "each calibrated on one half of the validation families and scored on the other."
    )
    parser.add_argument("exports", nargs="+", type=Path, help="export directories of one estate")
    parser.add_argument("--alpha", type=float, required=True, help="one minus the coverage")
    parser.add_argument(
        "--outcome",
        default=OUTCOME,
        help="outcome column to calibrate (default: rmse; Wave-1 uses nrmse)",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=None,
        help="optional tolerance level for reporting marginal and selective risk",
    )
    parser.add_argument(
        "--labels-only",
        action="store_true",
        help="open copies without pairs, such as the course sample",
    )
    args = parser.parse_args(argv)

    started = time.perf_counter()
    pooled = pool_frames(
        load_ladder_frame(export, require_pairs=not args.labels_only) for export in args.exports
    )
    coverage = 1.0 - args.alpha
    epsilon = resolve_epsilon(args.outcome)
    table = score_table(pooled, alpha=args.alpha, outcome=args.outcome, epsilon=epsilon)
    summary = compare_scores(table, coverage=coverage, epsilon=epsilon, tolerance=args.tolerance)

    families = pooled.rows("validation").keys["family"].drop_duplicates().map(family_half)
    print(f"validation families per half: {(families == 0).sum()} and {(families == 1).sum()}")
    print(
        f"{'score':<20}{'configs':>10}{'coverage':>12}{'median_width':>16}"
        f"{'p90_width':>16}{'winkler':>14}{'marg_risk':>12}{'sel_risk':>12}"
    )
    for name, row in summary.iterrows():
        print(
            f"{name:<20}{int(row['configs']):>10}{row['coverage']:>12.4f}"
            f"{row['median_width']:>16.6g}{row['p90_width']:>16.6g}"
            f"{row['winkler_score']:>14.6g}{row['marginal_risk']:>12.4f}"
            f"{row['selective_risk']:>12.4f}"
        )
    print(f"score chosen at coverage {coverage:.2f}: {choose(summary, coverage=coverage)}")
    print(f"wall time: {time.perf_counter() - started:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
