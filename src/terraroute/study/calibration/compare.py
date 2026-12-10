"""Phase 4: the three scores compared on validation rows (Section 4.6).

Section 4.6 gives validation the choice between the scores. This command
compares, on one estate, the upper end ``U`` of each score's bound on rmse.

* ``cqr`` is the primary score, with ``U = exp(q + correction) - epsilon``.
* ``locally_weighted`` is the secondary score, with ``U`` the prediction of
  rung 3 plus the multiplier times a spread. The spread is the prediction of
  a second rung 3 model fitted on the absolute train residuals of the first,
  floored at epsilon. Those residuals are in-sample, so the spread is that of
  families the model has seen.
* ``constant_radius`` is the September score, with ``U`` the prediction of
  rung 3 plus one radius.

Every model is fitted on train rows. The validation families are halved by
a hash of their names. Each score is calibrated per config on one half and
scored on the other, then the halves swap, and the two scored halves are
pooled. Coverage is the share of scored configs whose every row has an
error at or below ``U``, read as the row's score against the calibrated
value. Width is ``U`` in error units, as the median and the 90th percentile
over rows, with infinite values kept.

The rule was written before the command ran on any estate. A score is
eligible when its coverage is at least ``1 - alpha``. The choice is the
eligible score with the smallest median ``U``, or the score with the highest
coverage when none is eligible. Equal values go to the first of ``SCORES``.
The two residual scores are symmetric, so their ``U`` pays for a lower side
that this comparison does not read.

Run it on the exports of one estate::

    python -m terraroute.study.calibration.compare --alpha 0.1 EXPORT [EXPORT ...]

Rubric element: Model Optimization.
"""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from terraroute.conformal import grouped_max_radius
from terraroute.study.baselines.gradient_boosting import BoostedModel
from terraroute.study.baselines.physics_rule import pool_frames
from terraroute.study.calibration.cqr import CqrUpperBound, conformity_scores
from terraroute.study.calibration.locally_weighted import LocallyWeightedQuantile
from terraroute.study.calibration.upper_quantile import EPSILON, UpperQuantile
from terraroute.study.features.frame import LadderFrame, load_ladder_frame

SCORES = ("cqr", "locally_weighted", "constant_radius")
OUTCOME = "rmse"
HALF_SALT = "terraroute-score-comparison-v1"


def family_half(family: str) -> int:
    """The half of a validation family, 0 or 1, a fixed function of its name."""
    return hashlib.sha256(f"{HALF_SALT}:{family}".encode()).digest()[0] % 2


class ScoreModels(NamedTuple):
    """The models the three scores read, each fitted on train rows."""

    quantile: UpperQuantile
    point: BoostedModel
    spread: BoostedModel


def fit_score_models(train: LadderFrame, *, alpha: float, **settings) -> ScoreModels:
    """Fit the upper quantile, rung 3 and the spread of its absolute train residuals.

    ``settings`` are rung 3's fit settings and reach all three fits.
    """
    quantile = UpperQuantile.fit(train, outcome=OUTCOME, alpha=alpha, **settings)
    point = BoostedModel.fit(train, outcome=OUTCOME, **settings)
    residual = (train.outcomes[OUTCOME] - point.predict(train)).abs()
    with_residual = train.outcomes.assign(abs_residual=residual)
    spread = BoostedModel.fit(
        LadderFrame(train.keys, train.inputs, with_residual, train.splits),
        outcome="abs_residual",
        **settings,
    )
    return ScoreModels(quantile, point, spread)


def table_of(models: ScoreModels, frame: LadderFrame) -> pd.DataFrame:
    """One row per plan row of ``frame``, with what each score reads.

    The columns are ``config``, ``family``, ``half``, ``error``, ``quantile`` (log units),
    ``prediction`` and ``spread`` (error units).
    """
    return pd.DataFrame(
        {
            "config": frame.keys["config_id"],
            "family": frame.keys["family"],
            "half": frame.keys["family"].map(family_half),
            "error": frame.outcomes[OUTCOME].astype(float),
            "quantile": models.quantile.predict(frame),
            "prediction": models.point.predict(frame),
            "spread": np.maximum(models.spread.predict(frame), EPSILON[OUTCOME]),
        }
    )


def score_table(pooled: LadderFrame, *, alpha: float) -> pd.DataFrame:
    """The table of the validation rows, from models fitted on the train rows."""
    return table_of(fit_score_models(pooled.rows("train"), alpha=alpha), pooled.rows("validation"))


def score_fold(
    calibration: pd.DataFrame, scored: pd.DataFrame, *, coverage: float, epsilon: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per score, the upper end ``U`` on the scored rows and whether each row is inside it.

    Every score is calibrated on the ``calibration`` rows. A row is inside when its own
    score is at or below the calibrated value, which is ``error <= U`` without the round-off
    of taking the score back to error units.
    """
    residual = (calibration["error"] - calibration["prediction"]).abs()
    excess = (scored["error"] - scored["prediction"]).to_numpy()
    cqr = CqrUpperBound.calibrate(
        errors=calibration["error"],
        quantiles=calibration["quantile"],
        unit_ids=calibration["config"],
        coverage=coverage,
        epsilon=epsilon,
    )
    weighted = LocallyWeightedQuantile.calibrate(
        residuals=residual,
        spreads=calibration["spread"],
        unit_ids=calibration["config"],
        coverage=coverage,
    )
    radius = grouped_max_radius(residual.to_numpy(), calibration["config"], coverage)
    log_scores = conformity_scores(
        errors=scored["error"],
        quantiles=scored["quantile"],
        unit_ids=scored["config"],
        epsilon=epsilon,
    )
    bounds = {
        "cqr": cqr.bound(scored["quantile"]),
        "locally_weighted": scored["prediction"] + weighted.radius(scored["spread"]),
        "constant_radius": scored["prediction"] + radius,
    }
    inside = {
        "cqr": log_scores <= cqr.correction,
        "locally_weighted": excess / scored["spread"].to_numpy() <= weighted.multiplier,
        "constant_radius": excess <= radius,
    }
    return pd.DataFrame(bounds, index=scored.index), pd.DataFrame(inside, index=scored.index)


def compare_scores(table: pd.DataFrame, *, coverage: float, epsilon: float) -> pd.DataFrame:
    """Per score, the scored configs, their coverage and the width over rows, both folds pooled."""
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
    return pd.DataFrame(
        {
            "configs": len(covered),
            "coverage": covered.mean(),
            "median_width": bounds.quantile(0.5, interpolation="higher"),
            "p90_width": bounds.quantile(0.9, interpolation="higher"),
        }
    ).loc[list(SCORES)]


def choose(summary: pd.DataFrame, *, coverage: float) -> str:
    """The eligible score with the smallest median width, or the highest coverage with none."""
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
    table = score_table(pooled, alpha=args.alpha)
    summary = compare_scores(table, coverage=coverage, epsilon=EPSILON[OUTCOME])

    families = pooled.rows("validation").keys["family"].drop_duplicates().map(family_half)
    print(f"validation families per half: {(families == 0).sum()} and {(families == 1).sum()}")
    print(f"{'score':<20}{'configs':>10}{'coverage':>12}{'median_width':>16}{'p90_width':>16}")
    for name, row in summary.iterrows():
        print(
            f"{name:<20}{int(row['configs']):>10}{row['coverage']:>12.4f}"
            f"{row['median_width']:>16.6g}{row['p90_width']:>16.6g}"
        )
    print(f"score chosen at coverage {coverage:.2f}: {choose(summary, coverage=coverage)}")
    print(f"wall time: {time.perf_counter() - started:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
