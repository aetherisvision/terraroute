"""Rung 3 of the model ladder, one pooled gradient-boosted regressor (Phase 3).

One ``HistGradientBoostingRegressor`` predicts the outcome from the numeric
inputs and every categorical input, ``method`` included. A tree can split on
``method`` together with any other input, so the best method may depend on
two inputs at once, which the per-method curves of rung 2 cannot express. The
routing names the method with the lowest prediction among a config's rows.

The settings are those of the September model (``terraroute.tierb_gb``), with
early stopping off. The estimator's default switches it on above 10,000 rows
and then holds out a tenth of the training rows by row, which would split a
family between the fit and its stopping rule.

A numeric input that does not vary on the training rows is not given to the
trees. A column that differs only in its last bits would get one bin per
value, and float noise would then be a feature. A missing input is refused in
the fit and in the prediction. The trees could route it, and that would hide
a fault in an export.

Every fit and prediction runs under the OpenMP thread cap of
``terraroute.compute_threads``. The model is fitted on train rows only and
reads ``frame.inputs`` only. It clears the gate when its routing has a
strictly lower mean regret than the baseline of
:func:`~terraroute.study.baselines.physics_rule.select_baseline` on the
complete configs of the validation rows.

Run it on the exports of one estate::

    python -m terraroute.study.baselines.gradient_boosting EXPORT [EXPORT ...]

Rubric element: Model Training.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from terraroute.compute_threads import fit_threads
from terraroute.study.baselines.additive import compare_with_baseline
from terraroute.study.baselines.physics_rule import (
    complete_configs,
    pool_frames,
    score_choice,
)
from terraroute.study.features.frame import (
    LADDER_CATEGORICAL_INPUTS,
    LADDER_NUMERIC_INPUTS,
    LadderFrame,
    load_ladder_frame,
)

RUNG_NAME = "gradient_boosting"
_RELATIVE_SPREAD = 1e-9


def _complete_inputs(frame: LadderFrame) -> pd.DataFrame:
    """The raw input columns of the ladder, refused when any value is missing."""
    used = frame.inputs[[*LADDER_NUMERIC_INPUTS, *LADDER_CATEGORICAL_INPUTS]]
    missing = used.columns[used.isna().any()].tolist()
    if missing:
        raise ValueError(f"input(s) {missing} are missing on some rows")
    return used


def _features(
    used: pd.DataFrame, numeric: tuple[str, ...], categories: dict[str, tuple[str, ...]]
) -> pd.DataFrame:
    """The columns the trees read, each categorical input cast against its training levels."""
    features = used[list(numeric)].astype(float)
    for column, levels in categories.items():
        values = used[column].astype(str)
        # A level unseen in training is made missing here. Handing it to Categorical with
        # fixed categories is deprecated in pandas.
        features[column] = pd.Categorical(values.where(values.isin(levels)), categories=levels)
    return features


@dataclass(frozen=True)
class BoostedModel:
    """The fitted regressor, the inputs it reads and the thread count its fit ran on."""

    model: HistGradientBoostingRegressor
    numeric: tuple[str, ...]
    categories: dict[str, tuple[str, ...]]
    outcome: str
    threads: int

    @classmethod
    def fit(
        cls,
        train: LadderFrame,
        *,
        outcome: str = "rmse",
        max_iter: int = 60,
        learning_rate: float = 0.1,
        min_samples_leaf: int = 12,
        random_state: int = 0,
    ) -> BoostedModel:
        """Fit on a frame of train rows only. Any other row, or a missing input, is refused."""
        if train.keys.empty:
            raise ValueError("the training frame is empty")
        other = sorted(set(train.keys["split"]) - {"train"})
        if other:
            raise ValueError(f"the model is fitted on train rows only, got rows of {other}")
        used = _complete_inputs(train)
        values = used[list(LADDER_NUMERIC_INPUTS)].astype(float)
        varying = values.max() - values.min() > _RELATIVE_SPREAD * values.abs().max()
        numeric = tuple(varying.index[varying])
        categories = {
            column: tuple(sorted(used[column].astype(str).unique()))
            for column in LADDER_CATEGORICAL_INPUTS
        }
        estimator = HistGradientBoostingRegressor(
            categorical_features="from_dtype",
            early_stopping=False,
            max_iter=max_iter,
            learning_rate=learning_rate,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
        )
        features = _features(used, numeric, categories)
        with fit_threads(len(features)) as threads:
            estimator.fit(features, train.outcomes[outcome].astype(float))
        return cls(estimator, numeric, categories, outcome, threads)

    def predict(self, frame: LadderFrame) -> pd.Series:
        """The predicted outcome of every row. A missing input or an unseen method raises."""
        used = _complete_inputs(frame)
        # An unseen method routed as a missing category could still win a config.
        unknown = sorted(set(used["method"].astype(str)) - set(self.categories["method"]))
        if unknown:
            raise ValueError(f"the model was fitted on no row of method(s) {unknown}")
        features = _features(used, self.numeric, self.categories)
        with fit_threads(len(features)):
            predicted = self.model.predict(features)
        return pd.Series(predicted, index=frame.inputs.index, name=f"predicted_{self.outcome}")

    def route(self, frame: LadderFrame) -> pd.Series:
        """Per config, the method with the lowest prediction among the config's rows.

        On tied predictions the config's first row wins.
        """
        lowest = self.predict(frame).groupby(frame.keys["config_id"]).idxmin()
        return frame.inputs["method"].loc[lowest].set_axis(lowest.index)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fit the boosted model on the train rows of one estate's exports and "
        "compare its routing with the baseline chosen on validation."
    )
    parser.add_argument("exports", nargs="+", type=Path, help="export directories of one estate")
    parser.add_argument(
        "--labels-only",
        action="store_true",
        help="open copies without pairs, such as the course sample",
    )
    args = parser.parse_args(argv)

    pooled = pool_frames(
        load_ladder_frame(export, require_pairs=not args.labels_only) for export in args.exports
    )
    train = pooled.rows("train")
    started = time.perf_counter()
    model = BoostedModel.fit(train)
    fit_seconds = time.perf_counter() - started
    comparison = compare_with_baseline(model, pooled.rows("validation"))
    # The train score is a check on overfitting. It does not enter the gate.
    complete_train = complete_configs(train)
    train_score = score_choice(complete_train, model.route(complete_train), outcome=model.outcome)
    rows = [
        ("train", RUNG_NAME, train_score),
        ("validation", RUNG_NAME, comparison.model_score),
        ("validation", comparison.baseline, comparison.baseline_score),
    ]

    columns = list(comparison.model_score)
    print(f"{'split':<12}{'candidate':<20}" + "".join(f"{column:>30}" for column in columns))
    for split, name, score in rows:
        values = "".join(f"{score[column]:>30.10g}" for column in columns)
        print(f"{split:<12}{name:<20}{values}")
    print(
        f"fit time on {len(train.keys)} train rows: {fit_seconds:.3f} s "
        f"on {model.threads} OpenMP thread(s)"
    )
    print(f"baseline chosen on validation: {comparison.baseline}")
    verdict = "yes" if comparison.clears_gate else "no"
    print(f"rung 3 clears the gate, a strictly lower mean regret on validation: {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
