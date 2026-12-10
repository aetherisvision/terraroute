"""Rung 2 of the model ladder, one additive curve per method (Phase 3).

Each method gets its own ridge regression of the outcome on cubic splines of
the numeric inputs and a one-hot of the categorical inputs other than
``method``. Every curve shares one fitted preprocessor, so the predictions of
a config's rows compare, and the routing names the method with the lowest
prediction. One pooled curve with ``method`` as an input could not route,
because an additive model would add the same offset per method to every
config.

A numeric input that does not vary on the training rows gets no curve. The
spline stretches a column that differs only in its last bits over its whole
basis, and float noise would then be a feature.

The model is fitted on train rows only and reads ``frame.inputs`` only. It
clears the gate when its routing has a strictly lower mean regret than the
baseline of :func:`~terraroute.study.baselines.physics_rule.select_baseline`
on the complete configs of the validation rows.

Run it on the exports of one estate::

    python -m terraroute.study.baselines.additive EXPORT [EXPORT ...]

Rubric element: Model Training.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import OneHotEncoder, SplineTransformer

from terraroute.study.baselines.physics_rule import (
    complete_configs,
    pool_frames,
    score_choice,
    select_baseline,
)
from terraroute.study.features.frame import (
    LADDER_CATEGORICAL_INPUTS,
    LADDER_NUMERIC_INPUTS,
    LadderFrame,
    load_ladder_frame,
)

RUNG_NAME = "additive"
_CATEGORICAL = tuple(column for column in LADDER_CATEGORICAL_INPUTS if column != "method")
_ALPHAS = np.logspace(-3, 3, 13)
_RELATIVE_SPREAD = 1e-9


def _complete_inputs(frame: LadderFrame) -> pd.DataFrame:
    """The input columns the curves read, refused when any value is missing."""
    used = frame.inputs[[*LADDER_NUMERIC_INPUTS, *_CATEGORICAL]]
    missing = used.columns[used.isna().any()].tolist()
    if missing:
        raise ValueError(f"input(s) {missing} are missing on some rows")
    return used


class GateComparison(NamedTuple):
    """The baseline's name and score beside the model's, on the same validation configs."""

    baseline: str
    baseline_score: dict[str, float]
    model_score: dict[str, float]

    @property
    def clears_gate(self) -> bool:
        return self.model_score["mean_regret"] < self.baseline_score["mean_regret"]


@dataclass(frozen=True)
class AdditiveModel:
    """The shared fitted preprocessor and one fitted ridge curve per method."""

    preprocessor: ColumnTransformer
    curves: dict[str, RidgeCV]
    outcome: str

    @classmethod
    def fit(cls, train: LadderFrame, *, outcome: str = "rmse", n_knots: int = 3) -> AdditiveModel:
        """Fit on a frame of train rows only. Any other row, or a missing input, is refused."""
        if train.keys.empty:
            raise ValueError("the training frame is empty")
        other = sorted(set(train.keys["split"]) - {"train"})
        if other:
            raise ValueError(f"the model is fitted on train rows only, got rows of {other}")
        used = _complete_inputs(train)
        numeric = used[list(LADDER_NUMERIC_INPUTS)].astype(float)
        spread = numeric.max() - numeric.min()
        varying = spread > _RELATIVE_SPREAD * numeric.abs().max()
        splines = SplineTransformer(n_knots=n_knots, degree=3, include_bias=False)
        one_hot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        preprocessor = ColumnTransformer(
            [
                ("splines", splines, varying.index[varying].tolist()),
                ("one_hot", one_hot, list(_CATEGORICAL)),
            ]
        )
        design = preprocessor.fit_transform(used)
        methods = train.inputs["method"]
        curves = {}
        for method in sorted(methods.unique()):
            rows = (methods == method).to_numpy()
            curves[method] = RidgeCV(alphas=_ALPHAS).fit(
                design[rows], train.outcomes.loc[rows, outcome].astype(float)
            )
        return cls(preprocessor, curves, outcome)

    def predict(self, frame: LadderFrame) -> pd.Series:
        """The predicted outcome of every row through its method's curve. A missing input raises."""
        methods = frame.inputs["method"]
        unknown = sorted(set(methods) - set(self.curves))
        if unknown:
            raise ValueError(f"no fitted curve for method(s) {unknown}")
        design = self.preprocessor.transform(_complete_inputs(frame))
        predicted = pd.Series(np.nan, index=frame.inputs.index, name=f"predicted_{self.outcome}")
        for method, curve in self.curves.items():
            rows = (methods == method).to_numpy()
            if rows.any():
                predicted[rows] = curve.predict(design[rows])
        return predicted

    def route(self, frame: LadderFrame) -> pd.Series:
        """Per config, the method with the lowest prediction among the config's rows.

        On tied predictions the config's first row wins.
        """
        lowest = self.predict(frame).groupby(frame.keys["config_id"]).idxmin()
        return frame.inputs["method"].loc[lowest].set_axis(lowest.index)


def compare_with_baseline(model: AdditiveModel, validation: LadderFrame) -> GateComparison:
    """Score the model's routing and the chosen baseline on complete validation configs.

    ``select_baseline`` refuses any row outside validation, so the gate cannot be read on
    rows the model was fitted on.
    """
    choice = select_baseline(validation, outcome=model.outcome)
    complete = complete_configs(validation)
    model_score = score_choice(complete, model.route(complete), outcome=model.outcome)
    return GateComparison(choice.name, choice.scores[choice.name], model_score)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fit the additive model on the train rows of one estate's exports and "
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
    model = AdditiveModel.fit(train)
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
    print(f"fit time on {len(train.keys)} train rows: {fit_seconds:.3f} s")
    print(f"baseline chosen on validation: {comparison.baseline}")
    verdict = "yes" if comparison.clears_gate else "no"
    print(f"rung 2 clears the gate, a strictly lower mean regret on validation: {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
