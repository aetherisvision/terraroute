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
    PhysicalConstraints,
    admissible_row_mask,
    complete_configs,
    pool_frames,
    score_choice,
    score_constrained_choice,
    select_baseline,
    select_constrained_baseline,
)
from terraroute.study.features.frame import (
    LADDER_CATEGORICAL_INPUTS,
    LADDER_NUMERIC_INPUTS,
    SCHEMA_08_CATEGORICAL_INPUTS,
    SCHEMA_08_NUMERIC_INPUTS,
    LadderFrame,
    load_ladder_frame,
)

RUNG_NAME = "additive"
_CATEGORICAL = tuple(column for column in LADDER_CATEGORICAL_INPUTS if column != "method")
_SCHEMA_08_CATEGORICAL = tuple(
    column for column in SCHEMA_08_CATEGORICAL_INPUTS if column != "method"
)
_ALPHAS = np.logspace(-3, 3, 13)
_RELATIVE_SPREAD = 1e-9


def _has_schema_08_inputs(frame: LadderFrame) -> bool:
    required = set(SCHEMA_08_NUMERIC_INPUTS) | set(_SCHEMA_08_CATEGORICAL)
    return required.issubset(frame.inputs.columns)


def _complete_inputs(
    frame: LadderFrame,
    *,
    numeric_cols: tuple[str, ...] = LADDER_NUMERIC_INPUTS,
    categorical_cols: tuple[str, ...] = _CATEGORICAL,
) -> pd.DataFrame:
    """The input columns the curves read, refused when any value is missing."""
    used = frame.inputs[[*numeric_cols, *categorical_cols]]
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
    numeric_inputs: tuple[str, ...] = LADDER_NUMERIC_INPUTS
    categorical_inputs: tuple[str, ...] = _CATEGORICAL

    @classmethod
    def fit(
        cls,
        train: LadderFrame,
        *,
        outcome: str = "rmse",
        n_knots: int = 3,
        include_schema_08: bool | None = None,
    ) -> AdditiveModel:
        """Fit on a frame of train rows only. Any other row, or a missing input, is refused."""
        if train.keys.empty:
            raise ValueError("the training frame is empty")
        other = sorted(set(train.keys["split"]) - {"train"})
        if other:
            raise ValueError(f"the model is fitted on train rows only, got rows of {other}")
        use_08 = _has_schema_08_inputs(train) if include_schema_08 is None else include_schema_08
        numeric_cols = SCHEMA_08_NUMERIC_INPUTS if use_08 else LADDER_NUMERIC_INPUTS
        categorical_cols = _SCHEMA_08_CATEGORICAL if use_08 else _CATEGORICAL
        used = _complete_inputs(train, numeric_cols=numeric_cols, categorical_cols=categorical_cols)
        numeric = used[list(numeric_cols)].astype(float)
        spread = numeric.max() - numeric.min()
        varying = spread > _RELATIVE_SPREAD * numeric.abs().max()
        splines = SplineTransformer(n_knots=n_knots, degree=3, include_bias=False)
        one_hot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        preprocessor = ColumnTransformer(
            [
                ("splines", splines, varying.index[varying].tolist()),
                ("one_hot", one_hot, list(categorical_cols)),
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
        return cls(
            preprocessor,
            curves,
            outcome,
            numeric_inputs=numeric_cols,
            categorical_inputs=categorical_cols,
        )

    def predict(self, frame: LadderFrame) -> pd.Series:
        """The predicted outcome of every row through its method's curve. A missing input raises."""
        methods = frame.inputs["method"]
        unknown = sorted(set(methods) - set(self.curves))
        if unknown:
            raise ValueError(f"no fitted curve for method(s) {unknown}")
        design = self.preprocessor.transform(
            _complete_inputs(
                frame,
                numeric_cols=self.numeric_inputs,
                categorical_cols=self.categorical_inputs,
            )
        )
        predicted = pd.Series(np.nan, index=frame.inputs.index, name=f"predicted_{self.outcome}")
        for method, curve in self.curves.items():
            rows = (methods == method).to_numpy()
            if rows.any():
                predicted[rows] = curve.predict(design[rows])
        return predicted

    def route(
        self, frame: LadderFrame, *, constraints: PhysicalConstraints | None = None
    ) -> pd.Series:
        """Per config, the method with the lowest prediction among the config's rows.

        On tied predictions the config's first row wins. When ``constraints``
        is supplied, routing is restricted to pre-execution physically
        admissible rows (refusing configs with zero admissible candidates).
        """
        predicted = self.predict(frame)
        if constraints is not None:
            admissible = admissible_row_mask(
                frame, constraints=constraints, include_outcome_budgets=False
            )
            has_adm = admissible.groupby(frame.keys["config_id"]).any()
            if not has_adm.all():
                none_left = sorted(has_adm.index[~has_adm])
                raise ValueError(
                    f"{len(none_left)} config(s) have no physically admissible candidate: "
                    f"{none_left[:3]}"
                )
            predicted = predicted.where(admissible, np.inf)
        lowest = predicted.groupby(frame.keys["config_id"]).idxmin()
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


def compare_with_constrained_baseline(
    model: AdditiveModel,
    validation: LadderFrame,
    *,
    constraints: PhysicalConstraints | None = None,
    infeasible_penalty: float | None = None,
) -> GateComparison:
    """Constraint-aware (budget-feasible) H1 gate comparison on complete validation configs."""
    active = constraints if constraints is not None else PhysicalConstraints()
    choice = select_constrained_baseline(
        validation,
        outcome=model.outcome,
        constraints=active,
        infeasible_penalty=infeasible_penalty,
    )
    complete = complete_configs(validation)
    try:
        routed = model.route(complete, constraints=active)
    except TypeError:
        routed = model.route(complete)
    model_score = score_constrained_choice(
        complete,
        routed,
        outcome=model.outcome,
        constraints=active,
        infeasible_penalty=infeasible_penalty,
    )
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
