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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from terraroute.compute_threads import fit_threads
from terraroute.study.baselines.additive import compare_with_baseline
from terraroute.study.baselines.physics_rule import (
    PhysicalConstraints,
    admissible_row_mask,
    complete_configs,
    pool_frames,
    score_choice,
)
from terraroute.study.features.frame import (
    LADDER_CATEGORICAL_INPUTS,
    LADDER_NUMERIC_INPUTS,
    SCHEMA_08_CATEGORICAL_INPUTS,
    SCHEMA_08_NUMERIC_INPUTS,
    LadderFrame,
    load_ladder_frame,
)

RUNG_NAME = "gradient_boosting"
QUANTILE_RUNG_NAME = "quantile_gradient_boosting"
QUANTILE_LEVELS: tuple[float, ...] = (0.10, 0.50, 0.90)
_RELATIVE_SPREAD = 1e-9


def _has_schema_08_inputs(frame: LadderFrame) -> bool:
    required = set(SCHEMA_08_NUMERIC_INPUTS) | set(SCHEMA_08_CATEGORICAL_INPUTS)
    return required.issubset(frame.inputs.columns)


def _complete_inputs(
    frame: LadderFrame,
    *,
    numeric_cols: tuple[str, ...] = LADDER_NUMERIC_INPUTS,
    categorical_cols: tuple[str, ...] = LADDER_CATEGORICAL_INPUTS,
) -> pd.DataFrame:
    """The raw input columns of the ladder, refused when any value is missing."""
    used = frame.inputs[[*numeric_cols, *categorical_cols]]
    missing = used.columns[used.isna().any()].tolist()
    if missing:
        raise ValueError(f"input(s) {missing} are missing on some rows")
    return used


def quantile_column_name(level: float) -> str:
    """Canonical column name for a quantile level (e.g. ``0.10`` -> ``'q10'``)."""
    pct = level * 100.0
    if abs(pct - round(pct)) < 1e-9:
        return f"q{int(round(pct)):02d}"
    return f"q{pct:g}"


def enforce_monotonic_quantiles(
    raw: np.ndarray | pd.DataFrame, *, non_negative: bool = True
) -> np.ndarray:
    """Eliminate quantile crossings via row-wise Chernozhukov rearrangement.

    For each row ``i`` with predicted quantiles ``(q_1, ..., q_K)`` at strictly
    increasing quantile levels, sorting along ``axis=1`` yields a non-decreasing
    vector ``q'_1 <= ... <= q'_K`` with optimal ``L_p`` rearrangement distance
    and optional lower clipping at zero for non-negative error metrics.
    """
    arr = np.asarray(raw, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 1:
        raise ValueError("quantile predictions must be a 2-D array with at least one quantile")
    if not np.isfinite(arr).all():
        raise ValueError("quantile predictions contain non-finite values")
    rearranged = np.sort(arr, axis=1)
    if non_negative:
        rearranged = np.clip(rearranged, 0.0, None)
    return rearranged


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

    def route(
        self, frame: LadderFrame, *, constraints: PhysicalConstraints | None = None
    ) -> pd.Series:
        """Per config, the method with the lowest prediction among the config's rows.

        On tied predictions the config's first row wins. When ``constraints``
        is supplied, inadmissible rows are masked before selection.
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


@dataclass(frozen=True)
class QuantileBoostedModel:
    """Wave-1 native quantile-loss GBDT ``(q10, q50, q90)`` with physics priors.

    Fits one ``HistGradientBoostingRegressor(loss="quantile", quantile=q)`` per
    requested quantile level under the OpenMP thread cap, enforces monotonic
    quantile ordering (``q10 <= q50 <= q90``) at prediction time via
    :func:`enforce_monotonic_quantiles`, and respects pre-execution physical
    conservation, discrete, bound, and vector-rotation priors during routing.
    """

    models: Mapping[float, HistGradientBoostingRegressor]
    quantiles: tuple[float, ...]
    numeric: tuple[str, ...]
    categories: dict[str, tuple[str, ...]]
    outcome: str
    threads: int
    numeric_inputs: tuple[str, ...] = LADDER_NUMERIC_INPUTS
    categorical_inputs: tuple[str, ...] = LADDER_CATEGORICAL_INPUTS
    non_negative: bool = True
    physics_priors: PhysicalConstraints = field(default_factory=PhysicalConstraints)

    @classmethod
    def fit(
        cls,
        train: LadderFrame,
        *,
        outcome: str = "rmse",
        quantiles: Sequence[float] = QUANTILE_LEVELS,
        max_iter: int = 60,
        learning_rate: float = 0.1,
        min_samples_leaf: int = 12,
        random_state: int = 0,
        include_schema_08: bool | None = None,
        non_negative: bool = True,
        physics_priors: PhysicalConstraints | None = None,
    ) -> QuantileBoostedModel:
        """Fit native quantile regressors on train rows only."""
        levels = tuple(float(q) for q in quantiles)
        if not levels:
            raise ValueError("quantiles must not be empty")
        if any(not np.isfinite(q) or not (0.0 < q < 1.0) for q in levels):
            raise ValueError(f"quantiles must lie strictly in (0, 1); got {levels}")
        if any(levels[i] >= levels[i + 1] for i in range(len(levels) - 1)):
            raise ValueError(f"quantiles must be strictly increasing; got {levels}")

        if train.keys.empty:
            raise ValueError("the training frame is empty")
        other = sorted(set(train.keys["split"]) - {"train"})
        if other:
            raise ValueError(f"the model is fitted on train rows only, got rows of {other}")
        if outcome not in train.outcomes.columns:
            raise ValueError(f"outcome {outcome!r} is missing from train.outcomes")
        target = train.outcomes[outcome].astype(float)
        if not np.isfinite(target.to_numpy()).all():
            raise ValueError(f"outcome {outcome!r} contains non-finite values on training rows")

        use_08 = _has_schema_08_inputs(train) if include_schema_08 is None else include_schema_08
        numeric_cols = SCHEMA_08_NUMERIC_INPUTS if use_08 else LADDER_NUMERIC_INPUTS
        categorical_cols = SCHEMA_08_CATEGORICAL_INPUTS if use_08 else LADDER_CATEGORICAL_INPUTS

        used = _complete_inputs(train, numeric_cols=numeric_cols, categorical_cols=categorical_cols)
        values = used[list(numeric_cols)].astype(float)
        varying = values.max() - values.min() > _RELATIVE_SPREAD * values.abs().max()
        numeric = tuple(varying.index[varying])
        categories = {
            column: tuple(sorted(used[column].astype(str).unique())) for column in categorical_cols
        }
        features = _features(used, numeric, categories)

        fitted_models: dict[float, HistGradientBoostingRegressor] = {}
        with fit_threads(len(features)) as threads:
            for q in levels:
                estimator = HistGradientBoostingRegressor(
                    loss="quantile",
                    quantile=q,
                    categorical_features="from_dtype",
                    early_stopping=False,
                    max_iter=max_iter,
                    learning_rate=learning_rate,
                    min_samples_leaf=min_samples_leaf,
                    random_state=random_state,
                )
                estimator.fit(features, target)
                fitted_models[q] = estimator

        return cls(
            models=fitted_models,
            quantiles=levels,
            numeric=numeric,
            categories=categories,
            outcome=outcome,
            threads=threads,
            numeric_inputs=numeric_cols,
            categorical_inputs=categorical_cols,
            non_negative=non_negative,
            physics_priors=physics_priors if physics_priors is not None else PhysicalConstraints(),
        )

    def predict_quantiles(self, frame: LadderFrame) -> pd.DataFrame:
        """Predict monotonic quantiles ``(q10, q50, q90)`` for every row of ``frame``."""
        used = _complete_inputs(
            frame,
            numeric_cols=self.numeric_inputs,
            categorical_cols=self.categorical_inputs,
        )
        unknown = sorted(set(used["method"].astype(str)) - set(self.categories["method"]))
        if unknown:
            raise ValueError(f"the model was fitted on no row of method(s) {unknown}")
        features = _features(used, self.numeric, self.categories)
        with fit_threads(len(features)):
            raw = np.column_stack([self.models[q].predict(features) for q in self.quantiles])
        monotonic = enforce_monotonic_quantiles(raw, non_negative=self.non_negative)
        columns = [quantile_column_name(q) for q in self.quantiles]
        return pd.DataFrame(monotonic, index=frame.inputs.index, columns=columns)

    def predict(self, frame: LadderFrame, *, quantile: float = 0.50) -> pd.Series:
        """Return a single quantile prediction series (default ``q50`` median)."""
        matching = [q for q in self.quantiles if abs(q - quantile) < 1e-9]
        if not matching:
            raise ValueError(
                f"quantile {quantile!r} was not fitted; available quantiles: {self.quantiles}"
            )
        col = quantile_column_name(matching[0])
        return self.predict_quantiles(frame)[col].rename(f"predicted_{self.outcome}")

    def route(
        self,
        frame: LadderFrame,
        *,
        decision_quantile: float = 0.50,
        constraints: PhysicalConstraints | None = None,
        use_physics_priors: bool = True,
    ) -> pd.Series:
        """Route each config to its lowest-predicted admissible method.

        When ``use_physics_priors=True`` (the default), pre-execution physical
        priors (conservation for ``flux_extensive``/``cell_total``, discrete
        operators for ``categorical``, monotone bounds for ``bounded_fraction``,
        and Earth-relative rotation for ``vector``) filter inadmissible
        candidates before choosing the minimum predicted quantile.
        """
        predicted = self.predict(frame, quantile=decision_quantile)
        if use_physics_priors:
            active = constraints if constraints is not None else self.physics_priors
            admissible = admissible_row_mask(
                frame, constraints=active, include_outcome_budgets=False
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
