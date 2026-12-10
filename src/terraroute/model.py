"""Outcome prediction, direct joint-pass estimation, and split calibration.

Rubric element: Model Training.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from terraroute.applicability import ApplicabilityModel
from terraroute.budgets import add_joint_pass
from terraroute.compute_threads import fit_threads
from terraroute.conformal import grouped_max_radius
from terraroute.split import require_disjoint

NUMERIC_FEATURES = [
    "src_resolution_km",
    "dst_resolution_km",
    "resolution_ratio",
    "gradient_p50",
    "gradient_p95",
    "intermittency",
    "missing_fraction",
    "feature_scale_km",
    "domain_area_km2",
    "latitude_center",
    "valid_bounds",
    "accuracy_budget",
    "bias_budget",
    "conservation_budget",
    "spectrum_budget",
    "latency_budget",
]

CATEGORICAL_FEATURES = [
    "variable",
    "semantics",
    "source_crs",
    "target_crs",
    "method",
]

OUTCOMES = [
    "accuracy_error",
    "abs_bias",
    "conservation_defect_rel",
    "spectrum_deviation",
    "cold_latency_s",
    "peak_mem_mb",
]

# The five screening-budget columns are per-policy parameters, not
# properties of the transformation task itself -- an applicability
# ("have we seen a task like this before?") check has no business
# conditioning on them. "method" is likewise excluded from the categorical
# side: applicability is an event-level envelope check (one candidate
# method says nothing about whether the *event* is in-distribution), fit
# on one row per event below.
_APPLICABILITY_EXCLUDED_NUMERIC = {
    "accuracy_budget",
    "bias_budget",
    "conservation_budget",
    "spectrum_budget",
    "latency_budget",
}
APPLICABILITY_NUMERIC_FEATURES = [
    feature for feature in NUMERIC_FEATURES if feature not in _APPLICABILITY_EXCLUDED_NUMERIC
]
APPLICABILITY_CATEGORICAL_FEATURES = [
    feature for feature in CATEGORICAL_FEATURES if feature != "method"
]

ApplicabilityFitSplit = Literal["calibration", "validation"]


class TerraRouteConfig(BaseModel):
    probability_threshold: float = Field(default=0.80, ge=0, le=1)
    interval_coverage: float = Field(default=0.90, gt=0, lt=1)
    random_state: int = 0
    max_iter: int = Field(default=140, ge=20)
    learning_rate: float = Field(default=0.06, gt=0)
    min_samples_leaf: int = Field(default=8, ge=1)


@dataclass
class TerraRouteModel:
    """A fitted predictor with held-out calibration state."""

    config: TerraRouteConfig
    preprocessor: ColumnTransformer
    outcome_models: dict[str, HistGradientBoostingRegressor]
    pass_model: HistGradientBoostingClassifier
    probability_calibrator: IsotonicRegression | None
    conformal_radius: float
    applicability_model: ApplicabilityModel
    applicability_fit_split: ApplicabilityFitSplit

    # OpenMP threads the gradient-boosting fits ran on, chosen by
    # ``compute_threads.fit_thread_count`` from the training-row count and
    # capped by ``TERRAROUTE_MAX_FIT_THREADS``. Recorded so a run report can
    # state it; it does not affect predictions.
    fit_threads: int | None = None

    @classmethod
    def fit(
        cls,
        training: pd.DataFrame,
        calibration: pd.DataFrame,
        config: TerraRouteConfig | None = None,
        *,
        applicability_fit_split: ApplicabilityFitSplit,
        validation: pd.DataFrame | None = None,
    ) -> TerraRouteModel:
        """Fit on training events and calibrate the interval on disjoint calibration events.

        ``applicability_fit_split`` names the frame the applicability envelope
        and the isotonic pass-probability map are fit on: ``"validation"``
        takes ``validation``, a frame disjoint from both other splits, and
        ``"calibration"`` reuses the calibration frame and takes none.
        """
        config = config or TerraRouteConfig()
        training = add_joint_pass(training)
        calibration = add_joint_pass(calibration)
        require_disjoint(
            training, calibration, "event_id", label_a="training", label_b="calibration"
        )
        applicability_frame = _applicability_frame(
            applicability_fit_split, validation, training, calibration
        )
        training = _eligible_plans(training, "training")
        calibration = _eligible_plans(calibration, "calibration")
        applicability_frame = _eligible_plans(applicability_frame, applicability_fit_split)

        preprocessor = _make_preprocessor()
        x_train = preprocessor.fit_transform(_features(training))
        x_calibration = preprocessor.transform(_features(calibration))
        x_applicability = preprocessor.transform(_features(applicability_frame))

        outcome_models: dict[str, HistGradientBoostingRegressor] = {}
        # Thread count follows the training-row count: on a few hundred rows
        # HistGradientBoosting's per-node fork/join dwarfs the work and a
        # full-width pool is tens of times slower than one thread.
        with fit_threads(len(x_train)) as threads:
            for outcome in OUTCOMES:
                model = HistGradientBoostingRegressor(
                    random_state=config.random_state,
                    max_iter=config.max_iter,
                    learning_rate=config.learning_rate,
                    min_samples_leaf=config.min_samples_leaf,
                )
                model.fit(x_train, training[outcome].astype(float))
                outcome_models[outcome] = model

            pass_model = HistGradientBoostingClassifier(
                random_state=config.random_state,
                max_iter=config.max_iter,
                learning_rate=config.learning_rate,
                min_samples_leaf=config.min_samples_leaf,
            )
            pass_model.fit(x_train, training["joint_pass"].astype(int))
            # Prediction is one parallel region per tree and pays the same
            # per-region cost, so the held-out scoring stays inside.
            raw_applicability = _positive_probability(pass_model, x_applicability)
            accuracy_prediction = outcome_models["accuracy_error"].predict(x_calibration)
        probability_calibrator = _fit_probability_calibrator(
            raw_applicability, applicability_frame["joint_pass"].astype(int).to_numpy()
        )

        residuals = np.abs(calibration["accuracy_error"].to_numpy() - accuracy_prediction)
        # One score per held-out event preserves the event-block unit of
        # exchangeability -- see conformal.grouped_max_radius, shared by
        # every rung's identical max-pool-then-quantile calibration.
        radius = grouped_max_radius(
            residuals, calibration["event_id"].to_numpy(), config.interval_coverage
        )

        # One row per event: applicability is a property of the event (the
        # transformation task), not of any one candidate method, and fitting
        # on every method row would triple-count each event's features.
        applicability_events = applicability_frame.drop_duplicates(subset="event_id")
        applicability_model = ApplicabilityModel.fit(
            applicability_events,
            numeric_features=APPLICABILITY_NUMERIC_FEATURES,
            categorical_features=APPLICABILITY_CATEGORICAL_FEATURES,
        )
        return cls(
            config=config,
            preprocessor=preprocessor,
            outcome_models=outcome_models,
            pass_model=pass_model,
            probability_calibrator=probability_calibrator,
            conformal_radius=radius,
            applicability_model=applicability_model,
            applicability_fit_split=applicability_fit_split,
            fit_threads=threads,
        )

    def predict(self, candidates: pd.DataFrame) -> pd.DataFrame:
        """Predict every candidate; eligibility remains a deterministic input."""
        x = self.preprocessor.transform(_features(candidates))
        result = candidates[
            ["event_id", "plan_id", "method", "semantics", "valid_bounds", "eligible"]
        ].copy()
        # Same thread budget as the fit: on a 60-row frame the default pool
        # made this 1.2 s instead of 0.09 s on the 64-CPU host.
        with fit_threads(len(x)):
            for outcome, model in self.outcome_models.items():
                result[f"predicted_{outcome}"] = np.maximum(model.predict(x), 0.0)
            raw = _positive_probability(self.pass_model, x)
        calibrated = (
            self.probability_calibrator.predict(raw)
            if self.probability_calibrator is not None
            else raw
        )
        result["raw_joint_pass_probability"] = np.clip(raw, 0.0, 1.0)
        result["joint_pass_probability"] = np.clip(calibrated, 0.0, 1.0)
        center = result["predicted_accuracy_error"].to_numpy()
        result["accuracy_interval_lower"] = np.maximum(center - self.conformal_radius, 0.0)
        result["accuracy_interval_upper"] = center + self.conformal_radius

        # Applicability is scored once per event and broadcast to every
        # candidate row of that event -- it answers "have we seen a task
        # like this before?", which does not depend on which method row is
        # being looked at.
        candidate_events = candidates.drop_duplicates(subset="event_id")
        event_scores = self.applicability_model.score(candidate_events)[
            ["event_id", "applicability", "knn_distance"]
        ]
        result = result.merge(event_scores, on="event_id", how="left", validate="many_to_one")
        return result


def _features(frame: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(NUMERIC_FEATURES + CATEGORICAL_FEATURES) - set(frame.columns))
    if missing:
        raise ValueError(f"candidate table is missing model features: {missing}")
    result = frame[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    result["valid_bounds"] = result["valid_bounds"].astype(float)
    for column in CATEGORICAL_FEATURES:
        result[column] = result[column].astype(str)
    return result


def _applicability_frame(
    split: ApplicabilityFitSplit,
    validation: pd.DataFrame | None,
    training: pd.DataFrame,
    calibration: pd.DataFrame,
) -> pd.DataFrame:
    if split == "calibration":
        if validation is not None:
            raise ValueError("applicability_fit_split 'calibration' takes no validation frame")
        return calibration
    if split == "validation":
        if validation is None:
            raise ValueError("applicability_fit_split 'validation' needs a validation frame")
        validation = add_joint_pass(validation)
        require_disjoint(validation, training, "event_id", label_a="validation", label_b="training")
        require_disjoint(
            validation, calibration, "event_id", label_a="validation", label_b="calibration"
        )
        return validation
    raise ValueError(f"unknown applicability_fit_split {split!r}")


def _eligible_plans(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    eligible = frame.loc[frame["eligible"].astype(bool)].copy()
    if eligible.empty:
        raise ValueError(f"{label} has no eligible plans")
    return eligible


def _make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("impute", SimpleImputer(strategy="median"))])
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )


def _positive_probability(model: HistGradientBoostingClassifier, x: np.ndarray) -> np.ndarray:
    probabilities = model.predict_proba(x)
    classes = list(model.classes_)
    if 1 not in classes:
        return np.zeros(len(x), dtype=float)
    return probabilities[:, classes.index(1)]


def _fit_probability_calibrator(raw: np.ndarray, labels: np.ndarray) -> IsotonicRegression | None:
    if len(np.unique(labels)) < 2 or len(np.unique(raw)) < 2:
        return None
    calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    calibrator.fit(raw, labels)
    return calibrator
