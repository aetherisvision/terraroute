"""Phase 4: the upper quantile of the log error, fitted on train rows (Section 4.6).

No rung of the ladder fits a quantile, and the primary score of Section 4.6
needs one. :class:`UpperQuantile` models the ``1 - alpha`` quantile of
``y = log(E + epsilon)`` for one outcome ``E``. It is rung 3's estimator with
the pinball loss (``HistGradientBoostingRegressor(loss="quantile")``), with
rung 3's settings and input handling and early stopping off, so the
estimator's settings differ from that rung's in the loss alone. The target is
the log error, where rung 3's is the error. Rung 3 is the one rung whose
estimator takes a quantile loss as a setting.

``alpha`` is an argument with no default, because the preregistration fixes
it. ``EPSILON`` retains the Study 1 frozen constants per outcome at their
measured numerical floors on the train rows of the three Study 1 estates
(2026-11-18):

* ``rmse``: the smallest positive value is 1.25e-8 and exact zeros occur, so
  the floor is 1e-8.
* ``conservation_defect_rel``: round-off values end below 1e-13 and measured
  defects start at 1e-10, so 1e-12 lies in the empty gap between them.

For Wave 1 (AMS *AIES*), ``OUTCOME_EPSILON`` extends per-outcome numerical
floors across scale-normalized ``nrmse``, vector error metrics
(``vector_rmse``, ``vector_nrmse``, ``speed_bias``, ``vorticity_rmse``,
``vector_curl_rmse``, ``divergence_rmse``, ``vector_divergence_rmse``), and
bounded-fraction/conservation metrics, while ``UNIT_EPSILON`` provides
physical-unit floors (``mm/h``, ``m/s``, ``W/m^2``, ``K``, ``s^-1``) via
:func:`resolve_epsilon` so multi-unit estates scale cleanly without
log-transform distortion. An outcome without a declared or explicit epsilon
has no log scale here and is refused.

The model is fitted on train rows only and reads ``frame.inputs`` only, under
the OpenMP thread cap of ``terraroute.compute_threads``. Nothing that enters
a calibration score is fitted on the calibration events (standing rule 3).

Rubric element: Model Training.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from terraroute.compute_threads import fit_threads
from terraroute.study.baselines.gradient_boosting import (
    _RELATIVE_SPREAD,
    _complete_inputs,
    _features,
)
from terraroute.study.features.frame import (
    LADDER_CATEGORICAL_INPUTS,
    LADDER_NUMERIC_INPUTS,
    LadderFrame,
)

# Study 1 frozen floor constants (preserved unchanged for backward compatibility).
EPSILON = MappingProxyType({"rmse": 1e-8, "conservation_defect_rel": 1e-12})

# Wave-1 per-outcome floors extending Study 1 across dimensionless NRMSE,
# vector-field diagnostics, and conservation/bound metrics.
OUTCOME_EPSILON = MappingProxyType(
    {
        "rmse": 1e-8,
        "nrmse": 1e-8,
        "conservation_defect_rel": 1e-12,
        "mass_defect_rel": 1e-12,
        "bound_violation": 1e-12,
        "vector_rmse": 1e-8,
        "vector_nrmse": 1e-8,
        "speed_bias": 1e-8,
        "vorticity_rmse": 1e-12,
        "vector_curl_rmse": 1e-12,
        "divergence_rmse": 1e-12,
        "vector_divergence_rmse": 1e-12,
    }
)

# Physical-unit floors for raw-unit error metrics so mm/h, m/s, W/m^2, K, and
# s^-1 scale cleanly under log(E + epsilon) without distorting zero/small cells.
UNIT_EPSILON = MappingProxyType(
    {
        "dimensionless": 1e-8,
        "1": 1e-8,
        "mm/h": 1e-8,
        "mm h-1": 1e-8,
        "m/s": 1e-8,
        "m s-1": 1e-8,
        "W/m^2": 1e-6,
        "W m-2": 1e-6,
        "K": 1e-6,
        "s^-1": 1e-12,
        "s-1": 1e-12,
        "1/s": 1e-12,
    }
)


def _validate_epsilon(value: float) -> float:
    if isinstance(value, bool) or not (math.isfinite(value) and value > 0.0):
        raise ValueError("epsilon must be positive and finite")
    return float(value)


def resolve_epsilon(
    outcome: str,
    *,
    epsilon: float | None = None,
    epsilons: Mapping[str, float] | None = None,
    unit: str | None = None,
) -> float:
    """Resolve the positive finite log-transform floor ``epsilon`` for ``outcome``.

    Precedence:

    1. Explicit ``epsilon`` scalar.
    2. Caller-provided ``epsilons[outcome]`` mapping (e.g., preregistered metrics).
    3. Physical ``unit`` floor from :data:`UNIT_EPSILON` (``mm/h``, ``m/s``,
       ``W/m^2``, ``K``, ``s^-1``, ``dimensionless``).
    4. Built-in per-outcome floor from :data:`OUTCOME_EPSILON`.

    Refuses with ``ValueError`` when no valid positive finite floor is found.
    """
    if epsilon is not None:
        return _validate_epsilon(epsilon)
    if epsilons is not None and outcome in epsilons:
        return _validate_epsilon(epsilons[outcome])
    if unit is not None:
        if unit not in UNIT_EPSILON:
            raise ValueError(
                f"no epsilon is declared for unit {unit!r}; declared: {list(UNIT_EPSILON)}"
            )
        return float(UNIT_EPSILON[unit])
    if outcome in OUTCOME_EPSILON:
        return float(OUTCOME_EPSILON[outcome])
    raise ValueError(
        f"no epsilon is declared for {outcome!r}; declared: {list(OUTCOME_EPSILON)}"
    )


def log_error(errors: np.ndarray | pd.Series, epsilon: float) -> np.ndarray:
    """``log(E + epsilon)`` per row. A negative or non-finite error is refused."""
    floor = _validate_epsilon(epsilon)
    values = np.asarray(errors, dtype=float)
    if not (np.isfinite(values) & (values >= 0.0)).all():
        raise ValueError("errors must be finite and never negative")
    return np.log(values + floor)


@dataclass(frozen=True)
class UpperQuantile:
    """The fitted quantile model, the inputs it reads, its level and its epsilon."""

    model: HistGradientBoostingRegressor
    numeric: tuple[str, ...]
    categories: dict[str, tuple[str, ...]]
    outcome: str
    alpha: float
    epsilon: float
    threads: int

    @classmethod
    def fit(
        cls,
        train: LadderFrame,
        *,
        outcome: str,
        alpha: float,
        epsilon: float | None = None,
        epsilons: Mapping[str, float] | None = None,
        unit: str | None = None,
        max_iter: int = 60,
        learning_rate: float = 0.1,
        min_samples_leaf: int = 12,
        random_state: int = 0,
    ) -> UpperQuantile:
        """Fit the ``1 - alpha`` quantile of the log error on a frame of train rows only."""
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be strictly between zero and one")
        resolved_epsilon = resolve_epsilon(
            outcome, epsilon=epsilon, epsilons=epsilons, unit=unit
        )
        if train.keys.empty:
            raise ValueError("the training frame is empty")
        other = sorted(set(train.keys["split"]) - {"train"})
        if other:
            raise ValueError(f"the quantile is fitted on train rows only, got rows of {other}")
        if outcome not in train.outcomes.columns:
            raise ValueError(f"outcome {outcome!r} is absent from the training outcomes")
        used = _complete_inputs(train)
        values = used[list(LADDER_NUMERIC_INPUTS)].astype(float)
        varying = values.max() - values.min() > _RELATIVE_SPREAD * values.abs().max()
        numeric = tuple(varying.index[varying])
        categories = {
            column: tuple(sorted(used[column].astype(str).unique()))
            for column in LADDER_CATEGORICAL_INPUTS
        }
        estimator = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=1.0 - alpha,
            categorical_features="from_dtype",
            early_stopping=False,
            max_iter=max_iter,
            learning_rate=learning_rate,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
        )
        target = log_error(train.outcomes[outcome], resolved_epsilon)
        features = _features(used, numeric, categories)
        with fit_threads(len(features)) as threads:
            estimator.fit(features, target)
        return cls(estimator, numeric, categories, outcome, alpha, resolved_epsilon, threads)

    def predict(self, frame: LadderFrame) -> pd.Series:
        """The fitted quantile of ``log(E + epsilon)`` at every row, in log units.

        A missing input or a method absent from the fit raises.
        """
        used = _complete_inputs(frame)
        unknown = sorted(set(used["method"].astype(str)) - set(self.categories["method"]))
        if unknown:
            raise ValueError(f"the model was fitted on no row of method(s) {unknown}")
        features = _features(used, self.numeric, self.categories)
        with fit_threads(len(features)):
            fitted = self.model.predict(features)
        return pd.Series(fitted, index=frame.inputs.index, name=f"upper_log_{self.outcome}")


__all__ = [
    "EPSILON",
    "OUTCOME_EPSILON",
    "UNIT_EPSILON",
    "UpperQuantile",
    "log_error",
    "resolve_epsilon",
]
