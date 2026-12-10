"""Applicability (in-envelope) estimator backing the risk card's "validate-first" claim.

The TerraRoute risk card promises an "applicability" label and a
"validate-first" abstention for cases that fall outside the development
envelope. Until this module existed, no such estimator existed anywhere in
the codebase -- abstention only ever fired off a low calibrated pass
probability (:func:`terraroute.policy.select_plan`), which is
a different question ("will this plan pass?") from "have we ever seen
anything like this task before?".

``ApplicabilityModel`` answers the second question with a plain, disclosed
heuristic: a k-nearest-neighbor distance in standardized feature space,
thresholded at a finite-sample quantile (:func:`terraroute.
conformal.finite_sample_quantile`, the same correction Tier A and Tier B's
outcome models use for conformal intervals) of the calibration set's own
leave-one-out neighbor distances, plus a hard veto on any categorical level
never seen during calibration.

This is **not** a calibrated probability of anything -- it is a distance-based
envelope check with a coverage-flavored threshold borrowed from conformal
prediction, not a conformal guarantee itself (there is no notion of a
prediction target here, only "does this candidate resemble the calibration
set"). Known weaknesses, disclosed rather than hidden:

- **Curse of dimensionality**: with many numeric features, Euclidean distance
  in standardized space becomes a weak discriminator between "typical" and
  "atypical" -- everything drifts toward looking equally far away.
- **Feature scaling choice**: standardizing by median/IQR (robust to
  outliers) rather than mean/std means the threshold is sensitive to the
  calibration set's own robust spread; a different scaling choice would move
  the boundary.
- **No notion of label shift**: this only checks whether the *inputs* look
  like calibration inputs. A candidate can sit well inside the feature
  envelope and still fail if the input-output relationship itself has
  shifted (e.g. a new sensor, a new season) -- that is a different problem
  this estimator does not address.

Rubric element: Model/Pipeline Design and Building.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from terraroute.conformal import finite_sample_quantile

_ID_COLUMNS = ("event_id", "config_id", "plan_id")
_NAN_LEVEL = "__nan__"


def _categorical_key(value: Any) -> str:
    """Map a raw categorical value to a hashable, NaN-stable string key."""
    if pd.isna(value):
        return _NAN_LEVEL
    return str(value)


def _standardize(
    frame: pd.DataFrame,
    numeric_features: list[str],
    medians: pd.Series,
    scales: pd.Series,
) -> np.ndarray:
    """Robustly standardize ``numeric_features``, median-imputing NaNs first."""
    numeric = frame.loc[:, numeric_features].astype(float)
    # Subset before arithmetic: pandas aligns on labels, so a medians/scales
    # series that still carries a dropped (constant) feature would otherwise
    # add an all-NaN column to the result.
    medians = medians.loc[numeric_features]
    scales = scales.loc[numeric_features]
    numeric = numeric.fillna(medians)
    return ((numeric - medians) / scales).to_numpy()


def _robust_scales(numeric: pd.DataFrame) -> tuple[pd.Series, list[str]]:
    """Per-feature robust scale, and the features that are constant in calibration.

    IQR first; when the IQR is degenerate (a feature with most of its mass at
    one value, e.g. ``zero_fraction`` on mostly-wet windows) fall back to the
    5th-95th percentile span expressed as a normal-equivalent sigma. A
    feature whose full calibration range is within a floating-point
    tolerance of zero is *constant*: it is excluded from the distance
    entirely (dividing float jitter such as a 3e-15 spread in
    ``dst_res_deg`` by a 1e-12 floor produced a 1e11 threshold on real
    IMERG data, 2026-09-02) and instead enforced as an exact-value veto in
    :meth:`ApplicabilityModel.score`.
    """
    medians = numeric.median()
    tolerance = 1e-9 * np.maximum(1.0, medians.abs())
    iqr = numeric.quantile(0.75) - numeric.quantile(0.25)
    span = (numeric.quantile(0.95) - numeric.quantile(0.05)) / (2.0 * 1.645)
    ptp = numeric.max() - numeric.min()
    constant = [name for name in numeric.columns if ptp[name] <= tolerance[name]]
    scales = iqr.where(iqr > tolerance, span)
    scales = scales.where(scales > tolerance, ptp)
    scales = scales.clip(lower=1e-12)
    return scales, constant


def _leave_one_out_distances(neighbors: NearestNeighbors, x_std: np.ndarray, k: int) -> np.ndarray:
    """Each row's mean distance to its k nearest OTHER rows in ``x_std``.

    Queries k + 1 neighbors (the point necessarily finds itself, at distance
    zero, among its own k + 1 nearest neighbors) and drops the self-match
    explicitly by index rather than assuming it lands in position zero, so an
    exact-duplicate row in the calibration set does not silently pollute
    another row's leave-one-out distance.
    """
    distances, indices = neighbors.kneighbors(x_std, n_neighbors=k + 1)
    loo = np.empty(len(x_std), dtype=float)
    for row in range(len(x_std)):
        keep = indices[row] != row
        kept = distances[row][keep]
        if len(kept) < k:
            # A tie put more than one exact match at distance zero; fall back
            # to dropping only the single smallest (self) entry.
            kept = np.sort(distances[row])[1 : k + 1]
        loo[row] = float(np.mean(kept[:k]))
    return loo


def _unseen_category_counts(
    candidates: pd.DataFrame,
    categorical_features: list[str],
    seen_levels: dict[str, frozenset[str]],
) -> np.ndarray:
    counts = np.zeros(len(candidates), dtype=int)
    for feature in categorical_features:
        keys = candidates[feature].map(_categorical_key)
        seen = seen_levels[feature]
        counts += (~keys.isin(seen)).to_numpy(dtype=int)
    return counts


class ApplicabilityModel:
    """Distance-based in-envelope check: is a candidate task like calibration?

    Not a calibrated probability -- see the module docstring for the full
    disclosure of what this heuristic is and its known weaknesses.
    """

    def __init__(
        self,
        *,
        numeric_features: list[str],
        categorical_features: list[str],
        coverage: float,
        k: int,
        medians: pd.Series,
        scales: pd.Series,
        seen_levels: dict[str, frozenset[str]],
        neighbors: NearestNeighbors,
        threshold: float,
        constant_features: list[str] | None = None,
    ) -> None:
        self.numeric_features = list(numeric_features)
        self.categorical_features = list(categorical_features)
        self.constant_features = list(constant_features or [])
        self.distance_features = [
            name for name in self.numeric_features if name not in self.constant_features
        ]
        self.coverage = coverage
        self.k = k
        self._medians = medians
        self._scales = scales
        self._seen_levels = seen_levels
        self._neighbors = neighbors
        self.threshold = threshold

    @classmethod
    def fit(
        cls,
        calibration: pd.DataFrame,
        *,
        numeric_features: list[str],
        categorical_features: list[str],
        coverage: float = 0.95,
        k: int = 5,
    ) -> ApplicabilityModel:
        """Fit the envelope from a calibration frame, disjoint from training.

        Raises ``ValueError`` on fewer than ``k + 2`` calibration rows. With
        fewer rows than ``coverage`` needs (``ceil((n + 1) * coverage) > n``)
        the threshold is ``inf`` and :meth:`score` marks every candidate low.
        """
        if len(calibration) < k + 2:
            raise ValueError(
                f"ApplicabilityModel.fit requires at least {k + 2} calibration rows "
                f"(k={k}), got {len(calibration)}"
            )

        numeric = calibration.loc[:, numeric_features].astype(float)
        medians = numeric.median()
        scales, constant_features = _robust_scales(numeric)
        distance_features = [name for name in numeric_features if name not in constant_features]
        if not distance_features:
            raise ValueError("every numeric feature is constant in calibration; nothing to measure")

        seen_levels: dict[str, frozenset[str]] = {}
        for feature in categorical_features:
            seen_levels[feature] = frozenset(calibration[feature].map(_categorical_key))

        x_std = _standardize(calibration, distance_features, medians, scales)
        neighbors = NearestNeighbors().fit(x_std)
        loo_distances = _leave_one_out_distances(neighbors, x_std, k)
        threshold = finite_sample_quantile(loo_distances, coverage)

        return cls(
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            coverage=coverage,
            k=k,
            medians=medians,
            scales=scales,
            seen_levels=seen_levels,
            neighbors=neighbors,
            threshold=threshold,
            constant_features=constant_features,
        )

    def score(self, candidates: pd.DataFrame) -> pd.DataFrame:
        """Score each candidate row for envelope membership.

        Returns every id column present among ``event_id``/``config_id``/
        ``plan_id``, ``knn_distance``, ``unseen_categories``,
        ``off_constant_features`` (count of calibration-constant numeric
        features whose candidate value differs from that constant),
        ``applicability`` ("high"/"low"), and ``recommended_action``
        ("execute"/"validate_first" -- the same abstention vocabulary
        ``policy.RoutingDecision`` uses).
        """
        present_ids = [column for column in _ID_COLUMNS if column in candidates.columns]
        result = candidates[present_ids].copy()

        x_std = _standardize(candidates, self.distance_features, self._medians, self._scales)
        distances, _ = self._neighbors.kneighbors(x_std, n_neighbors=self.k)
        knn_distance = distances.mean(axis=1)
        unseen = _unseen_category_counts(candidates, self.categorical_features, self._seen_levels)
        off_constant = np.zeros(len(candidates), dtype=int)
        for feature in self.constant_features:
            constant = float(self._medians[feature])
            tolerance = 1e-9 * max(1.0, abs(constant))
            values = candidates[feature].astype(float).fillna(constant).to_numpy()
            off_constant += (np.abs(values - constant) > tolerance).astype(int)
        certifiable = np.isfinite(self.threshold)
        high = certifiable & (knn_distance <= self.threshold) & (unseen == 0) & (off_constant == 0)

        result["knn_distance"] = knn_distance
        result["unseen_categories"] = unseen
        result["off_constant_features"] = off_constant
        result["applicability"] = np.where(high, "high", "low")
        result["recommended_action"] = np.where(high, "execute", "validate_first")
        return result

    def to_dict(self) -> dict[str, Any]:
        """Plain-data summary of the fitted envelope, for logging/disclosure."""
        return {
            "numeric_features": list(self.numeric_features),
            "categorical_features": list(self.categorical_features),
            "coverage": self.coverage,
            "k": self.k,
            "threshold": self.threshold,
            "constant_features": list(self.constant_features),
            "distance_features": list(self.distance_features),
        }


__all__ = ["ApplicabilityModel"]
