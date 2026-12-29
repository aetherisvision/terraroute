"""Statistical covariate drift and conformal coverage collapse monitoring.

Provides pure, deterministic drift detectors for TerraRoute's operational
lifecycle:

1. **Population Stability Index (PSI)** (:func:`compute_psi`) over reference
   quantile bins with epsilon smoothing.
2. **Two-sample Kolmogorov-Smirnov (KS) test** (:func:`compute_ks`) via
   :func:`scipy.stats.ks_2samp`.
3. **1D Wasserstein distance** (:func:`compute_wasserstein`) via
   :func:`scipy.stats.wasserstein_distance`.
4. **Sliding-window conformal coverage collapse**
   (:func:`evaluate_sliding_coverage`), supporting both direct observation
   sequences and grouped units of exchangeability (such as ``config_id`` or
   ``event_id``) so multi-row configurations never dilute miscoverage alerts.

:class:`DriftMonitor` combines these checks into reproducible
:class:`DriftAlert` records with deterministic SHA-256 fingerprints and emits
structured JSON logs compatible with :mod:`terraroute.logging_utils`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance

AlertType = Literal["covariate_drift", "coverage_collapse"]
AlertSeverity = Literal["warning", "critical"]


def _as_finite_1d(values: Sequence[float] | np.ndarray, *, name: str) -> np.ndarray:
    """Validate and coerce ``values`` into a non-empty, finite 1-D float64 array."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _alert_fingerprint(
    alert_type: AlertType,
    metric: str,
    feature: str | None,
    observed_value: float,
    threshold: float,
) -> str:
    """Compute a deterministic SHA-256 fingerprint for a drift alert."""
    payload = {
        "alert_type": alert_type,
        "metric": metric,
        "feature": feature,
        "observed_value": round(float(observed_value), 12),
        "threshold": round(float(threshold), 12),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def compute_psi(
    reference: Sequence[float] | np.ndarray,
    current: Sequence[float] | np.ndarray,
    *,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute the Population Stability Index (PSI) between reference and current samples.

    Quantile bin edges are derived from ``reference`` with ``(-inf, +inf)``
    outer tails so out-of-range ``current`` observations are always captured.
    Degenerate constant reference arrays are handled without division by zero.

    Args:
        reference: 1-D finite reference feature array.
        current: 1-D finite current feature array.
        n_bins: Target number of quantile bins (must be ``>= 2``).
        eps: Positive probability floor preventing ``log(0)``.

    Returns:
        Non-negative PSI scalar (``0.0`` for identical distributions).
    """
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}")
    if not (math.isfinite(eps) and eps > 0.0):
        raise ValueError(f"eps must be positive and finite, got {eps}")

    ref = _as_finite_1d(reference, name="reference")
    cur = _as_finite_1d(current, name="current")

    ref_min = float(np.min(ref))
    ref_max = float(np.max(ref))
    if ref_min == ref_max:
        # Constant reference distribution: compare mass at the constant value vs outside.
        cur_same = float(np.mean(cur == ref_min))
        if cur_same == 1.0:
            return 0.0
        p_ref = np.array([1.0 - eps, eps], dtype=np.float64)
        p_cur = np.array([max(cur_same, eps), max(1.0 - cur_same, eps)], dtype=np.float64)
        p_cur = p_cur / np.sum(p_cur)
        return float(np.sum((p_cur - p_ref) * np.log(p_cur / p_ref)))

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    interior = np.unique(np.quantile(ref, quantiles[1:-1]))
    edges = np.concatenate(([-np.inf], interior, [np.inf]))

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_props = np.clip(ref_counts / float(ref.size), eps, None)
    cur_props = np.clip(cur_counts / float(cur.size), eps, None)
    ref_props = ref_props / np.sum(ref_props)
    cur_props = cur_props / np.sum(cur_props)

    psi = float(np.sum((cur_props - ref_props) * np.log(cur_props / ref_props)))
    return max(0.0, psi)


def compute_ks(
    reference: Sequence[float] | np.ndarray,
    current: Sequence[float] | np.ndarray,
) -> tuple[float, float]:
    """Compute the two-sample Kolmogorov-Smirnov statistic and p-value.

    Args:
        reference: 1-D finite reference feature array.
        current: 1-D finite current feature array.

    Returns:
        Tuple ``(statistic, pvalue)`` as Python floats.
    """
    ref = _as_finite_1d(reference, name="reference")
    cur = _as_finite_1d(current, name="current")
    result = ks_2samp(ref, cur, alternative="two-sided", method="auto")
    return float(result.statistic), float(result.pvalue)


def compute_wasserstein(
    reference: Sequence[float] | np.ndarray,
    current: Sequence[float] | np.ndarray,
) -> float:
    """Compute the 1-D Wasserstein (Earth Mover's) distance between samples.

    Args:
        reference: 1-D finite reference feature array.
        current: 1-D finite current feature array.

    Returns:
        Non-negative Wasserstein distance in the feature's native units.
    """
    ref = _as_finite_1d(reference, name="reference")
    cur = _as_finite_1d(current, name="current")
    return float(wasserstein_distance(ref, cur))


def compute_interval_miscoverage(
    y_true: Sequence[float] | np.ndarray,
    *,
    upper: Sequence[float] | np.ndarray,
    lower: Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Compute boolean miscoverage indicators for one-sided or two-sided intervals.

    Args:
        y_true: Observed target values.
        upper: Predicted upper conformal bounds (inclusive).
        lower: Optional predicted lower conformal bounds (inclusive). When
            omitted, evaluates one-sided upper-bound miscoverage ``y_true > upper``.

    Returns:
        1-D boolean :class:`numpy.ndarray` where ``True`` denotes miscoverage.
    """
    y_arr = _as_finite_1d(y_true, name="y_true")
    u_arr = _as_finite_1d(upper, name="upper")
    if y_arr.size != u_arr.size:
        raise ValueError("y_true and upper must have the same length")
    if lower is None:
        return y_arr > u_arr
    l_arr = _as_finite_1d(lower, name="lower")
    if l_arr.size != y_arr.size:
        raise ValueError("y_true and lower must have the same length")
    if np.any(l_arr > u_arr):
        raise ValueError("lower bound must not exceed upper bound")
    return (y_arr < l_arr) | (y_arr > u_arr)


@dataclass(frozen=True)
class DriftThresholds:
    """Configuration thresholds governing covariate drift and coverage collapse alerts.

    Attributes:
        psi_threshold: Alert when ``psi > psi_threshold``.
        ks_statistic_threshold: Alert when ``ks_statistic > ks_statistic_threshold``
            and ``ks_pvalue < ks_pvalue_threshold``.
        ks_pvalue_threshold: Significance cutoff paired with ``ks_statistic_threshold``.
        wasserstein_threshold: Alert when ``wasserstein > wasserstein_threshold``.
        alpha: Nominal conformal miscoverage rate in ``(0, 1)``.
        delta: Allowed empirical miscoverage slack in ``[0, 1 - alpha)``.
        window_size: Trailing number of units in the sliding coverage window.
        min_window_size: Minimum trailing units required before raising collapse.
        psi_bins: Number of quantile bins used by :func:`compute_psi`.
    """

    psi_threshold: float = 0.20
    ks_statistic_threshold: float = 0.15
    ks_pvalue_threshold: float = 0.01
    wasserstein_threshold: float = 0.25
    alpha: float = 0.10
    delta: float = 0.05
    window_size: int = 100
    min_window_size: int = 20
    psi_bins: int = 10

    def __post_init__(self) -> None:
        for name, val in (
            ("psi_threshold", self.psi_threshold),
            ("ks_statistic_threshold", self.ks_statistic_threshold),
            ("wasserstein_threshold", self.wasserstein_threshold),
        ):
            if not (math.isfinite(val) and val > 0.0):
                raise ValueError(f"{name} must be finite and positive, got {val}")
        if not (math.isfinite(self.ks_pvalue_threshold) and 0.0 < self.ks_pvalue_threshold <= 1.0):
            raise ValueError(
                f"ks_pvalue_threshold must be in (0, 1], got {self.ks_pvalue_threshold}"
            )
        if not (math.isfinite(self.alpha) and 0.0 < self.alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")
        if not (math.isfinite(self.delta) and 0.0 <= self.delta < 1.0 - self.alpha):
            raise ValueError(f"delta must be in [0, 1 - alpha), got {self.delta}")
        if self.min_window_size < 1:
            raise ValueError(f"min_window_size must be >= 1, got {self.min_window_size}")
        if self.window_size < self.min_window_size:
            raise ValueError(
                f"window_size ({self.window_size}) must be >= min_window_size "
                f"({self.min_window_size})"
            )
        if self.psi_bins < 2:
            raise ValueError(f"psi_bins must be >= 2, got {self.psi_bins}")


@dataclass(frozen=True)
class FeatureDriftResult:
    """Covariate drift diagnostics for a single feature."""

    feature: str
    psi: float
    ks_statistic: float
    ks_pvalue: float
    wasserstein: float
    psi_exceeded: bool
    ks_exceeded: bool
    wasserstein_exceeded: bool
    drifted: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize this feature drift result to a JSON-compatible dict."""
        return {
            "feature": self.feature,
            "psi": self.psi,
            "ks_statistic": self.ks_statistic,
            "ks_pvalue": self.ks_pvalue,
            "wasserstein": self.wasserstein,
            "psi_exceeded": self.psi_exceeded,
            "ks_exceeded": self.ks_exceeded,
            "wasserstein_exceeded": self.wasserstein_exceeded,
            "drifted": self.drifted,
        }


@dataclass(frozen=True)
class CoverageDriftResult:
    """Sliding-window empirical conformal miscoverage summary."""

    window_count: int
    total_units: int
    empirical_miscoverage: float
    nominal_alpha: float
    delta: float
    threshold: float
    unit: str
    collapsed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize this coverage drift result to a JSON-compatible dict."""
        return {
            "window_count": self.window_count,
            "total_units": self.total_units,
            "empirical_miscoverage": self.empirical_miscoverage,
            "nominal_alpha": self.nominal_alpha,
            "delta": self.delta,
            "threshold": self.threshold,
            "unit": self.unit,
            "collapsed": self.collapsed,
        }


@dataclass(frozen=True)
class DriftAlert:
    """Reproducible alert raised when covariate drift or coverage collapse occurs."""

    alert_type: AlertType
    metric: str
    feature: str | None
    observed_value: float
    threshold: float
    severity: AlertSeverity
    message: str
    fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize this drift alert to a JSON-compatible dict."""
        return {
            "alert_type": self.alert_type,
            "metric": self.metric,
            "feature": self.feature,
            "observed_value": self.observed_value,
            "threshold": self.threshold,
            "severity": self.severity,
            "message": self.message,
            "fingerprint": self.fingerprint,
        }


@dataclass(frozen=True)
class DriftReport:
    """Complete evaluation report emitted by :class:`DriftMonitor`."""

    feature_results: tuple[FeatureDriftResult, ...]
    coverage_result: CoverageDriftResult | None
    alerts: tuple[DriftAlert, ...]
    drift_detected: bool
    retraining_recommended: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full drift report to a JSON-compatible dict."""
        return {
            "feature_results": [item.to_dict() for item in self.feature_results],
            "coverage_result": (
                None if self.coverage_result is None else self.coverage_result.to_dict()
            ),
            "alerts": [alert.to_dict() for alert in self.alerts],
            "drift_detected": self.drift_detected,
            "retraining_recommended": self.retraining_recommended,
        }


def evaluate_sliding_coverage(
    miscovered: Sequence[bool] | np.ndarray,
    *,
    alpha: float,
    delta: float,
    window_size: int,
    min_window_size: int = 10,
    group_ids: Sequence[str | int] | None = None,
    unit_name: str = "config_id",
) -> CoverageDriftResult:
    """Evaluate trailing empirical conformal miscoverage against ``alpha + delta``.

    When ``group_ids`` is supplied, rows are aggregated per unique group using
    logical-OR (a group is miscovered if any of its rows is miscovered),
    ordered by each group's most recent appearance. This matches TerraRoute's
    grouped unit of exchangeability (``config_id`` / ``event_id``) and prevents
    multi-row configurations from diluting coverage collapse signals.

    Args:
        miscovered: Boolean sequence where ``True`` marks a miscovered observation.
        alpha: Nominal miscoverage level in ``(0, 1)``.
        delta: Allowed slack above ``alpha`` in ``[0, 1 - alpha)``.
        window_size: Maximum number of trailing units in the sliding window.
        min_window_size: Minimum units required before flagging collapse.
        group_ids: Optional group identifier sequence aligned with ``miscovered``.
        unit_name: Unit label reported when ``group_ids`` is provided.

    Returns:
        :class:`CoverageDriftResult` summarizing empirical miscoverage and alert state.
    """
    if not (math.isfinite(alpha) and 0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if not (math.isfinite(delta) and 0.0 <= delta < 1.0 - alpha):
        raise ValueError(f"delta must be in [0, 1 - alpha), got {delta}")
    if min_window_size < 1 or window_size < min_window_size:
        raise ValueError(
            f"require 1 <= min_window_size ({min_window_size}) <= window_size ({window_size})"
        )

    flags = np.asarray(miscovered, dtype=bool)
    if flags.ndim != 1 or flags.size == 0:
        raise ValueError("miscovered must be a non-empty 1-D boolean sequence")

    if group_ids is not None:
        if len(group_ids) != flags.size:
            raise ValueError("group_ids and miscovered must have the same length")
        group_state: dict[str | int, bool] = {}
        for gid, is_miss in zip(group_ids, flags.tolist(), strict=True):
            prev = group_state.pop(gid, False)
            group_state[gid] = prev or bool(is_miss)
        unit_flags = np.asarray(list(group_state.values()), dtype=bool)
        resolved_unit = unit_name
    else:
        unit_flags = flags
        resolved_unit = "observation"

    window = unit_flags[-window_size:]
    empirical = float(np.mean(window))
    threshold = float(alpha + delta)
    collapsed = (window.size >= min_window_size) and (empirical > threshold)

    return CoverageDriftResult(
        window_count=int(window.size),
        total_units=int(unit_flags.size),
        empirical_miscoverage=empirical,
        nominal_alpha=float(alpha),
        delta=float(delta),
        threshold=threshold,
        unit=resolved_unit,
        collapsed=collapsed,
    )


class DriftMonitor:
    """Stateful reference-anchored monitor for covariate drift and coverage collapse.

    Args:
        reference_features: Mapping from feature name to 1-D finite reference array.
        thresholds: Optional :class:`DriftThresholds` configuration.
        logger: Optional structured logger (defaults to ``terraroute.lifecycle.drift``).
    """

    def __init__(
        self,
        reference_features: Mapping[str, Sequence[float] | np.ndarray],
        *,
        thresholds: DriftThresholds | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        if not reference_features:
            raise ValueError("reference_features must contain at least one feature")
        self._reference: dict[str, np.ndarray] = {
            str(name): _as_finite_1d(vals, name=f"reference_features[{name!r}]")
            for name, vals in sorted(reference_features.items())
        }
        self._thresholds = thresholds or DriftThresholds()
        self._logger = logger or logging.getLogger("terraroute.lifecycle.drift")

    @property
    def thresholds(self) -> DriftThresholds:
        """Return the active :class:`DriftThresholds` configuration."""
        return self._thresholds

    def evaluate(
        self,
        current_features: Mapping[str, Sequence[float] | np.ndarray],
        *,
        miscovered: Sequence[bool] | np.ndarray | None = None,
        group_ids: Sequence[str | int] | None = None,
        unit_name: str = "config_id",
    ) -> DriftReport:
        """Evaluate covariate drift and optional sliding-window coverage collapse.

        Args:
            current_features: Mapping of feature name to current observation array.
            miscovered: Optional boolean miscoverage sequence.
            group_ids: Optional group identifiers (e.g. ``config_id``) for coverage pooling.
            unit_name: Unit label when ``group_ids`` is supplied.

        Returns:
            Reproducible :class:`DriftReport` containing per-feature metrics,
            coverage diagnostics, and deterministic alerts.
        """
        missing = [name for name in self._reference if name not in current_features]
        if missing:
            raise ValueError(f"current_features missing reference feature(s): {missing}")

        feature_results: list[FeatureDriftResult] = []
        alerts: list[DriftAlert] = []
        t = self._thresholds

        for name, ref_arr in self._reference.items():
            cur_arr = _as_finite_1d(current_features[name], name=f"current_features[{name!r}]")
            psi = compute_psi(ref_arr, cur_arr, n_bins=t.psi_bins)
            ks_stat, ks_pval = compute_ks(ref_arr, cur_arr)
            wass = compute_wasserstein(ref_arr, cur_arr)

            psi_exc = psi > t.psi_threshold
            ks_exc = (ks_stat > t.ks_statistic_threshold) and (ks_pval < t.ks_pvalue_threshold)
            wass_exc = wass > t.wasserstein_threshold
            drifted = psi_exc or ks_exc or wass_exc

            feature_results.append(
                FeatureDriftResult(
                    feature=name,
                    psi=psi,
                    ks_statistic=ks_stat,
                    ks_pvalue=ks_pval,
                    wasserstein=wass,
                    psi_exceeded=psi_exc,
                    ks_exceeded=ks_exc,
                    wasserstein_exceeded=wass_exc,
                    drifted=drifted,
                )
            )

            if psi_exc:
                alerts.append(
                    self._make_alert(
                        alert_type="covariate_drift",
                        metric="psi",
                        feature=name,
                        observed=psi,
                        threshold=t.psi_threshold,
                        severity="warning",
                        message=f"Feature {name!r} PSI {psi:.4f} exceeds {t.psi_threshold:.4f}",
                    )
                )
            if ks_exc:
                alerts.append(
                    self._make_alert(
                        alert_type="covariate_drift",
                        metric="ks_statistic",
                        feature=name,
                        observed=ks_stat,
                        threshold=t.ks_statistic_threshold,
                        severity="warning",
                        message=(
                            f"Feature {name!r} KS statistic {ks_stat:.4f} "
                            f"(p={ks_pval:.2e}) exceeds {t.ks_statistic_threshold:.4f}"
                        ),
                    )
                )
            if wass_exc:
                alerts.append(
                    self._make_alert(
                        alert_type="covariate_drift",
                        metric="wasserstein",
                        feature=name,
                        observed=wass,
                        threshold=t.wasserstein_threshold,
                        severity="warning",
                        message=(
                            f"Feature {name!r} Wasserstein {wass:.4f} "
                            f"exceeds {t.wasserstein_threshold:.4f}"
                        ),
                    )
                )

        coverage_result: CoverageDriftResult | None = None
        if miscovered is not None:
            coverage_result = evaluate_sliding_coverage(
                miscovered,
                alpha=t.alpha,
                delta=t.delta,
                window_size=t.window_size,
                min_window_size=t.min_window_size,
                group_ids=group_ids,
                unit_name=unit_name,
            )
            if coverage_result.collapsed:
                alerts.append(
                    self._make_alert(
                        alert_type="coverage_collapse",
                        metric="empirical_miscoverage",
                        feature=None,
                        observed=coverage_result.empirical_miscoverage,
                        threshold=coverage_result.threshold,
                        severity="critical",
                        message=(
                            f"Sliding-window conformal miscoverage "
                            f"{coverage_result.empirical_miscoverage:.4f} exceeds "
                            f"alpha + delta ({coverage_result.threshold:.4f}) over "
                            f"{coverage_result.window_count} {coverage_result.unit} unit(s)"
                        ),
                    )
                )

        for alert in alerts:
            log_fn = self._logger.error if alert.severity == "critical" else self._logger.warning
            log_fn(
                alert.message,
                extra={
                    "event": "lifecycle.drift.alert",
                    "alert_type": alert.alert_type,
                    "metric": alert.metric,
                    "feature": alert.feature,
                    "observed_value": alert.observed_value,
                    "threshold": alert.threshold,
                    "fingerprint": alert.fingerprint,
                },
            )

        drift_detected = bool(alerts)
        retraining_recommended = drift_detected
        self._logger.info(
            "Completed lifecycle drift evaluation",
            extra={
                "event": "lifecycle.drift.evaluated",
                "feature_count": len(feature_results),
                "alert_count": len(alerts),
                "drift_detected": drift_detected,
                "retraining_recommended": retraining_recommended,
            },
        )
        return DriftReport(
            feature_results=tuple(feature_results),
            coverage_result=coverage_result,
            alerts=tuple(alerts),
            drift_detected=drift_detected,
            retraining_recommended=retraining_recommended,
        )

    @staticmethod
    def _make_alert(
        *,
        alert_type: AlertType,
        metric: str,
        feature: str | None,
        observed: float,
        threshold: float,
        severity: AlertSeverity,
        message: str,
    ) -> DriftAlert:
        return DriftAlert(
            alert_type=alert_type,
            metric=metric,
            feature=feature,
            observed_value=float(observed),
            threshold=float(threshold),
            severity=severity,
            message=message,
            fingerprint=_alert_fingerprint(alert_type, metric, feature, observed, threshold),
        )


__all__ = [
    "AlertSeverity",
    "AlertType",
    "CoverageDriftResult",
    "DriftAlert",
    "DriftMonitor",
    "DriftReport",
    "DriftThresholds",
    "FeatureDriftResult",
    "compute_interval_miscoverage",
    "compute_ks",
    "compute_psi",
    "compute_wasserstein",
    "evaluate_sliding_coverage",
]
