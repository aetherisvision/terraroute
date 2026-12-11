"""Multi-signal model drift monitor and forecast-ledger auditor.

Separates pre-execution covariate/OOD drift (PSI, two-sample KS, IQR-scaled
Wasserstein-1, rolling OOD rate, unseen categories) from post-execution concept
and conformal calibration drift (coverage vs. 85% floor, risk vs. 15% ceiling,
RMSE degradation, and forecast-before-score ledger calibration drift), driving
deterministic triage between monitor, conformal-only recalibration, full
retraining, and emergency validate-first abstention.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.stats import binomtest, ks_2samp, wasserstein_distance

from terraroute.applicability import ApplicabilityModel
from terraroute.study.features.frame import (
    LADDER_CATEGORICAL_INPUTS,
    LADDER_NUMERIC_INPUTS,
    LadderFrame,
)

REFERENCE_SCHEMA = "terraroute-drift-reference/1"
REPORT_SCHEMA = "terraroute-drift-report/1"

DriftSeverity = Literal["nominal", "watch", "retrain_required", "halt_and_abstain"]
DriftAction = Literal[
    "none",
    "monitor",
    "recalibrate_conformal_only",
    "full_retrain",
    "validate_first_fallback",
]


class DriftError(ValueError):
    """Base exception for drift monitoring and validation."""


class LedgerValidationError(DriftError):
    """Raised when a forecast-before-score ledger record violates invariants."""


@dataclass(frozen=True)
class DriftThresholds:
    """Decision thresholds for covariate, concept, calibration, and ledger drift."""

    psi_watch: float = 0.10
    psi_alert: float = 0.25
    ks_alpha: float = 0.01
    wasserstein_iqr_alert: float = 0.50
    ood_rate_alert: float = 0.15
    ood_delta_alert: float = 0.08
    unseen_category_rate_alert: float = 0.01
    coverage_target: float = 0.90
    coverage_watch: float = 0.88
    coverage_floor: float = 0.85
    coverage_emergency: float = 0.75
    coverage_pvalue_alpha: float = 0.05
    risk_ceiling: float = 0.15
    risk_emergency: float = 0.25
    rmse_degradation_rel_alert: float = 0.15
    brier_alert: float = 0.12
    risk_bias_alert: float = 0.05
    min_samples: int = 20


@dataclass(frozen=True)
class NumericFeatureReference:
    """Compact histogram + quantile sketch of one reference numeric input."""

    edges: list[float]
    proportions: list[float]
    median: float
    iqr: float
    sample_quantiles: list[float]


@dataclass(frozen=True)
class ReferenceStats:
    """Pinned reference baseline statistics stored alongside a registered model."""

    numeric: dict[str, NumericFeatureReference]
    categorical_levels: dict[str, list[str]]
    baseline_ood_rate: float
    baseline_rmse: float
    baseline_coverage: float
    baseline_risk: float
    n_reference_rows: int
    baseline_prediction_rmse: float | None = None
    schema_version: str = REFERENCE_SCHEMA

    @classmethod
    def from_frame(
        cls,
        frame: LadderFrame,
        *,
        baseline_ood_rate: float = 0.0,
        baseline_rmse: float | None = None,
        baseline_prediction_rmse: float | None = None,
        baseline_coverage: float = 0.90,
        baseline_risk: float = 0.0,
    ) -> ReferenceStats:
        if frame.inputs.empty:
            raise DriftError("cannot build ReferenceStats from an empty frame")

        numeric: dict[str, NumericFeatureReference] = {}
        for col in LADDER_NUMERIC_INPUTS:
            vals = frame.inputs[col].astype(float).to_numpy()
            vals = vals[np.isfinite(vals)]
            if len(vals) == 0:
                raise DriftError(f"reference feature {col!r} has no finite values")
            med = float(np.median(vals))
            iqr = float(np.quantile(vals, 0.75) - np.quantile(vals, 0.25))
            if iqr <= 1e-12:
                spread = float(np.quantile(vals, 0.95) - np.quantile(vals, 0.05))
                iqr = max(spread, 1e-12)

            raw_edges = np.unique(np.quantile(vals, np.linspace(0.0, 1.0, 11)))
            if len(raw_edges) < 2:
                edges = [float(raw_edges[0]), float(raw_edges[0])]
                props = [1.0]
            else:
                edges = [float(e) for e in raw_edges]
                edges[0] = -math.inf
                edges[-1] = math.inf
                counts, _ = np.histogram(vals, bins=np.asarray(edges, dtype=float))
                props = [float(c / len(vals)) for c in counts]

            n_q = min(500, len(vals))
            quantiles = [float(q) for q in np.quantile(vals, np.linspace(0.0, 1.0, n_q))]
            numeric[col] = NumericFeatureReference(
                edges=edges,
                proportions=props,
                median=med,
                iqr=iqr,
                sample_quantiles=quantiles,
            )

        cats = {
            col: sorted(frame.inputs[col].dropna().astype(str).unique().tolist())
            for col in LADDER_CATEGORICAL_INPUTS
        }
        if baseline_rmse is None:
            rmse_col = frame.outcomes["rmse"].dropna().astype(float)
            resolved_rmse = float(rmse_col.mean()) if not rmse_col.empty else 0.0
        else:
            resolved_rmse = float(baseline_rmse)

        return cls(
            numeric=numeric,
            categorical_levels=cats,
            baseline_ood_rate=float(baseline_ood_rate),
            baseline_rmse=resolved_rmse,
            baseline_coverage=float(baseline_coverage),
            baseline_risk=float(baseline_risk),
            n_reference_rows=int(len(frame.inputs)),
            baseline_prediction_rmse=(
                None if baseline_prediction_rmse is None else float(baseline_prediction_rmse)
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "numeric": {k: asdict(v) for k, v in self.numeric.items()},
            "categorical_levels": {k: list(v) for k, v in self.categorical_levels.items()},
            "baseline_ood_rate": self.baseline_ood_rate,
            "baseline_rmse": self.baseline_rmse,
            "baseline_prediction_rmse": self.baseline_prediction_rmse,
            "baseline_coverage": self.baseline_coverage,
            "baseline_risk": self.baseline_risk,
            "n_reference_rows": self.n_reference_rows,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ReferenceStats:
        bpr = payload.get("baseline_prediction_rmse")
        return cls(
            schema_version=str(payload["schema_version"]),
            numeric={k: NumericFeatureReference(**v) for k, v in payload["numeric"].items()},
            categorical_levels={
                k: [str(item) for item in v] for k, v in payload["categorical_levels"].items()
            },
            baseline_ood_rate=float(payload["baseline_ood_rate"]),
            baseline_rmse=float(payload["baseline_rmse"]),
            baseline_prediction_rmse=None if bpr is None else float(bpr),
            baseline_coverage=float(payload["baseline_coverage"]),
            baseline_risk=float(payload["baseline_risk"]),
            n_reference_rows=int(payload["n_reference_rows"]),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> ReferenceStats:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class ForecastRecord:
    """Validated entry aligned to forecast-before-score ledger semantics."""

    job_id: str
    field: str | None
    advisor: str
    advisor_version: str
    method: str
    predicted_risk: float
    predicted_at: str
    measured_score: float | None = None
    measured_at: str | None = None


def _unit_interval(value: Any, name: str) -> float:
    val = float(value)
    if not (math.isfinite(val) and 0.0 <= val <= 1.0):
        raise LedgerValidationError(f"{name} must be finite in [0, 1], got {value!r}")
    return val


def load_forecast_ledger(path: str | Path) -> list[ForecastRecord]:
    """Read and validate JSONL forecast-before-score entries."""
    ledger_path = Path(path)
    if not ledger_path.is_file():
        raise LedgerValidationError(f"missing forecast ledger file {ledger_path}")

    records: list[ForecastRecord] = []
    for line_no, raw in enumerate(ledger_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        payload = json.loads(raw)
        try:
            pred_at = datetime.fromisoformat(str(payload["predicted_at"]).replace("Z", "+00:00"))
        except (KeyError, ValueError) as err:
            raise LedgerValidationError(f"line {line_no}: invalid predicted_at") from err
        pred_risk = _unit_interval(payload.get("predicted_risk"), "predicted_risk")

        measured_score: float | None = None
        measured_at_str: str | None = None
        if payload.get("measured_score") is not None or payload.get("measured_at") is not None:
            if payload.get("measured_score") is None or payload.get("measured_at") is None:
                raise LedgerValidationError(
                    f"line {line_no}: measured_score and measured_at must both be set"
                )
            measured_score = _unit_interval(payload["measured_score"], "measured_score")
            try:
                meas_at = datetime.fromisoformat(str(payload["measured_at"]).replace("Z", "+00:00"))
            except ValueError as err:
                raise LedgerValidationError(f"line {line_no}: invalid measured_at") from err
            if meas_at < pred_at:
                raise LedgerValidationError(
                    f"line {line_no}: measured_at precedes predicted_at"
                )
            measured_at_str = str(payload["measured_at"])

        records.append(
            ForecastRecord(
                job_id=str(payload["job_id"]),
                field=None if payload.get("field") is None else str(payload["field"]),
                advisor=str(payload["advisor"]),
                advisor_version=str(payload["advisor_version"]),
                method=str(payload["method"]),
                predicted_risk=pred_risk,
                predicted_at=str(payload["predicted_at"]),
                measured_score=measured_score,
                measured_at=measured_at_str,
            )
        )
    return records


@dataclass(frozen=True)
class FeatureDriftMetric:
    feature: str
    psi: float
    ks_statistic: float
    ks_pvalue: float
    wasserstein_iqr: float
    alert: bool
    watch: bool


@dataclass(frozen=True)
class CoverageDriftMetric:
    n_samples: int
    empirical_coverage: float
    binomial_pvalue: float
    below_floor: bool
    emergency: bool


@dataclass(frozen=True)
class LedgerDriftMetric:
    n_scored: int
    brier_score: float
    mean_risk_bias: float
    alert: bool


@dataclass(frozen=True)
class DriftReport:
    """Structured multi-signal drift report with deterministic triage recommendation."""

    evaluated_at_utc: str
    n_feature_rows: int
    n_outcome_rows: int
    n_scored_ledger_entries: int
    severity: DriftSeverity
    recommended_action: DriftAction
    triggered_rules: tuple[str, ...]
    feature_metrics: tuple[FeatureDriftMetric, ...]
    unseen_category_rates: dict[str, float]
    ood_rate: float | None
    coverage_metric: CoverageDriftMetric | None
    risk_violation_rate: float | None
    rmse_ratio: float | None
    ledger_metric: LedgerDriftMetric | None
    schema_version: str = REPORT_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        cov_metric = None if self.coverage_metric is None else asdict(self.coverage_metric)
        led_metric = None if self.ledger_metric is None else asdict(self.ledger_metric)
        return {
            "schema_version": self.schema_version,
            "evaluated_at_utc": self.evaluated_at_utc,
            "n_feature_rows": self.n_feature_rows,
            "n_outcome_rows": self.n_outcome_rows,
            "n_scored_ledger_entries": self.n_scored_ledger_entries,
            "severity": self.severity,
            "recommended_action": self.recommended_action,
            "triggered_rules": list(self.triggered_rules),
            "feature_metrics": [asdict(m) for m in self.feature_metrics],
            "unseen_category_rates": dict(self.unseen_category_rates),
            "ood_rate": self.ood_rate,
            "coverage_metric": cov_metric,
            "risk_violation_rate": self.risk_violation_rate,
            "rmse_ratio": self.rmse_ratio,
            "ledger_metric": led_metric,
        }

    def sha256(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def save(self, path: str | Path) -> str:
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return self.sha256()


def compute_psi(
    edges: Sequence[float],
    ref_props: Sequence[float],
    current_values: np.ndarray,
    *,
    eps: float = 1e-6,
) -> float:
    """Population Stability Index comparing ``current_values`` against ``ref_props``."""
    vals = np.asarray(current_values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return 0.0
    if len(ref_props) == 1 and len(edges) == 2 and edges[0] == edges[1]:
        const = edges[0]
        match_rate = float(np.mean(np.isclose(vals, const, rtol=1e-9, atol=1e-12)))
        if match_rate >= 1.0 - 1e-12:
            return 0.0
        cur = max(match_rate, eps)
        off = max(1.0 - match_rate, eps)
        return float((1.0 - cur) * math.log(1.0 / cur) + off * math.log(off / eps))

    counts, _ = np.histogram(vals, bins=np.asarray(edges, dtype=float))
    cur_props = counts / len(vals)
    psi = 0.0
    for r, c in zip(ref_props, cur_props, strict=True):
        r_safe = max(float(r), eps)
        c_safe = max(float(c), eps)
        psi += (c_safe - r_safe) * math.log(c_safe / r_safe)
    return float(psi)


class DriftMonitor:
    """Evaluates pre-execution covariate drift and post-execution calibration/ledger drift."""

    @staticmethod
    def evaluate(
        reference: ReferenceStats,
        current_features: pd.DataFrame,
        *,
        actual_rmse: np.ndarray | pd.Series | None = None,
        predicted_rmse: np.ndarray | pd.Series | None = None,
        upper_bound_90: np.ndarray | pd.Series | None = None,
        executed_mask: np.ndarray | pd.Series | None = None,
        tolerance_rmse: float | None = None,
        in_envelope: np.ndarray | pd.Series | None = None,
        applicability_model: ApplicabilityModel | None = None,
        forecast_ledger: Sequence[ForecastRecord] | None = None,
        thresholds: DriftThresholds | None = None,
    ) -> DriftReport:
        if current_features.empty:
            raise DriftError("current_features must not be empty")
        thresholds = DriftThresholds() if thresholds is None else thresholds

        feature_metrics: list[FeatureDriftMetric] = []
        covariate_alert = False
        covariate_watch = False
        rules: list[str] = []

        for col, ref in reference.numeric.items():
            if col not in current_features.columns:
                continue
            vals = current_features[col].astype(float).to_numpy()
            vals = vals[np.isfinite(vals)]
            if len(vals) == 0:
                continue
            psi = compute_psi(ref.edges, ref.proportions, vals)
            ref_sample = np.asarray(ref.sample_quantiles, dtype=float)
            ks = ks_2samp(ref_sample, vals, alternative="two-sided", method="auto")
            w_iqr = float(wasserstein_distance(ref_sample, vals) / ref.iqr)
            is_alert = (
                psi >= thresholds.psi_alert
                or (w_iqr >= thresholds.wasserstein_iqr_alert and ks.pvalue < thresholds.ks_alpha)
            )
            is_watch = not is_alert and psi >= thresholds.psi_watch
            if is_alert:
                covariate_alert = True
                rules.append(f"covariate-alert:{col}(psi={psi:.3f},w_iqr={w_iqr:.3f})")
            elif is_watch:
                covariate_watch = True
                rules.append(f"covariate-watch:{col}(psi={psi:.3f})")
            feature_metrics.append(
                FeatureDriftMetric(
                    feature=col,
                    psi=psi,
                    ks_statistic=float(ks.statistic),
                    ks_pvalue=float(ks.pvalue),
                    wasserstein_iqr=w_iqr,
                    alert=is_alert,
                    watch=is_watch,
                )
            )

        unseen_rates: dict[str, float] = {}
        unseen_alert = False
        for col, known in reference.categorical_levels.items():
            if col not in current_features.columns:
                continue
            values = current_features[col].astype(str)
            rate = float((~values.isin(known)).mean())
            unseen_rates[col] = rate
            if rate >= thresholds.unseen_category_rate_alert:
                unseen_alert = True
                rules.append(f"unseen-category:{col}(rate={rate:.3f})")

        ood_rate: float | None = None
        ood_alert = False
        if in_envelope is not None:
            env = np.asarray(in_envelope, dtype=bool)
            ood_rate = float(np.mean(~env))
        elif applicability_model is not None:
            scored = applicability_model.score(current_features)
            ood_rate = float(np.mean(scored["applicability"] == "low"))

        if ood_rate is not None and len(current_features) >= thresholds.min_samples:
            if (
                ood_rate >= thresholds.ood_rate_alert
                or (ood_rate - reference.baseline_ood_rate) >= thresholds.ood_delta_alert
            ):
                ood_alert = True
                rules.append(f"ood-rate-surge(rate={ood_rate:.3f})")

        coverage_metric: CoverageDriftMetric | None = None
        risk_violation_rate: float | None = None
        rmse_ratio: float | None = None
        concept_alert = False
        recal_only_alert = False
        emergency = False
        n_outcomes = 0

        if actual_rmse is not None:
            actual = np.asarray(actual_rmse, dtype=float)
            n_outcomes = len(actual)
            if n_outcomes > 0 and reference.baseline_rmse > 1e-12:
                rmse_ratio = float(np.mean(actual) / reference.baseline_rmse)
                if rmse_ratio >= 1.0 + thresholds.rmse_degradation_rel_alert:
                    concept_alert = True
                    rules.append(f"rmse-degradation(ratio={rmse_ratio:.3f})")
            if predicted_rmse is not None and len(predicted_rmse) == n_outcomes > 0:
                pred = np.asarray(predicted_rmse, dtype=float)
                mean_pred = max(float(np.mean(pred)), 1e-12)
                actual_over_pred = float(np.mean(actual)) / mean_pred
                if actual_over_pred >= 1.0 + thresholds.rmse_degradation_rel_alert:
                    concept_alert = True
                    rules.append("predicted-vs-actual-rmse-ratio-alert")
                if (
                    reference.baseline_prediction_rmse is not None
                    and reference.baseline_prediction_rmse > 1e-6
                ):
                    res_rmse = float(np.sqrt(np.mean((actual - pred) ** 2)))
                    if (
                        res_rmse / reference.baseline_prediction_rmse
                        >= 1.0 + thresholds.rmse_degradation_rel_alert
                    ):
                        concept_alert = True
                        rules.append("residual-rmse-degradation")

            if upper_bound_90 is not None and len(upper_bound_90) == n_outcomes > 0:
                bounds = np.asarray(upper_bound_90, dtype=float)
                covered = actual <= bounds
                k_cov = int(np.sum(covered))
                emp_cov = float(k_cov / n_outcomes)
                pval = float(
                    binomtest(
                        k_cov, n_outcomes, thresholds.coverage_target, alternative="less"
                    ).pvalue
                )
                is_emerg = (
                    n_outcomes >= thresholds.min_samples
                    and emp_cov < thresholds.coverage_emergency
                )
                below_floor = n_outcomes >= thresholds.min_samples and (
                    emp_cov < thresholds.coverage_floor
                    or (
                        emp_cov < thresholds.coverage_watch
                        and pval < thresholds.coverage_pvalue_alpha
                    )
                )
                if is_emerg:
                    emergency = True
                    rules.append(f"coverage-collapse(cov={emp_cov:.3f})")
                elif below_floor:
                    recal_only_alert = True
                    rules.append(f"coverage-drop(cov={emp_cov:.3f},p={pval:.4f})")
                coverage_metric = CoverageDriftMetric(
                    n_samples=n_outcomes,
                    empirical_coverage=emp_cov,
                    binomial_pvalue=pval,
                    below_floor=below_floor,
                    emergency=is_emerg,
                )

            if tolerance_rmse is not None and n_outcomes >= thresholds.min_samples:
                exec_arr = (
                    np.ones(n_outcomes, dtype=bool)
                    if executed_mask is None
                    else np.asarray(executed_mask, dtype=bool)
                )
                joint_viol = exec_arr & (actual > tolerance_rmse)
                risk_violation_rate = float(np.mean(joint_viol))
                if risk_violation_rate >= thresholds.risk_emergency:
                    emergency = True
                    rules.append(f"risk-emergency(risk={risk_violation_rate:.3f})")
                elif risk_violation_rate >= thresholds.risk_ceiling:
                    concept_alert = True
                    rules.append(f"risk-ceiling-breach(risk={risk_violation_rate:.3f})")

        ledger_metric: LedgerDriftMetric | None = None
        n_scored = 0
        if forecast_ledger is not None:
            scored = [r for r in forecast_ledger if r.measured_score is not None]
            n_scored = len(scored)
            if n_scored >= thresholds.min_samples:
                preds = np.array([r.predicted_risk for r in scored], dtype=float)
                meas = np.array([float(r.measured_score) for r in scored], dtype=float)
                brier = float(np.mean((preds - meas) ** 2))
                bias = float(np.mean(meas - preds))
                ledger_alert = brier >= thresholds.brier_alert or bias >= thresholds.risk_bias_alert
                if ledger_alert:
                    concept_alert = True
                    rules.append(f"ledger-calibration-drift(brier={brier:.3f},bias={bias:.3f})")
                ledger_metric = LedgerDriftMetric(
                    n_scored=n_scored,
                    brier_score=brier,
                    mean_risk_bias=bias,
                    alert=ledger_alert,
                )

        if emergency:
            severity: DriftSeverity = "halt_and_abstain"
            action: DriftAction = "validate_first_fallback"
        elif covariate_alert or unseen_alert or ood_alert or concept_alert:
            severity = "retrain_required"
            action = "full_retrain"
        elif recal_only_alert:
            severity = "retrain_required"
            action = "recalibrate_conformal_only"
        elif covariate_watch:
            severity = "watch"
            action = "monitor"
        else:
            severity = "nominal"
            action = "none"

        return DriftReport(
            evaluated_at_utc=datetime.now(UTC).isoformat(),
            n_feature_rows=int(len(current_features)),
            n_outcome_rows=int(n_outcomes),
            n_scored_ledger_entries=int(n_scored),
            severity=severity,
            recommended_action=action,
            triggered_rules=tuple(rules),
            feature_metrics=tuple(feature_metrics),
            unseen_category_rates=unseen_rates,
            ood_rate=ood_rate,
            coverage_metric=coverage_metric,
            risk_violation_rate=risk_violation_rate,
            rmse_ratio=rmse_ratio,
            ledger_metric=ledger_metric,
        )


__all__ = [
    "CoverageDriftMetric",
    "DriftAction",
    "DriftError",
    "DriftMonitor",
    "DriftReport",
    "DriftSeverity",
    "DriftThresholds",
    "FeatureDriftMetric",
    "ForecastRecord",
    "LedgerDriftMetric",
    "LedgerValidationError",
    "NumericFeatureReference",
    "REFERENCE_SCHEMA",
    "REPORT_SCHEMA",
    "ReferenceStats",
    "compute_psi",
    "load_forecast_ledger",
]
