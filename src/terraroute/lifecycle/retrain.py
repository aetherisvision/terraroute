"""Gated champion-challenger retraining harness for TerraRoute lifecycle MLOps.

Evaluates shadow challenger models against preregistered accuracy, selective
risk, conformal miscoverage, execution rate, sample-size, and latency gates
before promoting them in :class:`~terraroute.lifecycle.store.VersionedArtifactStore`.

Core safety invariants:

- Every challenger candidate is snapshotted into the versioned store with
  SHA-256 provenance **before** gate evaluation so rejected candidates remain
  auditable.
- Promotion is fail-closed: any failed preregistered gate keeps the active
  champion untouched.
- Optional post-promotion verification hooks automatically roll back to the
  previous champion on failure or exception.
- Zero cloud-specific orchestration dependencies: trainers, evaluators, and
  canary checks are injected via lightweight protocols.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from terraroute.lifecycle.store import (
    ActivePointer,
    ConformalThresholds,
    FeatureSchema,
    SnapshotRecord,
    VersionedArtifactStore,
    WeightsFormat,
)

DecisionStatus = Literal["promoted", "rejected", "rolled_back"]


@dataclass(frozen=True)
class PromotionGates:
    """Preregistered acceptance gates a challenger must satisfy before promotion.

    Attributes:
        max_mae: Upper bound on evaluation MAE (in target error units).
        max_selective_risk: Upper bound on conditional selective risk in ``[0, 1]``.
        max_p95_latency_ms: Upper bound on 95th-percentile inference latency in ms.
        max_miscoverage: Optional upper bound on empirical conformal miscoverage.
        min_execution_rate: Minimum fraction of queries executed (anti-abstention guard).
        max_mae_regression_rel: Optional relative MAE regression limit vs champion
            (for example ``0.05`` requires ``challenger.mae <= champion.mae * 1.05``).
        min_eval_units: Minimum number of evaluation units (for example ``config_id``s).
    """

    max_mae: float
    max_selective_risk: float
    max_p95_latency_ms: float
    max_miscoverage: float | None = None
    min_execution_rate: float = 0.0
    max_mae_regression_rel: float | None = None
    min_eval_units: int = 1

    def __post_init__(self) -> None:
        if not (math.isfinite(self.max_mae) and self.max_mae >= 0.0):
            raise ValueError(f"max_mae must be finite and >= 0, got {self.max_mae}")
        if not (math.isfinite(self.max_selective_risk) and 0.0 <= self.max_selective_risk <= 1.0):
            raise ValueError(
                f"max_selective_risk must be in [0, 1], got {self.max_selective_risk}"
            )
        if not (math.isfinite(self.max_p95_latency_ms) and self.max_p95_latency_ms > 0.0):
            raise ValueError(
                f"max_p95_latency_ms must be finite and > 0, got {self.max_p95_latency_ms}"
            )
        if self.max_miscoverage is not None and not (
            math.isfinite(self.max_miscoverage) and 0.0 <= self.max_miscoverage <= 1.0
        ):
            raise ValueError(f"max_miscoverage must be in [0, 1], got {self.max_miscoverage}")
        if not (math.isfinite(self.min_execution_rate) and 0.0 <= self.min_execution_rate <= 1.0):
            raise ValueError(
                f"min_execution_rate must be in [0, 1], got {self.min_execution_rate}"
            )
        if self.max_mae_regression_rel is not None and not (
            math.isfinite(self.max_mae_regression_rel) and self.max_mae_regression_rel >= 0.0
        ):
            raise ValueError(
                f"max_mae_regression_rel must be finite and >= 0, got {self.max_mae_regression_rel}"
            )
        if self.min_eval_units < 1:
            raise ValueError(f"min_eval_units must be >= 1, got {self.min_eval_units}")


@dataclass(frozen=True)
class CandidateMetrics:
    """Measured shadow evaluation metrics for a champion or challenger candidate.

    Attributes:
        mae: Mean absolute error on the evaluation set.
        selective_risk: Conditional selective risk ``P(violate | execute)`` in ``[0, 1]``.
        p95_latency_ms: 95th-percentile inference latency in milliseconds.
        miscoverage: Optional empirical conformal miscoverage rate in ``[0, 1]``.
        execution_rate: Share of evaluation units executed (not abstained) in ``[0, 1]``.
        eval_units: Number of evaluation units (for example ``config_id`` count).
        eval_unit_name: Name of the evaluation unit (default ``"config_id"``).
        extra: Optional auxiliary scalar metrics recorded for audit trails.
    """

    mae: float
    selective_risk: float
    p95_latency_ms: float
    miscoverage: float | None = None
    execution_rate: float = 1.0
    eval_units: int = 1
    eval_unit_name: str = "config_id"
    extra: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not (math.isfinite(self.mae) and self.mae >= 0.0):
            raise ValueError(f"mae must be finite and >= 0, got {self.mae}")
        if not (math.isfinite(self.selective_risk) and 0.0 <= self.selective_risk <= 1.0):
            raise ValueError(f"selective_risk must be in [0, 1], got {self.selective_risk}")
        if not (math.isfinite(self.p95_latency_ms) and self.p95_latency_ms >= 0.0):
            raise ValueError(
                f"p95_latency_ms must be finite and >= 0, got {self.p95_latency_ms}"
            )
        if self.miscoverage is not None and not (
            math.isfinite(self.miscoverage) and 0.0 <= self.miscoverage <= 1.0
        ):
            raise ValueError(f"miscoverage must be in [0, 1], got {self.miscoverage}")
        if not (math.isfinite(self.execution_rate) and 0.0 <= self.execution_rate <= 1.0):
            raise ValueError(f"execution_rate must be in [0, 1], got {self.execution_rate}")
        if self.eval_units < 1:
            raise ValueError(f"eval_units must be >= 1, got {self.eval_units}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize candidate metrics into a JSON-compatible dict."""
        return {
            "mae": self.mae,
            "selective_risk": self.selective_risk,
            "p95_latency_ms": self.p95_latency_ms,
            "miscoverage": self.miscoverage,
            "execution_rate": self.execution_rate,
            "eval_units": self.eval_units,
            "eval_unit_name": self.eval_unit_name,
            "extra": dict(self.extra),
        }


@dataclass(frozen=True)
class GateCheckResult:
    """Outcome of a single preregistered promotion gate check."""

    gate: str
    passed: bool
    observed: float
    threshold: float
    comparison: Literal["<=", ">="]
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize gate check outcome to a JSON-compatible dict."""
        return {
            "gate": self.gate,
            "passed": self.passed,
            "observed": self.observed,
            "threshold": self.threshold,
            "comparison": self.comparison,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class CandidateArtifactBundle:
    """Artifacts produced by a challenger training run ready to snapshot."""

    dataset_manifest: Mapping[str, Any]
    feature_schema: FeatureSchema
    conformal_thresholds: ConformalThresholds
    weights: Mapping[str, Any] | bytes
    weights_format: WeightsFormat = "json"
    model_family: str = "terraroute"
    tags: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class PromotionDecision:
    """Immutable audit record of a champion-challenger promotion evaluation."""

    status: DecisionStatus
    champion_version_id: str | None
    challenger_version_id: str
    active_version_id: str | None
    gate_results: tuple[GateCheckResult, ...]
    failed_gates: tuple[str, ...]
    challenger_metrics: CandidateMetrics
    champion_metrics: CandidateMetrics | None
    challenger_manifest_sha256: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full promotion decision to a JSON-compatible dict."""
        return {
            "status": self.status,
            "champion_version_id": self.champion_version_id,
            "challenger_version_id": self.challenger_version_id,
            "active_version_id": self.active_version_id,
            "gate_results": [g.to_dict() for g in self.gate_results],
            "failed_gates": list(self.failed_gates),
            "challenger_metrics": self.challenger_metrics.to_dict(),
            "champion_metrics": (
                None if self.champion_metrics is None else self.champion_metrics.to_dict()
            ),
            "challenger_manifest_sha256": self.challenger_manifest_sha256,
            "reason": self.reason,
        }


class CandidateTrainer(Protocol):
    """Protocol for a pluggable retraining callable producing a shadow bundle."""

    def __call__(self, champion_record: SnapshotRecord | None) -> CandidateArtifactBundle:
        """Train and return a :class:`CandidateArtifactBundle`."""


class CandidateEvaluator(Protocol):
    """Protocol for a pluggable shadow evaluator measuring candidate metrics."""

    def __call__(self, record: SnapshotRecord) -> CandidateMetrics:
        """Evaluate ``record`` and return :class:`CandidateMetrics`."""


class PostPromotionCheck(Protocol):
    """Protocol for an optional post-promotion verification hook."""

    def __call__(self, record: SnapshotRecord) -> bool:
        """Return True when the promoted snapshot passes post-activation verification."""


def evaluate_promotion_gates(
    challenger: CandidateMetrics,
    gates: PromotionGates,
    *,
    champion: CandidateMetrics | None = None,
) -> tuple[GateCheckResult, ...]:
    """Evaluate all preregistered gates against ``challenger`` metrics.

    Args:
        challenger: Measured metrics for the shadow challenger.
        gates: Preregistered :class:`PromotionGates` specification.
        champion: Optional current champion metrics for non-regression checks.

    Returns:
        Ordered tuple of :class:`GateCheckResult` items.
    """
    results: list[GateCheckResult] = [
        GateCheckResult(
            gate="min_eval_units",
            passed=challenger.eval_units >= gates.min_eval_units,
            observed=float(challenger.eval_units),
            threshold=float(gates.min_eval_units),
            comparison=">=",
            detail=(
                f"eval_units={challenger.eval_units} ({challenger.eval_unit_name}) "
                f"vs min={gates.min_eval_units}"
            ),
        ),
        GateCheckResult(
            gate="max_mae",
            passed=challenger.mae <= gates.max_mae,
            observed=challenger.mae,
            threshold=gates.max_mae,
            comparison="<=",
            detail=f"mae={challenger.mae:.6f} vs max={gates.max_mae:.6f}",
        ),
        GateCheckResult(
            gate="selective_risk",
            passed=challenger.selective_risk <= gates.max_selective_risk,
            observed=challenger.selective_risk,
            threshold=gates.max_selective_risk,
            comparison="<=",
            detail=(
                f"selective_risk={challenger.selective_risk:.6f} "
                f"vs max={gates.max_selective_risk:.6f}"
            ),
        ),
        GateCheckResult(
            gate="execution_rate",
            passed=challenger.execution_rate >= gates.min_execution_rate,
            observed=challenger.execution_rate,
            threshold=gates.min_execution_rate,
            comparison=">=",
            detail=(
                f"execution_rate={challenger.execution_rate:.6f} "
                f"vs min={gates.min_execution_rate:.6f}"
            ),
        ),
        GateCheckResult(
            gate="p95_latency_ms",
            passed=challenger.p95_latency_ms <= gates.max_p95_latency_ms,
            observed=challenger.p95_latency_ms,
            threshold=gates.max_p95_latency_ms,
            comparison="<=",
            detail=(
                f"p95_latency_ms={challenger.p95_latency_ms:.3f} "
                f"vs max={gates.max_p95_latency_ms:.3f}"
            ),
        ),
    ]

    if gates.max_miscoverage is not None:
        if challenger.miscoverage is None:
            results.append(
                GateCheckResult(
                    gate="miscoverage",
                    passed=False,
                    observed=float("nan"),
                    threshold=gates.max_miscoverage,
                    comparison="<=",
                    detail="miscoverage metric missing while max_miscoverage gate is configured",
                )
            )
        else:
            results.append(
                GateCheckResult(
                    gate="miscoverage",
                    passed=challenger.miscoverage <= gates.max_miscoverage,
                    observed=challenger.miscoverage,
                    threshold=gates.max_miscoverage,
                    comparison="<=",
                    detail=(
                        f"miscoverage={challenger.miscoverage:.6f} "
                        f"vs max={gates.max_miscoverage:.6f}"
                    ),
                )
            )

    if gates.max_mae_regression_rel is not None and champion is not None:
        limit = champion.mae * (1.0 + gates.max_mae_regression_rel)
        results.append(
            GateCheckResult(
                gate="mae_non_regression",
                passed=challenger.mae <= limit,
                observed=challenger.mae,
                threshold=limit,
                comparison="<=",
                detail=(
                    f"challenger mae={challenger.mae:.6f} vs "
                    f"champion limit={limit:.6f} "
                    f"(champion={champion.mae:.6f}, rel={gates.max_mae_regression_rel:.4f})"
                ),
            )
        )

    return tuple(results)


class RetrainingHarness:
    """Gated champion-challenger retraining and promotion orchestrator.

    Args:
        store: :class:`VersionedArtifactStore` backing immutable snapshots and active pointer.
        gates: Preregistered :class:`PromotionGates`.
        logger: Optional structured logger (defaults to ``terraroute.lifecycle.retrain``).
    """

    def __init__(
        self,
        store: VersionedArtifactStore,
        gates: PromotionGates,
        *,
        logger: logging.Logger | None = None,
    ) -> None:
        self._store = store
        self._gates = gates
        self._logger = logger or logging.getLogger("terraroute.lifecycle.retrain")

    def _decide_on_snapshot(
        self,
        *,
        champion_version_id: str | None,
        challenger_version_id: str,
        challenger_manifest_sha256: str,
        challenger_metrics: CandidateMetrics,
        champion_metrics: CandidateMetrics | None,
        post_promotion_check: PostPromotionCheck | None,
        actor: str,
    ) -> PromotionDecision:
        """Evaluate gates on an already-snapshotted challenger and promote/reject/rollback."""
        gate_results = evaluate_promotion_gates(
            challenger_metrics,
            self._gates,
            champion=champion_metrics,
        )
        failed = tuple(result.gate for result in gate_results if not result.passed)

        if failed:
            reason = f"challenger failed gate(s): {', '.join(failed)}"
            self._logger.warning(
                "Rejected challenger %s: %s",
                challenger_version_id,
                reason,
                extra={
                    "event": "lifecycle.retrain.rejected",
                    "champion_version_id": champion_version_id,
                    "challenger_version_id": challenger_version_id,
                    "failed_gates": list(failed),
                    "manifest_sha256": challenger_manifest_sha256,
                    "actor": actor,
                },
            )
            return PromotionDecision(
                status="rejected",
                champion_version_id=champion_version_id,
                challenger_version_id=challenger_version_id,
                active_version_id=self._store.get_active_version(),
                gate_results=gate_results,
                failed_gates=failed,
                challenger_metrics=challenger_metrics,
                champion_metrics=champion_metrics,
                challenger_manifest_sha256=challenger_manifest_sha256,
                reason=reason,
            )

        self._store.set_active_version(
            challenger_version_id,
            reason="gates_passed_promotion",
            actor=actor,
        )

        if post_promotion_check is not None:
            passed_post = False
            post_error: str | None = None
            try:
                promoted_record = self._store.load_snapshot(challenger_version_id, verify=True)
                passed_post = bool(post_promotion_check(promoted_record))
            except Exception as exc:  # pragma: no cover - defensive rollback path
                post_error = str(exc)
                passed_post = False

            if not passed_post:
                rollback_reason = (
                    f"post_promotion_check failed ({post_error})"
                    if post_error
                    else "post_promotion_check returned False"
                )
                if champion_version_id is not None:
                    self._store.rollback(
                        target_version_id=champion_version_id,
                        reason=rollback_reason,
                        actor=actor,
                    )
                self._logger.error(
                    "Rolled back challenger %s to %s: %s",
                    challenger_version_id,
                    champion_version_id,
                    rollback_reason,
                    extra={
                        "event": "lifecycle.retrain.rolled_back",
                        "champion_version_id": champion_version_id,
                        "challenger_version_id": challenger_version_id,
                        "reason": rollback_reason,
                        "actor": actor,
                    },
                )
                return PromotionDecision(
                    status="rolled_back",
                    champion_version_id=champion_version_id,
                    challenger_version_id=challenger_version_id,
                    active_version_id=self._store.get_active_version(),
                    gate_results=gate_results,
                    failed_gates=("post_promotion_check",),
                    challenger_metrics=challenger_metrics,
                    champion_metrics=champion_metrics,
                    challenger_manifest_sha256=challenger_manifest_sha256,
                    reason=rollback_reason,
                )

        self._logger.info(
            "Promoted challenger %s over champion %s",
            challenger_version_id,
            champion_version_id,
            extra={
                "event": "lifecycle.retrain.promoted",
                "champion_version_id": champion_version_id,
                "challenger_version_id": challenger_version_id,
                "manifest_sha256": challenger_manifest_sha256,
                "actor": actor,
            },
        )
        return PromotionDecision(
            status="promoted",
            champion_version_id=champion_version_id,
            challenger_version_id=challenger_version_id,
            active_version_id=self._store.get_active_version(),
            gate_results=gate_results,
            failed_gates=(),
            challenger_metrics=challenger_metrics,
            champion_metrics=champion_metrics,
            challenger_manifest_sha256=challenger_manifest_sha256,
            reason="all preregistered gates passed",
        )

    def evaluate_and_promote(
        self,
        *,
        challenger_bundle: CandidateArtifactBundle,
        challenger_metrics: CandidateMetrics,
        champion_metrics: CandidateMetrics | None = None,
        challenger_version_id: str | None = None,
        post_promotion_check: PostPromotionCheck | None = None,
        actor: str = "retraining_harness",
    ) -> PromotionDecision:
        """Snapshot a shadow challenger, evaluate preregistered gates, and promote or reject.

        Args:
            challenger_bundle: Artifacts for the shadow candidate.
            challenger_metrics: Measured evaluation metrics for the challenger.
            champion_metrics: Optional current champion metrics for non-regression checks.
            challenger_version_id: Optional explicit snapshot version ID.
            post_promotion_check: Optional post-activation verification callback.
            actor: Actor identifier recorded in store history and structured logs.

        Returns:
            :class:`PromotionDecision` recording ``promoted``, ``rejected``, or ``rolled_back``.
        """
        champion_version_id = self._store.get_active_version()
        manifest = self._store.save_snapshot(
            version_id=challenger_version_id,
            dataset_manifest=challenger_bundle.dataset_manifest,
            feature_schema=challenger_bundle.feature_schema,
            conformal_thresholds=challenger_bundle.conformal_thresholds,
            weights=challenger_bundle.weights,
            weights_format=challenger_bundle.weights_format,
            model_family=challenger_bundle.model_family,
            parent_version_id=champion_version_id,
            tags=challenger_bundle.tags,
            set_active=False,
            actor=actor,
        )
        return self._decide_on_snapshot(
            champion_version_id=champion_version_id,
            challenger_version_id=manifest.version_id,
            challenger_manifest_sha256=manifest.manifest_sha256,
            challenger_metrics=challenger_metrics,
            champion_metrics=champion_metrics,
            post_promotion_check=post_promotion_check,
            actor=actor,
        )

    def run_cycle(
        self,
        *,
        trainer: CandidateTrainer,
        evaluator: CandidateEvaluator,
        champion_metrics: CandidateMetrics | None = None,
        challenger_version_id: str | None = None,
        post_promotion_check: PostPromotionCheck | None = None,
        actor: str = "retraining_harness",
    ) -> PromotionDecision:
        """Execute a complete train -> snapshot -> verify -> evaluate -> promote/rollback cycle.

        Args:
            trainer: Callable producing a :class:`CandidateArtifactBundle`.
            evaluator: Callable scoring the verified challenger :class:`SnapshotRecord`.
            champion_metrics: Optional champion metrics for relative non-regression gates.
            challenger_version_id: Optional explicit snapshot version ID.
            post_promotion_check: Optional post-activation verification callback.
            actor: Actor identifier recorded in store history and structured logs.

        Returns:
            :class:`PromotionDecision` summarizing the cycle outcome.
        """
        champion_version_id = self._store.get_active_version()
        champion_record = (
            self._store.load_snapshot(champion_version_id, verify=True)
            if champion_version_id is not None
            else None
        )
        bundle = trainer(champion_record)
        manifest = self._store.save_snapshot(
            version_id=challenger_version_id,
            dataset_manifest=bundle.dataset_manifest,
            feature_schema=bundle.feature_schema,
            conformal_thresholds=bundle.conformal_thresholds,
            weights=bundle.weights,
            weights_format=bundle.weights_format,
            model_family=bundle.model_family,
            parent_version_id=champion_version_id,
            tags=bundle.tags,
            set_active=False,
            actor=actor,
        )
        challenger_record = self._store.load_snapshot(manifest.version_id, verify=True)
        challenger_metrics = evaluator(challenger_record)
        return self._decide_on_snapshot(
            champion_version_id=champion_version_id,
            challenger_version_id=manifest.version_id,
            challenger_manifest_sha256=manifest.manifest_sha256,
            challenger_metrics=challenger_metrics,
            champion_metrics=champion_metrics,
            post_promotion_check=post_promotion_check,
            actor=actor,
        )

    def rollback(
        self,
        *,
        target_version_id: str | None = None,
        reason: str = "manual_rollback",
        actor: str = "retraining_harness",
    ) -> ActivePointer:
        """Roll back the active version pointer via the backing artifact store."""
        return self._store.rollback(
            target_version_id=target_version_id,
            reason=reason,
            actor=actor,
        )


__all__ = [
    "CandidateArtifactBundle",
    "CandidateEvaluator",
    "CandidateMetrics",
    "CandidateTrainer",
    "DecisionStatus",
    "GateCheckResult",
    "PostPromotionCheck",
    "PromotionDecision",
    "PromotionGates",
    "RetrainingHarness",
    "evaluate_promotion_gates",
]
