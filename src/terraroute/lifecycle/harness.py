"""Automated training, recalibration, promotion gating, and drift-retraining harness.

Connects :class:`DatasetStore`, :class:`DriftMonitor`, and :class:`ModelRegistry`
into a single reproducible workflow supporting live dataset updates during
training, cheap conformal-only recalibration vs. full retraining, fail-closed
Champion-vs-Challenger promotion gates, and rollback safety.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from terraroute.applicability import ApplicabilityModel
from terraroute.lifecycle.drift import (
    DriftMonitor,
    DriftReport,
    DriftThresholds,
    ForecastRecord,
    ReferenceStats,
)
from terraroute.lifecycle.registry import (
    CalibrationArtifact,
    ModelRegistry,
    RegistryError,
    VersionLineage,
)
from terraroute.lifecycle.store import DatasetStore, SnapshotManifest
from terraroute.study.baselines.additive import AdditiveModel
from terraroute.study.baselines.gradient_boosting import BoostedModel
from terraroute.study.baselines.physics_rule import complete_configs, score_choice
from terraroute.study.calibration import risk_control
from terraroute.study.calibration.cqr import CqrUpperBound
from terraroute.study.calibration.upper_quantile import UpperQuantile
from terraroute.study.features.frame import (
    LADDER_CATEGORICAL_INPUTS,
    LADDER_NUMERIC_INPUTS,
    LadderFrame,
)
from terraroute.study.holdout import HoldoutGuard

TrainMode = Literal["full_retrain", "recalibrate_conformal_only"]
PromoteMode = Literal["champion", "shadow", "none"]


class HarnessError(RuntimeError):
    """Raised when training harness preconditions or gates fail cleanly."""


@dataclass(frozen=True)
class TrainingConfig:
    """Reproducible training / recalibration job specification."""

    dataset_id: str
    estate: str = "default"
    rungs: tuple[int, ...] = (3,)
    seeds: tuple[int, ...] = (0,)
    alpha: float = 0.10
    risk_alpha: float = 0.10
    tolerance_rmse: float | None = None
    mode: TrainMode = "full_retrain"
    promote_mode: PromoteMode = "champion"
    snapshot_id: str | None = None
    require_pairs: bool = False
    version_id: str | None = None


@dataclass(frozen=True)
class PromotionPolicy:
    """Fail-closed Champion-vs-Challenger gate thresholds."""

    min_coverage_floor: float = 0.85
    max_risk_ceiling: float = 0.15
    min_execution_rate: float = 0.05
    max_rmse_degradation_rel: float = 0.0
    min_rmse_improvement_on_drift: float = 0.0


@dataclass(frozen=True)
class PromotionDecision:
    passed: bool
    action: str
    challenger_metrics: dict[str, float]
    champion_metrics: dict[str, float] | None
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class TrainingRunResult:
    version_id: str
    snapshot_id: str
    mode: TrainMode
    promotion: PromotionDecision
    lineage: VersionLineage


@dataclass(frozen=True)
class DriftRetrainCycleResult:
    drift_report: DriftReport
    retrained: bool
    run_result: TrainingRunResult | None
    fallback_validate_first: bool


def _fit_point_models(
    config: TrainingConfig, train: LadderFrame, fields: dict[str, Path]
) -> dict[tuple[int, int], Any]:
    models: dict[tuple[int, int], Any] = {}
    for rung in config.rungs:
        for seed in config.seeds:
            if rung == 2:
                models[(rung, seed)] = AdditiveModel.fit(train, outcome="rmse")
            elif rung == 3:
                models[(rung, seed)] = BoostedModel.fit(train, outcome="rmse", random_state=seed)
            elif rung == 4:
                from terraroute.study.baselines.cnn import CnnModel

                models[(rung, seed)] = CnnModel.fit(train, fields, seed=seed)
            else:
                raise HarnessError(f"unsupported rung {rung}")
    return models


def _default_version_id(estate: str, mode: TrainMode) -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    suffix = uuid.uuid4().hex[:6]
    tag = "recal" if mode == "recalibrate_conformal_only" else "train"
    return f"{estate}-{tag}-{stamp}-{suffix}"


def _evaluate_bundle(
    primary_model: Any,
    upper_quantile: UpperQuantile,
    calibration: CalibrationArtifact,
    applicability: ApplicabilityModel,
    frame: LadderFrame,
) -> dict[str, float]:
    actual = frame.outcomes["rmse"].astype(float).to_numpy()
    preds = primary_model.predict(frame).astype(float).to_numpy()
    pred_rmse = float(np.sqrt(np.mean((actual - preds) ** 2)))

    quantiles = upper_quantile.predict(frame)
    cqr = CqrUpperBound(calibration.cqr_correction, calibration.epsilon)
    bounds = cqr.bound(quantiles).astype(float)
    coverage = float(np.mean(actual <= bounds))

    tol_log = math.log(calibration.tolerance_rmse + calibration.epsilon)
    headroom = tol_log - quantiles.to_numpy(float)
    supported = headroom > calibration.crc_margin
    execution_rate = float(np.mean(supported))
    joint_risk = float(np.mean(supported & (actual > calibration.tolerance_rmse)))

    app_scores = applicability.score(frame.inputs)
    ood_rate = float(np.mean(app_scores["applicability"] == "low"))

    mean_regret = math.nan
    try:
        comp = complete_configs(frame)
        if not comp.keys.empty:
            reg = score_choice(comp, primary_model.route(comp), outcome="rmse")
            mean_regret = float(reg["mean_regret"])
    except ValueError:
        pass

    return {
        "prediction_rmse": pred_rmse,
        "empirical_coverage": coverage,
        "joint_risk": joint_risk,
        "execution_rate": execution_rate,
        "ood_rate": ood_rate,
        "mean_regret": mean_regret,
    }


def _calibrate_on_split(
    config: TrainingConfig,
    upper_quantile: UpperQuantile,
    validation: LadderFrame,
    calibration_frame: LadderFrame,
) -> CalibrationArtifact:
    val_q = upper_quantile.predict(validation)
    cal_q = upper_quantile.predict(calibration_frame)
    cal_err = calibration_frame.outcomes["rmse"].astype(float)

    cqr = CqrUpperBound.calibrate(
        errors=cal_err,
        quantiles=cal_q,
        unit_ids=calibration_frame.keys["config_id"],
        coverage=1.0 - config.alpha,
        epsilon=upper_quantile.epsilon,
    )

    if config.tolerance_rmse is not None:
        tol = float(config.tolerance_rmse)
    else:
        val_bounds = np.exp(val_q.to_numpy(dtype=float)) - upper_quantile.epsilon
        tol = max(1e-6, float(np.quantile(val_bounds, 0.90)))

    cal_q_df = pd.DataFrame({"rmse": cal_q}, index=cal_q.index)
    cal_err_df = pd.DataFrame({"rmse": cal_err}, index=cal_err.index)
    tolerances = {"rmse": tol}
    epsilons = {"rmse": upper_quantile.epsilon}
    headroom_vals = pd.Series(
        risk_control.headroom(quantiles=cal_q_df, tolerances=tolerances, epsilons=epsilons),
        index=cal_q.index,
    )
    breaks = pd.Series(
        risk_control.breaks_tolerance(errors=cal_err_df, tolerances=tolerances),
        index=cal_q.index,
    )
    cost = pd.Series(np.arange(len(cal_q), dtype=float), index=cal_q.index)
    margin_grid = np.linspace(-3.0, 3.0, 121)
    margin = risk_control.select_margin(
        headroom=headroom_vals,
        breaks=breaks,
        cost=cost,
        event_ids=calibration_frame.keys["config_id"],
        margins=margin_grid,
        alpha=config.risk_alpha,
    )

    return CalibrationArtifact(
        outcome="rmse",
        alpha=config.alpha,
        epsilon=upper_quantile.epsilon,
        cqr_correction=float(cqr.correction),
        risk_alpha=config.risk_alpha,
        tolerance_rmse=tol,
        crc_margin=float(margin.value),
        crc_corrected_risk=float(margin.corrected_risk),
        calibration_events=int(margin.events),
    )


def _check_promotion_gate(
    challenger: dict[str, float],
    champion: dict[str, float] | None,
    *,
    policy: PromotionPolicy,
    drift_report: DriftReport | None,
) -> PromotionDecision:
    reasons: list[str] = []
    if challenger["empirical_coverage"] < policy.min_coverage_floor:
        reasons.append(
            f"coverage {challenger['empirical_coverage']:.3f} "
            f"< floor {policy.min_coverage_floor:.3f}"
        )
    if challenger["joint_risk"] > policy.max_risk_ceiling:
        reasons.append(
            f"joint_risk {challenger['joint_risk']:.3f} > ceiling {policy.max_risk_ceiling:.3f}"
        )
    if challenger["execution_rate"] < policy.min_execution_rate:
        reasons.append(
            f"execution_rate {challenger['execution_rate']:.3f} "
            f"< floor {policy.min_execution_rate:.3f}"
        )
    if champion is not None:
        limit = champion["prediction_rmse"] * (1.0 + policy.max_rmse_degradation_rel)
        if challenger["prediction_rmse"] > limit:
            reasons.append(
                f"challenger RMSE {challenger['prediction_rmse']:.5f} exceeds limit {limit:.5f}"
            )
        if (
            drift_report is not None
            and drift_report.recommended_action == "full_retrain"
            and policy.min_rmse_improvement_on_drift > 0.0
        ):
            gain = champion["prediction_rmse"] - challenger["prediction_rmse"]
            if gain < policy.min_rmse_improvement_on_drift:
                reasons.append(
                    f"drift retrain RMSE gain {gain:.5f} "
                    f"< min {policy.min_rmse_improvement_on_drift:.5f}"
                )

    passed = len(reasons) == 0
    if passed and not reasons:
        reasons = ["all promotion gates passed"]
    return PromotionDecision(
        passed=passed,
        action="promote" if passed else "reject",
        challenger_metrics=challenger,
        champion_metrics=champion,
        reasons=tuple(reasons),
    )


class TrainingHarness:
    """Reproducible training and continuous drift-retraining orchestrator."""

    def __init__(self, store: DatasetStore, registry: ModelRegistry) -> None:
        self.store = store
        self.registry = registry

    def _ingest_updates(
        self,
        config: TrainingConfig,
        *,
        new_exports: Sequence[str | Path],
        new_frames: Sequence[tuple[str, pd.DataFrame]],
        holdout_guard: HoldoutGuard | None,
    ) -> SnapshotManifest | None:
        last_snap: SnapshotManifest | None = None
        for export_dir in new_exports:
            last_snap = self.store.ingest_export(
                config.dataset_id,
                export_dir,
                holdout_guard=holdout_guard,
                require_pairs=config.require_pairs,
            )
        for label, df in new_frames:
            last_snap = self.store.append_dataframe(
                config.dataset_id,
                df,
                source_label=label,
                holdout_guard=holdout_guard,
            )
        return last_snap

    def run(
        self,
        config: TrainingConfig,
        *,
        new_exports: Sequence[str | Path] = (),
        new_frames: Sequence[tuple[str, pd.DataFrame]] = (),
        holdout_guard: HoldoutGuard | None = None,
        drift_report: DriftReport | None = None,
        policy: PromotionPolicy | None = None,
    ) -> TrainingRunResult:
        """Ingest any new data updates, fit/recalibrate, verify, and gate promotion."""
        policy = PromotionPolicy() if policy is None else policy
        updated_snap = self._ingest_updates(
            config, new_exports=new_exports, new_frames=new_frames, holdout_guard=holdout_guard
        )
        snap_id = config.snapshot_id or (updated_snap.snapshot_id if updated_snap else None)
        pooled, pair_paths, snapshot = self.store.load_snapshot(
            config.dataset_id, snap_id, splits=("train", "validation", "calibration")
        )

        train = pooled.rows("train")
        validation = pooled.rows("validation")
        calibration_frame = pooled.rows("calibration")
        for split_name, split_frame in (
            ("train", train),
            ("validation", validation),
            ("calibration", calibration_frame),
        ):
            if split_frame.keys.empty:
                raise HarnessError(
                    f"snapshot {snapshot.snapshot_id!r} has an empty {split_name!r} split"
                )

        champion_bundle = self.registry.load_champion(fields=pair_paths)
        parent_version = None if champion_bundle is None else champion_bundle.lineage.version_id

        if config.mode == "recalibrate_conformal_only":
            if champion_bundle is None:
                raise HarnessError(
                    "recalibrate_conformal_only requires an existing active champion"
                )
            models = champion_bundle.models
            upper_quantile = champion_bundle.upper_quantile
            applicability = champion_bundle.applicability
            rungs = champion_bundle.lineage.rungs
            seeds = champion_bundle.lineage.seeds
        elif config.mode == "full_retrain":
            models = _fit_point_models(config, train, pair_paths)
            upper_quantile = UpperQuantile.fit(
                train,
                outcome="rmse",
                alpha=config.alpha,
                random_state=config.seeds[0],
            )
            applicability = ApplicabilityModel.fit(
                train.inputs,
                numeric_features=list(LADDER_NUMERIC_INPUTS),
                categorical_features=list(LADDER_CATEGORICAL_INPUTS),
                coverage=1.0 - config.alpha,
            )
            rungs = config.rungs
            seeds = config.seeds
        else:
            raise ValueError(f"unknown training mode {config.mode!r}")

        calibration = _calibrate_on_split(config, upper_quantile, validation, calibration_frame)
        primary_key = max(models.keys())
        primary_model = models[primary_key]
        challenger_metrics = _evaluate_bundle(
            primary_model, upper_quantile, calibration, applicability, validation
        )
        ref_stats = ReferenceStats.from_frame(
            validation,
            baseline_ood_rate=challenger_metrics["ood_rate"],
            baseline_rmse=float(validation.outcomes["rmse"].astype(float).mean()),
            baseline_prediction_rmse=challenger_metrics["prediction_rmse"],
            baseline_coverage=challenger_metrics["empirical_coverage"],
            baseline_risk=challenger_metrics["joint_risk"],
        )

        version_id = config.version_id or _default_version_id(config.estate, config.mode)
        lineage = VersionLineage(
            version_id=version_id,
            dataset_id=config.dataset_id,
            dataset_snapshot_id=snapshot.snapshot_id,
            dataset_snapshot_sha256=snapshot.snapshot_sha256,
            estate=config.estate,
            rungs=rungs,
            seeds=seeds,
            mode=config.mode,
            parent_version_id=parent_version,
            drift_report_sha256=None if drift_report is None else drift_report.sha256(),
            status="candidate",
            metrics=challenger_metrics,
            promotion_reasons=(),
            created_at_utc=datetime.now(UTC).isoformat(),
        )
        registered = self.registry.register_candidate(
            version_id,
            lineage=lineage,
            models=models,
            upper_quantile=upper_quantile,
            calibration=calibration,
            applicability=applicability,
            reference_stats=ref_stats,
            validation_frame=validation,
        )
        self.registry.verify_version(version_id, validation_frame=validation, fields=pair_paths)

        champion_metrics: dict[str, float] | None = None
        if champion_bundle is not None:
            champion_metrics = _evaluate_bundle(
                champion_bundle.primary_model,
                champion_bundle.upper_quantile,
                champion_bundle.calibration,
                champion_bundle.applicability,
                validation,
            )

        decision = _check_promotion_gate(
            challenger_metrics, champion_metrics, policy=policy, drift_report=drift_report
        )

        if config.promote_mode == "none":
            final_lineage = registered
        elif not decision.passed:
            final_lineage = self.registry.reject_candidate(version_id, reasons=decision.reasons)
        elif config.promote_mode == "shadow":
            final_lineage = self.registry.promote_to_shadow(version_id, reasons=decision.reasons)
        elif config.promote_mode == "champion":
            final_lineage = self.registry.promote_to_champion(version_id, reasons=decision.reasons)
        else:
            raise ValueError(f"unknown promote_mode {config.promote_mode!r}")

        return TrainingRunResult(
            version_id=version_id,
            snapshot_id=snapshot.snapshot_id,
            mode=config.mode,
            promotion=decision,
            lineage=final_lineage,
        )

    def run_drift_retraining_cycle(
        self,
        *,
        dataset_id: str,
        current_features: pd.DataFrame,
        actual_rmse: np.ndarray | pd.Series | None = None,
        forecast_ledger: Sequence[ForecastRecord] | None = None,
        new_exports: Sequence[str | Path] = (),
        new_frames: Sequence[tuple[str, pd.DataFrame]] = (),
        holdout_guard: HoldoutGuard | None = None,
        thresholds: DriftThresholds | None = None,
        policy: PromotionPolicy | None = None,
        promote_mode: PromoteMode = "champion",
        estate: str | None = None,
    ) -> DriftRetrainCycleResult:
        """Evaluate active champion drift and trigger recalibration or full retraining."""
        thresholds = DriftThresholds() if thresholds is None else thresholds
        policy = PromotionPolicy() if policy is None else policy
        champion = self.registry.load_champion()
        if champion is None:
            raise RegistryError(
                "drift retraining cycle requires an active champion in the registry"
            )

        pred_rmse: np.ndarray | None = None
        upper_bound_90: np.ndarray | None = None
        executed_mask: np.ndarray | None = None
        if actual_rmse is not None:
            cur_frame = LadderFrame(
                keys=pd.DataFrame(
                    {
                        "config_id": [f"cur-{i}" for i in range(len(current_features))],
                        "family": [f"cur-fam-{i}" for i in range(len(current_features))],
                        "split": ["validation"] * len(current_features),
                    },
                    index=current_features.index,
                ),
                inputs=current_features,
                outcomes=pd.DataFrame(index=current_features.index),
                splits=("validation",),
            )
            pred_rmse = champion.primary_model.predict(cur_frame).to_numpy(dtype=float)
            cal_q = champion.upper_quantile.predict(cur_frame).to_numpy(dtype=float)
            upper_bound_90 = (
                np.exp(cal_q + champion.calibration.cqr_correction) - champion.calibration.epsilon
            )
            tol_log = math.log(
                champion.calibration.tolerance_rmse + champion.calibration.epsilon
            )
            headroom = tol_log - cal_q
            executed_mask = headroom > champion.calibration.crc_margin

        report = DriftMonitor.evaluate(
            champion.reference_stats,
            current_features,
            actual_rmse=actual_rmse,
            predicted_rmse=pred_rmse,
            upper_bound_90=upper_bound_90,
            executed_mask=executed_mask,
            tolerance_rmse=champion.calibration.tolerance_rmse,
            applicability_model=champion.applicability,
            forecast_ledger=forecast_ledger,
            thresholds=thresholds,
        )

        if report.recommended_action in ("none", "monitor"):
            return DriftRetrainCycleResult(
                drift_report=report,
                retrained=False,
                run_result=None,
                fallback_validate_first=False,
            )

        fallback = report.recommended_action == "validate_first_fallback"
        mode: TrainMode = (
            "recalibrate_conformal_only"
            if report.recommended_action == "recalibrate_conformal_only"
            else "full_retrain"
        )
        run_cfg = TrainingConfig(
            dataset_id=dataset_id,
            estate=estate or champion.lineage.estate,
            rungs=champion.lineage.rungs,
            seeds=champion.lineage.seeds,
            alpha=champion.calibration.alpha,
            risk_alpha=champion.calibration.risk_alpha,
            tolerance_rmse=champion.calibration.tolerance_rmse,
            mode=mode,
            promote_mode=promote_mode,
        )
        run_result = self.run(
            run_cfg,
            new_exports=new_exports,
            new_frames=new_frames,
            holdout_guard=holdout_guard,
            drift_report=report,
            policy=policy,
        )
        return DriftRetrainCycleResult(
            drift_report=report,
            retrained=True,
            run_result=run_result,
            fallback_validate_first=fallback,
        )


__all__ = [
    "DriftRetrainCycleResult",
    "HarnessError",
    "PromoteMode",
    "PromotionDecision",
    "PromotionPolicy",
    "TrainMode",
    "TrainingConfig",
    "TrainingHarness",
    "TrainingRunResult",
]
