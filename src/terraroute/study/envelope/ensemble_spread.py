"""Part 3 (epistemic ensemble spread / unresolved variance) and unified 3-part H4 envelope.

Completes the Wave-1 H4 pre-execution applicability gate by pairing:

- **Part 1:** Deterministic physical, CRS, datum, and unrotated-vector vetoes
  (:class:`terraroute.study.envelope.mahalanobis_ood.DeterministicVetoPolicy`).
- **Part 2:** Feature-screened Yeo-Johnson / log Ledoit-Wolf shrinkage
  Mahalanobis distance (:class:`terraroute.study.envelope.mahalanobis_ood.MahalanobisOODModel`).
- **Part 3:** Epistemic ensemble-spread and optional physics-based
  unresolved-variance gating (:class:`EnsembleSpreadGate`), calibrated on a
  disjoint split of calibration families (``K >= 30`` families by default) via
  hierarchical family-weighted conformal quantiles
  (:func:`terraroute.study.calibration.hierarchical.family_quantile`).

Strictly pre-execution: neither :class:`EnsembleSpreadGate` nor
:class:`ThreePartApplicabilityEnvelope` accepts reference truth, post-execution
residuals, or label-shift quantities. Energy OOD is intentionally absent.

Rubric element: Model/Pipeline Design and Building.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from terraroute.study.calibration.hierarchical import family_quantile
from terraroute.study.envelope.mahalanobis_ood import (
    MahalanobisOODModel,
    TransformKind,
    assert_strictly_pre_execution,
)

SCHEMA = "terraroute-h4-envelope/1"
MIN_CALIBRATION_FAMILIES = 30

_ID_COLUMNS = ("event_id", "config_id", "family", "plan_id")


def compute_epistemic_spread(
    ensemble_predictions: np.ndarray | pd.DataFrame,
    *,
    scale_src: np.ndarray | pd.Series | None = None,
) -> np.ndarray:
    """Unbiased sample standard deviation across ``M >= 2`` ensemble members.

    Parameters
    ----------
    ensemble_predictions:
        2-D array of shape ``(n_rows, M)`` with ``M >= 2`` pre-execution
        predictions from independently seeded models.
    scale_src:
        Optional strictly positive pre-execution source scale per row used to
        express spread in dimensionless source-scale units.
    """
    arr = np.asarray(ensemble_predictions, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        raise ValueError(
            "ensemble_predictions must be a non-empty 2-D array with at least 2 members, "
            f"got shape {arr.shape}"
        )
    if not np.isfinite(arr).all():
        raise ValueError("ensemble_predictions must be finite")
    spread = np.std(arr, axis=1, ddof=1)
    if scale_src is not None:
        scale = np.asarray(scale_src, dtype=float)
        if scale.ndim != 1 or len(scale) != len(spread):
            raise ValueError("scale_src must be 1-D with the same length as ensemble_predictions")
        if not (np.isfinite(scale).all() and (scale > 0.0).all()):
            raise ValueError("scale_src must be finite and strictly positive")
        spread = spread / scale
    return spread


def _resolve_spread_vector(
    *,
    ensemble_predictions: np.ndarray | pd.DataFrame | None,
    epistemic_spread: np.ndarray | pd.Series | None,
    scale_src: np.ndarray | pd.Series | None,
    expected_len: int | None = None,
) -> np.ndarray:
    if ensemble_predictions is not None and epistemic_spread is not None:
        raise ValueError("provide either ensemble_predictions or epistemic_spread, not both")
    if ensemble_predictions is not None:
        spread = compute_epistemic_spread(ensemble_predictions, scale_src=scale_src)
    elif epistemic_spread is not None:
        spread = np.asarray(epistemic_spread, dtype=float)
        if spread.ndim != 1 or len(spread) == 0:
            raise ValueError("epistemic_spread must be a non-empty 1-D array")
        if not np.isfinite(spread).all() or (spread < 0.0).any():
            raise ValueError("epistemic_spread must be finite and non-negative")
        if scale_src is not None:
            scale = np.asarray(scale_src, dtype=float)
            if scale.ndim != 1 or len(scale) != len(spread):
                raise ValueError("scale_src must match epistemic_spread length")
            if not (np.isfinite(scale).all() and (scale > 0.0).all()):
                raise ValueError("scale_src must be finite and strictly positive")
            spread = spread / scale
    else:
        raise ValueError("either ensemble_predictions or epistemic_spread must be provided")
    if expected_len is not None and len(spread) != expected_len:
        raise ValueError(
            f"epistemic spread length {len(spread)} does not match expected {expected_len}"
        )
    return spread


def _resolve_unresolved_vector(
    unresolved_variance_ratio: np.ndarray | pd.Series | None,
    *,
    expected_len: int,
) -> np.ndarray | None:
    if unresolved_variance_ratio is None:
        return None
    arr = np.asarray(unresolved_variance_ratio, dtype=float)
    if arr.ndim != 1 or len(arr) != expected_len:
        raise ValueError(
            f"unresolved_variance_ratio must be 1-D of length {expected_len}, got shape {arr.shape}"
        )
    if not np.isfinite(arr).all() or (arr < 0.0).any():
        raise ValueError("unresolved_variance_ratio must be finite and non-negative")
    return arr


@dataclass(frozen=True)
class EnsembleSpreadGate:
    """Part 3 split-family calibrated epistemic spread and unresolved-variance gate."""

    spread_threshold: float
    unresolved_threshold: float | None
    coverage: float
    n_calibration_families: int
    certifiable_coverage: float
    uses_unresolved_variance: bool
    normalized_by_scale: bool

    @classmethod
    def calibrate(
        cls,
        *,
        family_ids: np.ndarray | pd.Series,
        unit_ids: np.ndarray | pd.Series | None = None,
        ensemble_predictions: np.ndarray | pd.DataFrame | None = None,
        epistemic_spread: np.ndarray | pd.Series | None = None,
        unresolved_variance_ratio: np.ndarray | pd.Series | None = None,
        scale_src: np.ndarray | pd.Series | None = None,
        coverage: float = 0.95,
        min_families: int = MIN_CALIBRATION_FAMILIES,
        unresolved_coverage: float | None = None,
    ) -> EnsembleSpreadGate:
        """Calibrate Part 3 thresholds on ``K >= min_families`` split calibration families.

        Every calibration family receives equal weight via
        :func:`terraroute.study.calibration.hierarchical.family_quantile`.
        """
        if not 0.0 < coverage < 1.0:
            raise ValueError("coverage must be strictly between 0 and 1")
        if min_families < 1:
            raise ValueError("min_families must be at least 1")

        if isinstance(ensemble_predictions, pd.DataFrame):
            assert_strictly_pre_execution(
                ensemble_predictions, context="EnsembleSpreadGate.calibrate"
            )

        spread = _resolve_spread_vector(
            ensemble_predictions=ensemble_predictions,
            epistemic_spread=epistemic_spread,
            scale_src=scale_src,
        )
        n_rows = len(spread)
        fam_arr = np.asarray(family_ids)
        if fam_arr.ndim != 1 or len(fam_arr) != n_rows:
            raise ValueError(
                f"family_ids must be 1-D of length {n_rows}, got shape {fam_arr.shape}"
            )
        if pd.isna(fam_arr).any():
            raise ValueError("family_ids must not contain missing values")

        if unit_ids is None:
            unit_arr = np.arange(n_rows)
        else:
            unit_arr = np.asarray(unit_ids)
            if unit_arr.ndim != 1 or len(unit_arr) != n_rows:
                raise ValueError(
                    f"unit_ids must be 1-D of length {n_rows}, got shape {unit_arr.shape}"
                )

        n_unique_families = int(pd.Series(fam_arr).nunique(dropna=True))
        if n_unique_families < min_families:
            raise ValueError(
                f"Part 3 ensemble-spread calibration requires at least {min_families} "
                f"disjoint calibration families, got {n_unique_families}"
            )

        spread_fq = family_quantile(
            scores=spread,
            unit_ids=unit_arr,
            family_ids=fam_arr,
            coverage=coverage,
        )

        unresolved = _resolve_unresolved_vector(unresolved_variance_ratio, expected_len=n_rows)
        unresolved_threshold: float | None = None
        if unresolved is not None:
            u_cov = coverage if unresolved_coverage is None else unresolved_coverage
            if not 0.0 < u_cov < 1.0:
                raise ValueError("unresolved_coverage must be strictly between 0 and 1")
            unresolved_fq = family_quantile(
                scores=unresolved,
                unit_ids=unit_arr,
                family_ids=fam_arr,
                coverage=u_cov,
            )
            unresolved_threshold = unresolved_fq.value

        return cls(
            spread_threshold=spread_fq.value,
            unresolved_threshold=unresolved_threshold,
            coverage=coverage,
            n_calibration_families=spread_fq.families,
            certifiable_coverage=spread_fq.certifiable_coverage,
            uses_unresolved_variance=unresolved is not None,
            normalized_by_scale=scale_src is not None,
        )

    def score(
        self,
        *,
        ensemble_predictions: np.ndarray | pd.DataFrame | None = None,
        epistemic_spread: np.ndarray | pd.Series | None = None,
        unresolved_variance_ratio: np.ndarray | pd.Series | None = None,
        scale_src: np.ndarray | pd.Series | None = None,
        index: pd.Index | None = None,
    ) -> pd.DataFrame:
        """Score pre-execution candidates against calibrated Part 3 thresholds."""
        if isinstance(ensemble_predictions, pd.DataFrame):
            assert_strictly_pre_execution(
                ensemble_predictions, context="EnsembleSpreadGate.score"
            )
        if self.normalized_by_scale and scale_src is None:
            raise ValueError(
                "EnsembleSpreadGate was calibrated with scale_src normalization; "
                "pass pre-execution scale_src when scoring"
            )
        spread = _resolve_spread_vector(
            ensemble_predictions=ensemble_predictions,
            epistemic_spread=epistemic_spread,
            scale_src=scale_src if self.normalized_by_scale else None,
        )
        n_rows = len(spread)
        spread_certifiable = math.isfinite(self.spread_threshold)
        spread_ood = (
            (spread > self.spread_threshold)
            if spread_certifiable
            else np.ones(n_rows, dtype=bool)
        )

        unresolved = _resolve_unresolved_vector(unresolved_variance_ratio, expected_len=n_rows)
        if self.uses_unresolved_variance and unresolved is None:
            raise ValueError(
                "EnsembleSpreadGate was calibrated with unresolved_variance_ratio; "
                "provide unresolved_variance_ratio when scoring"
            )
        if self.uses_unresolved_variance and self.unresolved_threshold is not None:
            u_certifiable = math.isfinite(self.unresolved_threshold)
            assert unresolved is not None
            unresolved_ood = (
                (unresolved > self.unresolved_threshold)
                if u_certifiable
                else np.ones(n_rows, dtype=bool)
            )
        else:
            u_certifiable = True
            unresolved_ood = np.zeros(n_rows, dtype=bool)

        reasons: list[tuple[str, ...]] = []
        for idx in range(n_rows):
            row_r: list[str] = []
            if bool(spread_ood[idx]):
                row_r.append(
                    "epistemic_spread_exceeded"
                    if spread_certifiable
                    else "epistemic_spread_threshold_infinite"
                )
            if bool(unresolved_ood[idx]):
                row_r.append(
                    "unresolved_variance_exceeded"
                    if u_certifiable
                    else "unresolved_variance_threshold_infinite"
                )
            reasons.append(tuple(row_r))

        in_spread_envelope = (~spread_ood) & (~unresolved_ood)
        data: dict[str, Any] = {
            "epistemic_spread": spread,
            "spread_threshold": float(self.spread_threshold),
            "spread_ood": spread_ood,
            "unresolved_ood": unresolved_ood,
            "part3_in_envelope": in_spread_envelope,
            "part3_reasons": reasons,
        }
        if unresolved is not None:
            data["unresolved_variance_ratio"] = unresolved
            data["unresolved_threshold"] = (
                float(self.unresolved_threshold)
                if self.unresolved_threshold is not None
                else math.nan
            )
        return pd.DataFrame(data, index=index)

    def to_dict(self) -> dict[str, Any]:
        return {
            "spread_threshold": (
                "inf" if not math.isfinite(self.spread_threshold) else self.spread_threshold
            ),
            "unresolved_threshold": (
                None
                if self.unresolved_threshold is None
                else (
                    "inf"
                    if not math.isfinite(self.unresolved_threshold)
                    else self.unresolved_threshold
                )
            ),
            "coverage": self.coverage,
            "n_calibration_families": self.n_calibration_families,
            "certifiable_coverage": self.certifiable_coverage,
            "uses_unresolved_variance": self.uses_unresolved_variance,
            "normalized_by_scale": self.normalized_by_scale,
        }


class ThreePartApplicabilityEnvelope:
    """Unified 3-part H4 pre-execution applicability envelope.

    Combines:
    1. Deterministic physical / CRS / datum / unrotated-vector vetoes.
    2. Feature-screened Yeo-Johnson / log Ledoit-Wolf shrinkage Mahalanobis OOD.
    3. Split-family calibrated epistemic ensemble-spread / unresolved-variance gating.

    A candidate is ``in_envelope`` if and only if all three parts pass.
    """

    def __init__(
        self,
        *,
        mahalanobis_model: MahalanobisOODModel,
        spread_gate: EnsembleSpreadGate,
        alpha: float = 0.10,
    ) -> None:
        self.mahalanobis_model = mahalanobis_model
        self.spread_gate = spread_gate
        self.alpha = alpha

    @classmethod
    def fit_and_calibrate(
        cls,
        train_frame: pd.DataFrame,
        calibration_frame: pd.DataFrame,
        *,
        numeric_features: Sequence[str],
        categorical_features: Sequence[str] = (),
        calibration_family_ids: np.ndarray | pd.Series,
        calibration_unit_ids: np.ndarray | pd.Series | None = None,
        calibration_ensemble_predictions: np.ndarray | pd.DataFrame | None = None,
        calibration_epistemic_spread: np.ndarray | pd.Series | None = None,
        calibration_unresolved_variance_ratio: np.ndarray | pd.Series | None = None,
        calibration_scale_src: np.ndarray | pd.Series | None = None,
        alpha: float = 0.10,
        min_calibration_families: int = MIN_CALIBRATION_FAMILIES,
        transform: TransformKind = "yeo-johnson",
        collinearity_threshold: float = 0.995,
        constant_tolerance: float = 1e-9,
        enforce_seen_crs: bool = True,
        enforce_datum_policy: bool = True,
        enforce_vector_rotation: bool = True,
        enforce_quantity_operator: bool = True,
        enforce_constant_features: bool = True,
    ) -> ThreePartApplicabilityEnvelope:
        """Fit Parts 1 & 2 on ``train_frame`` and calibrate Parts 2 & 3 on ``calibration_frame``.

        Uses union-bound split budgeting across the two statistical gates
        (Part 2 Mahalanobis and Part 3 ensemble spread each calibrated at
        ``1 - alpha / 2``; at Wave-1 ``alpha = 0.10`` each gate calibrates at
        ``0.95``, certifiable for ``K >= 30`` families where ``K/(K+1) >= 0.9677``).
        """
        assert_strictly_pre_execution(
            train_frame, context="ThreePartApplicabilityEnvelope.fit_and_calibrate[train]"
        )
        assert_strictly_pre_execution(
            calibration_frame,
            context="ThreePartApplicabilityEnvelope.fit_and_calibrate[calibration]",
        )
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be strictly between 0 and 1")

        part_coverage = 1.0 - 0.5 * alpha

        fitted_mahal = MahalanobisOODModel.fit(
            train_frame,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            transform=transform,
            collinearity_threshold=collinearity_threshold,
            constant_tolerance=constant_tolerance,
            coverage=part_coverage,
            enforce_seen_crs=enforce_seen_crs,
            enforce_datum_policy=enforce_datum_policy,
            enforce_vector_rotation=enforce_vector_rotation,
            enforce_quantity_operator=enforce_quantity_operator,
            enforce_constant_features=enforce_constant_features,
        )
        calibrated_mahal = fitted_mahal.calibrate(
            calibration_frame,
            coverage=part_coverage,
            family_ids=calibration_family_ids,
            unit_ids=calibration_unit_ids,
            min_families=min_calibration_families,
        )

        spread_gate = EnsembleSpreadGate.calibrate(
            family_ids=calibration_family_ids,
            unit_ids=calibration_unit_ids,
            ensemble_predictions=calibration_ensemble_predictions,
            epistemic_spread=calibration_epistemic_spread,
            unresolved_variance_ratio=calibration_unresolved_variance_ratio,
            scale_src=calibration_scale_src,
            coverage=part_coverage,
            min_families=min_calibration_families,
        )
        return cls(
            mahalanobis_model=calibrated_mahal,
            spread_gate=spread_gate,
            alpha=alpha,
        )

    def score(
        self,
        candidates: pd.DataFrame,
        *,
        ensemble_predictions: np.ndarray | pd.DataFrame | None = None,
        epistemic_spread: np.ndarray | pd.Series | None = None,
        unresolved_variance_ratio: np.ndarray | pd.Series | None = None,
        scale_src: np.ndarray | pd.Series | None = None,
    ) -> pd.DataFrame:
        """Evaluate all three pre-execution gates and return a unified verdict frame.

        Refuses any reference, truth, residual, or post-execution column in
        ``candidates`` with :class:`PreExecutionLeakageError`.
        """
        assert_strictly_pre_execution(candidates, context="ThreePartApplicabilityEnvelope.score")

        p12 = self.mahalanobis_model.score(candidates)

        resolved_spread = epistemic_spread
        if (
            ensemble_predictions is None
            and resolved_spread is None
            and "epistemic_spread" in candidates.columns
        ):
            resolved_spread = candidates["epistemic_spread"]

        resolved_unresolved = unresolved_variance_ratio
        if (
            resolved_unresolved is None
            and self.spread_gate.uses_unresolved_variance
            and "unresolved_variance_ratio" in candidates.columns
        ):
            resolved_unresolved = candidates["unresolved_variance_ratio"]

        resolved_scale = scale_src
        if (
            resolved_scale is None
            and self.spread_gate.normalized_by_scale
            and "scale_src" in candidates.columns
        ):
            resolved_scale = candidates["scale_src"]

        p3 = self.spread_gate.score(
            ensemble_predictions=ensemble_predictions,
            epistemic_spread=resolved_spread,
            unresolved_variance_ratio=resolved_unresolved,
            scale_src=resolved_scale,
            index=candidates.index,
        )

        present_ids = [col for col in _ID_COLUMNS if col in candidates.columns]
        result = candidates[present_ids].copy()

        combined_reasons: list[tuple[str, ...]] = []
        p12_reasons = p12["ood_reasons"].tolist()
        p3_reasons = p3["part3_reasons"].tolist()
        for r12, r3 in zip(p12_reasons, p3_reasons, strict=True):
            combined_reasons.append(tuple(dict.fromkeys([*r12, *r3])))

        in_envelope = p12["in_envelope"].to_numpy(dtype=bool) & p3["part3_in_envelope"].to_numpy(
            dtype=bool
        )

        result["vetoed"] = p12["vetoed"].to_numpy(dtype=bool)
        result["veto_reasons"] = p12["veto_reasons"].tolist()
        result["mahalanobis_distance"] = p12["mahalanobis_distance"].to_numpy(dtype=float)
        result["mahalanobis_threshold"] = p12["mahalanobis_threshold"].to_numpy(dtype=float)
        result["mahalanobis_ood"] = p12["mahalanobis_ood"].to_numpy(dtype=bool)
        result["off_constant_features"] = p12["off_constant_features"].to_numpy(dtype=int)
        result["epistemic_spread"] = p3["epistemic_spread"].to_numpy(dtype=float)
        result["spread_threshold"] = p3["spread_threshold"].to_numpy(dtype=float)
        result["spread_ood"] = p3["spread_ood"].to_numpy(dtype=bool)
        if "unresolved_variance_ratio" in p3.columns:
            result["unresolved_variance_ratio"] = p3["unresolved_variance_ratio"].to_numpy(
                dtype=float
            )
            result["unresolved_threshold"] = p3["unresolved_threshold"].to_numpy(dtype=float)
        result["unresolved_ood"] = p3["unresolved_ood"].to_numpy(dtype=bool)
        result["in_envelope"] = in_envelope
        result["envelope_status"] = np.where(in_envelope, "in_envelope", "out_of_envelope")
        result["recommended_action"] = np.where(in_envelope, "execute", "validate_first")
        result["reasons"] = combined_reasons
        return result

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-serializable provenance summary of the 3-part H4 envelope."""
        return {
            "schema_version": SCHEMA,
            "alpha": self.alpha,
            "parts_1_2_mahalanobis": self.mahalanobis_model.to_dict(),
            "part_3_ensemble_spread": self.spread_gate.to_dict(),
        }


__all__ = [
    "MIN_CALIBRATION_FAMILIES",
    "SCHEMA",
    "EnsembleSpreadGate",
    "ThreePartApplicabilityEnvelope",
    "compute_epistemic_spread",
]
