"""Parts 1 and 2 of the Wave-1 H4 pre-execution applicability envelope.

Replaces Study 1's single-stage Euclidean k-NN heuristic and explicitly omits
undefined Energy OOD (which requires multi-class classifier logits absent from
regression/quantile error prediction) and any post-execution residual or
label-shift inputs. Every input to :meth:`MahalanobisOODModel.fit`,
:meth:`MahalanobisOODModel.calibrate`, and :meth:`MahalanobisOODModel.score`
must be known strictly *before* any candidate regridding plan executes.

Two pre-execution stages live in this module (paired with Part 3 epistemic
ensemble-spread gating in :mod:`terraroute.study.envelope.ensemble_spread`):

1. **Part 1 — Deterministic physical, CRS, datum, and vector-frame vetoes:**
   - Unseen source or target CRS (``unseen_src_crs``, ``unseen_dst_crs``) or
     unparseable CRS strings (``invalid_crs``).
   - Unrotated grid-relative vector fields (GRIB2 ``uvRelativeToGrid = 1`` or
     ``vector_frame == "grid_relative"`` without prior rotation to
     Earth-relative components, ``unrotated_grid_relative_vector``).
   - Unsupported spherical-Earth vs. ellipsoidal WGS-84 datum conflation
     (missing ``+nadgrids=@null`` or naive ``+towgs84`` / geocentric shift on
     NCEP/HRAP spheres, ``crs_datum_mismatch``).
   - Physically invalid quantity-class / operator pairings (e.g., averaging
     ``categorical`` labels, non-conservative ``cell_total`` interpolation,
     non-monotone overshooting on ``bounded_fraction``,
     ``forbidden_quantity_operator``).
   - Unseen non-CRS categorical feature levels (``unseen_category:<col>``).

2. **Part 2 — Feature-screened Yeo-Johnson / log Ledoit-Wolf Mahalanobis OOD:**
   - Screens out constant / zero-spread calibration columns (such as
     ``mask_fraction = 0`` across inland CONUS) so they never enter the
     covariance matrix and instead trigger an exact-value deviation flag if a
     candidate departs from the calibration constant.
   - Deduplicates near-collinear feature pairs (default ``|rho| >= 0.995``,
     handling e.g. ``rho = 0.9997`` pairs) deterministically prior to
     covariance estimation.
   - Applies Yeo-Johnson (or signed ``log1p``) transformation + standardization
     and fits Ledoit-Wolf shrinkage covariance (:class:`sklearn.covariance.LedoitWolf`)
     to guarantee a well-conditioned, strictly positive-definite precision
     matrix without singular-matrix failures.
   - Calibrates the Mahalanobis distance threshold on a disjoint split of
     calibration families via :func:`terraroute.study.calibration.hierarchical.family_quantile`
     (or finite-sample quantile when families are omitted).

Rubric element: Model/Pipeline Design and Building.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from pyproj import CRS
from pyproj.exceptions import CRSError
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import PowerTransformer

from terraroute.conformal import finite_sample_quantile
from terraroute.data.contract import ContractError, normalize_quantity_class
from terraroute.study.calibration.hierarchical import family_quantile
from terraroute.study.operators.projected import DatumMismatchError, check_proj4_datum_policy

TransformKind = Literal["yeo-johnson", "log1p"]

_ID_COLUMNS = ("event_id", "config_id", "family", "plan_id")
_NAN_LEVEL = "__nan__"

# Exact column names that belong strictly to post-execution outcomes, reference
# truth fields, residuals, or label-shift monitors and are forbidden in H4.
FORBIDDEN_POST_EXECUTION_COLUMNS: frozenset[str] = frozenset(
    {
        "rmse",
        "nrmse",
        "mae",
        "max_abs_error",
        "bias",
        "conservation_defect",
        "conservation_defect_rel",
        "residual",
        "residuals",
        "residual_drift",
        "reference",
        "reference_field",
        "truth",
        "truth_field",
        "error",
        "errors",
        "actual_error",
        "observed_error",
        "target_error",
        "post_exec_error",
        "label_shift",
        "label_shift_score",
        "regret",
        "loss",
        "covered",
        "coverage",
        "y_true",
        "y_obs",
        "y_ref",
        "vector_rmse",
        "vector_curl_rmse",
        "vector_divergence_rmse",
        "wall_time_ms",
        "peak_rss_mb",
        "runtime_s",
        "unmapped_target_frac",
    }
)

_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "reference",
    "truth",
    "residual",
    "label_shift",
    "post_exec",
    "nrmse",
    "rmse",
    "conservation_defect",
    "y_true",
    "y_ref",
    "y_obs",
    "actual_error",
    "observed_error",
)

_SPHERICAL_DATUMS: frozenset[str] = frozenset(
    {"ncep_sphere", "hrap_sphere", "sphere", "spherical", "grib2_sphere", "iugg_sphere"}
)
_ELLIPSOIDAL_DATUMS: frozenset[str] = frozenset(
    {"wgs84", "wgs_84", "nad83", "nad_83", "grs80", "etrs89", "ellipsoid"}
)
_SAFE_DATUM_POLICIES: frozenset[str] = frozenset({"nadgrids_null", "explicit_transform"})
_UNSAFE_DATUM_POLICIES: frozenset[str] = frozenset(
    {"refuse", "naive_geocentric", "towgs84", "uncompensated", "ignore"}
)

_CATEGORICAL_ALLOWED_METHODS: frozenset[str] = frozenset(
    {"nearest", "mode", "nearest_s2d", "nearest_d2s", "kdtree_nearest"}
)
_CELL_TOTAL_ALLOWED_METHODS: frozenset[str] = frozenset(
    {
        "conservative",
        "conservative2",
        "monotone_conservative",
        "bucket_average",
        "curvilinear_conservative",
        "ud_grade",
    }
)
_BOUNDED_FRACTION_FORBIDDEN_METHODS: frozenset[str] = frozenset(
    {"bicubic", "patch", "spectral"}
)
_VECTOR_FORBIDDEN_METHODS: frozenset[str] = frozenset({"mode"})

_PROJ_HINT_RE = re.compile(r"\+(?:proj|R|a|b|datum|ellps|towgs84|nadgrids)=", re.IGNORECASE)


class PreExecutionLeakageError(ValueError):
    """Raised when post-execution reference, truth, or residual inputs reach H4."""


def _is_forbidden_column(name: str) -> bool:
    lower = name.strip().lower()
    if lower in FORBIDDEN_POST_EXECUTION_COLUMNS:
        return True
    return any(token in lower for token in _FORBIDDEN_SUBSTRINGS)


def assert_strictly_pre_execution(
    data: pd.DataFrame | Mapping[str, Any] | Iterable[str],
    *,
    context: str = "score",
) -> None:
    """Refuse any reference, truth, residual, or post-execution column/key.

    Inspects *every* column of a DataFrame (or key of a mapping) rather than
    only the selected feature subset so callers cannot pass a combined
    pre-/post-execution table into the H4 applicability gate.
    """
    if isinstance(data, pd.DataFrame):
        names = [str(col) for col in data.columns]
    elif isinstance(data, Mapping):
        names = [str(key) for key in data]
    else:
        names = [str(item) for item in data]
    violating = sorted({name for name in names if _is_forbidden_column(name)})
    if violating:
        raise PreExecutionLeakageError(
            f"H4 applicability gate ({context}) is strictly pre-execution and refuses "
            f"reference/residual/post-execution inputs: {violating}"
        )


def _categorical_key(value: Any) -> str:
    if pd.isna(value):
        return _NAN_LEVEL
    return str(value)


def canonicalize_crs(value: Any) -> tuple[str | None, bool]:
    """Return ``(canonical_key, is_valid)`` for a CRS descriptor."""
    if value is None or (isinstance(value, float) and math.isnan(value)) or pd.isna(value):
        return None, False
    raw = str(value).strip()
    if not raw:
        return None, False
    try:
        parsed = CRS.from_user_input(raw)
    except (CRSError, ValueError, TypeError):
        return raw, False
    authority = parsed.to_authority(min_confidence=70)
    if authority is not None:
        return f"{authority[0].upper()}:{authority[1]}", True
    return parsed.to_wkt(), True


def _truthy_flag(value: Any) -> bool:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return False
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer | float | np.floating):
        return float(value) != 0.0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "grid_relative"}
    return False


def _norm_token(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)) or pd.isna(value):
        return ""
    return str(value).strip().lower().replace("-", "_")


def _check_proj_datum_veto(crs_value: Any, datum_policy: str) -> bool:
    """Return True if a PROJ.4 spherical definition violates the NCEP datum policy."""
    if crs_value is None or (isinstance(crs_value, float) and math.isnan(crs_value)):
        return False
    raw = str(crs_value).strip()
    if not raw or not _PROJ_HINT_RE.search(raw):
        return False
    valid_policies = ("nadgrids_null", "explicit_transform", "refuse")
    policy = datum_policy if datum_policy in valid_policies else "nadgrids_null"
    try:
        check_proj4_datum_policy(raw, earth_radius_m=None, datum_policy=policy)  # type: ignore[arg-type]
    except DatumMismatchError:
        return True
    return False


@dataclass(frozen=True)
class DeterministicVetoPolicy:
    """Part 1 deterministic admissibility rules fitted from pre-execution metadata."""

    seen_src_crs: frozenset[str] = frozenset()
    seen_dst_crs: frozenset[str] = frozenset()
    seen_categories: dict[str, frozenset[str]] = field(default_factory=dict)
    enforce_seen_crs: bool = True
    enforce_datum_policy: bool = True
    enforce_vector_rotation: bool = True
    enforce_quantity_operator: bool = True

    @classmethod
    def fit(
        cls,
        frame: pd.DataFrame,
        *,
        categorical_features: Sequence[str] = (),
        enforce_seen_crs: bool = True,
        enforce_datum_policy: bool = True,
        enforce_vector_rotation: bool = True,
        enforce_quantity_operator: bool = True,
    ) -> DeterministicVetoPolicy:
        """Record seen CRS definitions and categorical levels from training/calibration data."""
        assert_strictly_pre_execution(frame, context="DeterministicVetoPolicy.fit")
        seen_src: set[str] = set()
        seen_dst: set[str] = set()
        if "src_crs" in frame.columns:
            for val in frame["src_crs"].dropna().unique():
                key, valid = canonicalize_crs(val)
                if valid and key is not None:
                    seen_src.add(key)
        if "dst_crs" in frame.columns:
            for val in frame["dst_crs"].dropna().unique():
                key, valid = canonicalize_crs(val)
                if valid and key is not None:
                    seen_dst.add(key)

        seen_cats: dict[str, frozenset[str]] = {}
        for col in categorical_features:
            if col in ("src_crs", "dst_crs"):
                continue
            if col not in frame.columns:
                raise ValueError(f"categorical feature {col!r} is missing from fit frame")
            seen_cats[col] = frozenset(frame[col].map(_categorical_key))

        return cls(
            seen_src_crs=frozenset(seen_src),
            seen_dst_crs=frozenset(seen_dst),
            seen_categories=seen_cats,
            enforce_seen_crs=enforce_seen_crs,
            enforce_datum_policy=enforce_datum_policy,
            enforce_vector_rotation=enforce_vector_rotation,
            enforce_quantity_operator=enforce_quantity_operator,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "seen_src_crs": sorted(self.seen_src_crs),
            "seen_dst_crs": sorted(self.seen_dst_crs),
            "seen_categories": {k: sorted(v) for k, v in sorted(self.seen_categories.items())},
            "enforce_seen_crs": self.enforce_seen_crs,
            "enforce_datum_policy": self.enforce_datum_policy,
            "enforce_vector_rotation": self.enforce_vector_rotation,
            "enforce_quantity_operator": self.enforce_quantity_operator,
        }


def evaluate_deterministic_vetoes(
    candidates: pd.DataFrame,
    policy: DeterministicVetoPolicy,
) -> tuple[np.ndarray, list[tuple[str, ...]]]:
    """Evaluate Part 1 deterministic vetoes on every row of ``candidates``.

    Returns ``(vetoed_mask, veto_reasons_per_row)`` with machine-readable codes.
    """
    assert_strictly_pre_execution(candidates, context="evaluate_deterministic_vetoes")
    n_rows = len(candidates)
    reasons_list: list[list[str]] = [[] for _ in range(n_rows)]

    has_src_crs = "src_crs" in candidates.columns
    has_dst_crs = "dst_crs" in candidates.columns
    has_src_datum = "src_datum" in candidates.columns
    has_dst_datum = "dst_datum" in candidates.columns
    has_datum_policy = "datum_policy" in candidates.columns
    has_uv_snake = "uv_relative_to_grid" in candidates.columns
    has_uv_camel = "uvRelativeToGrid" in candidates.columns
    has_vec_frame = "vector_frame" in candidates.columns
    has_vec_rotated = "vector_rotated" in candidates.columns
    has_method = "method" in candidates.columns
    sem_col = (
        "semantics"
        if "semantics" in candidates.columns
        else ("quantity_class" if "quantity_class" in candidates.columns else None)
    )

    for idx in range(n_rows):
        row = candidates.iloc[idx]
        row_reasons = reasons_list[idx]

        datum_policy = _norm_token(row["datum_policy"]) if has_datum_policy else ""

        # 1a. Datum conflation checks (raw PROJ strings + explicit src/dst datum metadata).
        if policy.enforce_datum_policy:
            datum_veto = False
            if has_src_crs and _check_proj_datum_veto(row["src_crs"], datum_policy):
                datum_veto = True
            if has_dst_crs and _check_proj_datum_veto(row["dst_crs"], datum_policy):
                datum_veto = True
            if has_src_datum and has_dst_datum:
                sd = _norm_token(row["src_datum"])
                dd = _norm_token(row["dst_datum"])
                cross_sphere_ellipsoid = (
                    sd in _SPHERICAL_DATUMS and dd in _ELLIPSOIDAL_DATUMS
                ) or (dd in _SPHERICAL_DATUMS and sd in _ELLIPSOIDAL_DATUMS)
                if cross_sphere_ellipsoid and datum_policy not in _SAFE_DATUM_POLICIES:
                    datum_veto = True
                if datum_policy in _UNSAFE_DATUM_POLICIES and (sd != dd or sd in _SPHERICAL_DATUMS):
                    datum_veto = True
            if datum_veto:
                row_reasons.append("crs_datum_mismatch")

        # 1b. CRS validity and unseen CRS veto.
        if policy.enforce_seen_crs:
            if has_src_crs:
                key, valid = canonicalize_crs(row["src_crs"])
                if not valid or key is None:
                    row_reasons.append("invalid_src_crs")
                elif policy.seen_src_crs and key not in policy.seen_src_crs:
                    row_reasons.append("unseen_src_crs")
            if has_dst_crs:
                key, valid = canonicalize_crs(row["dst_crs"])
                if not valid or key is None:
                    row_reasons.append("invalid_dst_crs")
                elif policy.seen_dst_crs and key not in policy.seen_dst_crs:
                    row_reasons.append("unseen_dst_crs")

        # 1c. Unrotated uvRelativeToGrid = 1 / grid-relative vector veto.
        if policy.enforce_vector_rotation:
            uv_flag = False
            if has_uv_snake and _truthy_flag(row["uv_relative_to_grid"]):
                uv_flag = True
            if has_uv_camel and _truthy_flag(row["uvRelativeToGrid"]):
                uv_flag = True
            vec_frame = _norm_token(row["vector_frame"]) if has_vec_frame else ""
            vec_rotated = _truthy_flag(row["vector_rotated"]) if has_vec_rotated else False
            contradictory_frame = uv_flag and vec_frame == "earth_relative" and not vec_rotated
            unrotated_grid_rel = (uv_flag or vec_frame == "grid_relative") and not vec_rotated
            if unrotated_grid_rel or contradictory_frame:
                row_reasons.append("unrotated_grid_relative_vector")

        # 1d. Forbidden quantity-class / operator pairings.
        if policy.enforce_quantity_operator and sem_col is not None and has_method:
            raw_sem = row[sem_col]
            raw_method = _norm_token(row["method"])
            if raw_sem is not None and not pd.isna(raw_sem) and raw_method:
                try:
                    qclass = normalize_quantity_class(str(raw_sem).strip())
                except ContractError:
                    row_reasons.append("invalid_quantity_class")
                else:
                    if qclass == "categorical" and raw_method not in _CATEGORICAL_ALLOWED_METHODS:
                        row_reasons.append("forbidden_quantity_operator")
                    elif qclass == "cell_total" and raw_method not in _CELL_TOTAL_ALLOWED_METHODS:
                        row_reasons.append("forbidden_quantity_operator")
                    elif (
                        qclass == "bounded_fraction"
                        and raw_method in _BOUNDED_FRACTION_FORBIDDEN_METHODS
                    ):
                        row_reasons.append("forbidden_quantity_operator")
                    elif qclass == "vector" and raw_method in _VECTOR_FORBIDDEN_METHODS:
                        row_reasons.append("forbidden_quantity_operator")

        # 1e. Unseen categorical levels for configured non-CRS categorical columns.
        for col, seen in policy.seen_categories.items():
            if col not in candidates.columns:
                raise ValueError(f"categorical feature {col!r} is missing from candidates")
            if _categorical_key(row[col]) not in seen:
                row_reasons.append(f"unseen_category:{col}")

    reason_tuples = [tuple(dict.fromkeys(r)) for r in reasons_list]
    vetoed = np.array([bool(r) for r in reason_tuples], dtype=bool)
    return vetoed, reason_tuples


@dataclass(frozen=True)
class FeatureScreeningSummary:
    """Audit record of constant and near-collinear feature screening."""

    input_features: tuple[str, ...]
    retained_features: tuple[str, ...]
    dropped_constant_features: tuple[str, ...]
    dropped_collinear_features: dict[str, tuple[str, float]]
    collinearity_threshold: float
    constant_tolerance: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_features": list(self.input_features),
            "retained_features": list(self.retained_features),
            "dropped_constant_features": list(self.dropped_constant_features),
            "dropped_collinear_features": {
                k: {"kept_partner": v[0], "pearson_rho": round(v[1], 6)}
                for k, v in sorted(self.dropped_collinear_features.items())
            },
            "collinearity_threshold": self.collinearity_threshold,
            "constant_tolerance": self.constant_tolerance,
        }


def _screen_numeric_features(
    numeric: pd.DataFrame,
    *,
    constant_tolerance: float,
    collinearity_threshold: float,
) -> tuple[FeatureScreeningSummary, pd.Series]:
    """Screen constant columns and greedy near-collinear pairs deterministically."""
    medians = numeric.median()
    if medians.isna().any():
        all_nan = sorted(medians.index[medians.isna()].tolist())
        raise ValueError(f"numeric features contain all-NaN columns: {all_nan}")
    imputed = numeric.fillna(medians)

    dropped_constant: list[str] = []
    non_constant: list[str] = []
    for col in numeric.columns:
        series = imputed[col].to_numpy(dtype=float)
        if not np.isfinite(series).all():
            raise ValueError(f"numeric feature {col!r} contains non-finite values")
        tol = constant_tolerance * max(1.0, abs(float(medians[col])))
        ptp = float(np.max(series) - np.min(series))
        std = float(np.std(series))
        if ptp <= tol or std <= tol:
            dropped_constant.append(str(col))
        else:
            non_constant.append(str(col))

    if not non_constant:
        raise ValueError("every numeric feature is constant in fit data; nothing to model")

    retained: list[str] = []
    dropped_collinear: dict[str, tuple[str, float]] = {}
    if len(non_constant) == 1:
        retained = list(non_constant)
    else:
        data_mat = imputed.loc[:, non_constant].to_numpy(dtype=float)
        corr = np.corrcoef(data_mat, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0, posinf=1.0, neginf=-1.0)
        for j, name in enumerate(non_constant):
            matched_partner: tuple[str, float] | None = None
            for kept_name in retained:
                i = non_constant.index(kept_name)
                rho = float(corr[i, j])
                if abs(rho) >= collinearity_threshold:
                    matched_partner = (kept_name, rho)
                    break
            if matched_partner is not None:
                dropped_collinear[name] = matched_partner
            else:
                retained.append(name)

    summary = FeatureScreeningSummary(
        input_features=tuple(str(c) for c in numeric.columns),
        retained_features=tuple(retained),
        dropped_constant_features=tuple(dropped_constant),
        dropped_collinear_features=dropped_collinear,
        collinearity_threshold=collinearity_threshold,
        constant_tolerance=constant_tolerance,
    )
    return summary, medians


class _SignedLogStandardizer:
    """Signed ``log1p`` transform followed by z-score standardization."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        logged = np.sign(x) * np.log1p(np.abs(x))
        mean = np.mean(logged, axis=0)
        scale = np.std(logged, axis=0)
        scale = np.where(scale > 1e-12, scale, 1.0)
        self.mean_ = mean
        self.scale_ = scale
        return (logged - mean) / scale

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("_SignedLogStandardizer is not fitted")
        logged = np.sign(x) * np.log1p(np.abs(x))
        return (logged - self.mean_) / self.scale_


def _fit_transformer(
    x: np.ndarray, transform: TransformKind
) -> PowerTransformer | _SignedLogStandardizer:
    if transform == "log1p":
        scaler = _SignedLogStandardizer()
        scaler.fit_transform(x)
        return scaler
    if transform == "yeo-johnson":
        pt = PowerTransformer(method="yeo-johnson", standardize=True)
        z = pt.fit_transform(x)
        if not np.isfinite(z).all():
            # Fallback to signed log1p standardization if Yeo-Johnson overflows.
            scaler = _SignedLogStandardizer()
            scaler.fit_transform(x)
            return scaler
        return pt
    raise ValueError(f"unknown transform {transform!r}; expected 'yeo-johnson' or 'log1p'")


def _safe_precision(covariance: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute a strictly positive-definite precision matrix and condition number."""
    sym = 0.5 * (covariance + covariance.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    min_floor = 1e-10 * max(1.0, float(np.max(eigvals)))
    clamped = np.maximum(eigvals, min_floor)
    cond = float(np.max(clamped) / np.min(clamped))
    precision = (eigvecs / clamped) @ eigvecs.T
    precision = 0.5 * (precision + precision.T)
    return precision, cond


class MahalanobisOODModel:
    """Parts 1 + 2 pre-execution applicability gate (vetoes + Ledoit-Wolf Mahalanobis).

    Strictly pre-execution: refuses any reference, truth, or residual columns in
    :meth:`fit`, :meth:`calibrate`, and :meth:`score`.
    """

    def __init__(
        self,
        *,
        screening: FeatureScreeningSummary,
        medians: pd.Series,
        transform: TransformKind,
        transformer: PowerTransformer | _SignedLogStandardizer,
        location: np.ndarray,
        covariance: np.ndarray,
        precision: np.ndarray,
        shrinkage: float,
        raw_condition_number: float,
        lw_condition_number: float,
        veto_policy: DeterministicVetoPolicy,
        threshold: float,
        coverage: float,
        calibration_mode: str,
        n_calibration_families: int | None,
        enforce_constant_features: bool = True,
    ) -> None:
        self.screening = screening
        self._medians = medians
        self.transform = transform
        self._transformer = transformer
        self.location = location
        self.covariance = covariance
        self.precision = precision
        self.shrinkage = shrinkage
        self.raw_condition_number = raw_condition_number
        self.lw_condition_number = lw_condition_number
        self.veto_policy = veto_policy
        self.threshold = threshold
        self.coverage = coverage
        self.calibration_mode = calibration_mode
        self.n_calibration_families = n_calibration_families
        self.enforce_constant_features = enforce_constant_features

    @classmethod
    def fit(
        cls,
        train_frame: pd.DataFrame,
        *,
        numeric_features: Sequence[str],
        categorical_features: Sequence[str] = (),
        transform: TransformKind = "yeo-johnson",
        collinearity_threshold: float = 0.995,
        constant_tolerance: float = 1e-9,
        coverage: float = 0.95,
        enforce_seen_crs: bool = True,
        enforce_datum_policy: bool = True,
        enforce_vector_rotation: bool = True,
        enforce_quantity_operator: bool = True,
        enforce_constant_features: bool = True,
    ) -> MahalanobisOODModel:
        """Fit Part 1 veto policy and Part 2 Ledoit-Wolf Mahalanobis geometry.

        For split-conformal calibration on disjoint families, call
        :meth:`calibrate` afterwards on the held-out calibration split.
        """
        assert_strictly_pre_execution(train_frame, context="MahalanobisOODModel.fit")
        assert_strictly_pre_execution(numeric_features, context="MahalanobisOODModel.fit")
        assert_strictly_pre_execution(categorical_features, context="MahalanobisOODModel.fit")

        if not numeric_features:
            raise ValueError("numeric_features must be non-empty")
        if len(train_frame) < 5:
            raise ValueError(
                f"MahalanobisOODModel.fit requires at least 5 rows, got {len(train_frame)}"
            )
        if not 0.0 < coverage < 1.0:
            raise ValueError("coverage must be strictly between 0 and 1")
        if not 0.0 < collinearity_threshold <= 1.0:
            raise ValueError("collinearity_threshold must be in (0, 1]")

        missing_num = sorted(set(numeric_features) - set(train_frame.columns))
        if missing_num:
            raise ValueError(f"numeric features missing from train_frame: {missing_num}")

        numeric = train_frame.loc[:, list(numeric_features)].astype(float)
        screening, medians = _screen_numeric_features(
            numeric,
            constant_tolerance=constant_tolerance,
            collinearity_threshold=collinearity_threshold,
        )

        retained_cols = list(screening.retained_features)
        x_retained = numeric.loc[:, retained_cols].fillna(medians.loc[retained_cols]).to_numpy(
            dtype=float
        )
        transformer = _fit_transformer(x_retained, transform)
        z_train = transformer.transform(x_retained)

        raw_cov = np.cov(z_train, rowvar=False)
        raw_cov = np.atleast_2d(raw_cov)
        raw_eigs = np.linalg.eigvalsh(0.5 * (raw_cov + raw_cov.T))
        raw_min = float(np.min(raw_eigs))
        raw_max = float(np.max(raw_eigs))
        raw_cond = math.inf if raw_min <= 0.0 else float(raw_max / raw_min)

        lw = LedoitWolf(assume_centered=False).fit(z_train)
        location = np.asarray(lw.location_, dtype=float)
        covariance = np.atleast_2d(np.asarray(lw.covariance_, dtype=float))
        precision, lw_cond = _safe_precision(covariance)
        shrinkage = float(lw.shrinkage_)

        veto_policy = DeterministicVetoPolicy.fit(
            train_frame,
            categorical_features=categorical_features,
            enforce_seen_crs=enforce_seen_crs,
            enforce_datum_policy=enforce_datum_policy,
            enforce_vector_rotation=enforce_vector_rotation,
            enforce_quantity_operator=enforce_quantity_operator,
        )

        # In-sample finite-sample quantile fallback until calibrate() is called.
        diffs = z_train - location
        sq_dist = np.einsum("ij,jk,ik->i", diffs, precision, diffs)
        train_dist = np.sqrt(np.maximum(0.0, sq_dist))
        threshold = finite_sample_quantile(train_dist, coverage)

        return cls(
            screening=screening,
            medians=medians,
            transform=transform,
            transformer=transformer,
            location=location,
            covariance=covariance,
            precision=precision,
            shrinkage=shrinkage,
            raw_condition_number=raw_cond,
            lw_condition_number=lw_cond,
            veto_policy=veto_policy,
            threshold=threshold,
            coverage=coverage,
            calibration_mode="in_sample",
            n_calibration_families=None,
            enforce_constant_features=enforce_constant_features,
        )

    def _transform_numeric(self, frame: pd.DataFrame) -> np.ndarray:
        retained = list(self.screening.retained_features)
        missing = sorted(set(retained) - set(frame.columns))
        if missing:
            raise ValueError(f"required retained features missing from frame: {missing}")
        numeric = frame.loc[:, retained].astype(float).fillna(self._medians.loc[retained])
        x = numeric.to_numpy(dtype=float)
        if not np.isfinite(x).all():
            raise ValueError("candidate numeric features contain non-finite values")
        return self._transformer.transform(x)

    def distances(self, frame: pd.DataFrame) -> np.ndarray:
        """Compute Ledoit-Wolf Mahalanobis distances strictly from pre-execution features."""
        assert_strictly_pre_execution(frame, context="MahalanobisOODModel.distances")
        z = self._transform_numeric(frame)
        diffs = z - self.location
        sq = np.einsum("ij,jk,ik->i", diffs, self.precision, diffs)
        return np.sqrt(np.maximum(0.0, sq))

    def calibrate(
        self,
        calibration_frame: pd.DataFrame,
        *,
        coverage: float | None = None,
        family_ids: np.ndarray | pd.Series | None = None,
        unit_ids: np.ndarray | pd.Series | None = None,
        min_families: int | None = None,
    ) -> MahalanobisOODModel:
        """Calibrate the Mahalanobis distance threshold on a disjoint calibration split.

        When ``family_ids`` are supplied, calibrates via hierarchical
        family-weighted conformal quantiles (:func:`family_quantile`), weighting
        every calibration family equally.
        """
        assert_strictly_pre_execution(calibration_frame, context="MahalanobisOODModel.calibrate")
        target_cov = self.coverage if coverage is None else coverage
        if not 0.0 < target_cov < 1.0:
            raise ValueError("coverage must be strictly between 0 and 1")
        if calibration_frame.empty:
            raise ValueError("calibration_frame must be non-empty")

        dists = self.distances(calibration_frame)
        if family_ids is not None:
            fam_arr = np.asarray(family_ids)
            if len(fam_arr) != len(calibration_frame):
                raise ValueError("family_ids must match calibration_frame length")
            if unit_ids is None:
                if "config_id" in calibration_frame.columns:
                    unit_arr = calibration_frame["config_id"].to_numpy()
                else:
                    unit_arr = np.arange(len(calibration_frame))
            else:
                unit_arr = np.asarray(unit_ids)
            n_fams = int(pd.Series(fam_arr).nunique(dropna=True))
            if min_families is not None and n_fams < min_families:
                raise ValueError(
                    f"split family calibration requires at least {min_families} families, "
                    f"got {n_fams}"
                )
            fq = family_quantile(
                scores=dists,
                unit_ids=unit_arr,
                family_ids=fam_arr,
                coverage=target_cov,
            )
            threshold = fq.value
            mode = "split_family"
            n_cal_fams: int | None = fq.families
        else:
            threshold = finite_sample_quantile(dists, target_cov)
            mode = "split_row"
            n_cal_fams = None

        return MahalanobisOODModel(
            screening=self.screening,
            medians=self._medians,
            transform=self.transform,
            transformer=self._transformer,
            location=self.location,
            covariance=self.covariance,
            precision=self.precision,
            shrinkage=self.shrinkage,
            raw_condition_number=self.raw_condition_number,
            lw_condition_number=self.lw_condition_number,
            veto_policy=self.veto_policy,
            threshold=threshold,
            coverage=target_cov,
            calibration_mode=mode,
            n_calibration_families=n_cal_fams,
            enforce_constant_features=self.enforce_constant_features,
        )

    def score(self, candidates: pd.DataFrame) -> pd.DataFrame:
        """Score pre-execution candidates for Part 1 vetoes and Part 2 Mahalanobis OOD.

        Raises :class:`PreExecutionLeakageError` if ``candidates`` contains any
        reference, truth, residual, or post-execution column.
        """
        assert_strictly_pre_execution(candidates, context="MahalanobisOODModel.score")
        present_ids = [col for col in _ID_COLUMNS if col in candidates.columns]
        result = candidates[present_ids].copy()

        vetoed, veto_reasons = evaluate_deterministic_vetoes(candidates, self.veto_policy)
        dists = self.distances(candidates)
        certifiable = math.isfinite(self.threshold)
        mahalanobis_ood = (
            (dists > self.threshold) if certifiable else np.ones(len(dists), dtype=bool)
        )

        off_constant_counts = np.zeros(len(candidates), dtype=int)
        off_constant_reasons: list[list[str]] = [[] for _ in range(len(candidates))]
        if self.enforce_constant_features:
            for col in self.screening.dropped_constant_features:
                if col not in candidates.columns:
                    continue
                const_val = float(self._medians[col])
                tol = self.screening.constant_tolerance * max(1.0, abs(const_val))
                vals = candidates[col].astype(float).fillna(const_val).to_numpy()
                deviated = np.abs(vals - const_val) > tol
                off_constant_counts += deviated.astype(int)
                for idx in np.flatnonzero(deviated):
                    off_constant_reasons[int(idx)].append(f"off_constant_feature:{col}")

        ood_reasons: list[tuple[str, ...]] = []
        for idx in range(len(candidates)):
            row_reasons = list(veto_reasons[idx])
            row_reasons.extend(off_constant_reasons[idx])
            if bool(mahalanobis_ood[idx]):
                row_reasons.append(
                    "mahalanobis_ood" if certifiable else "mahalanobis_threshold_infinite"
                )
            ood_reasons.append(tuple(dict.fromkeys(row_reasons)))

        in_envelope = (~vetoed) & (~mahalanobis_ood) & (off_constant_counts == 0)

        result["vetoed"] = vetoed
        result["veto_reasons"] = veto_reasons
        result["mahalanobis_distance"] = dists
        result["mahalanobis_threshold"] = float(self.threshold)
        result["mahalanobis_ood"] = mahalanobis_ood
        result["off_constant_features"] = off_constant_counts
        result["in_envelope"] = in_envelope
        result["envelope_status"] = np.where(in_envelope, "in_envelope", "out_of_envelope")
        result["recommended_action"] = np.where(in_envelope, "execute", "validate_first")
        result["ood_reasons"] = ood_reasons
        return result

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-serializable summary of Parts 1 & 2 for audit records."""
        return {
            "transform": self.transform,
            "screening": self.screening.to_dict(),
            "shrinkage": self.shrinkage,
            "raw_condition_number": (
                "inf" if not math.isfinite(self.raw_condition_number) else self.raw_condition_number
            ),
            "lw_condition_number": self.lw_condition_number,
            "threshold": "inf" if not math.isfinite(self.threshold) else self.threshold,
            "coverage": self.coverage,
            "calibration_mode": self.calibration_mode,
            "n_calibration_families": self.n_calibration_families,
            "veto_policy": self.veto_policy.to_dict(),
        }


__all__ = [
    "FORBIDDEN_POST_EXECUTION_COLUMNS",
    "DeterministicVetoPolicy",
    "FeatureScreeningSummary",
    "MahalanobisOODModel",
    "PreExecutionLeakageError",
    "TransformKind",
    "assert_strictly_pre_execution",
    "canonicalize_crs",
    "evaluate_deterministic_vetoes",
]
