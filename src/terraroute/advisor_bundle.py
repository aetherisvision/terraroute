"""Portable, zero-pickle ``terraroute.advisor.v1`` bundle exporter and verifier.

Serializes fitted scikit-learn tree/GBDT quantile models together with their
conformal calibration offsets and H4 applicability envelope into a deterministic,
SHA-256-verified JSON bundle (plus optional ONNX artifacts when ``skl2onnx`` is
installed). Consumers such as ``omni-gridder`` and ``esmai`` verify bundle
integrity fail-closed on load and execute bit-exact pure-NumPy tree evaluation
without ever unpickling untrusted objects.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor

ADVISOR_BUNDLE_SCHEMA_VERSION: Literal["terraroute.advisor.v1"] = "terraroute.advisor.v1"
MODEL_SPEC_FILENAME = "model_spec.json"
MANIFEST_FILENAME = "manifest.json"
_HASH_CHUNK_BYTES = 1024 * 1024

logger = logging.getLogger("terraroute.advisor_bundle")


class BundleIntegrityError(ValueError):
    """Raised fail-closed when an advisor bundle fails schema or SHA-256 verification."""


class AdvisorBundleManifest(BaseModel):
    """Immutable, SHA-256-bound manifest for a ``terraroute.advisor.v1`` bundle.

    Attributes:
        schema_version: Closed wire version string (``"terraroute.advisor.v1"``).
        model_name: Human-readable identifier for the exported advisor model.
        created_utc: ISO-8601 UTC timestamp recorded at export time.
        feature_names: Ordered input feature names expected by the tree ensembles.
        quantiles: Strictly increasing quantile levels (each in ``(0, 1)``).
        conformal_offsets: Calibrated conformal adjustment offsets (dimensionless).
        h4_envelope: H4 applicability envelope parameters (e.g. Mahalanobis precision).
        model_spec_filename: Relative filename of the portable JSON tree specification.
        model_spec_sha256: Lowercase hex SHA-256 digest of ``model_spec_filename``.
        onnx_files: Optional mapping of exported ``*.onnx`` filenames to SHA-256 digests.
        sha256_digest: Lowercase hex SHA-256 digest over the canonical manifest body
            (excluding ``sha256_digest`` itself).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["terraroute.advisor.v1"] = ADVISOR_BUNDLE_SCHEMA_VERSION
    model_name: str = Field(min_length=1)
    created_utc: str = Field(min_length=1)
    feature_names: tuple[str, ...] = Field(min_length=1)
    quantiles: tuple[float, ...] = Field(min_length=1)
    conformal_offsets: dict[str, float]
    h4_envelope: dict[str, Any]
    model_spec_filename: str = MODEL_SPEC_FILENAME
    model_spec_sha256: str = Field(min_length=64, max_length=64)
    onnx_files: dict[str, str] = Field(default_factory=dict)
    sha256_digest: str = Field(min_length=64, max_length=64)


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    """Serialize ``payload`` into deterministic UTF-8 JSON bytes for hashing."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _sha256_file(path: Path) -> str:
    """Compute the lowercase hex SHA-256 digest of a file on disk."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_body_digest(manifest_payload: Mapping[str, Any]) -> str:
    """Compute the canonical SHA-256 digest over a manifest dict excluding ``sha256_digest``."""
    body = {k: v for k, v in manifest_payload.items() if k != "sha256_digest"}
    return hashlib.sha256(_canonical_json_bytes(body)).hexdigest()


def _safe_bundle_member_path(bundle_dir: Path, filename: str) -> Path:
    """Resolve ``filename`` inside ``bundle_dir`` and refuse path traversal."""
    if not filename or "/" in filename or "\\" in filename or filename in (".", ".."):
        raise BundleIntegrityError(f"Unsafe bundle member filename: {filename!r}")
    root = bundle_dir.resolve()
    candidate = (root / filename).resolve()
    if candidate.parent != root:
        raise BundleIntegrityError(f"Bundle member escapes bundle directory: {filename!r}")
    return candidate


def _quantile_key(level: float) -> str:
    """Format a quantile level (e.g. ``0.50``) as a canonical key (``'q50'``)."""
    pct = level * 100.0
    if abs(pct - round(pct)) < 1e-9:
        return f"q{int(round(pct)):02d}"
    return f"q{pct:g}"


def _serialize_sklearn_decision_tree(estimator: DecisionTreeRegressor) -> dict[str, Any]:
    """Extract a zero-pickle JSON tree structure from a fitted ``DecisionTreeRegressor``."""
    tree = estimator.tree_
    return {
        "children_left": [int(v) for v in tree.children_left.tolist()],
        "children_right": [int(v) for v in tree.children_right.tolist()],
        "feature": [int(v) for v in tree.feature.tolist()],
        "threshold": [float(v) for v in tree.threshold.tolist()],
        "value": [float(v) for v in tree.value[:, 0, 0].tolist()],
        "missing_go_to_left": [True] * int(tree.node_count),
    }


def _serialize_hist_gbdt_tree(predictor: Any) -> dict[str, Any]:
    """Extract a zero-pickle JSON tree structure from a ``HistGradientBoostingRegressor`` tree."""
    nodes = predictor.nodes
    if bool(np.any(nodes["is_categorical"])):
        raise ValueError(
            "Categorical splits in HistGradientBoostingRegressor are not supported in "
            "terraroute.advisor.v1 numeric bundles; encode categorical features numerically."
        )
    children_left: list[int] = []
    children_right: list[int] = []
    features: list[int] = []
    thresholds: list[float] = []
    values: list[float] = []
    missing_left: list[bool] = []
    for node in nodes:
        if int(node["is_leaf"]):
            children_left.append(-1)
            children_right.append(-1)
            features.append(-2)
            thresholds.append(0.0)
        else:
            children_left.append(int(node["left"]))
            children_right.append(int(node["right"]))
            features.append(int(node["feature_idx"]))
            thresholds.append(float(node["num_threshold"]))
        values.append(float(node["value"]))
        missing_left.append(bool(node["missing_go_to_left"]))
    return {
        "children_left": children_left,
        "children_right": children_right,
        "feature": features,
        "threshold": thresholds,
        "value": values,
        "missing_go_to_left": missing_left,
    }


def _serialize_estimator(estimator: Any, n_features: int) -> dict[str, Any]:
    """Serialize a supported scikit-learn regressor into a portable JSON tree ensemble spec."""
    if isinstance(estimator, GradientBoostingRegressor):
        if not hasattr(estimator, "estimators_"):
            raise ValueError("GradientBoostingRegressor must be fitted before export.")
        probe = np.zeros((1, n_features), dtype=np.float64)
        init_value = float(np.asarray(estimator._raw_predict_init(probe)).ravel()[0])
        trees = [
            _serialize_sklearn_decision_tree(stage[0]) for stage in estimator.estimators_
        ]
        return {
            "estimator_type": "gradient_boosting_regressor",
            "input_dtype": "float32",
            "init_value": init_value,
            "learning_rate": float(estimator.learning_rate),
            "trees": trees,
        }

    if isinstance(estimator, HistGradientBoostingRegressor):
        if not hasattr(estimator, "_predictors"):
            raise ValueError("HistGradientBoostingRegressor must be fitted before export.")
        baseline = float(np.asarray(estimator._baseline_prediction).ravel()[0])
        trees = [_serialize_hist_gbdt_tree(stage[0]) for stage in estimator._predictors]
        return {
            "estimator_type": "hist_gradient_boosting_regressor",
            "input_dtype": "float64",
            "init_value": baseline,
            "learning_rate": 1.0,
            "trees": trees,
        }

    if isinstance(estimator, DecisionTreeRegressor):
        if not hasattr(estimator, "tree_"):
            raise ValueError("DecisionTreeRegressor must be fitted before export.")
        return {
            "estimator_type": "decision_tree_regressor",
            "input_dtype": "float32",
            "init_value": 0.0,
            "learning_rate": 1.0,
            "trees": [_serialize_sklearn_decision_tree(estimator)],
        }

    raise TypeError(
        "Unsupported estimator type for terraroute.advisor.v1 export: "
        f"{type(estimator).__name__}. Expected GradientBoostingRegressor, "
        "HistGradientBoostingRegressor, or DecisionTreeRegressor."
    )


def _try_export_onnx_models(
    quantile_models: Mapping[float, Any],
    n_features: int,
    output_dir: Path,
) -> dict[str, str]:
    """Export optional ONNX artifacts when ``skl2onnx`` is installed; return filename->sha256."""
    try:
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType
    except ImportError:
        return {}

    onnx_digests: dict[str, str] = {}
    initial_type = [("float_input", FloatTensorType([None, n_features]))]
    for q_level in sorted(quantile_models):
        model = quantile_models[q_level]
        filename = f"model_{_quantile_key(q_level)}.onnx"
        onnx_model = convert_sklearn(model, initial_types=initial_type)
        target_path = output_dir / filename
        target_path.write_bytes(onnx_model.SerializeToString())
        onnx_digests[filename] = _sha256_file(target_path)
    return onnx_digests


def _evaluate_single_tree(
    x_eval: np.ndarray,
    tree_spec: Mapping[str, Any],
) -> np.ndarray:
    """Evaluate one serialized decision tree deterministically in pure NumPy."""
    children_left = np.asarray(tree_spec["children_left"], dtype=np.int64)
    children_right = np.asarray(tree_spec["children_right"], dtype=np.int64)
    features = np.asarray(tree_spec["feature"], dtype=np.int64)
    thresholds = np.asarray(tree_spec["threshold"], dtype=np.float64)
    values = np.asarray(tree_spec["value"], dtype=np.float64)
    missing_go_to_left = np.asarray(tree_spec["missing_go_to_left"], dtype=bool)

    n_samples = x_eval.shape[0]
    node_ids = np.zeros(n_samples, dtype=np.int64)

    while True:
        is_internal = children_left[node_ids] != -1
        if not np.any(is_internal):
            break
        active_rows = np.flatnonzero(is_internal)
        active_nodes = node_ids[active_rows]
        feat_idx = features[active_nodes]
        feat_vals = x_eval[active_rows, feat_idx]
        thresh = thresholds[active_nodes]

        is_nan = np.isnan(feat_vals)
        go_left = np.where(
            is_nan,
            missing_go_to_left[active_nodes],
            feat_vals <= thresh,
        )
        node_ids[active_rows] = np.where(
            go_left,
            children_left[active_nodes],
            children_right[active_nodes],
        )

    return values[node_ids]


def _evaluate_ensemble_spec(x_input: np.ndarray, ensemble_spec: Mapping[str, Any]) -> np.ndarray:
    """Evaluate a serialized tree ensemble spec with exact scikit-learn precision parity."""
    input_dtype = ensemble_spec.get("input_dtype", "float64")
    x_eval = np.asarray(x_input, dtype=np.float32 if input_dtype == "float32" else np.float64)
    init_value = float(ensemble_spec["init_value"])
    learning_rate = float(ensemble_spec["learning_rate"])

    preds = np.full(x_eval.shape[0], init_value, dtype=np.float64)
    for tree_spec in ensemble_spec["trees"]:
        leaf_vals = _evaluate_single_tree(x_eval, tree_spec)
        if learning_rate == 1.0:
            preds += leaf_vals
        else:
            preds += learning_rate * leaf_vals
    return preds


@dataclass(frozen=True)
class VerifiedAdvisorBundle:
    """SHA-256-verified ``terraroute.advisor.v1`` runtime bundle.

    Attributes:
        bundle_dir: Directory containing the verified bundle artifacts.
        manifest: Verified :class:`AdvisorBundleManifest`.
        model_spec: Verified portable JSON tree specification dictionary.
    """

    bundle_dir: Path
    manifest: AdvisorBundleManifest
    model_spec: dict[str, Any]

    def _validate_feature_matrix(self, features: np.ndarray) -> np.ndarray:
        """Validate 2-D numeric feature matrix shape against ``manifest.feature_names``."""
        arr = np.asarray(features, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2-D feature matrix, got shape {arr.shape}")
        expected_cols = len(self.manifest.feature_names)
        if arr.shape[1] != expected_cols:
            raise ValueError(
                f"Expected {expected_cols} feature column(s) "
                f"{list(self.manifest.feature_names)}, got {arr.shape[1]}"
            )
        return arr

    def predict_quantiles(self, features: np.ndarray) -> np.ndarray:
        """Predict raw quantile outputs in pure NumPy with bit-parity to scikit-learn.

        Args:
            features: 2-D numeric feature array of shape ``(n_samples, n_features)``.

        Returns:
            2-D ``float64`` array of shape ``(n_samples, n_quantiles)`` ordered by
            ``manifest.quantiles``.
        """
        x_arr = self._validate_feature_matrix(features)
        ensembles: Mapping[str, Any] = self.model_spec["quantile_ensembles"]
        columns = [
            _evaluate_ensemble_spec(x_arr, ensembles[_quantile_key(q_level)])
            for q_level in self.manifest.quantiles
        ]
        return np.column_stack(columns)

    def check_h4_envelope(self, features: np.ndarray) -> np.ndarray:
        """Evaluate the H4 applicability envelope for each feature row.

        Supports ``method == "mahalanobis_sq"`` using the bundle's ``mean``,
        ``precision_matrix``, and ``threshold``. Rows with non-finite features
        fail closed (``False``).

        Args:
            features: 2-D numeric feature array of shape ``(n_samples, n_features)``.

        Returns:
            1-D boolean array of shape ``(n_samples,)`` where ``True`` denotes
            in-envelope applicability.
        """
        x_arr = self._validate_feature_matrix(features)
        envelope = self.manifest.h4_envelope
        method = envelope.get("method", "mahalanobis_sq")
        if method != "mahalanobis_sq":
            raise ValueError(f"Unsupported H4 envelope method: {method!r}")

        mean = np.asarray(envelope["mean"], dtype=np.float64)
        precision = np.asarray(envelope["precision_matrix"], dtype=np.float64)
        threshold = float(envelope["threshold"])

        finite_mask = np.all(np.isfinite(x_arr), axis=1)
        safe_x = np.where(np.isfinite(x_arr), x_arr, mean)
        delta = safe_x - mean
        dist_sq = np.einsum("ij,jk,ik->i", delta, precision, delta)
        return finite_mask & (dist_sq <= threshold)

    def predict_calibrated(self, features: np.ndarray) -> dict[str, np.ndarray]:
        """Compute monotone, non-negative calibrated quantile bands and H4 status.

        Applies Chernozhukov row-wise rearrangement to enforce ``q_1 <= ... <= q_K``
        and adds the bundle's ``cqr_upper_offset`` (if configured) to form the
        conformalized upper bound ``cqr_upper``.

        Args:
            features: 2-D numeric feature array of shape ``(n_samples, n_features)``.

        Returns:
            Dictionary mapping each quantile key (e.g. ``"q10"``, ``"q50"``,
            ``"q90"``), ``"cqr_upper"``, and ``"in_envelope"`` to 1-D NumPy arrays.
        """
        raw = self.predict_quantiles(features)
        rearranged = np.clip(np.sort(raw, axis=1), 0.0, None)
        result: dict[str, np.ndarray] = {}
        for idx, q_level in enumerate(self.manifest.quantiles):
            result[_quantile_key(q_level)] = rearranged[:, idx]

        top_quantile = rearranged[:, -1]
        cqr_offset = float(self.manifest.conformal_offsets.get("cqr_upper_offset", 0.0))
        shifted = np.clip(top_quantile + cqr_offset, 0.0, None)
        result["cqr_upper"] = np.maximum(top_quantile, shifted)
        result["in_envelope"] = self.check_h4_envelope(features)
        return result


def export_advisor_v1_bundle(
    *,
    quantile_models: Mapping[float, Any],
    feature_names: Sequence[str],
    conformal_offsets: Mapping[str, float],
    h4_envelope: Mapping[str, Any],
    output_dir: Path | str,
    model_name: str = "terraroute-advisor-v1",
    export_onnx: bool = True,
) -> AdvisorBundleManifest:
    """Export a zero-pickle, SHA-256-verified ``terraroute.advisor.v1`` bundle.

    Args:
        quantile_models: Mapping of quantile level ``q in (0, 1)`` to fitted
            scikit-learn tree/GBDT regressor.
        feature_names: Ordered input feature names matching model training order.
        conformal_offsets: Mapping of conformal calibration offset names to floats.
        h4_envelope: H4 applicability envelope parameters (JSON-serializable dict).
        output_dir: Destination directory for ``model_spec.json``, ``manifest.json``,
            and optional ``*.onnx`` files.
        model_name: Human-readable model identifier recorded in the manifest.
        export_onnx: Attempt optional ONNX export when ``skl2onnx`` is installed.

    Returns:
        The verified :class:`AdvisorBundleManifest` written to ``manifest.json``.

    Raises:
        ValueError: If ``quantile_models`` is empty, quantile levels are invalid,
            or ``feature_names`` is empty/duplicated.
        TypeError: If an estimator type is unsupported.
    """
    if not quantile_models:
        raise ValueError("quantile_models must contain at least one fitted quantile estimator")

    feature_tuple = tuple(str(name) for name in feature_names)
    if not feature_tuple or len(set(feature_tuple)) != len(feature_tuple):
        raise ValueError("feature_names must be non-empty and contain unique names")

    sorted_quantiles = tuple(sorted(float(q) for q in quantile_models))
    if any(not (0.0 < q < 1.0) for q in sorted_quantiles):
        raise ValueError(f"All quantile levels must lie strictly in (0, 1); got {sorted_quantiles}")

    offsets_clean = {str(k): float(v) for k, v in conformal_offsets.items()}
    if any(not np.isfinite(v) for v in offsets_clean.values()):
        raise ValueError("conformal_offsets must contain only finite numeric values")

    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)

    n_features = len(feature_tuple)
    quantile_ensembles = {
        _quantile_key(q_level): _serialize_estimator(quantile_models[q_level], n_features)
        for q_level in sorted_quantiles
    }

    model_spec_payload: dict[str, Any] = {
        "schema_version": ADVISOR_BUNDLE_SCHEMA_VERSION,
        "feature_names": list(feature_tuple),
        "quantiles": list(sorted_quantiles),
        "conformal_offsets": offsets_clean,
        "h4_envelope": dict(h4_envelope),
        "quantile_ensembles": quantile_ensembles,
    }
    spec_path = dest / MODEL_SPEC_FILENAME
    spec_bytes = _canonical_json_bytes(model_spec_payload)
    spec_path.write_bytes(spec_bytes)
    spec_sha256 = hashlib.sha256(spec_bytes).hexdigest()

    onnx_files = (
        _try_export_onnx_models(quantile_models, n_features, dest) if export_onnx else {}
    )

    manifest_body: dict[str, Any] = {
        "schema_version": ADVISOR_BUNDLE_SCHEMA_VERSION,
        "model_name": model_name,
        "created_utc": datetime.now(tz=UTC).isoformat(),
        "feature_names": list(feature_tuple),
        "quantiles": list(sorted_quantiles),
        "conformal_offsets": offsets_clean,
        "h4_envelope": dict(h4_envelope),
        "model_spec_filename": MODEL_SPEC_FILENAME,
        "model_spec_sha256": spec_sha256,
        "onnx_files": onnx_files,
    }
    manifest_body["sha256_digest"] = _manifest_body_digest(manifest_body)
    manifest = AdvisorBundleManifest.model_validate(manifest_body)

    manifest_path = dest / MANIFEST_FILENAME
    manifest_path.write_bytes(_canonical_json_bytes(manifest.model_dump(mode="json")))

    logger.info(
        "Exported terraroute.advisor.v1 bundle",
        extra={
            "event": "advisor_bundle_exported",
            "model_name": model_name,
            "n_features": n_features,
            "n_quantiles": len(sorted_quantiles),
            "onnx_count": len(onnx_files),
            "sha256_digest": manifest.sha256_digest,
        },
    )
    return manifest


def load_and_verify_advisor_v1_bundle(bundle_dir: Path | str) -> VerifiedAdvisorBundle:
    """Load and fail-closed SHA-256-verify a ``terraroute.advisor.v1`` bundle.

    Verifies:
    1. ``manifest.json`` schema validity (strict ``extra="forbid"``).
    2. Constant-time SHA-256 digest match of the canonical manifest body.
    3. Safe path resolution and SHA-256 match of ``model_spec.json``.
    4. Safe path resolution and SHA-256 match of every declared ONNX artifact.
    5. Consistency of ``feature_names`` and ``quantiles`` between manifest and spec.

    Args:
        bundle_dir: Path to the exported bundle directory.

    Returns:
        A verified :class:`VerifiedAdvisorBundle` ready for pure-NumPy inference.

    Raises:
        BundleIntegrityError: If any file is missing, malformed, escapes
            ``bundle_dir``, or fails SHA-256 verification.
    """
    root = Path(bundle_dir)
    manifest_path = root / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise BundleIntegrityError(f"Missing bundle manifest: {MANIFEST_FILENAME}")

    try:
        raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = AdvisorBundleManifest.model_validate(raw_manifest)
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        raise BundleIntegrityError(f"Malformed advisor bundle manifest: {exc}") from exc

    expected_manifest_digest = _manifest_body_digest(manifest.model_dump(mode="json"))
    if not hmac.compare_digest(manifest.sha256_digest, expected_manifest_digest):
        logger.warning(
            "Advisor bundle manifest SHA-256 mismatch",
            extra={"event": "advisor_bundle_tamper_detected", "artifact": MANIFEST_FILENAME},
        )
        raise BundleIntegrityError(
            "Advisor bundle manifest SHA-256 mismatch; manifest may have been tampered with."
        )

    spec_path = _safe_bundle_member_path(root, manifest.model_spec_filename)
    if not spec_path.is_file():
        raise BundleIntegrityError(
            f"Missing model specification file: {manifest.model_spec_filename}"
        )

    actual_spec_sha256 = _sha256_file(spec_path)
    if not hmac.compare_digest(manifest.model_spec_sha256, actual_spec_sha256):
        logger.warning(
            "Advisor bundle model_spec SHA-256 mismatch",
            extra={
                "event": "advisor_bundle_tamper_detected",
                "artifact": manifest.model_spec_filename,
            },
        )
        raise BundleIntegrityError(
            f"SHA-256 mismatch for {manifest.model_spec_filename}; bundle may have been tampered."
        )

    for onnx_name, expected_digest in manifest.onnx_files.items():
        onnx_path = _safe_bundle_member_path(root, onnx_name)
        if not onnx_path.is_file():
            raise BundleIntegrityError(f"Missing declared ONNX artifact: {onnx_name}")
        actual_onnx_digest = _sha256_file(onnx_path)
        if not hmac.compare_digest(expected_digest, actual_onnx_digest):
            raise BundleIntegrityError(f"SHA-256 mismatch for ONNX artifact: {onnx_name}")

    try:
        model_spec = json.loads(spec_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BundleIntegrityError(
            f"Failed to parse {manifest.model_spec_filename}: {exc}"
        ) from exc

    if tuple(model_spec.get("feature_names", ())) != manifest.feature_names:
        raise BundleIntegrityError("Manifest feature_names do not match model_spec.json")
    if tuple(float(q) for q in model_spec.get("quantiles", ())) != manifest.quantiles:
        raise BundleIntegrityError("Manifest quantiles do not match model_spec.json")

    logger.info(
        "Verified terraroute.advisor.v1 bundle",
        extra={
            "event": "advisor_bundle_verified",
            "model_name": manifest.model_name,
            "sha256_digest": manifest.sha256_digest,
        },
    )
    return VerifiedAdvisorBundle(bundle_dir=root, manifest=manifest, model_spec=model_spec)
