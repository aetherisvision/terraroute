"""TDD unit, BDD, and integration tests for Wave 2D:

1. Stabilized ``terraroute.advisor.v1`` portable zero-pickle bundle export,
   bit-exact pure-NumPy tree evaluation parity (<= 1e-12 vs scikit-learn GBDT),
   optional ONNX metadata handling, H4 applicability envelope evaluation, and
   fail-closed SHA-256 tamper detection.
2. Blind pre-hashed external verification harness (H6b) for untouched CERFACS
   (``10.5281/zenodo.5343166``) and MIRA (``10.5281/zenodo.5518065``) ESMF Mesh
   suites, including immutability, blindness leakage refusal, and fail-closed
   SHA-256 verification prior to reference scoring.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor

from terraroute.advisor_bundle import (
    ADVISOR_BUNDLE_SCHEMA_VERSION,
    AdvisorBundleManifest,
    BundleIntegrityError,
    export_advisor_v1_bundle,
    load_and_verify_advisor_v1_bundle,
)
from terraroute.study.external_benchmark_h6b import (
    EXTERNAL_BENCHMARK_SUITES,
    CommitmentIntegrityError,
    evaluate_blind_commitment,
    freeze_blind_predictions,
)


def _make_synthetic_regression_dataset(
    *, n_train: int = 240, n_test: int = 60, n_features: int = 5, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]]:
    """Generate deterministic synthetic gridded-risk features and non-negative errors."""
    rng = np.random.default_rng(seed)
    x_train = rng.normal(loc=0.0, scale=1.0, size=(n_train, n_features))
    x_test = rng.normal(loc=0.0, scale=1.0, size=(n_test, n_features))
    signal = (
        0.25
        + 0.12 * np.abs(x_train[:, 0])
        + 0.08 * np.maximum(x_train[:, 1], 0.0)
        + 0.05 * (x_train[:, 2] ** 2)
        - 0.04 * x_train[:, 3]
        + 0.03 * np.sin(x_train[:, 4])
    )
    y_train = np.clip(signal + rng.normal(scale=0.03, size=n_train), 0.01, None)
    feature_names = tuple(f"feat_{idx}" for idx in range(n_features))
    return x_train, y_train, x_test, feature_names


def _make_h4_envelope(x_train: np.ndarray, feature_names: tuple[str, ...]) -> dict[str, object]:
    """Construct a Mahalanobis H4 applicability envelope from training features."""
    mean = np.mean(x_train, axis=0)
    cov = np.cov(x_train, rowvar=False) + np.eye(x_train.shape[1]) * 1e-6
    precision = np.linalg.inv(cov)
    return {
        "method": "mahalanobis_sq",
        "feature_names": list(feature_names),
        "mean": mean.tolist(),
        "precision_matrix": precision.tolist(),
        "threshold": 25.0,
    }


def test_export_and_reload_gbr_quantile_bundle_bit_parity(tmp_path: Path) -> None:
    """Given fitted quantile GradientBoostingRegressors, export and reload with <= 1e-12 parity."""
    x_train, y_train, x_test, feature_names = _make_synthetic_regression_dataset(seed=101)
    quantiles = (0.10, 0.50, 0.90)
    models = {
        q: GradientBoostingRegressor(
            loss="quantile",
            alpha=q,
            n_estimators=25,
            max_depth=3,
            learning_rate=0.08,
            random_state=17,
        ).fit(x_train, y_train)
        for q in quantiles
    }
    conformal_offsets = {"q10_offset": -0.004, "q90_offset": 0.018, "cqr_upper_offset": 0.022}
    h4_envelope = _make_h4_envelope(x_train, feature_names)

    bundle_dir = tmp_path / "advisor_gbr_v1"
    manifest = export_advisor_v1_bundle(
        quantile_models=models,
        feature_names=feature_names,
        conformal_offsets=conformal_offsets,
        h4_envelope=h4_envelope,
        output_dir=bundle_dir,
        model_name="terraroute-wave2d-gbr-test",
    )

    assert isinstance(manifest, AdvisorBundleManifest)
    assert manifest.schema_version == ADVISOR_BUNDLE_SCHEMA_VERSION == "terraroute.advisor.v1"
    assert manifest.feature_names == feature_names
    assert manifest.quantiles == quantiles
    assert manifest.conformal_offsets == conformal_offsets
    assert len(manifest.sha256_digest) == 64

    # Zero-pickle portability invariant: no pickle/joblib artifacts in the bundle.
    exported_suffixes = {p.suffix.lower() for p in bundle_dir.iterdir() if p.is_file()}
    assert exported_suffixes.isdisjoint({".pkl", ".pickle", ".joblib"})

    verified = load_and_verify_advisor_v1_bundle(bundle_dir)
    assert verified.manifest == manifest

    # Bit-exact parity against scikit-learn raw predictions.
    bundle_preds = verified.predict_quantiles(x_test)
    assert bundle_preds.shape == (x_test.shape[0], len(quantiles))
    for col_idx, q in enumerate(quantiles):
        sklearn_pred = models[q].predict(x_test)
        max_abs_diff = float(np.max(np.abs(bundle_preds[:, col_idx] - sklearn_pred)))
        assert max_abs_diff <= 1e-12, f"q={q} max_abs_diff={max_abs_diff}"

    # Calibrated prediction monotonicity and non-negativity.
    calibrated = verified.predict_calibrated(x_test)
    assert set(calibrated.keys()) >= {"q10", "q50", "q90", "cqr_upper", "in_envelope"}
    assert np.all(calibrated["q10"] >= 0.0)
    assert np.all(calibrated["q10"] <= calibrated["q50"] + 1e-15)
    assert np.all(calibrated["q50"] <= calibrated["q90"] + 1e-15)
    assert np.all(calibrated["q90"] <= calibrated["cqr_upper"] + 1e-15)

    # H4 applicability envelope discriminates in-distribution vs extreme OOD points.
    in_dist_mask = verified.check_h4_envelope(np.zeros((3, len(feature_names))))
    ood_mask = verified.check_h4_envelope(np.full((3, len(feature_names)), 12.0))
    assert np.all(in_dist_mask)
    assert not np.any(ood_mask)


def test_export_and_reload_hist_gbdt_bit_parity(tmp_path: Path) -> None:
    """Given fitted HistGradientBoostingRegressors, export and reload with <= 1e-12 parity."""
    x_train, y_train, x_test, feature_names = _make_synthetic_regression_dataset(seed=202)
    quantiles = (0.10, 0.50, 0.90)
    models = {
        q: HistGradientBoostingRegressor(
            loss="quantile",
            quantile=q,
            max_iter=30,
            max_depth=4,
            learning_rate=0.1,
            min_samples_leaf=10,
            early_stopping=False,
            random_state=29,
        ).fit(x_train, y_train)
        for q in quantiles
    }
    conformal_offsets = {"cqr_upper_offset": 0.015}
    h4_envelope = _make_h4_envelope(x_train, feature_names)

    bundle_dir = tmp_path / "advisor_hgbr_v1"
    export_advisor_v1_bundle(
        quantile_models=models,
        feature_names=feature_names,
        conformal_offsets=conformal_offsets,
        h4_envelope=h4_envelope,
        output_dir=bundle_dir,
        model_name="terraroute-wave2d-hgbr-test",
    )

    verified = load_and_verify_advisor_v1_bundle(bundle_dir)
    bundle_preds = verified.predict_quantiles(x_test)
    for col_idx, q in enumerate(quantiles):
        sklearn_pred = models[q].predict(x_test)
        max_abs_diff = float(np.max(np.abs(bundle_preds[:, col_idx] - sklearn_pred)))
        assert max_abs_diff <= 1e-12, f"HGBR q={q} max_abs_diff={max_abs_diff}"


def test_bundle_tamper_detection_fails_closed(tmp_path: Path) -> None:
    """Tampering with model_spec.json, manifest.json, or paths must fail closed."""
    x_train, y_train, _, feature_names = _make_synthetic_regression_dataset(seed=303)
    models = {
        0.50: GradientBoostingRegressor(
            loss="quantile", alpha=0.50, n_estimators=10, max_depth=2, random_state=3
        ).fit(x_train, y_train)
    }
    bundle_dir = tmp_path / "advisor_tamper"
    export_advisor_v1_bundle(
        quantile_models=models,
        feature_names=feature_names,
        conformal_offsets={"cqr_upper_offset": 0.01},
        h4_envelope=_make_h4_envelope(x_train, feature_names),
        output_dir=bundle_dir,
    )

    # 1. Tamper with model_spec.json content.
    spec_path = bundle_dir / "model_spec.json"
    original_spec = spec_path.read_text(encoding="utf-8")
    spec_path.write_text(original_spec + " ", encoding="utf-8")
    with pytest.raises(BundleIntegrityError, match="SHA-256"):
        load_and_verify_advisor_v1_bundle(bundle_dir)
    spec_path.write_text(original_spec, encoding="utf-8")

    # 2. Tamper with manifest.json conformal offset without updating sha256_digest.
    manifest_path = bundle_dir / "manifest.json"
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_data["conformal_offsets"]["cqr_upper_offset"] = 999.0
    manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")
    with pytest.raises(BundleIntegrityError, match="manifest"):
        load_and_verify_advisor_v1_bundle(bundle_dir)

    # 3. Missing model_spec.json after restoring manifest.
    manifest_data["conformal_offsets"]["cqr_upper_offset"] = 0.01
    manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")
    spec_path.unlink()
    with pytest.raises(BundleIntegrityError):
        load_and_verify_advisor_v1_bundle(bundle_dir)


def test_bundle_input_validation_errors(tmp_path: Path) -> None:
    """Invalid feature dimensions or malformed manifest paths are refused."""
    x_train, y_train, _, feature_names = _make_synthetic_regression_dataset(seed=404)
    models = {
        0.50: GradientBoostingRegressor(
            loss="quantile", alpha=0.50, n_estimators=5, max_depth=2, random_state=4
        ).fit(x_train, y_train)
    }
    bundle_dir = tmp_path / "advisor_validate"
    export_advisor_v1_bundle(
        quantile_models=models,
        feature_names=feature_names,
        conformal_offsets={"cqr_upper_offset": 0.01},
        h4_envelope=_make_h4_envelope(x_train, feature_names),
        output_dir=bundle_dir,
    )
    verified = load_and_verify_advisor_v1_bundle(bundle_dir)

    with pytest.raises(ValueError, match="feature"):
        verified.predict_quantiles(np.zeros((4, len(feature_names) + 1)))

    with pytest.raises(ValueError, match="quantile"):
        export_advisor_v1_bundle(
            quantile_models={},
            feature_names=feature_names,
            conformal_offsets={},
            h4_envelope=_make_h4_envelope(x_train, feature_names),
            output_dir=tmp_path / "empty_quantiles",
        )


def test_h6b_cerfacs_and_mira_registry() -> None:
    """Registry pins canonical Zenodo DOIs for CERFACS and MIRA ESMF Mesh suites."""
    assert EXTERNAL_BENCHMARK_SUITES["cerfacs"]["doi"] == "10.5281/zenodo.5343166"
    assert EXTERNAL_BENCHMARK_SUITES["mira"]["doi"] == "10.5281/zenodo.5518065"
    assert EXTERNAL_BENCHMARK_SUITES["cerfacs"]["topology"] == "esmf_mesh"
    assert EXTERNAL_BENCHMARK_SUITES["mira"]["topology"] == "esmf_mesh"


def _make_h6b_predictions_and_reference() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build synthetic blind predictions and held-out reference errors for H6b tests."""
    predictions = pd.DataFrame(
        [
            # Case 1: TerraRoute correctly picks conservative (lowest actual error)
            {
                "case_id": "mesh_001",
                "method": "bilinear",
                "pred_q10": 0.08,
                "pred_q50": 0.12,
                "pred_q90": 0.16,
                "cqr_upper": 0.18,
                "in_envelope": True,
            },
            {
                "case_id": "mesh_001",
                "method": "conservative",
                "pred_q10": 0.03,
                "pred_q50": 0.05,
                "pred_q90": 0.08,
                "cqr_upper": 0.09,
                "in_envelope": True,
            },
            {
                "case_id": "mesh_001",
                "method": "nearest",
                "pred_q10": 0.18,
                "pred_q50": 0.24,
                "pred_q90": 0.30,
                "cqr_upper": 0.33,
                "in_envelope": True,
            },
            # Case 2: TerraRoute picks bilinear (oracle is bilinear)
            {
                "case_id": "mesh_002",
                "method": "bilinear",
                "pred_q10": 0.04,
                "pred_q50": 0.06,
                "pred_q90": 0.09,
                "cqr_upper": 0.11,
                "in_envelope": True,
            },
            {
                "case_id": "mesh_002",
                "method": "conservative",
                "pred_q10": 0.09,
                "pred_q50": 0.13,
                "pred_q90": 0.17,
                "cqr_upper": 0.19,
                "in_envelope": True,
            },
            {
                "case_id": "mesh_002",
                "method": "nearest",
                "pred_q10": 0.15,
                "pred_q50": 0.21,
                "pred_q90": 0.28,
                "cqr_upper": 0.31,
                "in_envelope": False,
            },
        ]
    )
    reference = pd.DataFrame(
        [
            {"case_id": "mesh_001", "method": "bilinear", "actual_error": 0.13},
            {"case_id": "mesh_001", "method": "conservative", "actual_error": 0.06},
            {"case_id": "mesh_001", "method": "nearest", "actual_error": 0.25},
            {"case_id": "mesh_002", "method": "bilinear", "actual_error": 0.07},
            {"case_id": "mesh_002", "method": "conservative", "actual_error": 0.14},
            {"case_id": "mesh_002", "method": "nearest", "actual_error": 0.35},
        ]
    )
    return predictions, reference


@pytest.mark.parametrize(
    ("suite_name", "expected_doi"),
    [
        ("cerfacs", "10.5281/zenodo.5343166"),
        ("mira", "10.5281/zenodo.5518065"),
    ],
)
def test_h6b_blind_commitment_and_evaluation_lifecycle_bdd(
    tmp_path: Path, suite_name: str, expected_doi: str
) -> None:
    """Given blind predictions, freezing hashes them and evaluation verifies before scoring."""
    predictions_df, reference_df = _make_h6b_predictions_and_reference()
    commitment_dir = tmp_path / f"h6b_{suite_name}"

    record = freeze_blind_predictions(predictions_df, suite_name, commitment_dir)
    assert record.suite_name == suite_name
    assert record.suite_doi == expected_doi
    assert record.predictions_path.is_file()
    assert record.sha256_path.is_file()
    assert record.commitment_path.is_file()
    assert record.row_count == len(predictions_df)
    assert record.case_count == 2

    result = evaluate_blind_commitment(record.commitment_path, reference_df)
    assert result.suite_name == suite_name
    assert result.suite_doi == expected_doi
    assert result.predictions_sha256 == record.predictions_sha256
    assert result.n_cases == 2
    assert result.n_rows == 6
    assert result.oracle_hit_rate == pytest.approx(1.0)
    assert result.mean_regret == pytest.approx(0.0)
    assert result.routing_skill == pytest.approx(1.0)
    # 5 of 6 rows satisfy actual_error <= cqr_upper (mesh_002/nearest has 0.35 > 0.31, OOD)
    assert result.cqr_upper_coverage == pytest.approx(5.0 / 6.0)
    # All 5 in-envelope rows are covered by cqr_upper
    assert result.in_envelope_cqr_coverage == pytest.approx(1.0)
    assert result.central_interval_coverage == pytest.approx(5.0 / 6.0)


def test_h6b_tampered_commitment_refused_fail_closed(tmp_path: Path) -> None:
    """Modifying predictions.parquet, predictions.sha256, or manifest fails closed."""
    predictions_df, reference_df = _make_h6b_predictions_and_reference()
    commitment_dir = tmp_path / "h6b_tamper"
    record = freeze_blind_predictions(predictions_df, "cerfacs", commitment_dir)

    # 1. Tamper with predictions.parquet
    tampered_df = predictions_df.copy()
    tampered_df.loc[0, "pred_q50"] = 0.0001
    tampered_df.to_parquet(record.predictions_path, index=False)
    with pytest.raises(CommitmentIntegrityError, match="SHA-256"):
        evaluate_blind_commitment(record.commitment_path, reference_df)

    # Re-freeze into a clean directory to test .sha256 and manifest tampering
    dir2 = tmp_path / "h6b_tamper_sha"
    record2 = freeze_blind_predictions(predictions_df, "mira", dir2)
    record2.sha256_path.write_text("0" * 64 + "  predictions.parquet\n", encoding="utf-8")
    with pytest.raises(CommitmentIntegrityError, match="predictions.sha256"):
        evaluate_blind_commitment(record2.commitment_path, reference_df)

    dir3 = tmp_path / "h6b_tamper_manifest"
    record3 = freeze_blind_predictions(predictions_df, "mira", dir3)
    manifest_data = json.loads(record3.commitment_path.read_text(encoding="utf-8"))
    manifest_data["row_count"] = 999
    record3.commitment_path.write_text(json.dumps(manifest_data), encoding="utf-8")
    with pytest.raises(CommitmentIntegrityError, match="manifest"):
        evaluate_blind_commitment(record3.commitment_path, reference_df)


def test_h6b_refuses_reference_leakage_overwrite_and_unknown_suite(tmp_path: Path) -> None:
    """Blindness guard, immutability guard, and suite allowlist fail closed."""
    predictions_df, _ = _make_h6b_predictions_and_reference()

    # Unknown suite refused
    with pytest.raises(ValueError, match="suite"):
        freeze_blind_predictions(predictions_df, "unknown_suite", tmp_path / "bad_suite")

    # Reference leakage refused
    leaked_df = predictions_df.copy()
    leaked_df["actual_error"] = 0.05
    with pytest.raises(ValueError, match="reference"):
        freeze_blind_predictions(leaked_df, "cerfacs", tmp_path / "leaked")

    # Overwriting an existing frozen commitment refused
    target_dir = tmp_path / "immutable"
    freeze_blind_predictions(predictions_df, "cerfacs", target_dir)
    with pytest.raises(FileExistsError):
        freeze_blind_predictions(predictions_df, "cerfacs", target_dir)
