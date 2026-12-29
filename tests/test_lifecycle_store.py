"""Unit, integration, BDD, and regression tests for ``terraroute.lifecycle.store``.

Covers versioned artifact snapshotting, SHA-256 provenance verification,
safe JSON/NPZ/bytes weight serialization (no pickle), atomic pointer updates,
tamper detection, rollback, and structured JSON logging.
"""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path

import numpy as np
import pytest

from terraroute.lifecycle.store import (
    ArtifactIntegrityError,
    ConformalThresholds,
    FeatureSchema,
    FeatureSpec,
    SnapshotNotFoundError,
    VersionedArtifactStore,
)
from terraroute.logging_utils import configure_structured_logging


def _sample_schema() -> FeatureSchema:
    return FeatureSchema(
        schema_version="0.8",
        features=(
            FeatureSpec(name="scale_ratio", dtype="float64", units="dimensionless"),
            FeatureSpec(name="gradient_l2", dtype="float64", units="mm/km"),
            FeatureSpec(name="wet_fraction", dtype="float64", units="fraction"),
        ),
        metadata={"estate": "tier_a_spectral"},
    )


def _sample_thresholds() -> ConformalThresholds:
    return ConformalThresholds(
        alpha=0.10,
        delta=0.05,
        conformal_radius=0.18,
        selective_margin=0.07,
        per_level_margins={"tol_0": 0.05, "tol_1": 0.09},
        calibration_unit="config_id",
        calibration_count=64,
    )


def _sample_dataset_manifest() -> dict[str, object]:
    return {
        "dataset_id": "tier_a_v08_20261229",
        "row_count": 1200,
        "config_count": 120,
        "sha256": "a" * 64,
    }


def test_save_and_load_json_snapshot_roundtrip(tmp_path: Path) -> None:
    """Given a new store, saving and loading a JSON-weights snapshot preserves all fields."""
    store = VersionedArtifactStore(tmp_path / "store")
    manifest = store.save_snapshot(
        version_id="v001",
        dataset_manifest=_sample_dataset_manifest(),
        feature_schema=_sample_schema(),
        conformal_thresholds=_sample_thresholds(),
        weights={"coef": [0.1, -0.2, 0.3], "intercept": 0.05},
        weights_format="json",
        model_family="linear_ridge",
        tags={"stage": "shadow"},
    )

    assert manifest.version_id == "v001"
    assert len(manifest.manifest_sha256) == 64
    assert store.list_versions() == ("v001",)
    assert store.get_active_version() is None

    loaded = store.load_snapshot("v001", verify=True)
    assert loaded.manifest.manifest_sha256 == manifest.manifest_sha256
    assert loaded.dataset_manifest["dataset_id"] == "tier_a_v08_20261229"
    assert loaded.feature_schema.schema_version == "0.8"
    assert [f.name for f in loaded.feature_schema.features] == [
        "scale_ratio",
        "gradient_l2",
        "wet_fraction",
    ]
    assert loaded.conformal_thresholds.alpha == pytest.approx(0.10)
    assert loaded.conformal_thresholds.selective_margin == pytest.approx(0.07)
    assert loaded.weights_format == "json"
    assert loaded.weights == {"coef": [0.1, -0.2, 0.3], "intercept": 0.05}


def test_save_and_load_npz_weights_without_pickle(tmp_path: Path) -> None:
    """NPZ weights serialize and reload safely with allow_pickle=False."""
    store = VersionedArtifactStore(tmp_path / "store")
    arrays = {
        "layer1_w": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        "layer1_b": np.array([0.5, -0.5], dtype=np.float32),
    }
    store.save_snapshot(
        version_id="v_npz",
        dataset_manifest=_sample_dataset_manifest(),
        feature_schema=_sample_schema(),
        conformal_thresholds=_sample_thresholds(),
        weights=arrays,
        weights_format="npz",
        model_family="mlp",
    )

    loaded = store.load_snapshot("v_npz", verify=True)
    assert loaded.weights_format == "npz"
    assert isinstance(loaded.weights, dict)
    np.testing.assert_allclose(loaded.weights["layer1_w"], arrays["layer1_w"])
    np.testing.assert_allclose(loaded.weights["layer1_b"], arrays["layer1_b"])


def test_save_and_load_raw_bytes_weights(tmp_path: Path) -> None:
    """Opaque binary weights (e.g. safetensors bytes) round-trip with SHA-256 verification."""
    store = VersionedArtifactStore(tmp_path / "store")
    raw = b"\x00\x01\x02terraroute-weights-v1\xff"
    store.save_snapshot(
        version_id="v_bytes",
        dataset_manifest=_sample_dataset_manifest(),
        feature_schema=_sample_schema(),
        conformal_thresholds=_sample_thresholds(),
        weights=raw,
        weights_format="bytes",
    )

    loaded = store.load_snapshot("v_bytes", verify=True)
    assert loaded.weights_format == "bytes"
    assert loaded.weights == raw


def test_tampered_artifact_raises_integrity_error(tmp_path: Path) -> None:
    """Regression: modifying any snapshotted artifact file must fail SHA-256 verification."""
    store = VersionedArtifactStore(tmp_path / "store")
    store.save_snapshot(
        version_id="v_tamper",
        dataset_manifest=_sample_dataset_manifest(),
        feature_schema=_sample_schema(),
        conformal_thresholds=_sample_thresholds(),
        weights={"w": [1.0, 2.0]},
        weights_format="json",
    )

    weights_path = tmp_path / "store" / "versions" / "v_tamper" / "weights.json"
    weights_path.write_text('{"w": [999.0, 2.0]}', encoding="utf-8")

    with pytest.raises(ArtifactIntegrityError, match="SHA-256 mismatch"):
        store.verify_snapshot("v_tamper")

    with pytest.raises(ArtifactIntegrityError, match="SHA-256 mismatch"):
        store.load_snapshot("v_tamper", verify=True)


def test_tampered_manifest_raises_integrity_error(tmp_path: Path) -> None:
    """Regression: modifying snapshot_manifest.json directly must fail sidecar SHA-256 check."""
    store = VersionedArtifactStore(tmp_path / "store")
    store.save_snapshot(
        version_id="v_manifest_tamper",
        dataset_manifest=_sample_dataset_manifest(),
        feature_schema=_sample_schema(),
        conformal_thresholds=_sample_thresholds(),
        weights={"w": [1.0]},
        weights_format="json",
    )

    manifest_path = tmp_path / "store" / "versions" / "v_manifest_tamper" / "snapshot_manifest.json"
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw["model_family"] = "tampered_model"
    manifest_path.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(ArtifactIntegrityError, match="manifest"):
        store.verify_snapshot("v_manifest_tamper")


def test_active_pointer_promotion_and_rollback_bdd(tmp_path: Path) -> None:
    """BDD: Given v1 active and v2 promoted, rolling back restores v1 and preserves history."""
    stream = io.StringIO()
    logger = configure_structured_logging(
        "terraroute.test.lifecycle.store",
        level=logging.INFO,
        stream=stream,
        trace_id="trace-store-bdd",
    )
    store = VersionedArtifactStore(tmp_path / "store", logger=logger)

    store.save_snapshot(
        version_id="v1",
        dataset_manifest=_sample_dataset_manifest(),
        feature_schema=_sample_schema(),
        conformal_thresholds=_sample_thresholds(),
        weights={"w": [1.0]},
        set_active=True,
        reason="initial_champion",
    )
    assert store.get_active_version() == "v1"

    store.save_snapshot(
        version_id="v2",
        dataset_manifest=_sample_dataset_manifest(),
        feature_schema=_sample_schema(),
        conformal_thresholds=_sample_thresholds(),
        weights={"w": [2.0]},
        parent_version_id="v1",
    )
    pointer = store.set_active_version("v2", reason="promoted_challenger", actor="harness")
    assert pointer.active_version_id == "v2"
    assert len(pointer.history) == 2

    rolled = store.rollback(reason="post_deploy_regression", actor="harness")
    assert rolled.active_version_id == "v1"
    assert store.get_active_version() == "v1"
    assert len(rolled.history) == 3

    records = [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]
    events = [rec.get("event") for rec in records]
    assert "lifecycle.store.snapshot_saved" in events
    assert "lifecycle.store.active_updated" in events
    assert "lifecycle.store.rollback" in events
    assert all(rec.get("trace_id") == "trace-store-bdd" for rec in records)


def test_store_rejects_invalid_version_id_and_duplicates(tmp_path: Path) -> None:
    """Path traversal version IDs and duplicate overwrites are rejected."""
    store = VersionedArtifactStore(tmp_path / "store")
    with pytest.raises(ValueError, match="version_id"):
        store.save_snapshot(
            version_id="../escape",
            dataset_manifest=_sample_dataset_manifest(),
            feature_schema=_sample_schema(),
            conformal_thresholds=_sample_thresholds(),
            weights={"w": [1.0]},
        )

    store.save_snapshot(
        version_id="v_dup",
        dataset_manifest=_sample_dataset_manifest(),
        feature_schema=_sample_schema(),
        conformal_thresholds=_sample_thresholds(),
        weights={"w": [1.0]},
    )
    with pytest.raises(FileExistsError):
        store.save_snapshot(
            version_id="v_dup",
            dataset_manifest=_sample_dataset_manifest(),
            feature_schema=_sample_schema(),
            conformal_thresholds=_sample_thresholds(),
            weights={"w": [2.0]},
        )

    with pytest.raises(SnapshotNotFoundError):
        store.load_snapshot("does_not_exist")
