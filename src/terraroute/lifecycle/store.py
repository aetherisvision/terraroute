"""Versioned artifact store with SHA-256 provenance and atomic pointer updates.

Provides an engine-agnostic, local-filesystem artifact store for TerraRoute
lifecycle snapshots. Each immutable version directory captures four required
artifacts:

1. ``dataset_manifest.json`` — dataset provenance, counts, and checksums.
2. ``feature_schema.json`` — ordered feature schema (Schema 0.8+ compatible).
3. ``conformal_thresholds.json`` — conformal calibration parameters and margins.
4. ``weights.<ext>`` — fitted model weights serialized safely as ``json``,
   compressed NumPy ``npz`` (loaded strictly with ``allow_pickle=False``), or
   opaque ``bytes`` (such as safetensors payloads).

Every artifact file is SHA-256 digested into ``snapshot_manifest.json``, which
is itself accompanied by ``snapshot_manifest.json.sha256``. Writes stage into
a temporary sibling directory and promote atomically via :func:`os.replace` /
:meth:`pathlib.Path.rename`; active-version pointer updates and rollbacks use
atomic file replacement on ``active.json``. Raw ``pickle`` deserialization is
never used.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

WeightsFormat = Literal["json", "npz", "bytes"]

_VERSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_WEIGHTS_FILENAME: dict[WeightsFormat, str] = {
    "json": "weights.json",
    "npz": "weights.npz",
    "bytes": "weights.bin",
}
_CANONICAL_JSON_SEPARATORS = (",", ":")


class ArtifactStoreError(RuntimeError):
    """Base error raised by :class:`VersionedArtifactStore` operations."""


class ArtifactIntegrityError(ArtifactStoreError):
    """Raised when a snapshot manifest or artifact fails SHA-256 verification."""


class SnapshotNotFoundError(ArtifactStoreError):
    """Raised when a requested snapshot version does not exist in the store."""


def _utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(tz=UTC).isoformat()


def _canonical_json_bytes(payload: Any) -> bytes:
    """Serialize ``payload`` into deterministic canonical UTF-8 JSON bytes."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=_CANONICAL_JSON_SEPARATORS,
        allow_nan=False,
    ).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    """Return the lowercase hex SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> tuple[str, int]:
    """Return ``(sha256_hex, size_bytes)`` streamed from ``path``."""
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _validate_version_id(version_id: str) -> str:
    """Validate that ``version_id`` is a safe single-segment identifier."""
    if not isinstance(version_id, str) or not _VERSION_ID_RE.match(version_id):
        raise ValueError(
            f"invalid version_id {version_id!r}: must match {_VERSION_ID_RE.pattern}"
        )
    if version_id in (".", ".."):
        raise ValueError(f"invalid version_id {version_id!r}")
    return version_id


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    """Atomically write ``payload`` to ``target`` via a sibling temporary file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class FeatureSpec:
    """Schema specification for a single pre-execution model feature.

    Attributes:
        name: Unique feature column name.
        dtype: Expected data type string (for example ``"float64"``).
        units: Optional physical units string (for example ``"mm/km"``).
        nullable: Whether missing/null values are permitted for this feature.
    """

    name: str
    dtype: str
    units: str | None = None
    nullable: bool = False

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("FeatureSpec.name must be non-empty")
        if not self.dtype or not self.dtype.strip():
            raise ValueError("FeatureSpec.dtype must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        """Convert this feature specification into a JSON-serializable dict."""
        return {
            "name": self.name,
            "dtype": self.dtype,
            "units": self.units,
            "nullable": self.nullable,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FeatureSpec:
        """Reconstruct a :class:`FeatureSpec` from a decoded JSON mapping."""
        return cls(
            name=str(data["name"]),
            dtype=str(data["dtype"]),
            units=None if data.get("units") is None else str(data["units"]),
            nullable=bool(data.get("nullable", False)),
        )


@dataclass(frozen=True)
class FeatureSchema:
    """Ordered feature schema attached to a versioned model snapshot.

    Attributes:
        schema_version: Contract version string (for example ``"0.8"``).
        features: Ordered tuple of :class:`FeatureSpec` entries.
        metadata: Optional auxiliary schema metadata.
    """

    schema_version: str
    features: tuple[FeatureSpec, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.schema_version or not self.schema_version.strip():
            raise ValueError("FeatureSchema.schema_version must be non-empty")
        if not self.features:
            raise ValueError("FeatureSchema.features must contain at least one feature")
        names = [spec.name for spec in self.features]
        if len(set(names)) != len(names):
            raise ValueError("FeatureSchema feature names must be unique")

    def to_dict(self) -> dict[str, Any]:
        """Convert this feature schema into a JSON-serializable dict."""
        return {
            "schema_version": self.schema_version,
            "features": [spec.to_dict() for spec in self.features],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FeatureSchema:
        """Reconstruct a :class:`FeatureSchema` from a decoded JSON mapping."""
        raw_features = data.get("features", ())
        return cls(
            schema_version=str(data["schema_version"]),
            features=tuple(FeatureSpec.from_dict(item) for item in raw_features),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True)
class ConformalThresholds:
    """Conformal calibration thresholds and risk-control margins for a snapshot.

    Attributes:
        alpha: Nominal miscoverage or risk level in ``(0, 1)``.
        delta: Confidence or drift tolerance slack in ``[0, 1 - alpha)``.
        conformal_radius: Optional calibrated conformal interval radius.
        selective_margin: Optional selective-risk / CRC margin in log units.
        per_level_margins: Optional mapping of tolerance level name to margin.
        calibration_unit: Unit of exchangeability (default ``"config_id"``).
        calibration_count: Number of calibration units used to fit thresholds.
        metadata: Optional auxiliary calibration provenance.
    """

    alpha: float
    delta: float = 0.05
    conformal_radius: float | None = None
    selective_margin: float | None = None
    per_level_margins: dict[str, float] = field(default_factory=dict)
    calibration_unit: str = "config_id"
    calibration_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not (math.isfinite(self.alpha) and 0.0 < self.alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")
        if not (math.isfinite(self.delta) and 0.0 <= self.delta < 1.0 - self.alpha):
            raise ValueError(f"delta must be in [0, 1 - alpha), got {self.delta}")
        if self.conformal_radius is not None and (
            not math.isfinite(self.conformal_radius) or self.conformal_radius < 0.0
        ):
            raise ValueError(
                f"conformal_radius must be finite and non-negative, got {self.conformal_radius}"
            )
        if self.selective_margin is not None and not math.isfinite(self.selective_margin):
            raise ValueError(
                f"selective_margin must be finite, got {self.selective_margin}"
            )
        if self.calibration_count < 0:
            raise ValueError(f"calibration_count must be >= 0, got {self.calibration_count}")
        for level, margin in self.per_level_margins.items():
            if not math.isfinite(margin):
                raise ValueError(f"per_level_margins[{level!r}] must be finite, got {margin}")

    def to_dict(self) -> dict[str, Any]:
        """Convert thresholds into a JSON-serializable dict."""
        return {
            "alpha": float(self.alpha),
            "delta": float(self.delta),
            "conformal_radius": (
                None if self.conformal_radius is None else float(self.conformal_radius)
            ),
            "selective_margin": (
                None if self.selective_margin is None else float(self.selective_margin)
            ),
            "per_level_margins": {str(k): float(v) for k, v in self.per_level_margins.items()},
            "calibration_unit": self.calibration_unit,
            "calibration_count": int(self.calibration_count),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ConformalThresholds:
        """Reconstruct :class:`ConformalThresholds` from a decoded JSON mapping."""
        return cls(
            alpha=float(data["alpha"]),
            delta=float(data.get("delta", 0.05)),
            conformal_radius=(
                None if data.get("conformal_radius") is None else float(data["conformal_radius"])
            ),
            selective_margin=(
                None if data.get("selective_margin") is None else float(data["selective_margin"])
            ),
            per_level_margins={
                str(k): float(v) for k, v in dict(data.get("per_level_margins", {})).items()
            },
            calibration_unit=str(data.get("calibration_unit", "config_id")),
            calibration_count=int(data.get("calibration_count", 0)),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True)
class ArtifactDigest:
    """SHA-256 provenance record for a single file inside a snapshot."""

    relative_path: str
    sha256: str
    size_bytes: int
    format: str

    def to_dict(self) -> dict[str, Any]:
        """Convert digest metadata into a JSON-serializable dict."""
        return {
            "relative_path": self.relative_path,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "format": self.format,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ArtifactDigest:
        """Reconstruct :class:`ArtifactDigest` from a decoded JSON mapping."""
        return cls(
            relative_path=str(data["relative_path"]),
            sha256=str(data["sha256"]),
            size_bytes=int(data["size_bytes"]),
            format=str(data["format"]),
        )


@dataclass(frozen=True)
class SnapshotManifest:
    """Immutable provenance manifest describing one versioned snapshot."""

    version_id: str
    created_at_utc: str
    parent_version_id: str | None
    model_family: str
    weights_format: WeightsFormat
    artifacts: dict[str, ArtifactDigest]
    tags: dict[str, str] = field(default_factory=dict)
    manifest_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize the manifest body (excluding self-hash) for canonical hashing."""
        return {
            "schema": "terraroute-lifecycle-snapshot/1",
            "version_id": self.version_id,
            "created_at_utc": self.created_at_utc,
            "parent_version_id": self.parent_version_id,
            "model_family": self.model_family,
            "weights_format": self.weights_format,
            "artifacts": {k: v.to_dict() for k, v in sorted(self.artifacts.items())},
            "tags": dict(sorted(self.tags.items())),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, manifest_sha256: str) -> SnapshotManifest:
        """Reconstruct a :class:`SnapshotManifest` from decoded JSON and its hash."""
        weights_format = str(data["weights_format"])
        if weights_format not in _WEIGHTS_FILENAME:
            raise ArtifactIntegrityError(
                f"unsupported weights_format in manifest: {weights_format}"
            )
        artifacts = {
            str(k): ArtifactDigest.from_dict(v) for k, v in dict(data["artifacts"]).items()
        }
        parent = data.get("parent_version_id")
        return cls(
            version_id=str(data["version_id"]),
            created_at_utc=str(data["created_at_utc"]),
            parent_version_id=None if parent is None else str(parent),
            model_family=str(data["model_family"]),
            weights_format=weights_format,  # type: ignore[arg-type]
            artifacts=artifacts,
            tags={str(k): str(v) for k, v in dict(data.get("tags", {})).items()},
            manifest_sha256=manifest_sha256,
        )


@dataclass(frozen=True)
class SnapshotRecord:
    """Integrity-verified snapshot payload loaded from :class:`VersionedArtifactStore`."""

    manifest: SnapshotManifest
    dataset_manifest: dict[str, Any]
    feature_schema: FeatureSchema
    conformal_thresholds: ConformalThresholds
    weights: dict[str, Any] | dict[str, np.ndarray] | bytes
    weights_format: WeightsFormat


@dataclass(frozen=True)
class ActivePointer:
    """Current active/champion version pointer and append-only transition history."""

    active_version_id: str
    updated_at_utc: str
    reason: str
    actor: str
    history: tuple[dict[str, str], ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize active pointer state to a JSON-serializable dict."""
        return {
            "active_version_id": self.active_version_id,
            "updated_at_utc": self.updated_at_utc,
            "reason": self.reason,
            "actor": self.actor,
            "history": [dict(entry) for entry in self.history],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ActivePointer:
        """Reconstruct :class:`ActivePointer` from decoded JSON."""
        raw_history = data.get("history", ())
        return cls(
            active_version_id=str(data["active_version_id"]),
            updated_at_utc=str(data["updated_at_utc"]),
            reason=str(data["reason"]),
            actor=str(data["actor"]),
            history=tuple({str(k): str(v) for k, v in entry.items()} for entry in raw_history),
        )


class VersionedArtifactStore:
    """Local-filesystem versioned store with SHA-256 verification and atomic pointers.

    Args:
        root: Directory under which ``versions/`` and ``active.json`` are stored.
        logger: Optional structured logger (defaults to ``terraroute.lifecycle.store``).
    """

    def __init__(self, root: Path | str, *, logger: logging.Logger | None = None) -> None:
        self._root = Path(root)
        self._versions_dir = self._root / "versions"
        self._active_path = self._root / "active.json"
        self._logger = logger or logging.getLogger("terraroute.lifecycle.store")

    @property
    def root(self) -> Path:
        """Return the root directory of this artifact store."""
        return self._root

    def _version_dir(self, version_id: str) -> Path:
        safe_id = _validate_version_id(version_id)
        return self._versions_dir / safe_id

    def _write_weights_file(
        self,
        staging_dir: Path,
        weights: Mapping[str, Any] | bytes,
        weights_format: WeightsFormat,
    ) -> Path:
        """Write weights safely into ``staging_dir`` using only non-pickle formats."""
        if weights_format not in _WEIGHTS_FILENAME:
            raise ValueError(f"unsupported weights_format: {weights_format!r}")
        target = staging_dir / _WEIGHTS_FILENAME[weights_format]

        if weights_format == "json":
            if not isinstance(weights, Mapping):
                raise TypeError("weights_format='json' requires a Mapping")
            target.write_bytes(_canonical_json_bytes(dict(weights)))
        elif weights_format == "npz":
            if not isinstance(weights, Mapping):
                raise TypeError("weights_format='npz' requires a Mapping of array-like values")
            arrays = {str(k): np.asarray(v) for k, v in weights.items()}
            for name, arr in arrays.items():
                if arr.dtype == object:
                    raise ValueError(
                        f"object-dtype array {name!r} is forbidden in npz weights (no pickle)"
                    )
            np.savez_compressed(target, **arrays)
        else:
            if not isinstance(weights, (bytes, bytearray)):
                raise TypeError("weights_format='bytes' requires bytes or bytearray")
            target.write_bytes(bytes(weights))
        return target

    def _read_weights_file(
        self,
        path: Path,
        weights_format: WeightsFormat,
    ) -> dict[str, Any] | dict[str, np.ndarray] | bytes:
        """Read weights from ``path`` without ever invoking ``pickle``."""
        if weights_format == "json":
            return dict(json.loads(path.read_text(encoding="utf-8")))
        if weights_format == "npz":
            with np.load(path, allow_pickle=False) as archive:
                return {key: archive[key].copy() for key in archive.files}
        return path.read_bytes()

    def save_snapshot(
        self,
        *,
        dataset_manifest: Mapping[str, Any],
        feature_schema: FeatureSchema,
        conformal_thresholds: ConformalThresholds,
        weights: Mapping[str, Any] | bytes,
        weights_format: WeightsFormat = "json",
        version_id: str | None = None,
        model_family: str = "terraroute",
        parent_version_id: str | None = None,
        tags: Mapping[str, str] | None = None,
        set_active: bool = False,
        actor: str = "system",
        reason: str = "snapshot_saved",
    ) -> SnapshotManifest:
        """Atomically persist an immutable versioned snapshot with SHA-256 digests.

        Args:
            dataset_manifest: Mapping describing training/calibration dataset provenance.
            feature_schema: Ordered :class:`FeatureSchema` contract.
            conformal_thresholds: Calibrated :class:`ConformalThresholds`.
            weights: Model weights payload matching ``weights_format``.
            weights_format: Safe serialization format (``"json"``, ``"npz"``, or ``"bytes"``).
            version_id: Optional explicit version identifier; auto-generated when omitted.
            model_family: Model family label (for example ``"gbr"`` or ``"gam"``).
            parent_version_id: Optional parent snapshot ID in the lineage chain.
            tags: Optional string metadata tags.
            set_active: When True, atomically promotes this snapshot to active after save.
            actor: Actor name recorded in logs and active pointer history.
            reason: Human-readable reason recorded when ``set_active=True``.

        Returns:
            The persisted :class:`SnapshotManifest` with populated ``manifest_sha256``.

        Raises:
            FileExistsError: If ``version_id`` already exists in the store.
            ValueError: If ``version_id`` or artifact parameters are invalid.
        """
        self._versions_dir.mkdir(parents=True, exist_ok=True)
        resolved_id = (
            _validate_version_id(version_id)
            if version_id is not None
            else datetime.now(tz=UTC).strftime("v%Y%m%dT%H%M%S%fZ")
        )
        if parent_version_id is not None:
            _validate_version_id(parent_version_id)

        final_dir = self._version_dir(resolved_id)
        if final_dir.exists():
            raise FileExistsError(f"snapshot version {resolved_id!r} already exists")

        staging_dir = Path(
            tempfile.mkdtemp(dir=self._versions_dir, prefix=f".stage-{resolved_id}-")
        )
        try:
            dataset_path = staging_dir / "dataset_manifest.json"
            dataset_path.write_bytes(_canonical_json_bytes(dict(dataset_manifest)))

            schema_path = staging_dir / "feature_schema.json"
            schema_path.write_bytes(_canonical_json_bytes(feature_schema.to_dict()))

            thresholds_path = staging_dir / "conformal_thresholds.json"
            thresholds_path.write_bytes(_canonical_json_bytes(conformal_thresholds.to_dict()))

            weights_path = self._write_weights_file(staging_dir, weights, weights_format)

            artifact_files: dict[str, tuple[Path, str]] = {
                "dataset_manifest": (dataset_path, "json"),
                "feature_schema": (schema_path, "json"),
                "conformal_thresholds": (thresholds_path, "json"),
                "weights": (weights_path, weights_format),
            }
            digests: dict[str, ArtifactDigest] = {}
            for key, (path, fmt) in artifact_files.items():
                sha, size = _sha256_file(path)
                digests[key] = ArtifactDigest(
                    relative_path=path.name,
                    sha256=sha,
                    size_bytes=size,
                    format=fmt,
                )

            manifest = SnapshotManifest(
                version_id=resolved_id,
                created_at_utc=_utc_now_iso(),
                parent_version_id=parent_version_id,
                model_family=model_family,
                weights_format=weights_format,
                artifacts=digests,
                tags={str(k): str(v) for k, v in (tags or {}).items()},
            )
            manifest_bytes = _canonical_json_bytes(manifest.to_dict())
            manifest_sha = _sha256_bytes(manifest_bytes)
            (staging_dir / "snapshot_manifest.json").write_bytes(manifest_bytes)
            (staging_dir / "snapshot_manifest.json.sha256").write_text(
                f"{manifest_sha}  snapshot_manifest.json\n",
                encoding="utf-8",
            )

            staging_dir.rename(final_dir)
        except Exception:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise

        committed = SnapshotManifest(
            version_id=manifest.version_id,
            created_at_utc=manifest.created_at_utc,
            parent_version_id=manifest.parent_version_id,
            model_family=manifest.model_family,
            weights_format=manifest.weights_format,
            artifacts=manifest.artifacts,
            tags=manifest.tags,
            manifest_sha256=manifest_sha,
        )
        self._logger.info(
            "Saved lifecycle snapshot %s",
            resolved_id,
            extra={
                "event": "lifecycle.store.snapshot_saved",
                "version_id": resolved_id,
                "parent_version_id": parent_version_id,
                "model_family": model_family,
                "weights_format": weights_format,
                "manifest_sha256": manifest_sha,
                "actor": actor,
            },
        )
        if set_active:
            self.set_active_version(resolved_id, reason=reason, actor=actor)
        return committed

    def verify_snapshot(self, version_id: str) -> SnapshotManifest:
        """Verify SHA-256 digests of the snapshot manifest and every artifact file.

        Args:
            version_id: Snapshot version identifier to verify.

        Returns:
            Verified :class:`SnapshotManifest`.

        Raises:
            SnapshotNotFoundError: If ``version_id`` does not exist.
            ArtifactIntegrityError: If any file is missing, truncated, or tampered with.
        """
        version_dir = self._version_dir(version_id)
        if not version_dir.is_dir():
            raise SnapshotNotFoundError(f"snapshot {version_id!r} not found")

        manifest_path = version_dir / "snapshot_manifest.json"
        sidecar_path = version_dir / "snapshot_manifest.json.sha256"
        if not manifest_path.is_file() or not sidecar_path.is_file():
            raise ArtifactIntegrityError(
                f"snapshot {version_id!r} is missing manifest or sidecar SHA-256 file"
            )

        expected_line = sidecar_path.read_text(encoding="utf-8").strip()
        expected_manifest_sha = expected_line.split()[0] if expected_line else ""
        manifest_bytes = manifest_path.read_bytes()
        actual_manifest_sha = _sha256_bytes(manifest_bytes)
        if actual_manifest_sha != expected_manifest_sha:
            raise ArtifactIntegrityError(
                f"snapshot {version_id!r} manifest SHA-256 mismatch: "
                f"expected {expected_manifest_sha}, got {actual_manifest_sha}"
            )

        try:
            decoded = json.loads(manifest_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ArtifactIntegrityError(
                f"snapshot {version_id!r} manifest is corrupt JSON"
            ) from exc

        manifest = SnapshotManifest.from_dict(decoded, manifest_sha256=actual_manifest_sha)
        if manifest.version_id != version_id:
            raise ArtifactIntegrityError(
                f"snapshot directory {version_id!r} does not match manifest version_id "
                f"{manifest.version_id!r}"
            )

        required_keys = {"dataset_manifest", "feature_schema", "conformal_thresholds", "weights"}
        missing_keys = required_keys - set(manifest.artifacts)
        if missing_keys:
            missing_list = sorted(missing_keys)
            raise ArtifactIntegrityError(
                f"snapshot {version_id!r} manifest missing required artifacts: {missing_list}"
            )

        for key, digest in manifest.artifacts.items():
            artifact_path = (version_dir / digest.relative_path).resolve()
            try:
                artifact_path.relative_to(version_dir.resolve())
            except ValueError as exc:
                raise ArtifactIntegrityError(
                    f"snapshot {version_id!r} artifact {key!r} escapes snapshot directory"
                ) from exc
            if not artifact_path.is_file():
                raise ArtifactIntegrityError(
                    f"snapshot {version_id!r} missing artifact file {digest.relative_path!r}"
                )
            actual_sha, actual_size = _sha256_file(artifact_path)
            if actual_sha != digest.sha256 or actual_size != digest.size_bytes:
                raise ArtifactIntegrityError(
                    f"snapshot {version_id!r} artifact {key!r} SHA-256 mismatch: "
                    f"expected {digest.sha256} ({digest.size_bytes}B), "
                    f"got {actual_sha} ({actual_size}B)"
                )

        return manifest

    def load_snapshot(self, version_id: str, *, verify: bool = True) -> SnapshotRecord:
        """Load a snapshot record from disk, verifying SHA-256 integrity by default.

        Args:
            version_id: Snapshot version identifier to load.
            verify: Whether to run :meth:`verify_snapshot` before deserializing.

        Returns:
            Populated :class:`SnapshotRecord`.
        """
        version_dir = self._version_dir(version_id)
        if verify:
            manifest = self.verify_snapshot(version_id)
        else:
            if not version_dir.is_dir():
                raise SnapshotNotFoundError(f"snapshot {version_id!r} not found")
            manifest_bytes = (version_dir / "snapshot_manifest.json").read_bytes()
            manifest = SnapshotManifest.from_dict(
                json.loads(manifest_bytes.decode("utf-8")),
                manifest_sha256=_sha256_bytes(manifest_bytes),
            )

        dataset_manifest = dict(
            json.loads(
                (version_dir / manifest.artifacts["dataset_manifest"].relative_path).read_text(
                    encoding="utf-8"
                )
            )
        )
        feature_schema = FeatureSchema.from_dict(
            json.loads(
                (version_dir / manifest.artifacts["feature_schema"].relative_path).read_text(
                    encoding="utf-8"
                )
            )
        )
        conformal_thresholds = ConformalThresholds.from_dict(
            json.loads(
                (version_dir / manifest.artifacts["conformal_thresholds"].relative_path).read_text(
                    encoding="utf-8"
                )
            )
        )
        weights = self._read_weights_file(
            version_dir / manifest.artifacts["weights"].relative_path,
            manifest.weights_format,
        )
        return SnapshotRecord(
            manifest=manifest,
            dataset_manifest=dataset_manifest,
            feature_schema=feature_schema,
            conformal_thresholds=conformal_thresholds,
            weights=weights,
            weights_format=manifest.weights_format,
        )

    def list_versions(self) -> tuple[str, ...]:
        """Return all committed snapshot version IDs sorted lexicographically."""
        if not self._versions_dir.is_dir():
            return ()
        return tuple(
            sorted(
                entry.name
                for entry in self._versions_dir.iterdir()
                if entry.is_dir() and not entry.name.startswith(".")
            )
        )

    def get_active_pointer(self) -> ActivePointer | None:
        """Return the current :class:`ActivePointer`, or ``None`` if unset."""
        if not self._active_path.is_file():
            return None
        data = json.loads(self._active_path.read_text(encoding="utf-8"))
        return ActivePointer.from_dict(data)

    def get_active_version(self) -> str | None:
        """Return the currently active version ID, or ``None`` if no champion is set."""
        pointer = self.get_active_pointer()
        return None if pointer is None else pointer.active_version_id

    def set_active_version(
        self,
        version_id: str,
        *,
        reason: str = "manual_activation",
        actor: str = "system",
    ) -> ActivePointer:
        """Verify ``version_id`` and atomically update ``active.json``.

        Args:
            version_id: Target snapshot version identifier.
            reason: Audit reason recorded in the pointer history.
            actor: Actor name recorded in the pointer history.

        Returns:
            Updated :class:`ActivePointer`.
        """
        manifest = self.verify_snapshot(version_id)
        now = _utc_now_iso()
        prior = self.get_active_pointer()
        prior_history = () if prior is None else prior.history
        entry = {
            "version_id": version_id,
            "manifest_sha256": manifest.manifest_sha256,
            "updated_at_utc": now,
            "reason": reason,
            "actor": actor,
        }
        pointer = ActivePointer(
            active_version_id=version_id,
            updated_at_utc=now,
            reason=reason,
            actor=actor,
            history=(*prior_history, entry),
        )
        _atomic_write_bytes(self._active_path, _canonical_json_bytes(pointer.to_dict()))
        self._logger.info(
            "Updated active lifecycle version to %s",
            version_id,
            extra={
                "event": "lifecycle.store.active_updated",
                "version_id": version_id,
                "previous_version_id": None if prior is None else prior.active_version_id,
                "manifest_sha256": manifest.manifest_sha256,
                "reason": reason,
                "actor": actor,
            },
        )
        return pointer

    def rollback(
        self,
        target_version_id: str | None = None,
        *,
        reason: str = "rollback",
        actor: str = "system",
    ) -> ActivePointer:
        """Roll the active pointer back to a verified prior snapshot version.

        Args:
            target_version_id: Explicit version ID to restore; when ``None``,
                selects the most recent prior version in ``active.json`` history
                distinct from the currently active version.
            reason: Audit reason recorded in history and structured logs.
            actor: Actor name recorded in history and structured logs.

        Returns:
            Updated :class:`ActivePointer` pointing to the restored version.

        Raises:
            ArtifactStoreError: If no prior version exists to roll back to.
        """
        prior = self.get_active_pointer()
        if prior is None:
            raise ArtifactStoreError("cannot roll back: no active version pointer exists")

        resolved_target = target_version_id
        if resolved_target is None:
            for entry in reversed(prior.history[:-1]):
                candidate = entry.get("version_id")
                if candidate and candidate != prior.active_version_id:
                    resolved_target = candidate
                    break
        if resolved_target is None:
            raise ArtifactStoreError(
                f"cannot roll back from {prior.active_version_id!r}: no prior version in history"
            )

        manifest = self.verify_snapshot(resolved_target)
        now = _utc_now_iso()
        entry = {
            "version_id": resolved_target,
            "manifest_sha256": manifest.manifest_sha256,
            "updated_at_utc": now,
            "reason": reason,
            "actor": actor,
        }
        pointer = ActivePointer(
            active_version_id=resolved_target,
            updated_at_utc=now,
            reason=reason,
            actor=actor,
            history=(*prior.history, entry),
        )
        _atomic_write_bytes(self._active_path, _canonical_json_bytes(pointer.to_dict()))
        self._logger.warning(
            "Rolled back active lifecycle version from %s to %s",
            prior.active_version_id,
            resolved_target,
            extra={
                "event": "lifecycle.store.rollback",
                "from_version_id": prior.active_version_id,
                "to_version_id": resolved_target,
                "manifest_sha256": manifest.manifest_sha256,
                "reason": reason,
                "actor": actor,
            },
        )
        return pointer


__all__ = [
    "ActivePointer",
    "ArtifactDigest",
    "ArtifactIntegrityError",
    "ArtifactStoreError",
    "ConformalThresholds",
    "FeatureSchema",
    "FeatureSpec",
    "SnapshotManifest",
    "SnapshotNotFoundError",
    "SnapshotRecord",
    "VersionedArtifactStore",
    "WeightsFormat",
]
