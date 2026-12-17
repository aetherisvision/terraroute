"""Versioned model registry with SHA-256 verification, shadow staging, and rollback.

Stores immutable candidate bundles containing point models, upper quantile
estimators, conformal calibration artifacts, applicability envelopes,
drift reference statistics, and SHA-256 pin manifests. Every load and
promotion/rollback verifies bundle checksums before deserializing any artifact.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from terraroute.applicability import ApplicabilityModel
from terraroute.lifecycle.drift import ReferenceStats
from terraroute.study.baselines.saved import (
    RUNG_MODULES,
    check_prediction_pin,
    file_sha256,
    load_model,
    prediction_sha256,
    save_additive,
    save_boosted,
    save_cnn,
)
from terraroute.study.calibration.upper_quantile import UpperQuantile
from terraroute.study.features.frame import LadderFrame

LINEAGE_SCHEMA = "terraroute-registry-lineage/1"
PINS_SCHEMA = "terraroute-bundle-pins/1"
CALIBRATION_SCHEMA = "terraroute-calibration-artifact/1"

VersionStatus = Literal["candidate", "shadow", "champion", "archived", "rejected"]
_VERSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SUFFIX = {2: ".bin", 3: ".bin", 4: ".pt"}


class RegistryError(RuntimeError):
    """Base exception for model registry failures."""


class RegistryIntegrityError(RegistryError):
    """Raised when a model bundle fails SHA-256 or prediction pin checks."""


def _encode_float(value: float) -> float | str:
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    if math.isnan(value):
        return "nan"
    return float(value)


def _decode_float(value: float | str) -> float:
    if isinstance(value, str):
        return float(value)
    return float(value)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _verify_and_read_bytes(path: Path, expected_sha256: str) -> bytes:
    if not _SHA256_RE.fullmatch(expected_sha256):
        raise RegistryIntegrityError(f"invalid expected SHA-256 digest {expected_sha256!r}")
    if not path.is_file():
        raise RegistryIntegrityError(f"missing bundle file {path}")
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected_sha256:
        raise RegistryIntegrityError(
            f"SHA-256 mismatch for {path.name}: expected {expected_sha256}, got {actual}"
        )
    return data


def _save_new_pickle(obj: object, path: Path) -> str:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite immutable artifact {path}")
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    with path.open("xb") as handle:
        handle.write(data)
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class CalibrationArtifact:
    """Serialized conformal upper bound, domain tolerance, and CRC margin."""

    outcome: str
    alpha: float
    epsilon: float
    cqr_correction: float
    risk_alpha: float
    tolerance_rmse: float
    crc_margin: float
    crc_corrected_risk: float
    calibration_events: int
    schema_version: str = CALIBRATION_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "outcome": self.outcome,
            "alpha": self.alpha,
            "epsilon": self.epsilon,
            "cqr_correction": _encode_float(self.cqr_correction),
            "risk_alpha": self.risk_alpha,
            "tolerance_rmse": self.tolerance_rmse,
            "crc_margin": _encode_float(self.crc_margin),
            "crc_corrected_risk": self.crc_corrected_risk,
            "calibration_events": self.calibration_events,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CalibrationArtifact:
        return cls(
            schema_version=str(payload["schema_version"]),
            outcome=str(payload["outcome"]),
            alpha=float(payload["alpha"]),
            epsilon=float(payload["epsilon"]),
            cqr_correction=_decode_float(payload["cqr_correction"]),
            risk_alpha=float(payload["risk_alpha"]),
            tolerance_rmse=float(payload["tolerance_rmse"]),
            crc_margin=_decode_float(payload["crc_margin"]),
            crc_corrected_risk=float(payload["crc_corrected_risk"]),
            calibration_events=int(payload["calibration_events"]),
        )


@dataclass(frozen=True)
class VersionLineage:
    """Lineage and governance metadata for one registered model bundle."""

    version_id: str
    dataset_id: str
    dataset_snapshot_id: str
    dataset_snapshot_sha256: str
    estate: str
    rungs: tuple[int, ...]
    seeds: tuple[int, ...]
    mode: str
    parent_version_id: str | None
    drift_report_sha256: str | None
    status: VersionStatus
    metrics: dict[str, float]
    promotion_reasons: tuple[str, ...]
    created_at_utc: str
    git_commit: str | None = None
    schema_version: str = LINEAGE_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "version_id": self.version_id,
            "dataset_id": self.dataset_id,
            "dataset_snapshot_id": self.dataset_snapshot_id,
            "dataset_snapshot_sha256": self.dataset_snapshot_sha256,
            "estate": self.estate,
            "rungs": list(self.rungs),
            "seeds": list(self.seeds),
            "mode": self.mode,
            "parent_version_id": self.parent_version_id,
            "drift_report_sha256": self.drift_report_sha256,
            "status": self.status,
            "metrics": {k: _encode_float(float(v)) for k, v in self.metrics.items()},
            "promotion_reasons": list(self.promotion_reasons),
            "created_at_utc": self.created_at_utc,
            "git_commit": self.git_commit,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> VersionLineage:
        return cls(
            schema_version=str(payload["schema_version"]),
            version_id=str(payload["version_id"]),
            dataset_id=str(payload["dataset_id"]),
            dataset_snapshot_id=str(payload["dataset_snapshot_id"]),
            dataset_snapshot_sha256=str(payload["dataset_snapshot_sha256"]),
            estate=str(payload["estate"]),
            rungs=tuple(int(r) for r in payload["rungs"]),
            seeds=tuple(int(s) for s in payload["seeds"]),
            mode=str(payload["mode"]),
            parent_version_id=payload.get("parent_version_id"),
            drift_report_sha256=payload.get("drift_report_sha256"),
            status=payload["status"],
            metrics={k: _decode_float(v) for k, v in payload["metrics"].items()},
            promotion_reasons=tuple(str(r) for r in payload.get("promotion_reasons", ())),
            created_at_utc=str(payload["created_at_utc"]),
            git_commit=payload.get("git_commit"),
        )


@dataclass(frozen=True)
class LoadedBundle:
    """Verified, ready-to-serve bundle loaded from :class:`ModelRegistry`."""

    lineage: VersionLineage
    models: dict[tuple[int, int], Any]
    upper_quantile: UpperQuantile
    calibration: CalibrationArtifact
    applicability: ApplicabilityModel
    reference_stats: ReferenceStats
    primary_key: tuple[int, int]

    @property
    def primary_model(self) -> Any:
        return self.models[self.primary_key]


class ModelRegistry:
    """File-backed, SHA-256 verified registry supporting shadow, champion, and rollback."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    @staticmethod
    def _validate_version_id(version_id: str) -> str:
        if not isinstance(version_id, str) or not _VERSION_ID_RE.fullmatch(version_id):
            raise RegistryError(f"invalid version_id {version_id!r}")
        return version_id

    def _version_dir(self, version_id: str) -> Path:
        return self.root / "versions" / self._validate_version_id(version_id)

    def _champion_ptr(self) -> Path:
        return self.root / "active_champion.json"

    def _shadow_ptr(self) -> Path:
        return self.root / "shadow_challenger.json"

    def _history_path(self) -> Path:
        return self.root / "history.jsonl"

    def _append_history(
        self, event: str, version_id: str, *, reasons: Iterable[str] = ()
    ) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        entry = {
            "event": event,
            "version_id": version_id,
            "reasons": list(reasons),
            "at_utc": datetime.now(UTC).isoformat(),
        }
        with self._history_path().open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, sort_keys=True) + "\n")

    def history(self) -> list[dict[str, Any]]:
        path = self._history_path()
        if not path.is_file():
            return []
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def get_champion_id(self) -> str | None:
        ptr = self._champion_ptr()
        if not ptr.is_file():
            return None
        return str(json.loads(ptr.read_text(encoding="utf-8"))["version_id"])

    def get_shadow_id(self) -> str | None:
        ptr = self._shadow_ptr()
        if not ptr.is_file():
            return None
        return str(json.loads(ptr.read_text(encoding="utf-8"))["version_id"])

    def get_lineage(self, version_id: str) -> VersionLineage:
        vdir = self._version_dir(version_id)
        lpath = vdir / "lineage.json"
        if not lpath.is_file():
            raise RegistryError(f"unknown model version {version_id!r}")
        return VersionLineage.from_dict(json.loads(lpath.read_text(encoding="utf-8")))

    def list_versions(self) -> list[VersionLineage]:
        vroot = self.root / "versions"
        if not vroot.is_dir():
            return []
        out: list[VersionLineage] = []
        for entry in sorted(vroot.iterdir()):
            lpath = entry / "lineage.json"
            if entry.is_dir() and lpath.is_file():
                out.append(VersionLineage.from_dict(json.loads(lpath.read_text("utf-8"))))
        return out

    def register_candidate(
        self,
        version_id: str,
        *,
        lineage: VersionLineage,
        models: Mapping[tuple[int, int], Any],
        upper_quantile: UpperQuantile,
        calibration: CalibrationArtifact,
        applicability: ApplicabilityModel,
        reference_stats: ReferenceStats,
        validation_frame: LadderFrame,
    ) -> VersionLineage:
        """Persist an immutable versioned bundle and compute SHA-256 pins."""
        vdir = self._version_dir(version_id)
        if vdir.exists():
            raise RegistryError(f"version {version_id!r} already exists in registry")
        if not models:
            raise RegistryError("cannot register a bundle with no fitted point models")

        vdir.mkdir(parents=True, exist_ok=False)
        files_sha: dict[str, str] = {}
        model_entries: list[dict[str, Any]] = []

        for (rung, seed), model in sorted(models.items()):
            if rung not in RUNG_MODULES:
                raise RegistryError(f"unsupported rung {rung}")
            fname = f"rung-{rung}-seed-{seed}{_SUFFIX[rung]}"
            fpath = vdir / fname
            if rung == 2:
                digest = save_additive(model, fpath)
            elif rung == 3:
                digest = save_boosted(model, fpath)
            else:
                digest = save_cnn(model, fpath)
            files_sha[fname] = digest
            model_entries.append({"rung": rung, "seed": seed, "file": fname, "sha256": digest})

        files_sha["upper_quantile.bin"] = _save_new_pickle(
            upper_quantile, vdir / "upper_quantile.bin"
        )
        files_sha["applicability.bin"] = _save_new_pickle(
            applicability, vdir / "applicability.bin"
        )

        cal_path = vdir / "calibration.json"
        cal_path.write_text(
            json.dumps(calibration.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        files_sha["calibration.json"] = file_sha256(cal_path)

        ref_path = vdir / "reference_stats.json"
        reference_stats.save(ref_path)
        files_sha["reference_stats.json"] = file_sha256(ref_path)

        primary_rung, primary_seed = max(models.keys())
        primary_model = models[(primary_rung, primary_seed)]
        val_pred_sha = prediction_sha256(primary_model.predict(validation_frame), validation_frame)

        pins_payload = {
            "schema_version": PINS_SCHEMA,
            "version_id": version_id,
            "primary_rung": primary_rung,
            "primary_seed": primary_seed,
            "primary_validation_predictions_sha256": val_pred_sha,
            "models": model_entries,
            "files": files_sha,
        }
        with (vdir / "pins.json").open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(pins_payload, indent=2, sort_keys=True) + "\n")

        stored_lineage = VersionLineage(
            **{
                **asdict(lineage),
                "version_id": version_id,
                "status": "candidate",
            }
        )
        _atomic_write_json(vdir / "lineage.json", stored_lineage.to_dict())
        self._append_history(
            "register_candidate", version_id, reasons=stored_lineage.promotion_reasons
        )
        return stored_lineage

    def verify_version(
        self,
        version_id: str,
        *,
        validation_frame: LadderFrame | None = None,
        fields: Mapping[str, Path] | None = None,
    ) -> dict[str, Any]:
        """Verify every SHA-256 digest in ``pins.json`` before touching any artifact."""
        vdir = self._version_dir(version_id)
        pins_path = vdir / "pins.json"
        if not pins_path.is_file():
            raise RegistryIntegrityError(f"missing pins.json for version {version_id!r}")
        pins = json.loads(pins_path.read_text(encoding="utf-8"))
        if pins.get("schema_version") != PINS_SCHEMA:
            raise RegistryIntegrityError(f"unexpected pins schema in {version_id!r}")

        for fname, expected in pins["files"].items():
            _verify_and_read_bytes(vdir / fname, str(expected))

        if validation_frame is not None:
            pr = int(pins["primary_rung"])
            ps = int(pins["primary_seed"])
            entry = next(
                (m for m in pins["models"] if int(m["rung"]) == pr and int(m["seed"]) == ps),
                None,
            )
            if entry is None:
                raise RegistryIntegrityError(f"primary model missing from pins for {version_id!r}")
            model = load_model(RUNG_MODULES[pr], vdir / entry["file"], entry["sha256"], fields)
            try:
                check_prediction_pin(
                    model,
                    validation_frame,
                    str(pins["primary_validation_predictions_sha256"]),
                    version_id,
                )
            except Exception as err:
                raise RegistryIntegrityError(str(err)) from err
        return pins

    def load_version(
        self,
        version_id: str,
        *,
        fields: Mapping[str, Path] | None = None,
    ) -> LoadedBundle:
        """Verify all hashes and load a complete immutable bundle."""
        pins = self.verify_version(version_id, fields=fields)
        vdir = self._version_dir(version_id)
        lineage = self.get_lineage(version_id)

        models: dict[tuple[int, int], Any] = {}
        for entry in pins["models"]:
            rung = int(entry["rung"])
            seed = int(entry["seed"])
            models[(rung, seed)] = load_model(
                RUNG_MODULES[rung], vdir / entry["file"], str(entry["sha256"]), fields
            )

        uq_bytes = _verify_and_read_bytes(
            vdir / "upper_quantile.bin", str(pins["files"]["upper_quantile.bin"])
        )
        app_bytes = _verify_and_read_bytes(
            vdir / "applicability.bin", str(pins["files"]["applicability.bin"])
        )
        upper_quantile = pickle.loads(uq_bytes)  # noqa: S301, SHA-256 verified immediately above
        applicability = pickle.loads(app_bytes)  # noqa: S301, SHA-256 verified immediately above
        if not isinstance(upper_quantile, UpperQuantile):
            raise RegistryIntegrityError("upper_quantile.bin holds unexpected object type")
        if not isinstance(applicability, ApplicabilityModel):
            raise RegistryIntegrityError("applicability.bin holds unexpected object type")

        calibration = CalibrationArtifact.from_dict(
            json.loads((vdir / "calibration.json").read_text(encoding="utf-8"))
        )
        reference_stats = ReferenceStats.load(vdir / "reference_stats.json")
        return LoadedBundle(
            lineage=lineage,
            models=models,
            upper_quantile=upper_quantile,
            calibration=calibration,
            applicability=applicability,
            reference_stats=reference_stats,
            primary_key=(int(pins["primary_rung"]), int(pins["primary_seed"])),
        )

    def load_champion(self, *, fields: Mapping[str, Path] | None = None) -> LoadedBundle | None:
        champ_id = self.get_champion_id()
        if champ_id is None:
            return None
        return self.load_version(champ_id, fields=fields)

    def _set_status(
        self, version_id: str, status: VersionStatus, reasons: Iterable[str]
    ) -> VersionLineage:
        current = self.get_lineage(version_id)
        updated = VersionLineage(
            **{
                **asdict(current),
                "status": status,
                "promotion_reasons": tuple(str(r) for r in reasons),
            }
        )
        _atomic_write_json(self._version_dir(version_id) / "lineage.json", updated.to_dict())
        return updated

    def promote_to_shadow(
        self, version_id: str, *, reasons: Iterable[str] = ()
    ) -> VersionLineage:
        self.verify_version(version_id)
        updated = self._set_status(version_id, "shadow", reasons)
        _atomic_write_json(
            self._shadow_ptr(),
            {"version_id": version_id, "updated_at_utc": datetime.now(UTC).isoformat()},
        )
        self._append_history("promote_to_shadow", version_id, reasons=reasons)
        return updated

    def promote_to_champion(
        self, version_id: str, *, reasons: Iterable[str] = ()
    ) -> VersionLineage:
        self.verify_version(version_id)
        previous_id = self.get_champion_id()
        if previous_id is not None and previous_id != version_id:
            prev_lineage = self.get_lineage(previous_id)
            self._set_status(previous_id, "archived", prev_lineage.promotion_reasons)
            self._append_history(
                "archive_champion", previous_id, reasons=[f"superseded by {version_id}"]
            )

        updated = self._set_status(version_id, "champion", reasons)
        _atomic_write_json(
            self._champion_ptr(),
            {"version_id": version_id, "updated_at_utc": datetime.now(UTC).isoformat()},
        )
        self._append_history("promote_to_champion", version_id, reasons=reasons)
        return updated

    def reject_candidate(
        self, version_id: str, *, reasons: Iterable[str]
    ) -> VersionLineage:
        updated = self._set_status(version_id, "rejected", reasons)
        self._append_history("reject_candidate", version_id, reasons=reasons)
        return updated

    def rollback(self, target_version_id: str, *, reason: str) -> VersionLineage:
        """Atomically restore ``target_version_id`` after verifying its integrity."""
        self.verify_version(target_version_id)
        current_id = self.get_champion_id()
        if current_id is not None and current_id != target_version_id:
            cur_lineage = self.get_lineage(current_id)
            self._set_status(current_id, "archived", cur_lineage.promotion_reasons)
        updated = self._set_status(target_version_id, "champion", [reason])
        _atomic_write_json(
            self._champion_ptr(),
            {"version_id": target_version_id, "updated_at_utc": datetime.now(UTC).isoformat()},
        )
        self._append_history("rollback", target_version_id, reasons=[reason])
        return updated


__all__ = [
    "CALIBRATION_SCHEMA",
    "CalibrationArtifact",
    "LINEAGE_SCHEMA",
    "LoadedBundle",
    "ModelRegistry",
    "PINS_SCHEMA",
    "RegistryError",
    "RegistryIntegrityError",
    "VersionLineage",
    "VersionStatus",
]
