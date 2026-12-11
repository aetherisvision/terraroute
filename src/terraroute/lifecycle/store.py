"""Versioned append-only dataset store and cloud storage sync for TerraRoute lifecycle.

Provides immutable content-addressed Parquet shards, parent-linked snapshot
manifests, deterministic family-grouped split assignment, fail-closed
``HoldoutGuard`` protection on every append, SHA-256 verification on readback,
and an object-storage sync adapter for ``gs://`` URIs.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from terraroute.data.contract import SweepExportReader
from terraroute.data.products.windows import proposed_windows
from terraroute.study.baselines.physics_rule import pool_frames
from terraroute.study.features.frame import (
    LADDER_CATEGORICAL_INPUTS,
    LADDER_NUMERIC_INPUTS,
    LADDER_OUTCOMES,
    SPLITS,
    LadderFrame,
    assign_split,
    load_ladder_frame,
)
from terraroute.study.holdout import HeldOutDataError, HoldoutGuard

SHARD_SCHEMA = "terraroute-store-shard/1"
SNAPSHOT_SCHEMA = "terraroute-store-snapshot/1"
_ALLOWED_DEV_SPLITS = ("train", "validation", "calibration")
_DATASET_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_GCS_URI_RE = re.compile(r"^gs://[a-z0-9][a-z0-9._-]{1,61}[a-z0-9](/.*)?$")

DuplicatePolicy = Literal["skip", "replace", "error"]
RunnerFn = Callable[..., subprocess.CompletedProcess[str]]


class StoreError(RuntimeError):
    """Base error for dataset store operations."""


class StoreIntegrityError(StoreError):
    """Raised when a shard, digest sidecar, or snapshot fails verification."""


class HoldoutViolationError(StoreError, HeldOutDataError):
    """Raised when an ingest violates ``HoldoutGuard`` or targets held-out rows."""


class StorageSyncError(StoreError):
    """Raised when cloud object-storage synchronization fails or is misconfigured."""


@dataclass(frozen=True)
class ShardManifest:
    """Metadata and digest for one immutable Parquet shard."""

    shard_id: str
    dataset_id: str
    source_label: str
    row_count: int
    family_count: int
    sha256: str
    created_at_utc: str
    columns: tuple[str, ...]
    duplicate_policy: DuplicatePolicy
    schema_version: str = SHARD_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "shard_id": self.shard_id,
            "dataset_id": self.dataset_id,
            "source_label": self.source_label,
            "row_count": self.row_count,
            "family_count": self.family_count,
            "sha256": self.sha256,
            "created_at_utc": self.created_at_utc,
            "columns": list(self.columns),
            "duplicate_policy": self.duplicate_policy,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ShardManifest:
        return cls(
            schema_version=str(payload["schema_version"]),
            shard_id=str(payload["shard_id"]),
            dataset_id=str(payload["dataset_id"]),
            source_label=str(payload["source_label"]),
            row_count=int(payload["row_count"]),
            family_count=int(payload["family_count"]),
            sha256=str(payload["sha256"]),
            created_at_utc=str(payload["created_at_utc"]),
            columns=tuple(str(col) for col in payload["columns"]),
            duplicate_policy=payload["duplicate_policy"],
        )


@dataclass(frozen=True)
class SnapshotManifest:
    """Immutable snapshot metadata linking cumulative shards for a dataset."""

    snapshot_id: str
    dataset_id: str
    parent_snapshot_id: str | None
    shard_ids: tuple[str, ...]
    shard_policies: tuple[DuplicatePolicy, ...]
    row_count: int
    family_count: int
    snapshot_sha256: str
    created_at_utc: str
    schema_version: str = SNAPSHOT_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "snapshot_id": self.snapshot_id,
            "dataset_id": self.dataset_id,
            "parent_snapshot_id": self.parent_snapshot_id,
            "shard_ids": list(self.shard_ids),
            "shard_policies": list(self.shard_policies),
            "row_count": self.row_count,
            "family_count": self.family_count,
            "snapshot_sha256": self.snapshot_sha256,
            "created_at_utc": self.created_at_utc,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> SnapshotManifest:
        return cls(
            schema_version=str(payload["schema_version"]),
            snapshot_id=str(payload["snapshot_id"]),
            dataset_id=str(payload["dataset_id"]),
            parent_snapshot_id=payload.get("parent_snapshot_id"),
            shard_ids=tuple(str(s) for s in payload["shard_ids"]),
            shard_policies=tuple(payload["shard_policies"]),
            row_count=int(payload["row_count"]),
            family_count=int(payload["family_count"]),
            snapshot_sha256=str(payload["snapshot_sha256"]),
            created_at_utc=str(payload["created_at_utc"]),
        )


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _validate_dataset_id(dataset_id: str) -> str:
    if not isinstance(dataset_id, str) or not _DATASET_ID_RE.fullmatch(dataset_id):
        raise StoreError(f"invalid dataset_id {dataset_id!r}; expected [A-Za-z0-9._-]+")
    return dataset_id


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _check_holdout_dataframe(df: pd.DataFrame, guard: HoldoutGuard | None) -> None:
    if "is_confirmatory" in df.columns and df["is_confirmatory"].fillna(False).astype(bool).any():
        raise HoldoutViolationError(
            "refusing confirmatory-marked rows in development dataset store"
        )
    if "split" in df.columns and (df["split"].astype(str) == "test").any():
        raise HoldoutViolationError("refusing rows assigned to held-out 'test' split")

    if guard is None:
        return

    try:
        if "region" in df.columns:
            registry = proposed_windows()
            held_regions = {w.region for w in guard.manifest.regions}
            for region in df["region"].dropna().astype(str).unique():
                if region in held_regions:
                    raise HoldoutViolationError(f"region {region!r} is held out")
                window = registry.get(region)
                if window is not None:
                    guard.check_window(window)

        if "timestamp_utc" in df.columns:
            if "product" in df.columns:
                products = df["product"].astype(str)
            elif "variable" in df.columns:
                products = df["variable"].astype(str)
            else:
                products = pd.Series("unknown", index=df.index)
            parsed = pd.to_datetime(df["timestamp_utc"], utc=True, errors="raise")
            for product, ts in zip(products, parsed, strict=True):
                guard.check_time(product, ts.to_pydatetime())

        held_params = [r.parameter for r in guard.manifest.tier_a_ranges]
        if held_params and all(col in df.columns for col in held_params):
            for _, row in df[held_params].drop_duplicates().iterrows():
                guard.check_tier_a({param: float(row[param]) for param in held_params})
    except HoldoutViolationError:
        raise
    except HeldOutDataError as err:
        raise HoldoutViolationError(str(err)) from err


def _prepare_shard_dataframe(
    df: pd.DataFrame, *, preserve_splits: bool
) -> pd.DataFrame:
    if df.empty:
        raise StoreError("cannot append an empty dataframe")

    required_cols = [
        "config_id",
        "family",
        *LADDER_NUMERIC_INPUTS,
        *LADDER_CATEGORICAL_INPUTS,
        "rmse",
    ]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise StoreError(f"missing required column(s) for dataset store: {missing}")

    frame = df.copy().reset_index(drop=True)
    for col in ("config_id", "family", *LADDER_CATEGORICAL_INPUTS):
        if frame[col].isna().any():
            raise StoreError(f"column {col!r} contains missing values")
        frame[col] = frame[col].astype(str)

    for col in LADDER_NUMERIC_INPUTS:
        vals = frame[col].astype(float)
        if not np.isfinite(vals.to_numpy()).all():
            raise StoreError(f"numeric input {col!r} contains non-finite values")
        frame[col] = vals

    rmse_vals = frame["rmse"].astype(float)
    if not np.isfinite(rmse_vals.to_numpy()).all() or (rmse_vals < 0.0).any():
        raise StoreError("outcome 'rmse' must be finite and non-negative")
    frame["rmse"] = rmse_vals

    for outcome in LADDER_OUTCOMES:
        if outcome not in frame.columns:
            frame[outcome] = np.nan
        else:
            frame[outcome] = frame[outcome].astype(float)

    if preserve_splits:
        if "split" not in frame.columns:
            raise StoreError("preserve_splits=True requires a 'split' column")
        splits = frame["split"].astype(str)
        bad = sorted(set(splits) - set(_ALLOWED_DEV_SPLITS))
        if bad:
            raise StoreError(f"invalid development split(s) {bad}; expected {_ALLOWED_DEV_SPLITS}")
        frame["split"] = splits
        cross = frame.groupby("family")["split"].nunique()
        leaking = sorted(cross[cross > 1].index)
        if leaking:
            raise StoreError(f"family split leakage detected in incoming data: {leaking[:3]}")
    else:
        frame["split"] = frame["family"].map(assign_split)

    if frame.duplicated(["config_id", "method"]).any():
        raise StoreError("incoming dataframe contains duplicate (config_id, method) pairs")

    ordered_cols = [
        "config_id",
        "family",
        "split",
        *LADDER_NUMERIC_INPUTS,
        *LADDER_CATEGORICAL_INPUTS,
        *LADDER_OUTCOMES,
    ]
    if "pair_path" in frame.columns:
        frame["pair_path"] = frame["pair_path"].astype(str)
        ordered_cols.append("pair_path")
    return frame[ordered_cols]


class DatasetStore:
    """Append-only, SHA-256 verified Parquet store partitioned by versioned snapshots."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _dataset_dir(self, dataset_id: str) -> Path:
        return self.root / "datasets" / _validate_dataset_id(dataset_id)

    def _shard_dir(self, dataset_id: str, shard_id: str) -> Path:
        return self._dataset_dir(dataset_id) / "shards" / shard_id

    def _snapshots_dir(self, dataset_id: str) -> Path:
        return self._dataset_dir(dataset_id) / "snapshots"

    def _latest_path(self, dataset_id: str) -> Path:
        return self._dataset_dir(dataset_id) / "latest.json"

    def _index_path(self, dataset_id: str) -> Path:
        return self._dataset_dir(dataset_id) / "index.jsonl"

    def list_snapshots(self, dataset_id: str) -> list[SnapshotManifest]:
        index_path = self._index_path(dataset_id)
        if not index_path.is_file():
            return []
        snapshots: list[SnapshotManifest] = []
        for line in index_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            snap_id = json.loads(line)["snapshot_id"]
            snap_file = self._snapshots_dir(dataset_id) / f"{snap_id}.json"
            if not snap_file.is_file():
                raise StoreIntegrityError(f"missing snapshot manifest {snap_file}")
            snapshots.append(SnapshotManifest.from_dict(json.loads(snap_file.read_text("utf-8"))))
        return snapshots

    def latest_snapshot(self, dataset_id: str) -> SnapshotManifest:
        latest = self._latest_path(dataset_id)
        if not latest.is_file():
            raise StoreError(f"dataset {dataset_id!r} has no snapshots in {self.root}")
        snap_id = json.loads(latest.read_text(encoding="utf-8"))["snapshot_id"]
        return self.get_snapshot(dataset_id, snap_id)

    def get_snapshot(self, dataset_id: str, snapshot_id: str) -> SnapshotManifest:
        snap_file = self._snapshots_dir(dataset_id) / f"{snapshot_id}.json"
        if not snap_file.is_file():
            raise StoreError(f"unknown snapshot {snapshot_id!r} for dataset {dataset_id!r}")
        return SnapshotManifest.from_dict(json.loads(snap_file.read_text(encoding="utf-8")))

    def _read_verified_shard(self, dataset_id: str, shard_id: str) -> tuple[pd.DataFrame, str]:
        sdir = self._shard_dir(dataset_id, shard_id)
        data_path = sdir / "data.parquet"
        sha_path = sdir / "data.parquet.sha256"
        manifest_path = sdir / "shard_manifest.json"
        for required in (data_path, sha_path, manifest_path):
            if not required.is_file():
                raise StoreIntegrityError(f"missing store artifact {required}")

        expected_sha = sha_path.read_text(encoding="utf-8").strip()
        manifest = ShardManifest.from_dict(json.loads(manifest_path.read_text(encoding="utf-8")))
        if manifest.sha256 != expected_sha:
            raise StoreIntegrityError(f"shard manifest digest differs from sidecar for {shard_id}")

        actual_sha = hashlib.sha256(data_path.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise StoreIntegrityError(
                f"shard {shard_id!r} failed SHA-256 check: "
                f"expected {expected_sha}, got {actual_sha}"
            )
        return pq.read_table(data_path).to_pandas(), actual_sha

    def _assemble_snapshot_table(
        self, dataset_id: str, manifest: SnapshotManifest
    ) -> tuple[pd.DataFrame, list[str]]:
        combined: pd.DataFrame | None = None
        shard_hashes: list[str] = []
        for shard_id, policy in zip(manifest.shard_ids, manifest.shard_policies, strict=True):
            shard_df, shard_sha = self._read_verified_shard(dataset_id, shard_id)
            shard_hashes.append(shard_sha)
            if combined is None:
                combined = shard_df
            else:
                keep = "first" if policy == "skip" else "last"
                combined = (
                    pd.concat([combined, shard_df], ignore_index=True)
                    .drop_duplicates(subset=["config_id", "method"], keep=keep)
                    .reset_index(drop=True)
                )
        if combined is None:
            raise StoreIntegrityError(f"snapshot {manifest.snapshot_id!r} contains no shards")
        expected_snap_sha = self._compute_snapshot_sha(
            manifest.parent_snapshot_id, manifest.shard_ids, shard_hashes, manifest.shard_policies
        )
        if expected_snap_sha != manifest.snapshot_sha256:
            raise StoreIntegrityError(
                f"snapshot {manifest.snapshot_id!r} manifest digest mismatch"
            )
        return combined, shard_hashes

    @staticmethod
    def _compute_snapshot_sha(
        parent_id: str | None,
        shard_ids: Iterable[str],
        shard_hashes: Iterable[str],
        shard_policies: Iterable[str],
    ) -> str:
        payload = json.dumps(
            {
                "parent_snapshot_id": parent_id,
                "shard_ids": list(shard_ids),
                "shard_hashes": list(shard_hashes),
                "shard_policies": list(shard_policies),
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def append_dataframe(
        self,
        dataset_id: str,
        df: pd.DataFrame,
        *,
        source_label: str,
        holdout_guard: HoldoutGuard | None = None,
        on_duplicate: DuplicatePolicy = "skip",
        preserve_splits: bool = False,
    ) -> SnapshotManifest:
        """Validate, checksum, and append ``df`` into an immutable snapshot."""
        _validate_dataset_id(dataset_id)
        if on_duplicate not in ("skip", "replace", "error"):
            raise ValueError(f"unsupported duplicate policy {on_duplicate!r}")
        _check_holdout_dataframe(df, holdout_guard)
        prepared = _prepare_shard_dataframe(df, preserve_splits=preserve_splits)

        existing_latest = self._latest_path(dataset_id)
        parent: SnapshotManifest | None = None
        parent_df: pd.DataFrame | None = None
        if existing_latest.is_file():
            parent = self.latest_snapshot(dataset_id)
            parent_df, _ = self._assemble_snapshot_table(dataset_id, parent)
            existing_keys = set(zip(parent_df["config_id"], parent_df["method"], strict=True))
            incoming_keys = set(zip(prepared["config_id"], prepared["method"], strict=True))
            overlap = existing_keys & incoming_keys
            if on_duplicate == "error" and overlap:
                sample = sorted(overlap)[:3]
                raise StoreError(f"duplicate (config_id, method) keys refused: {sample}")

        seq = 1 if parent is None else len(parent.shard_ids) + 1
        shard_id = f"shard-{seq:05d}"
        sdir = self._shard_dir(dataset_id, shard_id)
        sdir.mkdir(parents=True, exist_ok=False)

        data_path = sdir / "data.parquet"
        pq.write_table(pa.Table.from_pandas(prepared, preserve_index=False), data_path)
        shard_sha = hashlib.sha256(data_path.read_bytes()).hexdigest()
        (sdir / "data.parquet.sha256").write_text(shard_sha + "\n", encoding="utf-8")

        created = _utc_now_iso()
        shard_manifest = ShardManifest(
            shard_id=shard_id,
            dataset_id=dataset_id,
            source_label=source_label,
            row_count=int(len(prepared)),
            family_count=int(prepared["family"].nunique()),
            sha256=shard_sha,
            created_at_utc=created,
            columns=tuple(str(c) for c in prepared.columns),
            duplicate_policy=on_duplicate,
        )
        with (sdir / "shard_manifest.json").open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(shard_manifest.to_dict(), indent=2, sort_keys=True) + "\n")

        if parent is None:
            shard_ids = (shard_id,)
            shard_policies: tuple[DuplicatePolicy, ...] = (on_duplicate,)
            cumulative = prepared
        else:
            shard_ids = (*parent.shard_ids, shard_id)
            shard_policies = (*parent.shard_policies, on_duplicate)
            keep = "first" if on_duplicate == "skip" else "last"
            assert parent_df is not None
            cumulative = (
                pd.concat([parent_df, prepared], ignore_index=True)
                .drop_duplicates(subset=["config_id", "method"], keep=keep)
                .reset_index(drop=True)
            )

        family_splits = cumulative.groupby("family")["split"].nunique()
        if (family_splits > 1).any():
            raise StoreError("appended rows violate family-level split isolation")

        shard_hashes = [self._read_verified_shard(dataset_id, sid)[1] for sid in shard_ids]
        snap_id = f"snap-{seq:05d}-{shard_sha[:12]}"
        snap_sha = self._compute_snapshot_sha(
            parent.snapshot_id if parent else None, shard_ids, shard_hashes, shard_policies
        )
        snap_manifest = SnapshotManifest(
            snapshot_id=snap_id,
            dataset_id=dataset_id,
            parent_snapshot_id=parent.snapshot_id if parent else None,
            shard_ids=shard_ids,
            shard_policies=shard_policies,
            row_count=int(len(cumulative)),
            family_count=int(cumulative["family"].nunique()),
            snapshot_sha256=snap_sha,
            created_at_utc=created,
        )

        snap_dir = self._snapshots_dir(dataset_id)
        snap_dir.mkdir(parents=True, exist_ok=True)
        with (snap_dir / f"{snap_id}.json").open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(snap_manifest.to_dict(), indent=2, sort_keys=True) + "\n")

        with self._index_path(dataset_id).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"snapshot_id": snap_id, "created_at_utc": created}) + "\n")
        _atomic_write_text(
            self._latest_path(dataset_id),
            json.dumps({"snapshot_id": snap_id, "snapshot_sha256": snap_sha}, indent=2) + "\n",
        )
        return snap_manifest

    def ingest_export(
        self,
        dataset_id: str,
        export_dir: str | Path,
        *,
        source_label: str | None = None,
        holdout_guard: HoldoutGuard | None = None,
        require_pairs: bool = False,
        on_duplicate: DuplicatePolicy = "skip",
    ) -> SnapshotManifest:
        """Ingest a validated sweep export directory while refusing held-out/confirmatory runs."""
        export_path = Path(export_dir)
        reader = SweepExportReader(export_path, require_pairs=require_pairs)
        if reader.manifest.confirmatory is not None:
            raise HoldoutViolationError(
                f"{export_path} carries a confirmatory stamp and cannot enter development store"
            )
        frame = load_ladder_frame(
            export_path, splits=_ALLOWED_DEV_SPLITS, require_pairs=require_pairs
        )
        table = pd.concat([frame.keys, frame.inputs, frame.outcomes], axis=1)
        if require_pairs:
            table["pair_path"] = table["config_id"].map(
                lambda cid: str(export_path / "pairs" / f"{cid}.nc")
            )
        return self.append_dataframe(
            dataset_id,
            table,
            source_label=source_label or str(export_path.name),
            holdout_guard=holdout_guard,
            on_duplicate=on_duplicate,
            preserve_splits=True,
        )

    def load_snapshot(
        self,
        dataset_id: str,
        snapshot_id: str | None = None,
        *,
        splits: tuple[str, ...] = ("train", "validation", "calibration"),
    ) -> tuple[LadderFrame, dict[str, Path], SnapshotManifest]:
        """Load and SHA-256 verify a snapshot as a :class:`LadderFrame` plus pair path map."""
        unknown = sorted(set(splits) - set(SPLITS))
        if unknown:
            raise ValueError(f"unknown split name(s) {unknown}")
        manifest = (
            self.latest_snapshot(dataset_id)
            if snapshot_id is None
            else self.get_snapshot(dataset_id, snapshot_id)
        )
        table, _ = self._assemble_snapshot_table(dataset_id, manifest)
        cross = table.groupby("family")["split"].nunique()
        leaking = sorted(cross[cross > 1].index)
        if leaking:
            raise StoreIntegrityError(f"corrupted split assignment for family {leaking[0]!r}")

        keep = table["split"].isin(splits)
        filtered = table[keep].reset_index(drop=True)
        pair_paths: dict[str, Path] = {}
        if "pair_path" in filtered.columns:
            for cid, pstr in zip(filtered["config_id"], filtered["pair_path"], strict=True):
                if pstr and cid not in pair_paths:
                    pair_paths[str(cid)] = Path(pstr)

        frame = LadderFrame(
            keys=filtered[["config_id", "family", "split"]].copy(),
            inputs=filtered[[*LADDER_NUMERIC_INPUTS, *LADDER_CATEGORICAL_INPUTS]].copy(),
            outcomes=filtered[list(LADDER_OUTCOMES)].copy(),
            splits=tuple(splits),
        )
        return frame, pair_paths, manifest

    @staticmethod
    def pool(frames: Iterable[LadderFrame]) -> LadderFrame:
        return pool_frames(list(frames))


class GcsStorageAdapter:
    """Synchronizes a local :class:`DatasetStore` prefix with an explicit ``gs://`` URI."""

    def __init__(self, *, runner: RunnerFn | None = None) -> None:
        self._runner = runner or subprocess.run

    @staticmethod
    def _validate_uri(remote_uri: str) -> str:
        cleaned = remote_uri.rstrip("/")
        if not isinstance(remote_uri, str) or not _GCS_URI_RE.fullmatch(cleaned):
            raise StorageSyncError(f"invalid gs:// URI {remote_uri!r}")
        return cleaned

    def push_dataset(self, store: DatasetStore, dataset_id: str, remote_uri: str) -> str:
        _validate_dataset_id(dataset_id)
        target = f"{self._validate_uri(remote_uri)}/datasets/{dataset_id}"
        local_dir = store._dataset_dir(dataset_id)
        if not local_dir.is_dir():
            raise StorageSyncError(f"local dataset directory missing: {local_dir}")
        self._rsync(str(local_dir), target)
        return target

    def pull_dataset(self, store: DatasetStore, dataset_id: str, remote_uri: str) -> Path:
        _validate_dataset_id(dataset_id)
        source = f"{self._validate_uri(remote_uri)}/datasets/{dataset_id}"
        local_dir = store._dataset_dir(dataset_id)
        local_dir.mkdir(parents=True, exist_ok=True)
        self._rsync(source, str(local_dir))
        return local_dir

    def _rsync(self, src: str, dst: str) -> None:
        cmd = ["gcloud", "storage", "rsync", "--recursive", src, dst]
        try:
            proc = self._runner(cmd, check=False, capture_output=True, text=True)
        except OSError as err:
            raise StorageSyncError(f"failed to invoke gcloud storage rsync: {err}") from err
        if proc.returncode != 0:
            raise StorageSyncError(
                f"gcloud storage rsync failed ({proc.returncode}): {proc.stderr.strip()}"
            )


__all__ = [
    "DatasetStore",
    "DuplicatePolicy",
    "GcsStorageAdapter",
    "HoldoutViolationError",
    "SHARD_SCHEMA",
    "SNAPSHOT_SCHEMA",
    "ShardManifest",
    "SnapshotManifest",
    "StorageSyncError",
    "StoreError",
    "StoreIntegrityError",
]
