"""Unit and integrity tests for ``terraroute.lifecycle.store``."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from terraroute.data.contract import _ARROW_CANONICAL, LABEL_COLUMNS
from terraroute.data.products.windows import held_out_window_names, proposed_windows
from terraroute.lifecycle.store import (
    DatasetStore,
    GcsStorageAdapter,
    HoldoutViolationError,
    StorageSyncError,
    StoreError,
    StoreIntegrityError,
)
from terraroute.study.features.frame import (
    LADDER_CATEGORICAL_INPUTS,
    LADDER_NUMERIC_INPUTS,
    LADDER_OUTCOMES,
)
from terraroute.study.holdout import HoldoutGuard, load_frozen


def _make_store_df(
    *,
    n_families: int = 12,
    start_family_idx: int = 0,
    methods: tuple[str, ...] = ("nearest", "bilinear", "conservative"),
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for fam_i in range(start_family_idx, start_family_idx + n_families):
        family = f"fam-{fam_i:03d}"
        config_id = f"cfg-{fam_i:03d}-0"
        base_grad = float(rng.uniform(0.1, 3.0))
        ratio = float(rng.choice([0.5, 1.0, 2.0, 4.0]))
        for m_idx, method in enumerate(methods):
            row: dict[str, object] = {
                "config_id": config_id,
                "family": family,
                "src_dy_km": 10.0,
                "src_dx_km": 8.0,
                "dst_dy_km": 10.0 / ratio,
                "dst_dx_km": 8.0 / ratio,
                "extent_ns_km": 100.0,
                "extent_ew_km": 100.0,
                "resolution_ratio": ratio,
                "mask_fraction": float(rng.uniform(0.0, 0.2)),
                "gradient_p50": base_grad,
                "gradient_p95": base_grad * 3.0,
                "variogram_range_km": float(rng.uniform(15.0, 60.0)),
                "zero_fraction": float(rng.uniform(0.0, 0.5)),
                "value_discreteness": 0.0,
                "variable": "precipitation",
                "semantics": "extensive" if m_idx % 2 == 0 else "intensive",
                "src_grid_kind": "rectilinear",
                "dst_grid_kind": "rectilinear",
                "method": method,
                "rmse": float(0.05 + 0.03 * base_grad + (0.04 if method == "nearest" else 0.01)),
                "mae": 0.04,
                "bias": 0.0,
                "conservation_defect_rel": 1e-4 if method != "bilinear" else 0.05,
                "variance_ratio": 0.95,
                "unmapped_target_frac": 0.0,
                "nan_bleed_count": 0.0,
                "runtime_s": 0.01,
                "peak_mem_mb": 16.0,
                "cost_usd_est": 1e-4,
            }
            for col in LADDER_NUMERIC_INPUTS:
                assert col in row
            for col in LADDER_CATEGORICAL_INPUTS:
                assert col in row
            for col in LADDER_OUTCOMES:
                assert col in row
            rows.append(row)
    return pd.DataFrame(rows)


def _write_confirmatory_export(root: Path, *, family: str = "fam-conf") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    row = {col: 1.0 for col, typ in LABEL_COLUMNS.items() if typ == "float"}
    for col, typ in LABEL_COLUMNS.items():
        if typ == "str":
            row[col] = "val"
        elif typ == "int":
            row[col] = 0
    row.update(
        {
            "config_id": "cfg-conf-1",
            "sweep_id": "conf-sweep",
            "variable": "precipitation",
            "semantics": "extensive",
            "src_grid_kind": "rectilinear",
            "dst_grid_kind": "rectilinear",
            "src_res_deg": 0.1,
            "dst_res_deg": 0.05,
            "resolution_ratio": 2.0,
            "lat_min": 30.0,
            "lat_max": 32.0,
            "lon_min": -100.0,
            "lon_max": -98.0,
            "mask_fraction": 0.0,
            "zero_fraction": 0.1,
            "unmapped_target_frac": 0.0,
            "method": "bilinear",
            "method_params": "{}",
            "reference_provenance": "product-self-reference",
            "accuracy_discrimination": "discriminating",
        }
    )
    df = pd.DataFrame([row])
    fields = [pa.field(col, _ARROW_CANONICAL[typ]) for col, typ in LABEL_COLUMNS.items()]
    table = pa.Table.from_pandas(
        df[list(LABEL_COLUMNS)], schema=pa.schema(fields), preserve_index=False
    )
    with pa.OSFile(str(root / "labels.arrow"), "wb") as sink:
        with pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)

    (root / "event_index.json").write_text(
        json.dumps({"cfg-conf-1": {"family": family}}), encoding="utf-8"
    )
    manifest = {
        "sweep_id": "conf-sweep",
        "created_at": datetime.now(UTC).isoformat(),
        "engine_version": "0.9.0",
        "schema_version": "0.7",
        "platform": "linux-64",
        "provenance": {"generator": "test", "seed": 0, "suite_digest": "deadbeef"},
        "n_configs": 1,
        "n_methods": 1,
        "n_label_rows": 1,
        "notes": "",
        "confirmatory": {
            "preregistration_sha256": "a" * 64,
            "tier_a_held_out_parameters": [],
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_append_snapshots_dedup_and_family_split_isolation(tmp_path: Path) -> None:
    store = DatasetStore(tmp_path / "store")
    df1 = _make_store_df(n_families=10, start_family_idx=0)
    snap1 = store.append_dataframe("mrms", df1, source_label="batch-1")
    assert snap1.parent_snapshot_id is None
    assert snap1.row_count == 30
    assert snap1.family_count == 10

    # Duplicate keys with on_duplicate="skip" keep the original RMSE values.
    df_dup = _make_store_df(n_families=2, start_family_idx=0)
    df_dup["rmse"] = 999.0
    snap2 = store.append_dataframe("mrms", df_dup, source_label="batch-dup", on_duplicate="skip")
    assert snap2.parent_snapshot_id == snap1.snapshot_id
    loaded_skip, _, _ = store.load_snapshot("mrms", snap2.snapshot_id)
    assert float(loaded_skip.outcomes["rmse"].max()) < 10.0

    # Duplicate keys with on_duplicate="replace" update existing rows.
    snap3 = store.append_dataframe(
        "mrms", df_dup, source_label="batch-replace", on_duplicate="replace"
    )
    loaded_rep, _, _ = store.load_snapshot("mrms", snap3.snapshot_id)
    assert float(loaded_rep.outcomes["rmse"].max()) == pytest.approx(999.0)

    # Duplicate keys with on_duplicate="error" fail closed.
    with pytest.raises(StoreError, match="duplicate"):
        store.append_dataframe("mrms", df_dup, source_label="batch-err", on_duplicate="error")

    # Append disjoint new families and confirm zero family crosses splits.
    df_new = _make_store_df(n_families=8, start_family_idx=10)
    snap4 = store.append_dataframe("mrms", df_new, source_label="batch-new")
    assert snap4.family_count == 18
    full_frame, _, _ = store.load_snapshot("mrms")
    assert (full_frame.keys.groupby("family")["split"].nunique() == 1).all()


def test_store_detects_shard_corruption(tmp_path: Path) -> None:
    store = DatasetStore(tmp_path / "store")
    snap = store.append_dataframe("imerg", _make_store_df(n_families=6), source_label="init")
    shard_file = (
        tmp_path / "store" / "datasets" / "imerg" / "shards" / snap.shard_ids[0] / "data.parquet"
    )
    raw = bytearray(shard_file.read_bytes())
    raw[-5] ^= 0xFF
    shard_file.write_bytes(bytes(raw))

    with pytest.raises(StoreIntegrityError, match="SHA-256"):
        store.load_snapshot("imerg")


def test_store_refuses_holdout_and_confirmatory_exports(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    guard = HoldoutGuard(load_frozen(repo_root / "data" / "holdout"))
    store = DatasetStore(tmp_path / "store")

    # Confirmatory export is refused unconditionally.
    conf_dir = _write_confirmatory_export(tmp_path / "conf_export")
    with pytest.raises(HoldoutViolationError, match="confirmatory"):
        store.ingest_export("mrms", conf_dir, holdout_guard=guard)

    # Test-split rows are refused unconditionally.
    bad_df = _make_store_df(n_families=4)
    bad_df["split"] = "test"
    with pytest.raises(HoldoutViolationError, match="test"):
        store.append_dataframe("mrms", bad_df, source_label="bad-test")

    # Held-out region is refused by HoldoutGuard.
    held_region = sorted(held_out_window_names())[0]
    reg_df = _make_store_df(n_families=4)
    reg_df["region"] = held_region
    with pytest.raises(HoldoutViolationError):
        store.append_dataframe("mrms", reg_df, source_label="bad-region", holdout_guard=guard)

    # Overlapping coordinates with held-out window or held-out year (2026) are refused.
    dev_region = next(name for name in proposed_windows() if name not in held_out_window_names())
    yr_df = _make_store_df(n_families=4)
    yr_df["region"] = dev_region
    yr_df["product"] = "mrms"
    yr_df["timestamp_utc"] = "2026-07-01T12:00:00+00:00"
    with pytest.raises(HoldoutViolationError, match="held-out year 2026"):
        store.append_dataframe("mrms", yr_df, source_label="bad-year", holdout_guard=guard)


def test_gcs_storage_adapter_sync_commands_and_errors(tmp_path: Path) -> None:
    store = DatasetStore(tmp_path / "store")
    store.append_dataframe("abi", _make_store_df(n_families=3), source_label="s1")

    seen_cmds: list[list[str]] = []

    def _ok_runner(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    adapter = GcsStorageAdapter(runner=_ok_runner)
    remote = adapter.push_dataset(store, "abi", "gs://my-terraroute-bucket/lifecycle")
    assert remote == "gs://my-terraroute-bucket/lifecycle/datasets/abi"
    assert seen_cmds[0][:4] == ["gcloud", "storage", "rsync", "--recursive"]

    adapter.pull_dataset(store, "abi", "gs://my-terraroute-bucket/lifecycle/")
    assert len(seen_cmds) == 2

    with pytest.raises(StorageSyncError, match="invalid gs://"):
        adapter.push_dataset(store, "abi", "https://not-gcs/bucket")

    def _fail_runner(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="permission denied")

    bad_adapter = GcsStorageAdapter(runner=_fail_runner)
    with pytest.raises(StorageSyncError, match="permission denied"):
        bad_adapter.push_dataset(store, "abi", "gs://my-terraroute-bucket/lifecycle")
