"""End-to-end tests for ``ModelRegistry``, ``TrainingHarness``, and ``terraroute-lifecycle`` CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from terraroute.lifecycle.cli import main as cli_main
from terraroute.lifecycle.drift import DriftThresholds
from terraroute.lifecycle.harness import PromotionPolicy, TrainingConfig, TrainingHarness
from terraroute.lifecycle.registry import ModelRegistry, RegistryIntegrityError
from terraroute.lifecycle.store import DatasetStore


def _make_store_df(
    *, n_families: int = 60, start_family_idx: int = 0, seed: int = 7
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for fam_i in range(start_family_idx, start_family_idx + n_families):
        base_grad = float(rng.uniform(0.1, 3.0))
        ratio = float(rng.choice([0.5, 1.0, 2.0, 4.0]))
        for m_idx, method in enumerate(("nearest", "bilinear", "conservative")):
            rows.append(
                {
                    "config_id": f"cfg-{fam_i:03d}-0",
                    "family": f"fam-{fam_i:03d}",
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
                    "rmse": float(
                        0.05 + 0.03 * base_grad + (0.04 if method == "nearest" else 0.01)
                    ),
                }
            )
    return pd.DataFrame(rows)


def _setup_populated_store(tmp_path: Path) -> tuple[DatasetStore, ModelRegistry, TrainingHarness]:
    store = DatasetStore(tmp_path / "store")
    registry = ModelRegistry(tmp_path / "registry")
    # 60 families ensures non-empty train/validation/calibration (~60/20/20 split).
    df = _make_store_df(n_families=150, start_family_idx=0, seed=7)
    store.append_dataframe("mrms", df, source_label="initial-estates")
    return store, registry, TrainingHarness(store, registry)


def test_harness_train_update_recalibrate_shadow_reject_and_rollback(tmp_path: Path) -> None:
    store, registry, harness = _setup_populated_store(tmp_path)

    # 1. Initial train -> verify -> promote champion v1.
    cfg_v1 = TrainingConfig(
        dataset_id="mrms",
        estate="mrms",
        rungs=(3,),
        seeds=(0,),
        mode="full_retrain",
        promote_mode="champion",
        version_id="v1",
    )
    res1 = harness.run(cfg_v1)
    assert res1.promotion.passed is True
    assert res1.lineage.status == "champion"
    assert registry.get_champion_id() == "v1"

    # 2. Live data update during recalibrate_conformal_only reuses champion point model.
    df_extra = _make_store_df(n_families=30, start_family_idx=150, seed=19)
    cfg_v2 = TrainingConfig(
        dataset_id="mrms",
        estate="mrms",
        mode="recalibrate_conformal_only",
        promote_mode="champion",
        version_id="v2",
    )
    res2 = harness.run(cfg_v2, new_frames=[("stream-update-1", df_extra)])
    assert res2.mode == "recalibrate_conformal_only"
    assert res2.lineage.parent_version_id == "v1"
    assert res2.lineage.status == "champion"
    assert registry.get_champion_id() == "v2"
    assert len(store.list_snapshots("mrms")) == 2

    # 3. Failing challenger policy rejects v3 cleanly while preserving active champion v2.
    res3 = harness.run(
        TrainingConfig(dataset_id="mrms", estate="mrms", version_id="v3", promote_mode="champion"),
        policy=PromotionPolicy(min_coverage_floor=1.01),
    )
    assert res3.promotion.passed is False
    assert res3.lineage.status == "rejected"
    assert registry.get_champion_id() == "v2"

    # 4. Shadow staging promotes challenger to shadow pointer without displacing champion v2.
    res4 = harness.run(
        TrainingConfig(dataset_id="mrms", estate="mrms", version_id="v4", promote_mode="shadow")
    )
    assert res4.promotion.passed is True
    assert res4.lineage.status == "shadow"
    assert registry.get_shadow_id() == "v4"
    assert registry.get_champion_id() == "v2"

    # 5. Atomic rollback restores v1 cleanly; tampering v1's bundle blocks rollback/load.
    rolled = registry.rollback("v1", reason="latency regression on v2")
    assert rolled.status == "champion"
    assert registry.get_champion_id() == "v1"

    cal_file = tmp_path / "registry" / "versions" / "v2" / "calibration.json"
    cal_file.write_text(cal_file.read_text() + " ", encoding="utf-8")
    with pytest.raises(RegistryIntegrityError, match="SHA-256"):
        registry.rollback("v2", reason="corrupted target")


def test_closed_loop_drift_retraining_cycle_and_cli_smoke(tmp_path: Path) -> None:
    store, registry, harness = _setup_populated_store(tmp_path)
    harness.run(TrainingConfig(dataset_id="mrms", estate="mrms", version_id="v1"))

    val_frame, _, _ = store.load_snapshot("mrms", splits=("validation",))
    actual = val_frame.outcomes["rmse"].to_numpy(dtype=float)

    # Nominal run: no retrain triggered.
    nom = harness.run_drift_retraining_cycle(
        dataset_id="mrms",
        current_features=val_frame.inputs,
        actual_rmse=actual,
        thresholds=DriftThresholds(min_samples=10),
    )
    assert nom.retrained is False
    assert nom.drift_report.severity == "nominal"

    # Severe covariate drift + live new data -> automatic full_retrain to v2 champion.
    df_shifted = _make_store_df(n_families=30, start_family_idx=100, seed=99)
    df_shifted["gradient_p50"] = df_shifted["gradient_p50"] + 15.0
    shifted_inputs = val_frame.inputs.copy()
    shifted_inputs["gradient_p50"] = shifted_inputs["gradient_p50"] + 15.0

    cycled = harness.run_drift_retraining_cycle(
        dataset_id="mrms",
        current_features=shifted_inputs,
        new_frames=[("drift-batch", df_shifted)],
        thresholds=DriftThresholds(min_samples=10),
        policy=PromotionPolicy(max_rmse_degradation_rel=1.0),
    )
    assert cycled.retrained is True
    assert cycled.drift_report.recommended_action == "full_retrain"
    assert cycled.run_result is not None
    assert cycled.run_result.lineage.status == "champion"

    # CLI smoke test over snapshots, train, verify, status, and rollback.
    assert cli_main(["snapshots", "--store", str(tmp_path / "store"), "--dataset", "mrms"]) == 0
    assert (
        cli_main(
            [
                "verify",
                "--registry",
                str(tmp_path / "registry"),
                "--version",
                "v1",
            ]
        )
        == 0
    )
    assert cli_main(["status", "--registry", str(tmp_path / "registry")]) == 0
    assert (
        cli_main(
            [
                "rollback",
                "--registry",
                str(tmp_path / "registry"),
                "--version",
                "v1",
                "--reason",
                "cli test",
            ]
        )
        == 0
    )
    assert registry.get_champion_id() == "v1"
