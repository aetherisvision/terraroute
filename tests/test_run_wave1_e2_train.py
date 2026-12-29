"""Offline unit tests for scripts/run_wave1_e2_train.py (Stage E2-E4a runner)."""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path

from terraroute.study.estates.hrrr_stage4_cases import write_wave1_sharded_estate
from terraroute.study.estates.satellite_swath import (
    generate_satellite_swath_cases,
    write_satellite_swath_estate,
)
from terraroute.study.estates.tier_a_spectral import TierAV2Generator
from terraroute.study.holdout_wave1 import Wave1HoldoutGuard, load_frozen_wave1

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_wave1_e2_train.py"
_SPEC = importlib.util.spec_from_file_location("run_wave1_e2_train", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
run_e2 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(run_e2)


class _FakeResponse(io.BytesIO):
    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def test_list_and_download_gcs_prefix_skips_pairs_by_default(tmp_path: Path) -> None:
    calls: list[str] = []

    def fake_opener(req, timeout=30.0):
        calls.append(req.full_url)
        if "storage/v1/b/av-terraroute-wave1-data/o?" in req.full_url:
            body = {
                "items": [
                    {"name": "estates/wave1/mrms/manifest.json"},
                    {"name": "estates/wave1/mrms/labels/part-00000.parquet"},
                    {"name": "estates/wave1/mrms/pairs/shard-00000.nc"},
                ]
            }
            return _FakeResponse(json.dumps(body).encode("utf-8"))
        return _FakeResponse(b"DATA")

    downloaded = run_e2.download_gcs_prefix(
        "gs://av-terraroute-wave1-data/estates/wave1/mrms",
        tmp_path,
        access_token="tok-123",
        include_pairs=False,
        opener=fake_opener,
    )
    rels = sorted(p.relative_to(tmp_path).as_posix() for p in downloaded)
    assert rels == ["labels/part-00000.parquet", "manifest.json"]
    assert not (tmp_path / "pairs" / "shard-00000.nc").exists()


def test_end_to_end_e2_train_and_h4_envelope_offline(tmp_path: Path) -> None:
    manifest = load_frozen_wave1(Path("data/holdout"))
    guard = Wave1HoldoutGuard(manifest)
    cases = TierAV2Generator(guard, seed=20261228).cases(24)
    estate_dir = tmp_path / "estate"
    write_wave1_sharded_estate(
        estate_dir,
        cases,
        sweep_id="wave1-e2-smoke",
        generator="tier_a_v2",
        seed=20261228,
        cases_per_shard=12,
    )
    out_dir = tmp_path / "models"
    rc = run_e2.main(
        [
            "--regime",
            "tier-a-v2",
            "--local-estate-dir",
            str(estate_dir),
            "--out-dir",
            str(out_dir),
            "--max-iter",
            "15",
            "--skip-upload",
        ]
    )
    assert rc == 0
    report = json.loads((out_dir / "e2_validation_report.json").read_text())
    assert report["regime"] == "tier-a-v2"
    assert report["train_rows"] > 0
    assert report["validation_rows"] > 0
    assert len(report["gbdt"]["sha256"]) == 64
    assert len(report["h4_envelope"]["sha256"]) == 64
    assert len(report["recommended_e4b_nrmse_tolerances"]) >= 1
    assert (out_dir / "gbdt_quantile_ensemble.pkl").is_file()
    assert (out_dir / "h4_envelope.json").is_file()


def test_satellite_swath_e2_train_and_h4_envelope_offline(tmp_path: Path) -> None:
    assert "satellite-swath" in run_e2.DEFAULT_REGIMES
    cases, split_df = generate_satellite_swath_cases(24, seed=20261228)
    estate_dir = tmp_path / "sat_estate"
    write_satellite_swath_estate(estate_dir, cases, split_df, seed=20261228, cases_per_shard=12)
    out_dir = tmp_path / "sat_models"
    rc = run_e2.main(
        [
            "--regime",
            "satellite-swath",
            "--local-estate-dir",
            str(estate_dir),
            "--out-dir",
            str(out_dir),
            "--max-iter",
            "15",
            "--skip-upload",
        ]
    )
    assert rc == 0
    report = json.loads((out_dir / "e2_validation_report.json").read_text())
    assert report["regime"] == "satellite-swath"
    assert report["train_rows"] > 0
    assert report["validation_rows"] > 0
    assert len(report["gbdt"]["sha256"]) == 64
    assert len(report["h4_envelope"]["sha256"]) == 64
