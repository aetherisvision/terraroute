"""Offline unit tests for scripts/run_wave1_e2_train.py (Stage E2-E4a runner)."""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path

from terraroute.study.estates.hrrr_stage4_cases import write_wave1_sharded_estate
from terraroute.study.estates.satellite_swath import (
    GOES16_S3_BUCKET_URL,
    GOES18_S3_BUCKET_URL,
    NOAA20_VIIRS_S3_BUCKET_URL,
    ingest_satellite_swath_cases,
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
    _sat_spec = importlib.util.spec_from_file_location(
        "test_estates_satellite_swath_helpers_e2",
        Path(__file__).resolve().parent / "test_estates_satellite_swath.py",
    )
    assert _sat_spec is not None and _sat_spec.loader is not None
    _sat_mod = importlib.util.module_from_spec(_sat_spec)
    _sat_spec.loader.exec_module(_sat_mod)
    _write_fixture_goes_nc = _sat_mod._write_fixture_goes_nc
    _write_fixture_viirs_pair = _sat_mod._write_fixture_viirs_pair

    assert "satellite-swath" in run_e2.DEFAULT_REGIMES
    manifest = load_frozen_wave1(Path(__file__).resolve().parents[1] / "data" / "holdout")
    guard = Wave1HoldoutGuard(manifest)

    g16_bytes = _write_fixture_goes_nc(
        tmp_path / "g16.nc",
        subsat_lon=-75.0,
        lon_bounds=(-91.0, -73.0),
        lat_bounds=(28.0, 43.5),
        nx=64,
        ny=64,
    ).read_bytes()
    g18_bytes = _write_fixture_goes_nc(
        tmp_path / "g18.nc",
        subsat_lon=-137.0,
        lon_bounds=(-125.5, -120.5),
        lat_bounds=(38.0, 41.0),
        nx=64,
        ny=64,
    ).read_bytes()
    sdr_p, geo_p = _write_fixture_viirs_pair(
        tmp_path / "svi05.h5",
        tmp_path / "gitco.h5",
        lon_bounds=(-90.5, -89.0),
        lat_bounds=(28.5, 30.0),
        n_along=64,
        n_across=64,
    )
    sdr_bytes, geo_bytes = sdr_p.read_bytes(), geo_p.read_bytes()

    def _xml(keys: list[str]) -> bytes:
        items = "".join(f"<Contents><Key>{k}</Key></Contents>" for k in keys)
        return (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
            f"{items}</ListBucketResult>"
        ).encode()

    def fake_opener(url: str) -> bytes:
        if "list-type=2" in url:
            if GOES16_S3_BUCKET_URL in url:
                return _xml(["ABI-L2-CMIPC/2024/167/18/OR_ABI-L2-CMIPC-M6C13_G16_test.nc"])
            if GOES18_S3_BUCKET_URL in url:
                return _xml(["ABI-L2-CMIPC/2024/167/18/OR_ABI-L2-CMIPC-M6C13_G18_test.nc"])
            if NOAA20_VIIRS_S3_BUCKET_URL in url and "VIIRS-I5-SDR" in url:
                return _xml(
                    ["VIIRS-I5-SDR/2024/06/15/SVI05_j01_d20240615_t1830000_e1831250_b34000_ops.h5"]
                )
            if NOAA20_VIIRS_S3_BUCKET_URL in url and "VIIRS-IMG-GEO-TC" in url:
                return _xml(
                    [
                        "VIIRS-IMG-GEO-TC/2024/06/15/"
                        "GITCO_j01_d20240615_t1830000_e1831250_b34000_ops.h5"
                    ]
                )
            return _xml([])
        if GOES16_S3_BUCKET_URL in url:
            return g16_bytes
        if GOES18_S3_BUCKET_URL in url:
            return g18_bytes
        if "SVI05" in url:
            return sdr_bytes
        return geo_bytes

    cases, split_df, _ = ingest_satellite_swath_cases(
        guard,
        tmp_path / "cache",
        opener=fake_opener,
        goes16_months=6,
        goes18_months=4,
        viirs_months=4,
        operations=("coarsening-f2",),
        fine_size=64,
        coarse_size=32,
        viirs_stride=1,
    )
    estate_dir = tmp_path / "sat_estate"
    write_satellite_swath_estate(estate_dir, cases, split_df, seed=20261228, cases_per_shard=16)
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
