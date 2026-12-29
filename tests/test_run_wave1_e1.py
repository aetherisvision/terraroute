"""Offline unit tests for scripts/run_wave1_e1.py (Stage E1 Vertex AI runner)."""

from __future__ import annotations

import base64
import gzip
import importlib.util
import io
import json
import tarfile
from datetime import date
from pathlib import Path

import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_wave1_e1.py"
_SPEC = importlib.util.spec_from_file_location("run_wave1_e1", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
run_wave1_e1 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(run_wave1_e1)


class _FakeResponse(io.BytesIO):
    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def test_parse_gcs_uri() -> None:
    assert run_wave1_e1.parse_gcs_uri("gs://av-terraroute-wave1-data") == (
        "av-terraroute-wave1-data",
        "",
    )
    assert run_wave1_e1.parse_gcs_uri("gs://av-terraroute-wave1-data/estates/wave1/mrms/") == (
        "av-terraroute-wave1-data",
        "estates/wave1/mrms",
    )
    with pytest.raises(ValueError):
        run_wave1_e1.parse_gcs_uri("https://example.com/bucket")


def test_fetch_metadata_token_and_secret() -> None:
    def fake_token_opener(req, timeout=10.0):
        assert req.get_header("Metadata-flavor") == "Google"
        return _FakeResponse(json.dumps({"access_token": "tok-123"}).encode("utf-8"))

    token = run_wave1_e1.fetch_metadata_access_token(opener=fake_token_opener)
    assert token == "tok-123"

    encoded = base64.b64encode(b"earthdata-secret-val\n").decode("ascii")

    def fake_secret_opener(req, timeout=15.0):
        assert req.get_header("Authorization") == "Bearer tok-123"
        assert "aetherisvision-terraroute" in req.full_url
        return _FakeResponse(json.dumps({"payload": {"data": encoded}}).encode("utf-8"))

    secret = run_wave1_e1.fetch_secret_payload(
        "aetherisvision-terraroute",
        "og-source-nasa-earthdata-token",
        access_token=token,
        opener=fake_secret_opener,
    )
    assert secret == "earthdata-secret-val"


def test_upload_directory_enforces_object_cap(tmp_path: Path) -> None:
    (tmp_path / "a.json").write_text("{}")
    (tmp_path / "b.parquet").write_bytes(b"PAR1")
    uploaded_urls: list[str] = []

    def fake_upload_opener(req, timeout=120.0):
        uploaded_urls.append(req.full_url)
        return _FakeResponse(b"{}")

    uris = run_wave1_e1.upload_directory_to_gcs(
        tmp_path,
        "gs://av-terraroute-wave1-data/estates/wave1/tier-a-v2",
        access_token="tok-123",
        opener=fake_upload_opener,
        max_objects=5,
    )
    assert uris == [
        "gs://av-terraroute-wave1-data/estates/wave1/tier-a-v2/a.json",
        "gs://av-terraroute-wave1-data/estates/wave1/tier-a-v2/b.parquet",
    ]
    assert len(uploaded_urls) == 2

    with pytest.raises(RuntimeError, match="exceeds Wave-1 cap"):
        run_wave1_e1.upload_directory_to_gcs(
            tmp_path,
            "gs://av-terraroute-wave1-data/estates/wave1/tier-a-v2",
            access_token="tok-123",
            opener=fake_upload_opener,
            max_objects=1,
        )


def test_tier_a_v2_cli_smoke_skip_upload(tmp_path: Path) -> None:
    out_dir = tmp_path / "tier-a-v2"
    rc = run_wave1_e1.main(
        [
            "--regime",
            "tier-a-v2",
            "--out-dir",
            str(out_dir),
            "--n-cases",
            "4",
            "--skip-upload",
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "e1_run_summary.json").read_text())
    assert summary["regime"] == "tier-a-v2"
    assert summary["cases_written"] == 4
    assert len(summary["holdout_wave1_sha256"]) == 64
    assert (out_dir / "manifest.json").is_file()


def test_stage4_tar_opener_extracts_conus_grib2(tmp_path: Path) -> None:
    tar_buf = io.BytesIO()
    payload = b"GRIB-FAKE-CONUS-PAYLOAD"
    with tarfile.open(fileobj=tar_buf, mode="w") as tf:
        info = tarfile.TarInfo(name="ncep_stage_iv_source_files_20240615/conus_20240615_24h.grb2")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    tar_bytes = tar_buf.getvalue()
    seen_urls: list[str] = []

    def fake_opener(url: str, timeout: float = 120.0) -> _FakeResponse:
        seen_urls.append(url)
        return _FakeResponse(tar_bytes)

    opener = run_wave1_e1.make_stage4_tar_opener(tmp_path, opener=fake_opener)
    data1 = opener(
        "https://water.noaa.gov/resources/downloads/precip/stageIV/2024/06/15/st4_conus.2024061512.01h.grb2"
    )
    assert data1 == payload
    # Second call for same day hits local SSD cache (zero extra HTTP download)
    data2 = opener(
        "https://water.noaa.gov/resources/downloads/precip/stageIV/2024/06/15/st4_conus.2024061518.01h.grb2"
    )
    assert data2 == payload
    assert seen_urls == [
        "https://water.noaa.gov/resources/downloads/precip/stageIV/2024/06/15/ncep_stage_iv_source_files_20240615.tar"
    ]

    # Also verify gzipped early-2020 .grb.gz extraction
    gz_buf = io.BytesIO()
    gz_payload = gzip.compress(b"GRIB1-EARLY-2020")
    with tarfile.open(fileobj=gz_buf, mode="w") as tf:
        info = tarfile.TarInfo(name="ncep_stage_iv_source_files_20200331/conus_20200331_24h.grb.gz")
        info.size = len(gz_payload)
        tf.addfile(info, io.BytesIO(gz_payload))
    gz_opener = run_wave1_e1.make_stage4_tar_opener(
        tmp_path, opener=lambda url, timeout=120.0: _FakeResponse(gz_buf.getvalue())
    )
    assert (
        gz_opener(
            "https://water.noaa.gov/resources/downloads/precip/stageIV/2020/03/31/st4_conus.2020033112.01h.grb2"
        )
        == b"GRIB1-EARLY-2020"
    )


def test_mur_cmr_opener_selects_exact_day_granule() -> None:
    cmr_body = json.dumps(
        {
            "feed": {
                "entry": [
                    {"id": "G1-POCLOUD", "title": "20240615090000-JPL-L4_GHRSST-SSTfnd-MUR"},
                    {"id": "G2-POCLOUD", "title": "20240616090000-JPL-L4_GHRSST-SSTfnd-MUR"},
                ]
            }
        }
    ).encode("utf-8")
    cmr_opener = run_wave1_e1.make_mur_cmr_opener(
        date(2024, 6, 15),
        opener=lambda url, timeout=60.0: _FakeResponse(cmr_body),
    )
    filtered = json.loads(cmr_opener("https://cmr.earthdata.nasa.gov/search/granules.json"))
    assert [e["id"] for e in filtered["feed"]["entry"]] == ["G1-POCLOUD"]


def test_satellite_swath_cli_smoke_skip_upload_and_prefreeze_defaults(tmp_path: Path) -> None:
    assert "satellite-swath" in run_wave1_e1.DEFAULT_REGIMES
    assert run_wave1_e1.DEFAULT_MRMS_TARGET_EVENTS >= 420
    assert run_wave1_e1.DEFAULT_MUR_SST_TARGET_DAYS >= 72
    out_dir = tmp_path / "satellite-swath"
    rc = run_wave1_e1.main(
        [
            "--regime",
            "satellite-swath",
            "--out-dir",
            str(out_dir),
            "--n-satellite-cases",
            "12",
            "--skip-upload",
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "e1_run_summary.json").read_text())
    assert summary["regime"] == "satellite-swath"
    assert summary["cases_written"] == 12
    assert summary["total_objects"] < 500
    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "split_assignments.csv").is_file()
