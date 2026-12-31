"""Unit, BDD, integration, and regression tests for Stage E5 held-out estate ingest.

Covers ``scripts/run_wave1_e5_ingest_holdout.py``:
- Fail-closed frozen Stage E4b preregistration SHA-256 verification before any held-out
  data fetch or file write.
- Strict held-out scope enforcement (zero overlap with ``development_regions`` or
  years ``<= 2025``) across all 6 Wave-1 regimes (``tier-a-v2``, ``hrrr``, ``stage4``,
  ``mrms``, ``mur-sst``, ``satellite-swath`` with 2026 GOES-19/GOES-18 + NOAA-20 VIIRS).
- Explicit ``split_assignments.csv`` writing ``split = "test"`` and family disjointness
  verification, round-tripped through ``load_ladder_frame(..., splits=("test",))``.
- Fresh GCE metadata OAuth2 access-token fetch immediately prior to GCS upload to
  ``gs://av-terraroute-wave1-data/estates/wave1-confirmatory/<regime>/`` (< 500 objects).
"""

from __future__ import annotations

import importlib.util
import io
import json
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from terraroute.data.products.common import SpatialWindow
from terraroute.study.estates.cases import EstateCase
from terraroute.study.features.frame import load_ladder_frame
from terraroute.study.holdout import HeldOutDataError
from terraroute.study.holdout_wave1 import load_frozen_wave1
from terraroute.study.operators.geographic import GeoGrid
from terraroute.study.preregistration import (
    WAVE1_FILE_NAME,
    PreregistrationError,
    load_frozen_wave1_preregistration,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HOLDOUT_DIR = REPO_ROOT / "data" / "holdout"
PREREG_DIR = REPO_ROOT / "data" / "preregistration"
PREREG_FILE = PREREG_DIR / WAVE1_FILE_NAME
INGEST_SCRIPT = REPO_ROOT / "scripts" / "run_wave1_e5_ingest_holdout.py"


def _load_ingest_module() -> Any:
    """Import ``scripts/run_wave1_e5_ingest_holdout.py`` as a Python module."""
    if not INGEST_SCRIPT.is_file():
        raise FileNotFoundError(f"Missing script under test: {INGEST_SCRIPT}")
    spec = importlib.util.spec_from_file_location("run_wave1_e5_ingest_holdout", INGEST_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeHttpResponse(io.BytesIO):
    """Minimal context-manager HTTP response stub for stdlib ``urllib``."""

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def _frozen_prereg_sha256() -> str:
    """Return the verified SHA-256 of the frozen Stage E4b preregistration on disk."""
    return load_frozen_wave1_preregistration(PREREG_DIR).sha256()


def _synthetic_held_out_case(
    *,
    estate: str,
    config_id: str,
    family: str,
    variable: str = "precip",
    units: str = "mm",
    semantics: str = "flux_extensive",
) -> EstateCase:
    """Build a small valid Schema 0.8 ``EstateCase`` for offline writer/loader tests."""
    src = GeoGrid(np.linspace(-123.0, -121.5, 9), np.linspace(46.0, 47.5, 9))
    dst = GeoGrid(np.linspace(-123.0, -121.5, 17), np.linspace(46.0, 47.5, 17))
    rng = np.random.default_rng(42)
    coarse = rng.uniform(0.5, 5.0, size=(8, 8))
    ref = rng.uniform(0.5, 5.0, size=(16, 16))
    return EstateCase(
        estate=estate,
        config_id=config_id,
        family=family,
        variable=variable,
        units=units,
        semantics=semantics,
        source=src,
        target=dst,
        coarse=coarse,
        reference=ref,
        geometry="refinement-f2",
        src_grid_kind="rectilinear-source",
        dst_grid_kind="rectilinear-target",
        reference_provenance="product-self-reference",
        identity=f"https://example.invalid/{config_id}",
        vacuous_methods=(),
        attributes={"product": estate, "region": "wave1-held-pacific-nw", "std_coarse": 1.2},
        src_crs="EPSG:4326",
        dst_crs="EPSG:4326",
        src_datum="WGS84",
        dst_datum="WGS84",
    )


def test_bdd_fail_closed_preregistration_sha256_mismatch_before_any_fetch_or_write(
    tmp_path: Path,
) -> None:
    """Given a mismatched --preregistration-sha256, ingest refuses before any I/O."""
    mod = _load_ingest_module()
    out_dir = tmp_path / "held-out-tier-a"
    cache_dir = tmp_path / "cache"
    bad_sha = "0" * 64
    assert bad_sha != _frozen_prereg_sha256()

    with pytest.raises(PreregistrationError, match="does not match"):
        mod.main(
            [
                "--regime",
                "tier-a-v2",
                "--preregistration",
                str(PREREG_FILE),
                "--preregistration-sha256",
                bad_sha,
                "--holdout-dir",
                str(HOLDOUT_DIR),
                "--out-dir",
                str(out_dir),
                "--cache-dir",
                str(cache_dir),
                "--n-cases",
                "4",
                "--skip-upload",
            ]
        )

    assert not out_dir.exists()


def test_fail_closed_missing_preregistration_file_refused(tmp_path: Path) -> None:
    """Missing preregistration directory or sidecar fails closed before any fetch."""
    mod = _load_ingest_module()
    empty_prereg = tmp_path / "missing_prereg"
    empty_prereg.mkdir()

    with pytest.raises((FileNotFoundError, PreregistrationError)):
        mod.verify_preregistration_lock(
            empty_prereg / WAVE1_FILE_NAME,
            _frozen_prereg_sha256(),
            holdout_dir=HOLDOUT_DIR,
        )


def test_confirmatory_guard_strictly_enforces_held_out_regions_and_2026_only() -> None:
    """Wave1ConfirmatoryGuard accepts held-out 2026 scope and refuses all dev scope."""
    mod = _load_ingest_module()
    manifest = load_frozen_wave1(HOLDOUT_DIR)
    guard = mod.Wave1ConfirmatoryGuard(manifest)

    # All 9 held-out regions succeed for hrrr in 2026.
    ts_2026 = datetime(2026, 6, 15, 18, 0, tzinfo=UTC)
    for win in manifest.held_out_regions:
        guard.check_window(win, product="hrrr")
    guard.check_time("hrrr", ts_2026)

    # Land vs coastal product restrictions enforced.
    land_win = next(w for w in manifest.held_out_regions if w.region == "wave1-held-pacific-nw")
    coastal_win = next(
        w for w in manifest.held_out_regions if w.region == "wave1-held-sst-gulf-maine"
    )
    guard.check_window(land_win, product="mrms")
    guard.check_window(land_win, product="stage4")
    guard.check_window(coastal_win, product="mur_sst")

    with pytest.raises(HeldOutDataError):
        guard.check_window(land_win, product="mur_sst")
    with pytest.raises(HeldOutDataError):
        guard.check_window(coastal_win, product="mrms")
    with pytest.raises(HeldOutDataError):
        guard.check_window(coastal_win, product="stage4")

    # Every development region is strictly refused.
    for dev_win in manifest.development_regions:
        with pytest.raises(HeldOutDataError):
            guard.check_window(dev_win, product="hrrr")

    # Any unknown/unregistered box is refused.
    rogue = SpatialWindow(
        region="wave1-held-pacific-nw",
        lat_min=39.0,
        lat_max=40.5,
        lon_min=-122.5,
        lon_max=-121.0,
    )
    with pytest.raises(HeldOutDataError):
        guard.check_window(rogue, product="hrrr")

    # Non-2026 timestamps (<= 2025 or >= 2027) and naive datetimes are strictly refused.
    for bad_ts in (
        datetime(2025, 12, 31, 23, 59, tzinfo=UTC),
        datetime(2024, 7, 1, 12, 0, tzinfo=UTC),
        datetime(2027, 1, 1, 0, 0, tzinfo=UTC),
        datetime(2026, 6, 15, 18, 0),  # naive
    ):
        with pytest.raises(HeldOutDataError):
            guard.check_time("hrrr", bad_ts)


def test_held_out_schedules_have_zero_dev_overlap_and_strict_2026_dates() -> None:
    """All synoptic, MUR SST, and satellite schedules contain only held-out regions & 2026."""
    mod = _load_ingest_module()
    manifest = load_frozen_wave1(HOLDOUT_DIR)
    guard = mod.Wave1ConfirmatoryGuard(manifest)
    dev_names = {w.region for w in manifest.development_regions}
    held_names = {w.region for w in manifest.held_out_regions}

    # HRRR: all 9 held-out regions, 72 events in 2026-01-15..2026-11-15
    hrrr_events = mod.select_held_out_synoptic_events(guard, "hrrr", target_events=72, seed=2026)
    assert len(hrrr_events) == 72
    assert {e.window.region for e in hrrr_events} == held_names
    assert not ({e.window.region for e in hrrr_events} & dev_names)
    assert all(date(2026, 1, 15) <= e.timestamp.date() <= date(2026, 11, 15) for e in hrrr_events)

    # Stage IV & MRMS: strictly the 6 land held-out regions
    for prod in ("stage4", "mrms"):
        evs = mod.select_held_out_synoptic_events(guard, prod, target_events=72, seed=2026)
        assert len(evs) == 72
        regions = {e.window.region for e in evs}
        assert len(regions) == 6
        assert regions <= held_names
        assert all("-sst-" not in r for r in regions)
        assert all(date(2026, 1, 15) <= e.timestamp.date() <= date(2026, 11, 15) for e in evs)

    # MUR SST: 24 days in 2026 (up to 2026-12-15), 3 coastal held-out regions
    mur_windows = mod.held_out_mur_sst_windows(manifest)
    assert set(mur_windows) == {
        "wave1-held-sst-gulf-maine",
        "wave1-held-sst-california-bight",
        "wave1-held-sst-florida-straits",
    }
    mur_days = mod.stratified_2026_mur_days(target_days=24)
    assert len(mur_days) == 24
    assert all(d.year == 2026 and d <= date(2026, 12, 15) for d in mur_days)
    assert len({d.month for d in mur_days}) == 12

    # Satellite swath: GOES-19 (East) + GOES-18 (West) + NOAA-20 VIIRS over 3 coastal blocks
    sat_sched = mod.build_held_out_satellite_schedule(guard, goes_months=11, viirs_months=11)
    goes_sats = {sat for sat, _, _ in sat_sched.goes_tasks}
    assert goes_sats == {"goes19", "goes18"}
    for _sat, ts, win in sat_sched.goes_tasks:
        assert ts.year == 2026 and 1 <= ts.month <= 11
        assert win.region in mur_windows
        assert win.region not in dev_names
    for day, wins in sat_sched.viirs_tasks:
        assert day.year == 2026 and 1 <= day.month <= 11
        assert {w.region for w in wins} == set(mur_windows)


def test_fetch_goes_2026_abi_url_routes_goes19_and_goes18_buckets() -> None:
    """GOES-19 resolves from noaa-goes19 S3 bucket and GOES-18 from noaa-goes18."""
    mod = _load_ingest_module()
    seen_urls: list[str] = []

    def fake_opener(url: str) -> bytes:
        seen_urls.append(url)
        key = "ABI-L2-CMIPC/2026/015/18/OR_ABI-L2-CMIPC-M6C13_G19_s20260151801170.nc"
        if "noaa-goes18" in url:
            key = "ABI-L2-CMIPC/2026/015/18/OR_ABI-L2-CMIPC-M6C13_G18_s20260151801170.nc"
        xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
            f"<Contents><Key>{key}</Key></Contents>"
            "</ListBucketResult>"
        )
        return xml.encode("utf-8")

    ts = datetime(2026, 1, 15, 18, 0, tzinfo=UTC)
    url19 = mod.fetch_goes_2026_abi_url("goes19", ts, opener=fake_opener)
    url18 = mod.fetch_goes_2026_abi_url("goes18", ts, opener=fake_opener)

    assert url19.startswith("https://noaa-goes19.s3.amazonaws.com/")
    assert url18.startswith("https://noaa-goes18.s3.amazonaws.com/")
    assert any("noaa-goes19.s3.amazonaws.com" in u for u in seen_urls)
    assert any("noaa-goes18.s3.amazonaws.com" in u for u in seen_urls)


def test_bdd_tier_a_v2_holdout_round_trips_into_load_ladder_frame_test_split(
    tmp_path: Path,
) -> None:
    """Offline tier-a-v2 held-out ingest writes split=test and loads cleanly into Stage E5."""
    mod = _load_ingest_module()
    prereg_sha = _frozen_prereg_sha256()
    out_dir = tmp_path / "confirmatory-tier-a-v2"
    cache_dir = tmp_path / "cache"

    rc = mod.main(
        [
            "--regime",
            "tier-a-v2",
            "--preregistration",
            str(PREREG_FILE),
            "--preregistration-sha256",
            prereg_sha,
            "--holdout-dir",
            str(HOLDOUT_DIR),
            "--out-dir",
            str(out_dir),
            "--cache-dir",
            str(cache_dir),
            "--n-cases",
            "10",
            "--seed",
            "20260101",
            "--skip-upload",
        ]
    )
    assert rc == 0

    # Manifest carries the exact Stage E4b preregistration confirmatory stamp.
    manifest_json = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_json["confirmatory"]["preregistration_sha256"] == prereg_sha

    # split_assignments.csv marks every config as split = "test" with tiera-v2-held- family IDs.
    split_csv = out_dir / "split_assignments.csv"
    assert split_csv.is_file()
    split_df = pd.read_csv(split_csv)
    assert len(split_df) == 10
    assert set(split_df["split"]) == {"test"}
    assert all(str(f).startswith("tiera-v2-held-") for f in split_df["family_key"])

    # Extrapolation cases actually hit the frozen held-out tier_a_v2_ranges.
    summary = json.loads((out_dir / "e5_holdout_ingest_summary.json").read_text(encoding="utf-8"))
    assert summary["cases_written"] == 10
    assert summary["extrapolation_cases"] > 0
    assert summary["in_range_held_out_cases"] > 0
    assert summary["total_objects"] < 500

    # Loads seamlessly into Stage E5 load_ladder_frame(..., splits=("test",)).
    frame = load_ladder_frame(
        out_dir,
        splits=("test",),
        require_pairs=False,
        include_schema_08_columns=True,
    )
    assert not frame.keys.empty
    assert set(frame.keys["split"]) == {"test"}
    assert frame.keys["config_id"].nunique() == 10

    # Refuses development split loading on confirmatory export.
    with pytest.raises(HeldOutDataError):
        load_ladder_frame(out_dir, splits=("train",), require_pairs=False)


def test_write_confirmatory_sharded_estate_enforces_disjointness_and_test_split(
    tmp_path: Path,
) -> None:
    """Confirmatory writer refuses dev-prefixed families and loads cleanly as split='test'."""
    mod = _load_ingest_module()
    prereg_sha = _frozen_prereg_sha256()

    # Refuses any development-named family.
    leaked_case = _synthetic_held_out_case(
        estate="mrms",
        config_id="mrms-wave1-dev-northern-ca-20250615T12-refinement-f2",
        family="mrms-wave1-dev-northern-ca-2025-06",
    )
    with pytest.raises(HeldOutDataError, match="disjoint"):
        mod.write_confirmatory_sharded_estate(
            tmp_path / "leaked",
            [leaked_case],
            sweep_id="wave1-confirmatory-mrms",
            generator="mrms_wave1_confirmatory",
            preregistration_sha256=prereg_sha,
            regime="mrms",
        )

    # Accepts strict held-out 2026 family and loads cleanly via load_ladder_frame.
    valid_cases = [
        _synthetic_held_out_case(
            estate="mrms",
            config_id=f"mrms-wave1-held-pacific-nw-20260{m}15T12-refinement-f2",
            family=f"mrms-wave1-held-pacific-nw-2026-0{m}",
        )
        for m in (1, 2)
    ]
    out_dir = tmp_path / "mrms-confirmatory"
    n_objects = mod.write_confirmatory_sharded_estate(
        out_dir,
        valid_cases,
        sweep_id="wave1-confirmatory-mrms",
        generator="mrms_wave1_confirmatory",
        preregistration_sha256=prereg_sha,
        regime="mrms",
    )
    assert n_objects < 500
    frame = load_ladder_frame(
        out_dir,
        splits=("test",),
        require_pairs=False,
        include_schema_08_columns=True,
    )
    assert set(frame.keys["split"]) == {"test"}
    assert set(frame.keys["family"]) == {
        "mrms-wave1-held-pacific-nw-2026-01",
        "mrms-wave1-held-pacific-nw-2026-02",
    }


def test_fresh_metadata_oauth2_token_fetched_immediately_before_gcs_upload(
    tmp_path: Path,
) -> None:
    """GCS upload fetches a fresh metadata token right before uploading to confirmatory prefix."""
    mod = _load_ingest_module()
    prereg_sha = _frozen_prereg_sha256()
    out_dir = tmp_path / "tier-a-upload"
    cache_dir = tmp_path / "cache"

    token_calls: list[str] = []
    uploaded_urls: list[tuple[str, str]] = []

    def fake_urlopen(req: Any, timeout: float = 30.0) -> _FakeHttpResponse:
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if "metadata.google.internal" in url:
            tok = f"fresh-token-{len(token_calls) + 1}"
            token_calls.append(tok)
            return _FakeHttpResponse(json.dumps({"access_token": tok}).encode("utf-8"))
        if "storage.googleapis.com/upload" in url:
            auth = req.headers.get("Authorization", "")
            uploaded_urls.append((url, auth))
            return _FakeHttpResponse(b"{}")
        raise AssertionError(f"Unexpected URL: {url}")

    rc = mod.run_cli_with_opener(
        [
            "--regime",
            "tier-a-v2",
            "--preregistration",
            str(PREREG_FILE),
            "--preregistration-sha256",
            prereg_sha,
            "--holdout-dir",
            str(HOLDOUT_DIR),
            "--out-dir",
            str(out_dir),
            "--cache-dir",
            str(cache_dir),
            "--n-cases",
            "4",
            "--seed",
            "20260101",
        ],
        opener=fake_urlopen,
    )
    assert rc == 0
    assert len(token_calls) >= 1
    assert uploaded_urls
    latest_token = token_calls[-1]
    assert all(auth == f"Bearer {latest_token}" for _, auth in uploaded_urls)
    assert all("estates%2Fwave1-confirmatory%2Ftier-a-v2%2F" in url for url, _ in uploaded_urls)
