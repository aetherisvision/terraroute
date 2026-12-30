#!/usr/bin/env python3
"""Stage E1 Vertex AI Spot runner for TerraRoute Wave-1 sharded estates.

Loads the frozen E0 Wave-1 holdout manifest (``data/holdout/holdout-wave1.json``),
enforces :class:`Wave1HoldoutGuard` fail-closed before any fetch or generation,
writes sharded Schema 0.8 estates (<500 objects per estate) onto local SSD, and
uploads them to ``gs://av-terraroute-wave1-data/estates/wave1/<regime>/`` using
stdlib HTTP + GCE metadata OAuth2 tokens (zero extra SDK dependencies).
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import logging
import os
import re
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from terraroute.data.products.hrrr_stage4 import select_wave1_synoptic_events
from terraroute.data.products.mur_sst import wave1_mur_sst_development_windows
from terraroute.study.estates.hrrr_stage4_cases import (
    hrrr_cases_for_hour,
    stage4_cases_for_hour,
    write_wave1_sharded_estate,
)
from terraroute.study.estates.mrms_scaleup import (
    cases_for_hour_wave1,
    select_wave1_mrms_events,
)
from terraroute.study.estates.mur_sst_cases import (
    cases_for_day as mur_sst_cases_for_day,
)
from terraroute.study.estates.mur_sst_cases import write_mur_sst_estate
from terraroute.study.estates.satellite_swath import (
    DEFAULT_GOES16_MONTHS,
    DEFAULT_GOES18_MONTHS,
    DEFAULT_VIIRS_MONTHS,
    ingest_satellite_swath_cases,
    write_satellite_swath_estate,
)
from terraroute.study.estates.satellite_swath import (
    Opener as SatelliteOpener,
)
from terraroute.study.estates.tier_a_spectral import TierAV2Generator
from terraroute.study.holdout_wave1 import Wave1HoldoutGuard, load_frozen_wave1

logger = logging.getLogger("terraroute.e1")

DEFAULT_PROJECT = "aetherisvision-terraroute"
DEFAULT_BUCKET = "gs://av-terraroute-wave1-data"
DEFAULT_HOLDOUT_DIR = Path("data/holdout")
DEFAULT_EARTHDATA_SECRET = "og-source-nasa-earthdata-token"
DEFAULT_REGIMES: tuple[str, ...] = (
    "tier-a-v2",
    "mrms",
    "hrrr",
    "stage4",
    "mur-sst",
    "satellite-swath",
)
DEFAULT_MRMS_TARGET_EVENTS = 420
DEFAULT_SYNOPTIC_TARGET_EVENTS = 240
DEFAULT_MUR_SST_TARGET_DAYS = 144
MAX_UPLOAD_OBJECTS = 500

_METADATA_TOKEN_URL = (
    "http://metadata.google.internal/computeMetadata/v1/instance/"
    "service-accounts/default/token"
)


def fetch_metadata_access_token(
    *,
    opener: Callable[..., Any] | None = None,
    timeout: float = 10.0,
) -> str:
    """Obtain an OAuth2 access token from the GCE/Vertex AI metadata server."""
    open_fn = opener or urllib.request.urlopen
    req = urllib.request.Request(
        _METADATA_TOKEN_URL,
        headers={"Metadata-Flavor": "Google"},
    )
    with open_fn(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    token = payload.get("access_token")
    if not isinstance(token, str) or not token:
        raise RuntimeError("GCE metadata server returned empty access_token")
    return token


def fetch_secret_payload(
    project: str,
    secret_id: str,
    *,
    access_token: str,
    version: str = "latest",
    opener: Callable[..., Any] | None = None,
    timeout: float = 15.0,
) -> str:
    """Fetch a Secret Manager payload via REST API without logging its value."""
    open_fn = opener or urllib.request.urlopen
    url = (
        f"https://secretmanager.googleapis.com/v1/projects/{project}/"
        f"secrets/{secret_id}/versions/{version}:access"
    )
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {access_token}"},
    )
    with open_fn(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    encoded = body.get("payload", {}).get("data")
    if not isinstance(encoded, str) or not encoded:
        raise RuntimeError(f"Secret {secret_id!r} returned empty payload")
    return base64.b64decode(encoded).decode("utf-8").strip()


def parse_gcs_uri(uri: str) -> tuple[str, str]:
    """Split ``gs://bucket/optional/prefix`` into ``(bucket, prefix)``."""
    if not uri.startswith("gs://"):
        raise ValueError(f"Expected gs:// URI, got {uri!r}")
    rest = uri.removeprefix("gs://").strip("/")
    if not rest:
        raise ValueError(f"Empty bucket in GCS URI {uri!r}")
    if "/" not in rest:
        return rest, ""
    bucket, prefix = rest.split("/", 1)
    return bucket, prefix.strip("/")


def upload_file_to_gcs(
    local_path: Path,
    bucket: str,
    object_name: str,
    *,
    access_token: str,
    opener: Callable[..., Any] | None = None,
    retries: int = 3,
    timeout: float = 120.0,
) -> str:
    """Upload a single file to GCS via JSON media upload API with retries."""
    open_fn = opener or urllib.request.urlopen
    data = local_path.read_bytes()
    content_type = (
        "application/json"
        if local_path.suffix == ".json"
        else "application/octet-stream"
    )
    encoded_name = urllib.parse.quote(object_name, safe="")
    url = (
        f"https://storage.googleapis.com/upload/storage/v1/b/{bucket}/o"
        f"?uploadType=media&name={encoded_name}"
    )
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(
            url,
            data=data,
            method="POST",
            headers={
                "Authorization": f"Bearer {access_token}",
                "Content-Type": content_type,
                "Content-Length": str(len(data)),
            },
        )
        try:
            with open_fn(req, timeout=timeout) as resp:
                resp.read()
            return f"gs://{bucket}/{object_name}"
        except (urllib.error.URLError, OSError) as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(2.0**attempt)
    raise RuntimeError(
        f"Failed to upload {local_path.name} to gs://{bucket}/{object_name}: {last_err}"
    )


def upload_directory_to_gcs(
    local_dir: Path,
    gcs_prefix: str,
    *,
    access_token: str,
    opener: Callable[..., Any] | None = None,
    max_objects: int = MAX_UPLOAD_OBJECTS,
) -> list[str]:
    """Upload all files under ``local_dir`` to ``gcs_prefix`` (enforcing <500 cap)."""
    files = sorted(p for p in local_dir.rglob("*") if p.is_file())
    if len(files) > max_objects:
        raise RuntimeError(
            f"Refusing upload: {len(files)} objects exceeds Wave-1 cap ({max_objects})"
        )
    bucket, prefix = parse_gcs_uri(gcs_prefix)
    uploaded: list[str] = []
    for path in files:
        rel = path.relative_to(local_dir).as_posix()
        obj_name = f"{prefix}/{rel}" if prefix else rel
        uri = upload_file_to_gcs(
            path,
            bucket,
            obj_name,
            access_token=access_token,
            opener=opener,
        )
        uploaded.append(uri)
    return uploaded


def _sha256_file(path: Path) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of ``path``."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_summary(out_dir: Path, summary: dict[str, Any]) -> Path:
    """Write ``summary`` as canonical indented JSON under ``out_dir/e1_run_summary.json``."""
    summary_path = out_dir / "e1_run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary_path


def run_tier_a_v2(
    guard: Wave1HoldoutGuard,
    out_dir: Path,
    *,
    n_cases: int = 20160,
    seed: int = 20261228,
    cases_per_shard: int = 128,
) -> dict[str, Any]:
    """Generate the Tier A v2 analytic suite and write sharded Schema 0.8 output."""
    gen = TierAV2Generator(guard, seed=seed)
    cases = gen.cases(n_cases)
    write_wave1_sharded_estate(
        out_dir,
        cases,
        sweep_id="wave1-tier-a-v2",
        generator="tier_a_v2",
        seed=seed,
        cases_per_shard=cases_per_shard,
        notes="Wave-1 Stage E1 Tier A v2 analytic suite (latlon, LCC, Polar Stereo, vectors).",
    )
    return {
        "regime": "tier-a-v2",
        "cases_written": len(cases),
        "seed": seed,
        "cases_per_shard": cases_per_shard,
    }


def run_mrms(
    guard: Wave1HoldoutGuard,
    out_dir: Path,
    cache_dir: Path,
    *,
    target_events: int = DEFAULT_MRMS_TARGET_EVENTS,
    seed: int = 20261228,
    cases_per_shard: int = 64,
) -> dict[str, Any]:
    """Ingest stratified 2020-2025 MRMS wet events and write sharded Schema 0.8 output."""
    events = select_wave1_mrms_events(
        guard,
        start_year=2020,
        end_year=2025,
        target_events=target_events,
        seed=seed,
    )
    active_cases = []
    dry_flat_cases = []
    succeeded = 0
    skipped = 0
    for ev in events:
        try:
            batch = cases_for_hour_wave1(guard, ev.window, ev.timestamp, cache_dir)
            active_cases.extend(batch.active_cases)
            dry_flat_cases.extend(batch.dry_or_flat_cases)
            succeeded += 1
        except Exception as exc:
            skipped += 1
            logger.warning(
                "Skipping MRMS event %s @ %s: %s",
                ev.window.region,
                ev.timestamp.isoformat(),
                exc,
            )
    all_cases = [*active_cases, *dry_flat_cases]
    if not all_cases:
        raise RuntimeError(
            f"MRMS E1 produced zero cases across {len(events)} selected events ({skipped} skipped)"
        )
    write_wave1_sharded_estate(
        out_dir,
        all_cases,
        sweep_id="wave1-mrms",
        generator="mrms_wave1",
        seed=seed,
        cases_per_shard=cases_per_shard,
        notes="Wave-1 Stage E1 stratified 2020-2025 MRMS precipitation estate.",
    )
    return {
        "regime": "mrms",
        "events_selected": len(events),
        "events_succeeded": succeeded,
        "events_skipped": skipped,
        "active_cases": len(active_cases),
        "dry_flat_cases": len(dry_flat_cases),
        "cases_written": len(all_cases),
    }


def run_hrrr(
    guard: Wave1HoldoutGuard,
    out_dir: Path,
    cache_dir: Path,
    *,
    target_events: int = 240,
    seed: int = 20261228,
    cases_per_shard: int = 64,
) -> dict[str, Any]:
    """Ingest stratified 2020-2025 HRRR .idx byte-range winds/DSWRF into sharded Schema 0.8."""
    events = select_wave1_synoptic_events(
        guard,
        "hrrr",
        start_year=2020,
        end_year=2025,
        target_events=target_events,
        seed=seed,
    )
    active_cases = []
    dry_flat_cases = []
    succeeded = 0
    skipped = 0
    for ev in events:
        try:
            batch = hrrr_cases_for_hour(guard, ev.window, ev.timestamp, cache_dir)
            active_cases.extend(batch.active_cases)
            dry_flat_cases.extend(batch.dry_or_flat_cases)
            succeeded += 1
        except Exception as exc:
            skipped += 1
            logger.warning(
                "Skipping HRRR event %s @ %s: %s",
                ev.window.region,
                ev.timestamp.isoformat(),
                exc,
            )
    all_cases = [*active_cases, *dry_flat_cases]
    if not all_cases:
        raise RuntimeError(
            f"HRRR E1 produced zero cases across {len(events)} selected events ({skipped} skipped)"
        )
    write_wave1_sharded_estate(
        out_dir,
        all_cases,
        sweep_id="wave1-hrrr",
        generator="hrrr_wave1",
        seed=seed,
        cases_per_shard=cases_per_shard,
        notes="Wave-1 Stage E1 stratified 2020-2025 HRRR 10-m winds (uvRelativeToGrid=1) & DSWRF.",
    )
    return {
        "regime": "hrrr",
        "events_selected": len(events),
        "events_succeeded": succeeded,
        "events_skipped": skipped,
        "active_cases": len(active_cases),
        "dry_flat_cases": len(dry_flat_cases),
        "cases_written": len(all_cases),
    }


_STAGE4_DATE_RE = re.compile(r"st4_conus\.(\d{8})\d{2}\.01h\.grb2$")


def make_stage4_tar_opener(
    cache_dir: Path,
    *,
    opener: Callable[..., Any] | None = None,
) -> Callable[[str], bytes]:
    """Fetch NCEP Stage IV daily ``.tar`` bundles from water.noaa.gov as CONUS GRIB bytes."""
    open_fn = opener or urllib.request.urlopen
    tar_cache = cache_dir / "stage4_tars"
    tar_cache.mkdir(parents=True, exist_ok=True)

    def _open(url: str) -> bytes:
        """Download or read cached Stage IV daily tar bundle and return CONUS GRIB bytes."""
        match = _STAGE4_DATE_RE.search(url)
        if not match:
            with open_fn(url, timeout=60.0) as resp:
                return bytes(resp.read())
        ymd = match.group(1)
        yyyy, mm, dd = ymd[:4], ymd[4:6], ymd[6:8]
        tar_path = tar_cache / f"ncep_stage_iv_source_files_{ymd}.tar"
        if not tar_path.is_file():
            tar_url = (
                f"https://water.noaa.gov/resources/downloads/precip/stageIV/"
                f"{yyyy}/{mm}/{dd}/ncep_stage_iv_source_files_{ymd}.tar"
            )
            with open_fn(tar_url, timeout=120.0) as resp:
                tar_path.write_bytes(resp.read())
        with tarfile.open(tar_path, "r") as tf:
            conus_members = [
                m
                for m in tf.getmembers()
                if m.isfile()
                and "conus" in Path(m.name).name.lower()
                and m.name.endswith((".grb2", ".grb", ".grb.gz", ".grb2.gz"))
            ]
            if not conus_members:
                raise RuntimeError(f"No CONUS GRIB member found in {tar_path.name}")
            extracted = tf.extractfile(conus_members[0])
            if extracted is None:
                raise RuntimeError(f"Failed to extract {conus_members[0].name}")
            raw = extracted.read()
            if conus_members[0].name.endswith(".gz"):
                return gzip.decompress(raw)
            return raw

    return _open


def run_stage4(
    guard: Wave1HoldoutGuard,
    out_dir: Path,
    cache_dir: Path,
    *,
    target_events: int = 240,
    seed: int = 20261228,
    cases_per_shard: int = 64,
) -> dict[str, Any]:
    """Ingest stratified 2020-2025 NCEP Stage IV HRAP precipitation into sharded Schema 0.8."""
    events = select_wave1_synoptic_events(
        guard,
        "stage4",
        start_year=2020,
        end_year=2025,
        target_events=target_events,
        seed=seed,
    )
    stage4_opener = make_stage4_tar_opener(cache_dir)
    active_cases = []
    dry_flat_cases = []
    succeeded = 0
    skipped = 0
    for ev in events:
        try:
            batch = stage4_cases_for_hour(
                guard, ev.window, ev.timestamp, cache_dir, opener=stage4_opener
            )
            active_cases.extend(batch.active_cases)
            dry_flat_cases.extend(batch.dry_or_flat_cases)
            succeeded += 1
        except Exception as exc:
            skipped += 1
            logger.warning(
                "Skipping Stage IV event %s @ %s: %s",
                ev.window.region,
                ev.timestamp.isoformat(),
                exc,
            )
    all_cases = [*active_cases, *dry_flat_cases]
    if not all_cases:
        raise RuntimeError(
            f"Stage IV E1 produced zero cases across {len(events)} events ({skipped} skipped)"
        )
    write_wave1_sharded_estate(
        out_dir,
        all_cases,
        sweep_id="wave1-stage4",
        generator="stage4_wave1",
        seed=seed,
        cases_per_shard=cases_per_shard,
        notes="Wave-1 Stage E1 stratified 2020-2025 NCEP Stage IV Polar Stereo HRAP precip.",
    )
    return {
        "regime": "stage4",
        "events_selected": len(events),
        "events_succeeded": succeeded,
        "events_skipped": skipped,
        "active_cases": len(active_cases),
        "dry_flat_cases": len(dry_flat_cases),
        "cases_written": len(all_cases),
    }


def _stratified_mur_days(start_year: int = 2020, end_year: int = 2025) -> list[date]:
    """Select 144 deterministic month-first days across 2020-2025 (2 per month).

    Emits Pass 1 (15th of every month across ``start_year..end_year``, 72 days
    covering all 72 months) followed by Pass 2 (5th of every month, 72 more days
    for 2x monthly redundancy). Every date lies ``<= 2025-12-15``, strictly
    outside the 7-day Wave-1 temporal buffer before held-out year 2026.
    """
    pass_one = [
        date(year, month, 15)
        for year in range(start_year, end_year + 1)
        for month in range(1, 13)
    ]
    pass_two = [
        date(year, month, 5)
        for year in range(start_year, end_year + 1)
        for month in range(1, 13)
    ]
    return [*pass_one, *pass_two]


def make_mur_cmr_opener(
    day: date,
    *,
    opener: Callable[..., Any] | None = None,
) -> Callable[[str], bytes]:
    """Filter CMR daily MUR-JPL-L4-GLOB-v4.1 query to the single granule matching ``day``."""
    open_fn = opener or urllib.request.urlopen
    day_prefix = day.strftime("%Y%m%d")

    def _open(url: str) -> bytes:
        """Fetch CMR feed JSON and disambiguate to the unique granule prefixed by ``day``."""
        with open_fn(url, timeout=60.0) as resp:
            raw = resp.read()
        payload = json.loads(raw.decode("utf-8"))
        entries = payload.get("feed", {}).get("entry", [])
        if isinstance(entries, list) and len(entries) > 1:
            matched = [
                e for e in entries if str(e.get("title", "")).startswith(day_prefix)
            ]
            if len(matched) == 1:
                payload["feed"]["entry"] = matched
                return json.dumps(payload).encode("utf-8")
        return bytes(raw)

    return _open


def run_mur_sst(
    guard: Wave1HoldoutGuard,
    out_dir: Path,
    cache_dir: Path,
    *,
    target_days: int = DEFAULT_MUR_SST_TARGET_DAYS,
    seed: int = 20261228,
    cases_per_shard: int = 32,
) -> dict[str, Any]:
    """Ingest JPL MUR SST v4.1 coastal/frontal Harmony regional subsets."""
    windows = wave1_mur_sst_development_windows(guard.manifest)
    days = _stratified_mur_days(2020, 2025)[:target_days]
    all_cases = []
    succeeded = 0
    skipped = 0
    for window in windows.values():
        for day in days:
            try:
                cases = mur_sst_cases_for_day(
                    guard,
                    window,
                    day,
                    cache_dir,
                    cmr_opener=make_mur_cmr_opener(day),
                )
                all_cases.extend(cases)
                succeeded += 1
            except Exception as exc:
                skipped += 1
                logger.warning(
                    "Skipping MUR SST %s @ %s: %s",
                    window.region,
                    day.isoformat(),
                    exc,
                )
    if not all_cases:
        raise RuntimeError(
            f"MUR SST E1 produced zero cases across {len(windows)} windows x {len(days)} days"
        )
    export = write_mur_sst_estate(
        out_dir,
        all_cases,
        sweep_id="wave1-mur-sst",
        seed=seed,
        cases_per_shard=cases_per_shard,
        notes="Wave-1 Stage E1 JPL MUR SST v4.1 coastal/frontal Harmony regional estate.",
    )
    return {
        "regime": "mur-sst",
        "windows": sorted(windows.keys()),
        "window_days_succeeded": succeeded,
        "window_days_skipped": skipped,
        "cases_written": len(all_cases),
        "total_objects": export.n_objects,
    }


def run_satellite_swath(
    guard: Wave1HoldoutGuard,
    out_dir: Path,
    cache_dir: Path,
    *,
    goes16_months: int = DEFAULT_GOES16_MONTHS,
    goes18_months: int = DEFAULT_GOES18_MONTHS,
    viirs_months: int = DEFAULT_VIIRS_MONTHS,
    seed: int = 20261228,
    cases_per_shard: int = 32,
    opener: SatelliteOpener | None = None,
) -> dict[str, Any]:
    """Ingest real NOAA GOES-16/18 ABI and NOAA-20 VIIRS observations into Schema 0.8."""
    cases, split_df, ingest_stats = ingest_satellite_swath_cases(
        guard,
        cache_dir,
        opener=opener,
        goes16_months=goes16_months,
        goes18_months=goes18_months,
        viirs_months=viirs_months,
    )
    export = write_satellite_swath_estate(
        out_dir,
        cases,
        split_df,
        sweep_id="wave1-satellite-swath",
        seed=seed,
        cases_per_shard=cases_per_shard,
    )
    return {
        "regime": "satellite-swath",
        "cases_written": export.n_cases,
        "total_objects": export.n_objects,
        "split_family_counts": export.split_family_counts,
        "sensor_counts": export.sensor_counts,
        "ingest_stats": ingest_stats,
        "seed": seed,
        "cases_per_shard": cases_per_shard,
    }


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for the Stage E1 estate runner."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--regime",
        required=True,
        choices=DEFAULT_REGIMES,
        help="Wave-1 E1 regime to execute.",
    )
    parser.add_argument(
        "--holdout-dir",
        type=Path,
        default=DEFAULT_HOLDOUT_DIR,
        help="Directory containing frozen holdout-wave1.json and .sha256.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Local staging directory (defaults to /tmp/terraroute-e1/<regime>).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Local raw download cache directory (defaults to /tmp/terraroute-cache/<regime>).",
    )
    parser.add_argument(
        "--gcs-bucket",
        default=os.environ.get("TERRAROUTE_WAVE1_BUCKET", DEFAULT_BUCKET),
        help="Destination GCS bucket URI (default: gs://av-terraroute-wave1-data).",
    )
    parser.add_argument(
        "--project",
        default=DEFAULT_PROJECT,
        help="GCP project for Secret Manager lookup (mur-sst Earthdata token).",
    )
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--n-cases", type=int, default=20160, help="Tier A v2 case count.")
    parser.add_argument(
        "--goes16-months",
        type=int,
        default=DEFAULT_GOES16_MONTHS,
        help="GOES-16 ABI Band 13 monthly samples (2020-2025, default: 60).",
    )
    parser.add_argument(
        "--goes18-months",
        type=int,
        default=DEFAULT_GOES18_MONTHS,
        help="GOES-18 ABI Band 13 monthly samples (2023-2025, default: 36).",
    )
    parser.add_argument(
        "--viirs-months",
        type=int,
        default=DEFAULT_VIIRS_MONTHS,
        help="NOAA-20 VIIRS Band I5 monthly sample days (2021-2025, default: 48).",
    )
    parser.add_argument(
        "--target-events",
        type=int,
        default=None,
        help="Stratified synoptic event count (defaults to 420 for mrms, 240 for hrrr/stage4).",
    )
    parser.add_argument(
        "--target-days",
        type=int,
        default=DEFAULT_MUR_SST_TARGET_DAYS,
        help="MUR SST stratified days (default: 144 across 2020-2025).",
    )
    parser.add_argument(
        "--skip-upload",
        action="store_true",
        help="Stage locally only without uploading to GCS (for local smoke tests).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute a Wave-1 Stage E1 estate build and optional GCS upload.

    Args:
        argv: Optional CLI argument list; defaults to ``sys.argv[1:]`` when ``None``.

    Returns:
        Process exit code (``0`` on success).
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = build_parser().parse_args(argv)
    manifest = load_frozen_wave1(args.holdout_dir)
    guard = Wave1HoldoutGuard(manifest)
    holdout_sha256 = _sha256_file(args.holdout_dir / "holdout-wave1.json")

    out_dir = args.out_dir or Path(f"/tmp/terraroute-e1/{args.regime}")
    cache_dir = args.cache_dir or Path(f"/tmp/terraroute-cache/{args.regime}")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    access_token: str | None = None
    has_earthdata = bool(
        os.environ.get("OG_SOURCE_NASA_EARTHDATA_TOKEN") or os.environ.get("EARTHDATA_TOKEN")
    )
    if not args.skip_upload or (args.regime == "mur-sst" and not has_earthdata):
        access_token = fetch_metadata_access_token()

    if args.regime == "mur-sst" and not has_earthdata:
        assert access_token is not None
        token_val = fetch_secret_payload(
            args.project,
            DEFAULT_EARTHDATA_SECRET,
            access_token=access_token,
        )
        os.environ["OG_SOURCE_NASA_EARTHDATA_TOKEN"] = token_val
        os.environ["EARTHDATA_TOKEN"] = token_val
    elif args.regime == "mur-sst":
        token_val = (
            os.environ.get("OG_SOURCE_NASA_EARTHDATA_TOKEN")
            or os.environ.get("EARTHDATA_TOKEN")
            or ""
        )
        os.environ["OG_SOURCE_NASA_EARTHDATA_TOKEN"] = token_val
        os.environ["EARTHDATA_TOKEN"] = token_val

    started_at = datetime.now(UTC).isoformat()
    logger.info("Starting Wave-1 E1 regime=%s holdout_sha256=%s", args.regime, holdout_sha256)

    if args.regime == "tier-a-v2":
        summary = run_tier_a_v2(guard, out_dir, n_cases=args.n_cases, seed=args.seed)
    elif args.regime == "mrms":
        mrms_events = (
            args.target_events
            if args.target_events is not None
            else DEFAULT_MRMS_TARGET_EVENTS
        )
        summary = run_mrms(
            guard, out_dir, cache_dir, target_events=mrms_events, seed=args.seed
        )
    elif args.regime == "hrrr":
        hrrr_events = (
            args.target_events
            if args.target_events is not None
            else DEFAULT_SYNOPTIC_TARGET_EVENTS
        )
        summary = run_hrrr(
            guard, out_dir, cache_dir, target_events=hrrr_events, seed=args.seed
        )
    elif args.regime == "stage4":
        stage4_events = (
            args.target_events
            if args.target_events is not None
            else DEFAULT_SYNOPTIC_TARGET_EVENTS
        )
        summary = run_stage4(
            guard, out_dir, cache_dir, target_events=stage4_events, seed=args.seed
        )
    elif args.regime == "satellite-swath":
        summary = run_satellite_swath(
            guard,
            out_dir,
            cache_dir,
            goes16_months=args.goes16_months,
            goes18_months=args.goes18_months,
            viirs_months=args.viirs_months,
            seed=args.seed,
        )
    else:
        summary = run_mur_sst(
            guard, out_dir, cache_dir, target_days=args.target_days, seed=args.seed
        )

    summary["started_at_utc"] = started_at
    summary["finished_at_utc"] = datetime.now(UTC).isoformat()
    summary["holdout_wave1_sha256"] = holdout_sha256

    _write_summary(out_dir, summary)

    if not args.skip_upload:
        # Always fetch a fresh GCE metadata OAuth2 token right before upload:
        # long E1 runs (e.g. 20,160 Tier A v2 cases) exceed the 60-minute token TTL.
        upload_token = fetch_metadata_access_token()
        gcs_prefix = f"{args.gcs_bucket.rstrip('/')}/estates/wave1/{args.regime}"
        uploaded = upload_directory_to_gcs(out_dir, gcs_prefix, access_token=upload_token)
        summary["gcs_prefix"] = gcs_prefix
        summary["uploaded_objects"] = len(uploaded)
        _write_summary(out_dir, summary)
        # Re-upload final summary with upload count
        bucket, prefix = parse_gcs_uri(gcs_prefix)
        upload_file_to_gcs(
            out_dir / "e1_run_summary.json",
            bucket,
            f"{prefix}/e1_run_summary.json",
            access_token=upload_token,
        )
        logger.info("Uploaded %d objects to %s", len(uploaded), gcs_prefix)

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
