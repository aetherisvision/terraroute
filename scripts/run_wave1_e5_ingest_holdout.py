#!/usr/bin/env python3
"""Stage E5 held-out confirmatory estate ingestion runner for AMS AIES.

Ingests and stages held-out 2026 confirmatory estates strictly AFTER the Stage E4b
preregistration (``data/preregistration/wave1_aies_preregistration.json``) has been
cryptographically verified on disk against its ``.sha256`` sidecar and the caller's
``--preregistration-sha256`` pin.

Scientific & Fail-Closed Guarantees:
1. **Preregistration Lock Gate:** Verifies ``wave1_aies_preregistration.json``,
   its ``.sha256`` sidecar, ``--preregistration-sha256``, and the Stage E0
   ``data/holdout/holdout-wave1.json`` link BEFORE performing any held-out fetch
   or writing any file.
2. **Strict Held-Out Scope (Zero Development Overlap):**
   :class:`Wave1ConfirmatoryGuard` enforces the exact mirror image of
   :class:`~terraroute.study.holdout_wave1.Wave1HoldoutGuard` — permitting ONLY
   registered ``held_out_regions`` (>= 400 km from every development block),
   ONLY 2026 UTC timestamps, and (for extrapolation draws) ``tier_a_v2_ranges``.
3. **Confirmatory Split & Disjointness Stamp:** Every confirmatory estate is
   written as a sharded Schema 0.8 export (< 500 objects) with
   ``manifest.json["confirmatory"]["preregistration_sha256"]`` AND an explicit
   ``split_assignments.csv`` mapping every ``config_id`` / ``family_key`` to
   ``split = "test"``, verified 100% disjoint from development family IDs.
4. **Fresh-Token GCS Upload:** Fetches a fresh GCE metadata OAuth2 token
   immediately before uploading to
   ``gs://av-terraroute-wave1-data/estates/wave1-confirmatory/<regime>/``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
import os
import re
import sys
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Literal, cast

import h5py
import numpy as np
import pandas as pd

from terraroute.data.contract import MAX_ESTATE_OBJECTS
from terraroute.data.family_split import validate_split_coverage, write_split_assignments
from terraroute.data.products.common import SpatialWindow
from terraroute.logging_utils import configure_structured_logging
from terraroute.study.estates.cases import EstateCase
from terraroute.study.estates.hrrr_stage4_cases import (
    hrrr_cases_for_hour,
    stage4_cases_for_hour,
)
from terraroute.study.estates.mrms_scaleup import (
    cases_for_hour_wave1,
    wave1_monthly_family,
)
from terraroute.study.estates.mur_sst_cases import (
    cases_for_day as mur_sst_cases_for_day,
)
from terraroute.study.estates.mur_sst_cases import write_mur_sst_estate
from terraroute.study.estates.satellite_swath import (
    DEFAULT_COARSE_SIZE,
    DEFAULT_FINE_SIZE,
    GOES18_S3_BUCKET_URL,
    GOES_ABI_BAND13_TOKEN,
    GOES_ABI_PRODUCT,
    SatelliteOperation,
    _download_cached,
    build_goes_abi_cases,
    build_viirs_swath_cases,
    decode_goes_abi_cmi,
    decode_viirs_i5_pair,
    discover_viirs_pairs_for_day,
    list_s3_keys,
)
from terraroute.study.estates.satellite_swath import (
    Opener as SatelliteOpener,
)
from terraroute.study.estates.tier_a_spectral import (
    DEVELOPMENT_RANGES,
    TIER_A_V2_GRID_FAMILIES,
    TIER_A_V2_OPERATIONS,
    TIER_A_V2_QUANTITY_CLASSES,
    TierAV2Generator,
    held_out_ranges_wave1,
)
from terraroute.study.estates.writer import SCHEMA_VERSION_08, EstateWriter
from terraroute.study.holdout import HeldOutDataError
from terraroute.study.holdout_wave1 import (
    TIER_A_V2_PARAMETERS,
    Wave1HoldoutManifest,
    Wave1Product,
    edge_to_edge_distance_km,
    load_frozen_wave1,
    validate_wave1_product,
)
from terraroute.study.preregistration import (
    WAVE1_FILE_NAME,
    PreregistrationError,
    Wave1Preregistration,
    cross_check_wave1,
    load_frozen_wave1_preregistration,
)


def _load_sibling_script(module_name: str, filename: str) -> Any:
    """Load a sibling CLI module under ``scripts/`` for DRY helper reuse."""
    script_path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load sibling script {script_path.name}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


_E1 = _load_sibling_script("_terraroute_run_wave1_e1", "run_wave1_e1.py")

DEFAULT_PROJECT: str = _E1.DEFAULT_PROJECT
DEFAULT_HOLDOUT_DIR = Path("data/holdout")
DEFAULT_PREREGISTRATION_PATH = Path("data/preregistration") / WAVE1_FILE_NAME
DEFAULT_EARTHDATA_SECRET: str = _E1.DEFAULT_EARTHDATA_SECRET
DEFAULT_CONFIRMATORY_GCS_PREFIX = "gs://av-terraroute-wave1-data/estates/wave1-confirmatory"
DEFAULT_REGIMES: tuple[str, ...] = (
    "tier-a-v2",
    "mrms",
    "hrrr",
    "stage4",
    "mur-sst",
    "satellite-swath",
)

GOES19_S3_BUCKET_URL = "https://noaa-goes19.s3.amazonaws.com"
"""Public NOAA NODD S3 HTTPS endpoint for GOES-19 ABI (GOES-East, 2025-present)."""

GOES19_HELD_OUT_REGIONS: tuple[str, ...] = (
    "wave1-held-sst-gulf-maine",
    "wave1-held-sst-florida-straits",
)
"""East coastal held-out blocks observed cleanly by GOES-19 East in 2026."""

GOES18_HELD_OUT_REGIONS: tuple[str, ...] = ("wave1-held-sst-california-bight",)
"""West coastal held-out block observed cleanly by GOES-18 West in 2026."""

VIIRS_HELD_OUT_REGIONS: tuple[str, ...] = (
    "wave1-held-sst-gulf-maine",
    "wave1-held-sst-california-bight",
    "wave1-held-sst-florida-straits",
)
"""Coastal held-out blocks targeted for 2026 NOAA-20 VIIRS swath extraction."""

DEFAULT_SYNOPTIC_TARGET_EVENTS = 72
DEFAULT_MUR_SST_TARGET_DAYS = 24
DEFAULT_TIER_A_CASES = 1000
DEFAULT_TIER_A_EXTRAP_FRACTION = 0.6
DEFAULT_SAT_MONTHS = 11
HELD_OUT_SYNOPTIC_START = date(2026, 1, 15)
HELD_OUT_SYNOPTIC_END = date(2026, 11, 15)
HELD_OUT_MUR_MAX_DATE = date(2026, 12, 15)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_COORD_ATOL = 1e-6
_VIIRS_FILL_GEO_THRESHOLD = -900.0
_SYNOPTIC_HOURS_UTC: tuple[int, ...] = (0, 6, 12, 18)

Goes2026Satellite = Literal["goes19", "goes18"]


@dataclass(frozen=True)
class HeldOutSynopticEvent:
    """One guard-verified 2026 held-out synoptic weather event."""

    product: Literal["hrrr", "stage4", "mrms"]
    window: SpatialWindow
    timestamp: datetime


@dataclass(frozen=True)
class HeldOutSatelliteSchedule:
    """Verified 2026 held-out schedule for GOES-19, GOES-18, and NOAA-20 VIIRS."""

    goes_tasks: tuple[tuple[Goes2026Satellite, datetime, SpatialWindow], ...]
    viirs_tasks: tuple[tuple[date, tuple[SpatialWindow, ...]], ...]


def verify_preregistration_lock(
    preregistration_path: Path,
    expected_sha256: str,
    *,
    holdout_dir: Path = DEFAULT_HOLDOUT_DIR,
) -> Wave1Preregistration:
    """Verify frozen Stage E4b preregistration file, sidecar, CLI SHA-256, and E0 link.

    Must execute BEFORE any held-out fetch or file write. Fails closed with
    :class:`PreregistrationError` or :class:`FileNotFoundError` on any mismatch.

    Args:
        preregistration_path: Path to ``wave1_aies_preregistration.json`` (or its dir).
        expected_sha256: 64-character lowercase hex SHA-256 supplied by caller.
        holdout_dir: Directory containing frozen ``holdout-wave1.json`` and ``.sha256``.

    Returns:
        Verified :class:`Wave1Preregistration` document.
    """
    if not _SHA256_RE.fullmatch(expected_sha256):
        raise PreregistrationError(
            "--preregistration-sha256 must be a 64-character lowercase hex digest"
        )
    if preregistration_path.is_dir():
        prereg_dir = preregistration_path
    else:
        if preregistration_path.name != WAVE1_FILE_NAME:
            raise PreregistrationError(
                f"Expected frozen file named {WAVE1_FILE_NAME!r}, got {preregistration_path.name!r}"
            )
        prereg_dir = preregistration_path.parent

    document = load_frozen_wave1_preregistration(prereg_dir)
    if document.sha256() != expected_sha256:
        raise PreregistrationError(
            f"Frozen preregistration sha256 {document.sha256()} does not match "
            f"--preregistration-sha256 {expected_sha256}"
        )
    cross_check_wave1(document, holdout_dir=holdout_dir)
    return document


class Wave1ConfirmatoryGuard:
    """Fail-closed held-out confirmatory guard (mirror image of ``Wave1HoldoutGuard``).

    Permits ONLY registered ``held_out_regions`` (>= 400 km from every development
    region), ONLY timestamps strictly inside ``held_out_years`` / ``held_out_spans``
    (2026), and (unless ``allow_in_range=True``) Tier A v2 draws hitting the frozen
    ``tier_a_v2_ranges``.
    """

    def __init__(self, manifest: Wave1HoldoutManifest, *, allow_in_range_tier_a: bool = False):
        """Initialize the confirmatory guard from a verified Stage E0 manifest."""
        self.manifest = manifest
        self.allow_in_range_tier_a = bool(allow_in_range_tier_a)
        self._held_by_name: dict[str, SpatialWindow] = {
            w.region: w for w in manifest.held_out_regions
        }
        self._dev_names: frozenset[str] = frozenset(w.region for w in manifest.development_regions)

    def check_product(self, product: str) -> Wave1Product:
        """Validate ``product`` belongs to the hardened Wave-1 manifest scope."""
        validated = validate_wave1_product(product)
        if validated not in self.manifest.products:
            raise HeldOutDataError(f"product {validated!r} is not admitted by Wave-1 manifest")
        return validated

    def check_window(self, window: SpatialWindow, *, product: str | None = None) -> None:
        """Permit only exact registered ``held_out_regions`` disjoint from development."""
        if product is not None:
            validated_prod = self.check_product(product)
        else:
            validated_prod = None

        if window.region in self._dev_names:
            raise HeldOutDataError(
                f"window {window.region!r} is a development block; confirmatory ingest "
                "refuses all development regions"
            )
        registered = self._held_by_name.get(window.region)
        if registered is None:
            raise HeldOutDataError(
                f"window {window.region!r} is not a registered held-out Wave-1 spatial block"
            )
        if (
            abs(window.lat_min - registered.lat_min) > _COORD_ATOL
            or abs(window.lat_max - registered.lat_max) > _COORD_ATOL
            or abs(window.lon_min - registered.lon_min) > _COORD_ATOL
            or abs(window.lon_max - registered.lon_max) > _COORD_ATOL
        ):
            raise HeldOutDataError(
                f"window {window.region!r} bounds do not match frozen held-out block coordinates"
            )
        for dev in self.manifest.development_regions:
            dist = edge_to_edge_distance_km(window, dev)
            if dist < self.manifest.min_spatial_separation_km:
                raise HeldOutDataError(
                    f"window {window.region!r} is {dist:.2f} km from development block "
                    f"{dev.region!r}; requires >= {self.manifest.min_spatial_separation_km:.1f} km"
                )
        if validated_prod is not None:
            allowed_prods = self.manifest.region_products.get(window.region, ())
            if validated_prod not in allowed_prods:
                raise HeldOutDataError(
                    f"product {validated_prod!r} is not registered for held-out region "
                    f"{window.region!r} (allowed: {allowed_prods})"
                )

    def check_time(self, product: str, start: datetime, end: datetime | None = None) -> None:
        """Permit only UTC timestamps strictly inside frozen held-out years/spans (2026)."""
        validated = self.check_product(product)
        end_dt = start if end is None else end
        for val in (start, end_dt):
            if not isinstance(val, datetime) or val.tzinfo is None or val.utcoffset() is None:
                raise HeldOutDataError("times must be timezone-aware UTC datetimes")
        first, last = start.astimezone(UTC), end_dt.astimezone(UTC)
        if last < first:
            raise HeldOutDataError("time span ends before it starts")

        for held_year in self.manifest.held_out_years:
            if not held_year.covers(validated):
                continue
            y_start, y_end = held_year.utc_bounds()
            if y_start <= first and last < y_end:
                return
        for held_span in self.manifest.held_out_spans:
            if not held_span.covers(validated):
                continue
            s_start, s_end = held_span.utc_bounds()
            if s_start <= first and last < s_end:
                return
        raise HeldOutDataError(
            f"{validated} {first.isoformat()}..{last.isoformat()} lies outside frozen "
            "held-out confirmatory year(s)/span(s)"
        )

    def check_tier_a_v2(self, parameters: Mapping[str, float]) -> None:
        """Validate a Tier A v2 confirmatory draw against frozen ``tier_a_v2_ranges``."""
        hit_held_out = False
        for held in self.manifest.tier_a_v2_ranges:
            if held.parameter not in parameters:
                raise HeldOutDataError(
                    f"draw omits required Tier A v2 parameter {held.parameter!r}"
                )
            val = float(parameters[held.parameter])
            if not math.isfinite(val):
                raise HeldOutDataError(f"{held.parameter} must be finite, got {val}")
            if held.contains(val):
                hit_held_out = True
        if not self.allow_in_range_tier_a and not hit_held_out:
            raise HeldOutDataError(
                "extrapolation Tier A v2 confirmatory draw did not hit any held-out range"
            )


def held_out_windows_for_product(
    manifest: Wave1HoldoutManifest,
    product: Wave1Product,
) -> tuple[SpatialWindow, ...]:
    """Return all frozen ``held_out_regions`` registered for ``product``."""
    return tuple(
        w
        for w in manifest.held_out_regions
        if product in manifest.region_products.get(w.region, ())
    )


def held_out_mur_sst_windows(manifest: Wave1HoldoutManifest) -> dict[str, SpatialWindow]:
    """Return the 3 coastal held-out blocks registered for ``mur_sst``."""
    return {w.region: w for w in held_out_windows_for_product(manifest, "mur_sst")}


def select_held_out_synoptic_events(
    guard: Wave1ConfirmatoryGuard,
    product: Literal["hrrr", "stage4", "mrms"],
    *,
    target_events: int = DEFAULT_SYNOPTIC_TARGET_EVENTS,
    seed: int = 20261231,
    start_date: date = HELD_OUT_SYNOPTIC_START,
    end_date: date = HELD_OUT_SYNOPTIC_END,
) -> tuple[HeldOutSynopticEvent, ...]:
    """Select deterministic stratified 2026 held-out synoptic events across held-out regions.

    Spreads events evenly across all eligible ``held_out_regions`` and months
    between ``start_date`` (default ``2026-01-15``) and ``end_date`` (default
    ``2026-11-15``), verifying every ``(window, timestamp)`` through ``guard``.
    """
    if target_events <= 0:
        raise ValueError(f"target_events must be positive, got {target_events}")
    windows = held_out_windows_for_product(guard.manifest, product)
    if not windows:
        raise HeldOutDataError(f"No held-out regions registered for product {product!r}")

    span_days = (end_date - start_date).days
    if span_days <= 0:
        raise ValueError("end_date must be strictly after start_date")

    rng = np.random.default_rng(seed)
    events: list[HeldOutSynopticEvent] = []
    used_pairs: set[tuple[str, datetime]] = set()
    for idx in range(target_events):
        win = windows[idx % len(windows)]
        # Stratify uniformly across [start_date, end_date] with deterministic jitter.
        base_offset = int(round((idx / max(1, target_events - 1)) * span_days))
        jitter = int(rng.integers(-2, 3))
        day_offset = max(0, min(span_days, base_offset + jitter))
        ev_date = start_date + timedelta(days=day_offset)
        hour = _SYNOPTIC_HOURS_UTC[(idx + int(rng.integers(0, len(_SYNOPTIC_HOURS_UTC)))) % 4]
        ts = datetime(ev_date.year, ev_date.month, ev_date.day, hour, 0, tzinfo=UTC)
        while (win.region, ts) in used_pairs:
            ts = ts + timedelta(hours=6)
            if ts.date() > end_date:
                ts = datetime(start_date.year, start_date.month, start_date.day, 12, 0, tzinfo=UTC)
        guard.check_window(win, product=product)
        guard.check_time(product, ts)
        used_pairs.add((win.region, ts))
        events.append(HeldOutSynopticEvent(product=product, window=win, timestamp=ts))
    return tuple(events)


def stratified_2026_mur_days(*, target_days: int = DEFAULT_MUR_SST_TARGET_DAYS) -> list[date]:
    """Select up to 24 deterministic 2026 MUR SST days (2 per month, Jan-Dec up to Dec 15)."""
    if target_days <= 0:
        raise ValueError(f"target_days must be positive, got {target_days}")
    pass_one = [date(2026, month, 15) for month in range(1, 13)]
    pass_two = [date(2026, month, 5) for month in range(1, 13)]
    days = [*pass_one, *pass_two][:target_days]
    assert all(d.year == 2026 and d <= HELD_OUT_MUR_MAX_DATE for d in days)
    return days


def fetch_goes_2026_abi_url(
    satellite: Goes2026Satellite,
    timestamp: datetime,
    *,
    opener: SatelliteOpener | None = None,
) -> str:
    """Resolve the first public NOAA S3 HTTPS URL for 2026 GOES-19/18 ABI Band 13."""
    if satellite == "goes19":
        bucket = GOES19_S3_BUCKET_URL
    elif satellite == "goes18":
        bucket = GOES18_S3_BUCKET_URL
    else:
        raise ValueError(f"Expected 'goes19' or 'goes18' for 2026, got {satellite!r}")

    utc_dt = timestamp.astimezone(UTC)
    for hour_offset in (0, 1):
        probe = utc_dt + timedelta(hours=hour_offset)
        doy = probe.timetuple().tm_yday
        prefix = (
            f"{GOES_ABI_PRODUCT}/{probe.year:04d}/{doy:03d}/{probe.hour:02d}/"
            f"{GOES_ABI_BAND13_TOKEN}"
        )
        keys = list_s3_keys(bucket, prefix, opener=opener, max_keys=12)
        nc_keys = [k for k in keys if k.endswith(".nc")]
        if nc_keys:
            return f"{bucket}/{nc_keys[0]}"
    raise RuntimeError(f"No {satellite} {GOES_ABI_BAND13_TOKEN} granule found near {utc_dt}")


def build_held_out_satellite_schedule(
    guard: Wave1ConfirmatoryGuard,
    *,
    goes_months: int = DEFAULT_SAT_MONTHS,
    viirs_months: int = DEFAULT_SAT_MONTHS,
) -> HeldOutSatelliteSchedule:
    """Build a guard-verified 2026 monthly schedule for GOES-19, GOES-18, and VIIRS."""
    win_by_name = {w.region: w for w in guard.manifest.held_out_regions}
    g19_windows = tuple(win_by_name[r] for r in GOES19_HELD_OUT_REGIONS if r in win_by_name)
    g18_windows = tuple(win_by_name[r] for r in GOES18_HELD_OUT_REGIONS if r in win_by_name)
    viirs_windows = tuple(win_by_name[r] for r in VIIRS_HELD_OUT_REGIONS if r in win_by_name)

    g_months = max(0, min(11, goes_months))
    v_months = max(0, min(11, viirs_months))

    goes_dates = [datetime(2026, mo, 15, 18, 0, tzinfo=UTC) for mo in range(1, g_months + 1)]
    viirs_days = [date(2026, mo, 15) for mo in range(1, v_months + 1)]

    goes_tasks: list[tuple[Goes2026Satellite, datetime, SpatialWindow]] = []
    for ts in goes_dates:
        for win in g19_windows:
            guard.check_window(win)
            guard.check_time("mur_sst", ts)
            goes_tasks.append(("goes19", ts, win))
        for win in g18_windows:
            guard.check_window(win)
            guard.check_time("mur_sst", ts)
            goes_tasks.append(("goes18", ts, win))

    viirs_tasks: list[tuple[date, tuple[SpatialWindow, ...]]] = []
    for day in viirs_days:
        ts_day = datetime.combine(day, time(18, 0), tzinfo=UTC)
        for win in viirs_windows:
            guard.check_window(win)
            guard.check_time("mur_sst", ts_day)
        viirs_tasks.append((day, viirs_windows))

    return HeldOutSatelliteSchedule(
        goes_tasks=tuple(goes_tasks),
        viirs_tasks=tuple(viirs_tasks),
    )


def assert_held_out_family_disjointness(cases: Sequence[EstateCase], *, regime: str) -> None:
    """Assert every confirmatory case family is 100% disjoint from development family IDs."""
    if not cases:
        raise ValueError(f"Confirmatory regime {regime!r} produced zero cases")
    for case in cases:
        fam = str(case.family)
        if "wave1-dev-" in fam:
            raise HeldOutDataError(
                f"Confirmatory case {case.config_id!r} carries development family {fam!r}; "
                "families must be 100% disjoint from development"
            )
        if regime == "tier-a-v2":
            if not fam.startswith("tiera-v2-held-"):
                raise HeldOutDataError(
                    f"Tier A v2 confirmatory family {fam!r} must be prefixed 'tiera-v2-held-' "
                    "to stay disjoint from development"
                )
        else:
            if "wave1-held-" not in fam or "-2026-" not in fam:
                raise HeldOutDataError(
                    f"Confirmatory family {fam!r} for {regime!r} must carry both "
                    "'wave1-held-' and '-2026-' to stay disjoint from development"
                )


def write_confirmatory_split_assignments(
    export_dir: Path,
    cases: Sequence[EstateCase],
) -> Path:
    """Write ``split_assignments.csv`` mapping every confirmatory config/family to ``test``."""
    rows = [
        {"config_id": case.config_id, "family_key": case.family, "split": "test"}
        for case in cases
    ]
    split_df = pd.DataFrame(rows)
    validate_split_coverage([c.config_id for c in cases], split_df)
    split_path = export_dir / "split_assignments.csv"
    write_split_assignments(split_df, split_path)
    return split_path


def write_confirmatory_sharded_estate(
    out_dir: str | Path,
    cases: Sequence[EstateCase],
    *,
    sweep_id: str,
    generator: str,
    preregistration_sha256: str,
    regime: str,
    seed: int = 20261231,
    cases_per_shard: int = 64,
    rows_per_label_shard: int = 50_000,
    notes: str = "",
) -> int:
    """Write a confirmatory sharded Schema 0.8 estate with ``split='test'`` (< 500 objects)."""
    case_list = list(cases)
    assert_held_out_family_disjointness(case_list, regime=regime)

    export = EstateWriter(
        out_dir,
        sweep_id=sweep_id,
        generator=generator,
        seed=seed,
        timing_repeats=1,
        notes=notes,
        preregistration_sha256=preregistration_sha256,
        schema_version=SCHEMA_VERSION_08,
        sharded=True,
        cases_per_shard=cases_per_shard,
        rows_per_label_shard=rows_per_label_shard,
    ).write(case_list)
    write_confirmatory_split_assignments(export, case_list)

    total_objects = sum(1 for p in export.rglob("*") if p.is_file())
    if total_objects >= MAX_ESTATE_OBJECTS:
        raise RuntimeError(
            f"Confirmatory estate at {export} wrote {total_objects} objects >= {MAX_ESTATE_OBJECTS}"
        )
    return total_objects


def run_tier_a_v2_holdout(
    manifest: Wave1HoldoutManifest,
    out_dir: Path,
    *,
    preregistration_sha256: str,
    n_cases: int = DEFAULT_TIER_A_CASES,
    extrapolation_fraction: float = DEFAULT_TIER_A_EXTRAP_FRACTION,
    seed: int = 20261231,
    cases_per_shard: int = 128,
) -> dict[str, Any]:
    """Generate stratified held-out Tier A v2 extrapolation + in-range confirmatory cases."""
    if n_cases <= 0:
        raise ValueError(f"n_cases must be positive, got {n_cases}")
    if not (0.0 < extrapolation_fraction <= 1.0):
        raise ValueError("extrapolation_fraction must lie in (0, 1]")

    n_extrap = max(1, int(round(n_cases * extrapolation_fraction)))
    n_in_range = max(0, n_cases - n_extrap)

    extrap_guard = Wave1ConfirmatoryGuard(manifest, allow_in_range_tier_a=False)
    in_range_guard = Wave1ConfirmatoryGuard(manifest, allow_in_range_tier_a=True)

    cases: list[EstateCase] = []
    # 1. Stratified single-parameter extrapolation draws cycling through all 5 held-out ranges.
    n_params = len(TIER_A_V2_PARAMETERS)
    per_param_base = n_extrap // n_params
    rem = n_extrap % n_params
    global_idx = 0
    for p_idx, param_name in enumerate(TIER_A_V2_PARAMETERS):
        count = per_param_base + (1 if p_idx < rem else 0)
        if count == 0:
            continue
        ranges = held_out_ranges_wave1(manifest, [param_name])
        gen = TierAV2Generator(
            cast(Any, extrap_guard),
            seed=seed + 1000 + p_idx,
            ranges=ranges,
            grid_families=TIER_A_V2_GRID_FAMILIES,
            quantity_classes=TIER_A_V2_QUANTITY_CLASSES,
            operations=TIER_A_V2_OPERATIONS,
        )
        for raw_case in gen.cases(count):
            suffix = f"extrap-{param_name.replace('_', '-')}-{seed}-{global_idx:05d}"
            cases.append(
                replace(
                    raw_case,
                    config_id=f"tiera-v2-held-{suffix}",
                    family=f"tiera-v2-held-{suffix}",
                    attributes={
                        **raw_case.attributes,
                        "held_out_stratum": "extrapolation",
                        "extrapolated_parameter": param_name,
                    },
                )
            )
            global_idx += 1

    # 2. In-range held-out draws (disjoint seeds & family IDs prefixed tiera-v2-held-).
    if n_in_range > 0:
        gen_in = TierAV2Generator(
            cast(Any, in_range_guard),
            seed=seed + 9000,
            ranges=DEVELOPMENT_RANGES,
            grid_families=TIER_A_V2_GRID_FAMILIES,
            quantity_classes=TIER_A_V2_QUANTITY_CLASSES,
            operations=TIER_A_V2_OPERATIONS,
        )
        for raw_case in gen_in.cases(n_in_range):
            suffix = f"inrange-{seed}-{global_idx:05d}"
            cases.append(
                replace(
                    raw_case,
                    config_id=f"tiera-v2-held-{suffix}",
                    family=f"tiera-v2-held-{suffix}",
                    attributes={
                        **raw_case.attributes,
                        "held_out_stratum": "in_range_held_out",
                    },
                )
            )
            global_idx += 1

    total_objects = write_confirmatory_sharded_estate(
        out_dir,
        cases,
        sweep_id="wave1-confirmatory-tier-a-v2",
        generator="tier_a_v2_confirmatory",
        preregistration_sha256=preregistration_sha256,
        regime="tier-a-v2",
        seed=seed,
        cases_per_shard=cases_per_shard,
        notes="Stage E5 held-out Tier A v2 confirmatory suite (extrapolation + in-range).",
    )
    return {
        "regime": "tier-a-v2",
        "cases_written": len(cases),
        "extrapolation_cases": n_extrap,
        "in_range_held_out_cases": n_in_range,
        "n_families": len({c.family for c in cases}),
        "total_objects": total_objects,
        "seed": seed,
    }


def run_hrrr_holdout(
    guard: Wave1ConfirmatoryGuard,
    out_dir: Path,
    cache_dir: Path,
    *,
    preregistration_sha256: str,
    target_events: int = DEFAULT_SYNOPTIC_TARGET_EVENTS,
    seed: int = 20261231,
    cases_per_shard: int = 64,
    log: logging.Logger | None = None,
) -> dict[str, Any]:
    """Ingest stratified 2026 held-out HRRR events strictly over all 9 held-out regions."""
    logger = log or logging.getLogger("terraroute.e5.ingest")
    events = select_held_out_synoptic_events(
        guard, "hrrr", target_events=target_events, seed=seed
    )
    active_cases: list[EstateCase] = []
    dry_flat_cases: list[EstateCase] = []
    succeeded = 0
    skipped = 0
    for ev in events:
        try:
            batch = hrrr_cases_for_hour(cast(Any, guard), ev.window, ev.timestamp, cache_dir)
            fam = wave1_monthly_family("hrrr", ev.window.region, ev.timestamp)
            active_cases.extend(replace(c, family=fam) for c in batch.active_cases)
            dry_flat_cases.extend(replace(c, family=fam) for c in batch.dry_or_flat_cases)
            succeeded += 1
        except Exception as exc:
            skipped += 1
            logger.warning(
                "Skipping held-out HRRR event",
                extra={
                    "event": "hrrr_holdout_event_skipped",
                    "region": ev.window.region,
                    "timestamp": ev.timestamp.isoformat(),
                    "error": str(exc)[:256],
                },
            )
    all_cases = [*active_cases, *dry_flat_cases]
    total_objects = write_confirmatory_sharded_estate(
        out_dir,
        all_cases,
        sweep_id="wave1-confirmatory-hrrr",
        generator="hrrr_wave1_confirmatory",
        preregistration_sha256=preregistration_sha256,
        regime="hrrr",
        seed=seed,
        cases_per_shard=cases_per_shard,
        notes="Stage E5 held-out 2026 HRRR 10-m winds & DSWRF over 9 held-out regions.",
    )
    return {
        "regime": "hrrr",
        "events_selected": len(events),
        "events_succeeded": succeeded,
        "events_skipped": skipped,
        "active_cases": len(active_cases),
        "dry_flat_cases": len(dry_flat_cases),
        "cases_written": len(all_cases),
        "n_families": len({c.family for c in all_cases}),
        "total_objects": total_objects,
    }


def run_stage4_holdout(
    guard: Wave1ConfirmatoryGuard,
    out_dir: Path,
    cache_dir: Path,
    *,
    preregistration_sha256: str,
    target_events: int = DEFAULT_SYNOPTIC_TARGET_EVENTS,
    seed: int = 20261231,
    cases_per_shard: int = 64,
    opener: Callable[[str], bytes] | None = None,
    log: logging.Logger | None = None,
) -> dict[str, Any]:
    """Ingest stratified 2026 held-out Stage IV events over the 6 land held-out regions."""
    logger = log or logging.getLogger("terraroute.e5.ingest")
    events = select_held_out_synoptic_events(
        guard, "stage4", target_events=target_events, seed=seed
    )
    stage4_opener = opener or _E1.make_stage4_tar_opener(cache_dir)
    active_cases: list[EstateCase] = []
    dry_flat_cases: list[EstateCase] = []
    succeeded = 0
    skipped = 0
    for ev in events:
        try:
            batch = stage4_cases_for_hour(
                cast(Any, guard),
                ev.window,
                ev.timestamp,
                cache_dir,
                opener=stage4_opener,
            )
            fam = wave1_monthly_family("stage4", ev.window.region, ev.timestamp)
            active_cases.extend(replace(c, family=fam) for c in batch.active_cases)
            dry_flat_cases.extend(replace(c, family=fam) for c in batch.dry_or_flat_cases)
            succeeded += 1
        except Exception as exc:
            skipped += 1
            logger.warning(
                "Skipping held-out Stage IV event",
                extra={
                    "event": "stage4_holdout_event_skipped",
                    "region": ev.window.region,
                    "timestamp": ev.timestamp.isoformat(),
                    "error": str(exc)[:256],
                },
            )
    all_cases = [*active_cases, *dry_flat_cases]
    total_objects = write_confirmatory_sharded_estate(
        out_dir,
        all_cases,
        sweep_id="wave1-confirmatory-stage4",
        generator="stage4_wave1_confirmatory",
        preregistration_sha256=preregistration_sha256,
        regime="stage4",
        seed=seed,
        cases_per_shard=cases_per_shard,
        notes="Stage E5 held-out 2026 NCEP Stage IV HRAP precip over 6 land held-out regions.",
    )
    return {
        "regime": "stage4",
        "events_selected": len(events),
        "events_succeeded": succeeded,
        "events_skipped": skipped,
        "active_cases": len(active_cases),
        "dry_flat_cases": len(dry_flat_cases),
        "cases_written": len(all_cases),
        "n_families": len({c.family for c in all_cases}),
        "total_objects": total_objects,
    }


def run_mrms_holdout(
    guard: Wave1ConfirmatoryGuard,
    out_dir: Path,
    cache_dir: Path,
    *,
    preregistration_sha256: str,
    target_events: int = DEFAULT_SYNOPTIC_TARGET_EVENTS,
    seed: int = 20261231,
    cases_per_shard: int = 64,
    opener: Callable[[str], bytes] | None = None,
    log: logging.Logger | None = None,
) -> dict[str, Any]:
    """Ingest stratified 2026 held-out MRMS events over the 6 land held-out regions."""
    logger = log or logging.getLogger("terraroute.e5.ingest")
    events = select_held_out_synoptic_events(
        guard, "mrms", target_events=target_events, seed=seed
    )
    active_cases: list[EstateCase] = []
    dry_flat_cases: list[EstateCase] = []
    succeeded = 0
    skipped = 0
    for ev in events:
        try:
            batch = cases_for_hour_wave1(
                cast(Any, guard), ev.window, ev.timestamp, cache_dir, opener=opener
            )
            active_cases.extend(batch.active_cases)
            dry_flat_cases.extend(batch.dry_or_flat_cases)
            succeeded += 1
        except Exception as exc:
            skipped += 1
            logger.warning(
                "Skipping held-out MRMS event",
                extra={
                    "event": "mrms_holdout_event_skipped",
                    "region": ev.window.region,
                    "timestamp": ev.timestamp.isoformat(),
                    "error": str(exc)[:256],
                },
            )
    all_cases = [*active_cases, *dry_flat_cases]
    total_objects = write_confirmatory_sharded_estate(
        out_dir,
        all_cases,
        sweep_id="wave1-confirmatory-mrms",
        generator="mrms_wave1_confirmatory",
        preregistration_sha256=preregistration_sha256,
        regime="mrms",
        seed=seed,
        cases_per_shard=cases_per_shard,
        notes="Stage E5 held-out 2026 MRMS precipitation over 6 land held-out regions.",
    )
    return {
        "regime": "mrms",
        "events_selected": len(events),
        "events_succeeded": succeeded,
        "events_skipped": skipped,
        "active_cases": len(active_cases),
        "dry_flat_cases": len(dry_flat_cases),
        "cases_written": len(all_cases),
        "n_families": len({c.family for c in all_cases}),
        "total_objects": total_objects,
    }


def run_mur_sst_holdout(
    guard: Wave1ConfirmatoryGuard,
    out_dir: Path,
    cache_dir: Path,
    *,
    preregistration_sha256: str,
    target_days: int = DEFAULT_MUR_SST_TARGET_DAYS,
    seed: int = 20261231,
    cases_per_shard: int = 32,
    opener: Callable[[str], bytes] | None = None,
    cmr_opener_factory: Callable[[date], Callable[[str], bytes]] | None = None,
    log: logging.Logger | None = None,
) -> dict[str, Any]:
    """Ingest stratified 2026 JPL MUR SST v4.1 subsets over the 3 coastal held-out regions."""
    logger = log or logging.getLogger("terraroute.e5.ingest")
    windows = held_out_mur_sst_windows(guard.manifest)
    days = stratified_2026_mur_days(target_days=target_days)
    make_cmr = cmr_opener_factory or _E1.make_mur_cmr_opener

    all_cases: list[EstateCase] = []
    succeeded = 0
    skipped = 0
    for window in windows.values():
        for day in days:
            try:
                cases = mur_sst_cases_for_day(
                    cast(Any, guard),
                    window,
                    day,
                    cache_dir,
                    opener=opener,
                    cmr_opener=make_cmr(day),
                )
                all_cases.extend(cases)
                succeeded += 1
            except Exception as exc:
                skipped += 1
                logger.warning(
                    "Skipping held-out MUR SST window-day",
                    extra={
                        "event": "mur_sst_holdout_skipped",
                        "region": window.region,
                        "day": day.isoformat(),
                        "error": str(exc)[:256],
                    },
                )
    assert_held_out_family_disjointness(all_cases, regime="mur-sst")
    export = write_mur_sst_estate(
        out_dir,
        all_cases,
        sweep_id="wave1-confirmatory-mur-sst",
        seed=seed,
        cases_per_shard=cases_per_shard,
        notes="Stage E5 held-out 2026 JPL MUR SST v4.1 over 3 coastal held-out regions.",
        preregistration_sha256=preregistration_sha256,
    )
    write_confirmatory_split_assignments(export.export_dir, all_cases)
    total_objects = sum(1 for p in export.export_dir.rglob("*") if p.is_file())
    if total_objects >= MAX_ESTATE_OBJECTS:
        raise RuntimeError(
            f"MUR SST confirmatory estate wrote {total_objects} objects >= {MAX_ESTATE_OBJECTS}"
        )
    return {
        "regime": "mur-sst",
        "windows": sorted(windows.keys()),
        "window_days_succeeded": succeeded,
        "window_days_skipped": skipped,
        "cases_written": len(all_cases),
        "n_families": len({c.family for c in all_cases}),
        "total_objects": total_objects,
    }


def run_satellite_swath_holdout(
    guard: Wave1ConfirmatoryGuard,
    out_dir: Path,
    cache_dir: Path,
    *,
    preregistration_sha256: str,
    goes_months: int = DEFAULT_SAT_MONTHS,
    viirs_months: int = DEFAULT_SAT_MONTHS,
    operations: Sequence[SatelliteOperation] = ("coarsening-f2", "refinement-f2"),
    fine_size: int = DEFAULT_FINE_SIZE,
    coarse_size: int = DEFAULT_COARSE_SIZE,
    viirs_stride: int = 2,
    max_viirs_granules_per_day: int = 24,
    seed: int = 20261231,
    cases_per_shard: int = 32,
    opener: SatelliteOpener | None = None,
    log: logging.Logger | None = None,
) -> dict[str, Any]:
    """Ingest real 2026 GOES-19/18 ABI and NOAA-20 VIIRS over the 3 coastal held-out blocks."""
    logger = log or logging.getLogger("terraroute.e5.ingest")
    schedule = build_held_out_satellite_schedule(
        guard, goes_months=goes_months, viirs_months=viirs_months
    )
    cache_root = Path(cache_dir)
    cases: list[EstateCase] = []
    stats = {"goes_cases": 0, "viirs_cases": 0, "goes_skipped": 0, "viirs_days_skipped": 0}

    goes_grouped: dict[tuple[Goes2026Satellite, datetime], list[SpatialWindow]] = {}
    for sat, ts, win in schedule.goes_tasks:
        goes_grouped.setdefault((sat, ts), []).append(win)

    for (sat, ts), windows in goes_grouped.items():
        try:
            url = fetch_goes_2026_abi_url(sat, ts, opener=opener)
            fname = url.rsplit("/", 1)[-1]
            local_nc = _download_cached(url, cache_root / sat / fname, opener=opener)
        except Exception as exc:
            stats["goes_skipped"] += len(windows)
            logger.warning(
                "Skipping held-out GOES archive hour",
                extra={
                    "event": "goes_holdout_hour_skipped",
                    "satellite": sat,
                    "timestamp": ts.isoformat(),
                    "error": str(exc)[:256],
                },
            )
            continue

        for win in windows:
            try:
                scene = decode_goes_abi_cmi(
                    local_nc,
                    satellite=cast(Any, sat),
                    source_url=url,
                    timestamp=ts,
                    window=win,
                )
                built = build_goes_abi_cases(
                    cast(Any, guard),
                    scene,
                    win,
                    operations=operations,
                    fine_size=fine_size,
                    coarse_size=coarse_size,
                )
                cases.extend(built)
                stats["goes_cases"] += len(built)
            except Exception as exc:
                stats["goes_skipped"] += 1
                logger.warning(
                    "Skipping held-out GOES window",
                    extra={
                        "event": "goes_holdout_window_skipped",
                        "satellite": sat,
                        "region": win.region,
                        "timestamp": ts.isoformat(),
                        "error": str(exc)[:256],
                    },
                )

    for day, windows in schedule.viirs_tasks:
        try:
            granule_pairs = discover_viirs_pairs_for_day(day, opener=opener)
        except Exception as exc:
            stats["viirs_days_skipped"] += 1
            logger.warning(
                "Skipping held-out VIIRS day",
                extra={
                    "event": "viirs_holdout_day_skipped",
                    "day": day.isoformat(),
                    "error": str(exc)[:256],
                },
            )
            continue
        if not granule_pairs:
            stats["viirs_days_skipped"] += 1
            continue

        step = max(1, len(granule_pairs) // max(1, max_viirs_granules_per_day))
        candidates = granule_pairs[::step][:max_viirs_granules_per_day]
        remaining = {w.region: w for w in windows}
        day_matched = 0

        for sdr_url, geo_url, gran_ts in candidates:
            if not remaining:
                break
            try:
                geo_name = geo_url.rsplit("/", 1)[-1]
                sdr_name = sdr_url.rsplit("/", 1)[-1]
                local_geo = _download_cached(
                    geo_url, cache_root / "viirs" / geo_name, opener=opener
                )
                matched_regions: list[SpatialWindow] = []
                with h5py.File(local_geo, "r") as gf:
                    geo_grp = gf["All_Data/VIIRS-IMG-GEO-TC_All"]
                    lat_q = np.asarray(geo_grp["Latitude"][::8, ::8], dtype=np.float64)
                    lon_q = np.asarray(geo_grp["Longitude"][::8, ::8], dtype=np.float64)
                    valid_q = (lat_q > _VIIRS_FILL_GEO_THRESHOLD) & (
                        lon_q > _VIIRS_FILL_GEO_THRESHOLD
                    )
                    if np.any(valid_q):
                        for win in remaining.values():
                            hit = (
                                valid_q
                                & (lat_q >= win.lat_min)
                                & (lat_q <= win.lat_max)
                                & (lon_q >= win.lon_min)
                                & (lon_q <= win.lon_max)
                            )
                            if int(np.sum(hit)) >= 4:
                                matched_regions.append(win)
                if not matched_regions:
                    continue

                local_sdr = _download_cached(
                    sdr_url, cache_root / "viirs" / sdr_name, opener=opener
                )
                for win in matched_regions:
                    scene = decode_viirs_i5_pair(
                        local_sdr,
                        local_geo,
                        sdr_url=sdr_url,
                        geo_url=geo_url,
                        timestamp=gran_ts,
                        window=win,
                        stride=viirs_stride,
                    )
                    if scene is None:
                        continue
                    built = build_viirs_swath_cases(
                        cast(Any, guard),
                        scene,
                        win,
                        operations=operations,
                        fine_size=fine_size,
                        coarse_size=coarse_size,
                    )
                    cases.extend(built)
                    stats["viirs_cases"] += len(built)
                    day_matched += 1
                    remaining.pop(win.region, None)
            except Exception as exc:
                logger.warning(
                    "Skipping held-out VIIRS granule",
                    extra={
                        "event": "viirs_holdout_granule_skipped",
                        "day": day.isoformat(),
                        "error": str(exc)[:256],
                    },
                )
        if day_matched == 0:
            stats["viirs_days_skipped"] += 1

    total_objects = write_confirmatory_sharded_estate(
        out_dir,
        cases,
        sweep_id="wave1-confirmatory-satellite-swath",
        generator="satellite_swath_wave1_confirmatory",
        preregistration_sha256=preregistration_sha256,
        regime="satellite-swath",
        seed=seed,
        cases_per_shard=cases_per_shard,
        notes=(
            "Stage E5 held-out 2026 GOES-19/18 ABI Band 13 & NOAA-20 VIIRS "
            "over 3 coastal blocks."
        ),
    )
    return {
        "regime": "satellite-swath",
        "cases_written": len(cases),
        "n_families": len({c.family for c in cases}),
        "total_objects": total_objects,
        "ingest_stats": stats,
        "seed": seed,
    }


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI parser for Stage E5 held-out confirmatory estate ingestion."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--regime",
        required=True,
        choices=DEFAULT_REGIMES,
        help="Wave-1 confirmatory regime to ingest.",
    )
    parser.add_argument(
        "--preregistration",
        type=Path,
        default=DEFAULT_PREREGISTRATION_PATH,
        help="Path to frozen wave1_aies_preregistration.json (or its directory).",
    )
    parser.add_argument(
        "--preregistration-sha256",
        required=True,
        help="Expected 64-character SHA-256 of the frozen Stage E4b preregistration.",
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
        help="Local staging directory (defaults to /tmp/terraroute-e5-holdout/<regime>).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Local raw download cache directory.",
    )
    parser.add_argument(
        "--gcs-prefix",
        default=os.environ.get(
            "TERRAROUTE_CONFIRMATORY_GCS_PREFIX", DEFAULT_CONFIRMATORY_GCS_PREFIX
        ),
        help="Destination GCS prefix (uploads to <gcs-prefix>/<regime>/).",
    )
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("--n-cases", type=int, default=DEFAULT_TIER_A_CASES)
    parser.add_argument("--target-events", type=int, default=DEFAULT_SYNOPTIC_TARGET_EVENTS)
    parser.add_argument("--target-days", type=int, default=DEFAULT_MUR_SST_TARGET_DAYS)
    parser.add_argument("--goes-months", type=int, default=DEFAULT_SAT_MONTHS)
    parser.add_argument("--viirs-months", type=int, default=DEFAULT_SAT_MONTHS)
    parser.add_argument("--log-file", type=Path, default=None)
    parser.add_argument("--skip-upload", action="store_true")
    return parser


def run_cli_with_opener(
    argv: Sequence[str] | None = None,
    *,
    opener: Callable[..., Any] | None = None,
) -> int:
    """Execute held-out confirmatory ingest with an injectable HTTP opener for offline tests."""
    args = build_parser().parse_args(argv)
    trace_id = f"e5-ingest-{uuid.uuid4().hex[:12]}"
    log = configure_structured_logging(
        "terraroute.e5.ingest",
        log_file=args.log_file,
        trace_id=trace_id,
    )

    # FAIL-CLOSED GATE: verify Stage E4b preregistration + Stage E0 holdout BEFORE any I/O.
    document = verify_preregistration_lock(
        args.preregistration,
        args.preregistration_sha256,
        holdout_dir=args.holdout_dir,
    )
    prereg_sha256 = document.sha256()
    manifest = load_frozen_wave1(args.holdout_dir)
    guard = Wave1ConfirmatoryGuard(manifest)

    out_dir = args.out_dir or Path(f"/tmp/terraroute-e5-holdout/{args.regime}")
    cache_dir = args.cache_dir or Path(f"/tmp/terraroute-e5-holdout-cache/{args.regime}")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    has_earthdata = bool(
        os.environ.get("OG_SOURCE_NASA_EARTHDATA_TOKEN") or os.environ.get("EARTHDATA_TOKEN")
    )
    if args.regime == "mur-sst" and not has_earthdata:
        secret_token = _E1.fetch_metadata_access_token(opener=opener)
        earthdata_val = _E1.fetch_secret_payload(
            args.project,
            DEFAULT_EARTHDATA_SECRET,
            access_token=secret_token,
            opener=opener,
        )
        os.environ["OG_SOURCE_NASA_EARTHDATA_TOKEN"] = earthdata_val
        os.environ["EARTHDATA_TOKEN"] = earthdata_val

    started_at = datetime.now(UTC).isoformat()
    log.info(
        "Starting Stage E5 held-out confirmatory ingest",
        extra={
            "event": "e5_holdout_ingest_started",
            "regime": args.regime,
            "preregistration_sha256": prereg_sha256,
        },
    )

    if args.regime == "tier-a-v2":
        summary = run_tier_a_v2_holdout(
            manifest,
            out_dir,
            preregistration_sha256=prereg_sha256,
            n_cases=args.n_cases,
            seed=args.seed,
        )
    elif args.regime == "hrrr":
        summary = run_hrrr_holdout(
            guard,
            out_dir,
            cache_dir,
            preregistration_sha256=prereg_sha256,
            target_events=args.target_events,
            seed=args.seed,
            log=log,
        )
    elif args.regime == "stage4":
        summary = run_stage4_holdout(
            guard,
            out_dir,
            cache_dir,
            preregistration_sha256=prereg_sha256,
            target_events=args.target_events,
            seed=args.seed,
            log=log,
        )
    elif args.regime == "mrms":
        summary = run_mrms_holdout(
            guard,
            out_dir,
            cache_dir,
            preregistration_sha256=prereg_sha256,
            target_events=args.target_events,
            seed=args.seed,
            log=log,
        )
    elif args.regime == "mur-sst":
        summary = run_mur_sst_holdout(
            guard,
            out_dir,
            cache_dir,
            preregistration_sha256=prereg_sha256,
            target_days=args.target_days,
            seed=args.seed,
            log=log,
        )
    elif args.regime == "satellite-swath":
        summary = run_satellite_swath_holdout(
            guard,
            out_dir,
            cache_dir,
            preregistration_sha256=prereg_sha256,
            goes_months=args.goes_months,
            viirs_months=args.viirs_months,
            seed=args.seed,
            log=log,
        )
    else:
        raise ValueError(f"Unsupported regime {args.regime!r}")

    summary.update(
        {
            "preregistration_sha256": prereg_sha256,
            "holdout_wave1_sha256": document.holdout_wave1_sha256,
            "started_at_utc": started_at,
            "finished_at_utc": datetime.now(UTC).isoformat(),
        }
    )
    summary_path = out_dir / "e5_holdout_ingest_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if not args.skip_upload:
        # ALWAYS fetch a fresh GCE metadata OAuth2 token immediately prior to upload.
        fresh_upload_token = _E1.fetch_metadata_access_token(opener=opener)
        dest_prefix = f"{args.gcs_prefix.rstrip('/')}/{args.regime}"
        uploaded = _E1.upload_directory_to_gcs(
            out_dir,
            dest_prefix,
            access_token=fresh_upload_token,
            opener=opener,
            max_objects=MAX_ESTATE_OBJECTS,
        )
        log.info(
            "Uploaded confirmatory estate to GCS",
            extra={
                "event": "e5_holdout_ingest_uploaded",
                "regime": args.regime,
                "uploaded_count": len(uploaded),
                "destination": dest_prefix,
            },
        )

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Stage E5 held-out confirmatory estate ingestion."""
    return run_cli_with_opener(argv)


if __name__ == "__main__":
    raise SystemExit(main())
