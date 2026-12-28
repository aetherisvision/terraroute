"""Stage E0 Wave-1 holdout manifest, geodesic separation, temporal buffers, and guard."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from terraroute.data.products.common import SpatialWindow
from terraroute.study.holdout import HeldOutDataError, HeldOutRange, load_chain
from terraroute.study.holdout_wave1 import (
    DEFERRED_WAVE2_PRODUCTS,
    HASH_NAME,
    MANIFEST_NAME,
    MIN_SPATIAL_SEPARATION_KM,
    MIN_TEMPORAL_GAP_DAYS,
    SCHEMA,
    WAVE1_PRODUCTS,
    HeldOutTimeSpan,
    Wave1HeldOutYear,
    Wave1HoldoutGuard,
    Wave1HoldoutManifest,
    edge_to_edge_distance_km,
    freeze_wave1_manifest,
    great_circle_distance_km,
    load_frozen_wave1,
    proposed_wave1_manifest,
    validate_wave1_product,
    verify_wave1_manifest,
)

REPO_HOLDOUT_DIR = Path(__file__).resolve().parents[1] / "data" / "holdout"

DEV_TIER_A_V2 = {
    "spectral_slope_beta": 3.5,
    "anisotropy": 1.2,
    "wet_fraction": 0.6,
    "latitude_center_deg": 38.0,
    "source_cell_deg": 0.1,
}


def test_frozen_repo_wave1_manifest_verifies_and_matches_proposal() -> None:
    loaded = load_frozen_wave1(REPO_HOLDOUT_DIR)
    proposed = proposed_wave1_manifest()
    assert loaded == proposed
    assert loaded.schema_version == SCHEMA
    assert loaded.stage == "E0"
    assert verify_wave1_manifest(REPO_HOLDOUT_DIR) == proposed.sha256()
    assert loaded.products == WAVE1_PRODUCTS
    assert set(DEFERRED_WAVE2_PRODUCTS) <= set(loaded.excluded_wave2_products)
    assert loaded.min_block_separation_km() >= MIN_SPATIAL_SEPARATION_KM

    # Study 1 chain stays intact and matches provenance hashes recorded in Wave-1 E0.
    study1_chain = load_chain(REPO_HOLDOUT_DIR)
    assert loaded.study1_holdout_sha256s == tuple(m.sha256() for m in study1_chain)


@pytest.mark.skipif(shutil.which("sha256sum") is None, reason="sha256sum is not installed")
def test_repo_wave1_manifest_passes_sha256sum() -> None:
    done = subprocess.run(
        ["sha256sum", "-c", HASH_NAME],
        cwd=REPO_HOLDOUT_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0
    assert done.stdout.strip() == f"{MANIFEST_NAME}: OK"


def test_geodesic_edge_to_edge_distance_handles_overlap_wrapping_and_antimeridian() -> None:
    box = SpatialWindow(region="a", lat_min=35.0, lat_max=36.0, lon_min=-100.0, lon_max=-99.0)
    assert edge_to_edge_distance_km(box, box) == 0.0

    # Same ground written in 0..360 longitude convention overlaps identically.
    wrapped = SpatialWindow(
        region="a-360",
        lat_min=35.0,
        lat_max=36.0,
        lon_min=260.0,
        lon_max=261.0,
    )
    assert edge_to_edge_distance_km(box, wrapped) == 0.0

    # Touching along one meridian gives exact 0.0 km separation.
    touching = SpatialWindow(
        region="east",
        lat_min=35.0,
        lat_max=36.0,
        lon_min=-99.0,
        lon_max=-98.0,
    )
    assert edge_to_edge_distance_km(box, touching) == 0.0

    # Antimeridian proximity: 2 degrees across 180E/180W (closest along lat=-1.0 parallel).
    west_of_dl = SpatialWindow(region="w", lat_min=-1.0, lat_max=0.0, lon_min=178.0, lon_max=179.0)
    east_of_dl = SpatialWindow(
        region="e", lat_min=-1.0, lat_max=0.0, lon_min=-179.0, lon_max=-178.0
    )
    dl_dist = edge_to_edge_distance_km(west_of_dl, east_of_dl)
    assert dl_dist == pytest.approx(great_circle_distance_km(-1.0, 179.0, -1.0, 181.0), rel=1e-9)
    assert 220.0 < dl_dist < 225.0


def test_geodesic_edge_to_edge_finds_interior_meridian_minimum() -> None:
    # A small mid-latitude box next to a tall latitude band: the closest point
    # on the tall box lies strictly inside its western meridian edge, not at a corner.
    small = SpatialWindow(
        region="small", lat_min=40.0, lat_max=41.0, lon_min=-100.0, lon_max=-99.0
    )
    tall = SpatialWindow(region="tall", lat_min=35.0, lat_max=45.0, lon_min=-90.0, lon_max=-89.0)
    exact = edge_to_edge_distance_km(small, tall)
    corner_min = min(
        great_circle_distance_km(la, -99.0, lb, -90.0)
        for la in (40.0, 41.0)
        for lb in (35.0, 45.0)
    )
    assert exact < corner_min - 10.0

    # Verify against dense brute-force sampling along the closest meridians.
    dense_lats_a = np.linspace(40.0, 41.0, 500)
    dense_lats_b = np.linspace(35.0, 45.0, 2000)
    brute = min(
        great_circle_distance_km(float(la), -99.0, float(lb), -90.0)
        for la in (40.0, 41.0)
        for lb in dense_lats_b
    )
    brute = min(
        brute,
        min(
            great_circle_distance_km(float(la), -99.0, float(lb), -90.0)
            for la in dense_lats_a
            for lb in (35.0, 45.0)
        ),
    )
    assert exact == pytest.approx(brute, abs=1e-3)


def test_manifest_refuses_spatial_separation_below_400_km() -> None:
    manifest = proposed_wave1_manifest()
    # Place a development window ~220 km from wave1-held-desert-sw (32.5..34.0, -112.5..-111.0).
    too_close = SpatialWindow(
        region="too-close-dev",
        lat_min=32.5,
        lat_max=34.0,
        lon_min=-108.5,
        lon_max=-107.0,
    )
    dist = edge_to_edge_distance_km(too_close, manifest.held_out_regions[1])
    assert 200.0 < dist < MIN_SPATIAL_SEPARATION_KM
    payload = manifest.model_dump(mode="json")
    payload["development_regions"] = [too_close.model_dump(mode="json")]
    payload["region_products"] = {}
    with pytest.raises(ValidationError, match="400.0 km"):
        Wave1HoldoutManifest.model_validate_json(json.dumps(payload))

    # Lowering min_spatial_separation_km below 400 km is also refused by schema.
    low_sep = manifest.model_dump(mode="json")
    low_sep["min_spatial_separation_km"] = 350.0
    with pytest.raises(ValidationError):
        Wave1HoldoutManifest.model_validate_json(json.dumps(low_sep))


@pytest.mark.parametrize(
    "product",
    [
        "goes_abi",
        "viirs",
        "ccmp",
        "ceres",
        "toa",
        "GOES_ABI",
        "goes18_abi",
        "ceres_syn1deg",
        "ccmp_v3",
        "viirs_l1b",
    ],
)
def test_deferred_wave2_products_are_explicitly_refused(product: str) -> None:
    with pytest.raises(HeldOutDataError, match="Wave 2"):
        validate_wave1_product(product)

    guard = Wave1HoldoutGuard(proposed_wave1_manifest())
    with pytest.raises(HeldOutDataError, match="Wave 2"):
        guard.check_product(product)
    with pytest.raises(HeldOutDataError, match="Wave 2"):
        guard.check_time(product, datetime(2024, 6, 1, tzinfo=UTC))
    with pytest.raises(HeldOutDataError, match="Wave 2"):
        guard.check_window(proposed_wave1_manifest().development_regions[0], product=product)


@pytest.mark.parametrize("product", WAVE1_PRODUCTS)
def test_hardened_wave1_products_are_admitted(product: str) -> None:
    assert validate_wave1_product(product) == product
    guard = Wave1HoldoutGuard(proposed_wave1_manifest())
    assert guard.check_product(product) == product


def test_manifest_schema_refuses_wave2_products_or_unverified_year() -> None:
    manifest = proposed_wave1_manifest()

    with_goes = manifest.model_dump(mode="json")
    with_goes["products"] = [*with_goes["products"], "goes_abi"]
    with pytest.raises(ValidationError):
        Wave1HoldoutManifest.model_validate_json(json.dumps(with_goes))

    missing_excl = manifest.model_dump(mode="json")
    missing_excl["excluded_wave2_products"] = ["goes_abi"]
    with pytest.raises(ValidationError, match="excluded_wave2_products"):
        Wave1HoldoutManifest.model_validate_json(json.dumps(missing_excl))

    with pytest.raises(ValidationError, match="archive_verified"):
        Wave1HeldOutYear(year=2026, archive_verified=False)

    with pytest.raises(ValidationError):
        Wave1HeldOutYear(year=2026, buffer_days=6)

    with pytest.raises(ValidationError):
        HeldOutTimeSpan(start=date(2025, 7, 10), end=date(2025, 7, 20), buffer_days=6)

    with pytest.raises(ValidationError, match="on or before"):
        HeldOutTimeSpan(start=date(2025, 7, 20), end=date(2025, 7, 10), buffer_days=7)

    no_time = manifest.model_dump(mode="json")
    no_time["held_out_years"] = []
    no_time["held_out_spans"] = []
    with pytest.raises(ValidationError, match="held_out_years or held_out_spans"):
        Wave1HoldoutManifest.model_validate_json(json.dumps(no_time))


def test_guard_enforces_400_km_spatial_block_buffer() -> None:
    manifest = proposed_wave1_manifest()
    guard = Wave1HoldoutGuard(manifest)

    for dev_box in manifest.development_regions:
        guard.check_window(dev_box)

    for held_box in manifest.held_out_regions:
        with pytest.raises(HeldOutDataError, match="held-out"):
            guard.check_window(held_box)
        renamed = held_box.model_copy(update={"region": "sneaky-alias"})
        with pytest.raises(HeldOutDataError, match="edge-to-edge"):
            guard.check_window(renamed)
        wrapped = SpatialWindow(
            region="sneaky-360",
            lat_min=held_box.lat_min,
            lat_max=held_box.lat_max,
            lon_min=held_box.lon_min + 360.0,
            lon_max=held_box.lon_max + 360.0,
        )
        with pytest.raises(HeldOutDataError, match="edge-to-edge"):
            guard.check_window(wrapped)

    # Non-overlapping candidate window only ~300 km from wave1-held-upper-plains is refused.
    near_upper_plains = SpatialWindow(
        region="too-close-dakota",
        lat_min=43.0,
        lat_max=44.0,
        lon_min=-101.5,
        lon_max=-100.0,
    )
    assert 250.0 < edge_to_edge_distance_km(near_upper_plains, manifest.held_out_regions[2]) < 400.0
    with pytest.raises(HeldOutDataError, match="400.0 km"):
        guard.check_window(near_upper_plains)


def test_guard_enforces_7_day_temporal_gap_around_held_out_year() -> None:
    guard = Wave1HoldoutGuard(proposed_wave1_manifest())

    # Exact 7-day boundary before 2026-01-01T00:00Z is admitted.
    guard.check_time("mrms", datetime(2025, 12, 25, 0, 0, 0, tzinfo=UTC))
    guard.check_time("stage4", datetime(2024, 6, 15, 12, tzinfo=UTC))
    guard.check_time(
        "hrrr",
        datetime(2025, 12, 24, 0, tzinfo=UTC),
        datetime(2025, 12, 25, 0, tzinfo=UTC),
    )
    guard.check_time("mur_sst", datetime(2027, 1, 8, 0, 0, 0, tzinfo=UTC))

    # One second inside the 7-day buffer before or after 2026 is refused.
    with pytest.raises(HeldOutDataError, match="7-day temporal gap buffer"):
        guard.check_time("mrms", datetime(2025, 12, 25, 0, 0, 1, tzinfo=UTC))
    with pytest.raises(HeldOutDataError, match="7-day temporal gap buffer"):
        guard.check_time(
            "hrrr",
            datetime(2025, 12, 24, 12, tzinfo=UTC),
            datetime(2025, 12, 25, 12, tzinfo=UTC),
        )
    with pytest.raises(HeldOutDataError, match="7-day temporal gap buffer"):
        guard.check_time("mur_sst", datetime(2027, 1, 7, 23, 59, 59, tzinfo=UTC))

    # Timezone conversion: 2025-12-24 20:00 UTC-5 == 2025-12-25 01:00 UTC (inside 7-day buffer).
    with pytest.raises(HeldOutDataError, match="7-day temporal gap buffer"):
        guard.check_time(
            "stage4",
            datetime(2025, 12, 24, 20, 0, 0, tzinfo=timezone(timedelta(hours=-5))),
        )

    # Inside held-out calendar year 2026 is refused.
    with pytest.raises(HeldOutDataError, match="overlaps held-out year 2026"):
        guard.check_time("mrms", datetime(2026, 5, 1, tzinfo=UTC))

    # Naive and reversed timestamps fail closed.
    with pytest.raises(HeldOutDataError, match="timezone-aware"):
        guard.check_time("mrms", datetime(2025, 5, 1))
    with pytest.raises(HeldOutDataError, match="ends before it starts"):
        guard.check_time("mrms", datetime(2025, 5, 2, tzinfo=UTC), datetime(2025, 5, 1, tzinfo=UTC))


def test_guard_enforces_7_day_temporal_gap_around_explicit_held_out_span() -> None:
    base = proposed_wave1_manifest()
    span = HeldOutTimeSpan(
        start=date(2025, 7, 10),
        end=date(2025, 7, 20),
        products=("hrrr",),
        buffer_days=MIN_TEMPORAL_GAP_DAYS,
    )
    payload = base.model_dump(mode="json")
    payload["held_out_spans"] = [span.model_dump(mode="json")]
    manifest = Wave1HoldoutManifest.model_validate_json(json.dumps(payload))
    guard = Wave1HoldoutGuard(manifest)

    # Outside buffer (<= July 3 00:00Z, >= July 28 00:00Z) admitted for hrrr.
    guard.check_time("hrrr", datetime(2025, 7, 3, 0, 0, 0, tzinfo=UTC))
    guard.check_time("hrrr", datetime(2025, 7, 28, 0, 0, 0, tzinfo=UTC))

    # Inside pre-span buffer, inside span, and inside post-span buffer refused for hrrr.
    with pytest.raises(HeldOutDataError, match="7-day temporal gap buffer"):
        guard.check_time("hrrr", datetime(2025, 7, 3, 0, 0, 1, tzinfo=UTC))
    with pytest.raises(HeldOutDataError, match="overlaps held-out span"):
        guard.check_time("hrrr", datetime(2025, 7, 15, 12, tzinfo=UTC))
    with pytest.raises(HeldOutDataError, match="7-day temporal gap buffer"):
        guard.check_time("hrrr", datetime(2025, 7, 27, 23, 59, 59, tzinfo=UTC))

    # Product-scoped span does not block unrelated Wave-1 product mrms in July 2025.
    guard.check_time("mrms", datetime(2025, 7, 15, 12, tzinfo=UTC))


def test_guard_enforces_tier_a_v2_parameter_ranges_fail_closed() -> None:
    guard = Wave1HoldoutGuard(proposed_wave1_manifest())
    guard.check_tier_a_v2(DEV_TIER_A_V2)

    with pytest.raises(HeldOutDataError, match="held-out"):
        guard.check_tier_a_v2({**DEV_TIER_A_V2, "spectral_slope_beta": 5.5})
    with pytest.raises(HeldOutDataError, match="anisotropy"):
        guard.check_tier_a_v2({k: v for k, v in DEV_TIER_A_V2.items() if k != "anisotropy"})
    with pytest.raises(HeldOutDataError, match="finite"):
        guard.check_tier_a_v2({**DEV_TIER_A_V2, "wet_fraction": float("nan")})
    with pytest.raises(HeldOutDataError, match="finite"):
        guard.check_tier_a_v2({**DEV_TIER_A_V2, "source_cell_deg": float("inf")})


def test_freeze_and_load_verify_canonical_bytes_and_refuse_tampering(tmp_path: Path) -> None:
    manifest = proposed_wave1_manifest()
    written = freeze_wave1_manifest(manifest, tmp_path)
    assert hashlib.sha256(written.read_bytes()).hexdigest() == manifest.sha256()
    assert load_frozen_wave1(tmp_path) == manifest

    with pytest.raises(FileExistsError, match="frozen once"):
        freeze_wave1_manifest(manifest, tmp_path)

    # Pretty-printing out of canonical form even with updated hash is refused.
    spaced = json.dumps(json.loads(written.read_text(encoding="utf-8")), indent=2)
    written.write_text(spaced, encoding="utf-8")
    digest = hashlib.sha256(spaced.encode("utf-8")).hexdigest()
    (tmp_path / HASH_NAME).write_text(f"{digest}  {MANIFEST_NAME}\n", encoding="utf-8")
    with pytest.raises(HeldOutDataError, match="canonical"):
        load_frozen_wave1(tmp_path)

    # Tampered hash is refused.
    written.write_bytes(manifest.canonical_json().encode("utf-8"))
    (tmp_path / HASH_NAME).write_text(f"{'0' * 64}  {MANIFEST_NAME}\n", encoding="utf-8")
    with pytest.raises(HeldOutDataError, match="recorded sha256"):
        load_frozen_wave1(tmp_path)

    # Missing hash is refused.
    (tmp_path / HASH_NAME).unlink()
    with pytest.raises(HeldOutDataError, match="missing"):
        load_frozen_wave1(tmp_path)

    # Missing manifest raises FileNotFoundError.
    written.unlink()
    with pytest.raises(FileNotFoundError):
        load_frozen_wave1(tmp_path)


def test_held_out_range_import_and_duplicate_parameter_rejection() -> None:
    manifest = proposed_wave1_manifest()
    dup = manifest.model_dump(mode="json")
    dup["tier_a_v2_ranges"] = [
        HeldOutRange(parameter="anisotropy", low_exclusive=2.0, high_inclusive=3.0).model_dump(
            mode="json"
        ),
        HeldOutRange(parameter="anisotropy", low_exclusive=3.0, high_inclusive=4.0).model_dump(
            mode="json"
        ),
    ]
    with pytest.raises(ValidationError, match="distinct"):
        Wave1HoldoutManifest.model_validate_json(json.dumps(dup))
