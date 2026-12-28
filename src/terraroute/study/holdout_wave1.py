"""Stage E0: the Wave-1 (AIES) held-out set, frozen and hashed before any fetch.

Study 1's held-out manifest chain (``data/holdout/holdout-manifest*.json``)
and confirmatory exports (``data/confirmatory/``) are permanently closed.
Wave 1 freezes a fresh, self-contained E0 manifest (``holdout-wave1.json``
plus ``holdout-wave1.json.sha256``) before any data fetch or model fitting:

* **Hardened 4-regime scope only:** ``tier_a_v2``, ``mrms``, ``stage4``,
  ``hrrr``, and ``mur_sst``. Deferred Wave-2 satellite and radiative products
  (``goes_abi``, ``viirs``, ``ccmp``, ``ceres``, ``toa``) are explicitly
  refused.
* **Spatial block isolation (>= 400 km):** every pair of development and
  held-out spatial windows must be separated by at least ``400 km`` exact
  edge-to-edge great-circle geodesic distance on the IUGG mean sphere
  (:data:`EARTH_RADIUS_KM`). :class:`Wave1HoldoutGuard` also refuses any
  candidate development window within ``400 km`` of a held-out block.
* **Temporal gap isolation (>= 7 days / verified full calendar year):**
  every held-out calendar year (requiring ``archive_verified=True``) and
  every held-out date span enforces a symmetric temporal gap buffer of at
  least 7 days on both boundaries so synoptic persistence cannot leak across
  the split.
* **Tier A v2 parameter extrapolation ranges:** held-out parameter ranges
  are checked fail-closed on every synthetic draw.

The frozen file stores the manifest's canonical JSON (sorted keys, compact
separators, UTF-8) alongside a ``sha256sum -c``-compatible ``.sha256`` file
so the document hash and the on-disk byte hash are one digest.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from terraroute.data.products.common import SpatialWindow
from terraroute.study.holdout import HeldOutDataError, HeldOutRange
from terraroute.study.operators.geographic import EARTH_RADIUS_KM

SCHEMA = "terraroute-holdout-wave1/1"
MANIFEST_NAME = "holdout-wave1.json"
HASH_NAME = MANIFEST_NAME + ".sha256"

MIN_SPATIAL_SEPARATION_KM = 400.0
MIN_TEMPORAL_GAP_DAYS = 7

Wave1Product = Literal["tier_a_v2", "mrms", "stage4", "hrrr", "mur_sst"]

WAVE1_PRODUCTS: tuple[Wave1Product, ...] = (
    "tier_a_v2",
    "mrms",
    "stage4",
    "hrrr",
    "mur_sst",
)
WAVE1_REAL_PRODUCTS: tuple[Wave1Product, ...] = (
    "mrms",
    "stage4",
    "hrrr",
    "mur_sst",
)
DEFERRED_WAVE2_PRODUCTS: tuple[str, ...] = (
    "goes_abi",
    "viirs",
    "ccmp",
    "ceres",
    "toa",
)
_DEFERRED_WAVE2_TOKENS: tuple[str, ...] = (
    *DEFERRED_WAVE2_PRODUCTS,
    "goes",
    "goes18",
    "goes19",
    "abi",
    "ccmp_v3",
    "ceres_syn1deg",
)

TIER_A_V2_PARAMETERS: tuple[str, ...] = (
    "spectral_slope_beta",
    "anisotropy",
    "wet_fraction",
    "latitude_center_deg",
    "source_cell_deg",
)

# Study 1's permanently closed holdout manifest hashes (recorded for audit
# provenance; Study 1 files are never modified by Wave 1).
STUDY1_CLOSED_HOLDOUT_SHA256S: tuple[str, ...] = (
    "d6068bcd1a6545473444337240b0f6f327d6ce6bc19ac467aeb1d74fe7c758ce",
    "ab2165776b0c3d015e395ba559d7648903667834eaeab7d2754dd57da936fafa",
)

_STRICT = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")


def validate_wave1_product(product: str) -> Wave1Product:
    """Validate that ``product`` belongs to the hardened Wave-1 4-regime scope.

    Deferred Wave-2 products (``goes_abi``, ``viirs``, ``ccmp``, ``ceres``,
    ``toa``) and any unknown product identifiers fail closed with
    :class:`HeldOutDataError`.
    """
    if not isinstance(product, str) or not product:
        raise HeldOutDataError("product must be a non-empty Wave-1 product name")
    normalized = product.strip().lower().replace("-", "_")
    if normalized in DEFERRED_WAVE2_PRODUCTS or any(
        normalized == tok or normalized.startswith(f"{tok}_") for tok in _DEFERRED_WAVE2_TOKENS
    ):
        raise HeldOutDataError(
            f"product {product!r} is deferred to Wave 2 and excluded from Wave-1 E0 scope"
        )
    if product not in WAVE1_PRODUCTS:
        raise HeldOutDataError(
            f"product {product!r} is outside hardened Wave-1 scope {WAVE1_PRODUCTS}"
        )
    return product


def great_circle_distance_km(
    lat1_deg: float,
    lon1_deg: float,
    lat2_deg: float,
    lon2_deg: float,
    *,
    radius_km: float = EARTH_RADIUS_KM,
) -> float:
    """Exact spherical great-circle distance in km via the Haversine formula."""
    for value in (lat1_deg, lon1_deg, lat2_deg, lon2_deg, radius_km):
        if not math.isfinite(value):
            raise ValueError("coordinates and radius_km must be finite")
    if radius_km <= 0.0:
        raise ValueError("radius_km must be positive")
    phi1 = math.radians(lat1_deg)
    phi2 = math.radians(lat2_deg)
    dphi = phi2 - phi1
    dlambda = math.radians(lon2_deg - lon1_deg)
    sin_dphi = math.sin(0.5 * dphi)
    sin_dlon = math.sin(0.5 * dlambda)
    hav = sin_dphi * sin_dphi + math.cos(phi1) * math.cos(phi2) * sin_dlon * sin_dlon
    return 2.0 * radius_km * math.asin(min(1.0, math.sqrt(max(0.0, hav))))


def _min_longitude_separation_deg(a: SpatialWindow, b: SpatialWindow) -> float:
    """Shortest angular longitude gap in ``[0, 180]`` degrees on the circle."""
    width_a = a.lon_max - a.lon_min
    width_b = b.lon_max - b.lon_min
    if width_a >= 360.0 or width_b >= 360.0:
        return 0.0
    start_a = ((a.lon_min + 180.0) % 360.0) - 180.0
    start_b = ((b.lon_min + 180.0) % 360.0) - 180.0
    end_a = start_a + width_a
    best = 180.0
    for shift in (-720.0, -360.0, 0.0, 360.0, 720.0):
        shifted_start = start_b + shift
        shifted_end = shifted_start + width_b
        gap = max(0.0, start_a - shifted_end, shifted_start - end_a)
        if gap < best:
            best = gap
    return min(best, 180.0)


def _boxes_overlap_or_touch(a: SpatialWindow, b: SpatialWindow) -> bool:
    """Return True if two closed windows intersect on the sphere."""
    if max(a.lat_min, b.lat_min) > min(a.lat_max, b.lat_max):
        return False
    return _min_longitude_separation_deg(a, b) == 0.0


def edge_to_edge_distance_km(
    a: SpatialWindow,
    b: SpatialWindow,
    *,
    radius_km: float = EARTH_RADIUS_KM,
) -> float:
    """Exact minimum spherical geodesic distance (km) between two closed boxes.

    For two non-wrapping latitude-longitude boxes on the IUGG sphere, the
    central angle is minimized at the shortest angular longitude separation
    ``dlon_min``. Because ``cos(theta)`` has no interior maximum on the
    latitude product rectangle (its sole stationary point ``(0, 0)`` is a
    saddle when ``|cos(dlon_min)| < 1``), the global minimum distance lies
    either at one of the four corner pairs or at an edge-interior stationary
    point ``phi* = atan2(sin(phi_bar), cos(dlon_min) * cos(phi_bar))`` where
    a great circle meets a bounding meridian orthogonally.
    """
    if _boxes_overlap_or_touch(a, b):
        return 0.0
    dlon = _min_longitude_separation_deg(a, b)
    cos_dlon = math.cos(math.radians(dlon))
    candidates: list[tuple[float, float]] = [
        (lat_a, lat_b)
        for lat_a in (a.lat_min, a.lat_max)
        for lat_b in (b.lat_min, b.lat_max)
    ]
    if dlon > 0.0 and cos_dlon > 0.0:
        for lat_a in (a.lat_min, a.lat_max):
            rad_a = math.radians(lat_a)
            lat_b_star = math.degrees(
                math.atan2(math.sin(rad_a), cos_dlon * math.cos(rad_a))
            )
            if b.lat_min <= lat_b_star <= b.lat_max:
                candidates.append((lat_a, lat_b_star))
        for lat_b in (b.lat_min, b.lat_max):
            rad_b = math.radians(lat_b)
            lat_a_star = math.degrees(
                math.atan2(math.sin(rad_b), cos_dlon * math.cos(rad_b))
            )
            if a.lat_min <= lat_a_star <= a.lat_max:
                candidates.append((lat_a_star, lat_b))
    return min(
        great_circle_distance_km(lat_a, 0.0, lat_b, dlon, radius_km=radius_km)
        for lat_a, lat_b in candidates
    )


class HeldOutTimeSpan(BaseModel):
    """A held-out UTC date span protected by a >= 7-day symmetric gap buffer."""

    model_config = _STRICT

    start: date
    end: date
    products: tuple[Wave1Product, ...] | None = None
    buffer_days: int = Field(default=MIN_TEMPORAL_GAP_DAYS, ge=MIN_TEMPORAL_GAP_DAYS)
    note: str = ""

    @model_validator(mode="after")
    def _valid(self) -> HeldOutTimeSpan:
        if self.start > self.end:
            raise ValueError("start must be on or before end")
        if self.products is not None:
            if not self.products:
                raise ValueError("products must be None or non-empty")
            if len(set(self.products)) != len(self.products):
                raise ValueError("products must not contain duplicates")
        return self

    def covers(self, product: str) -> bool:
        return self.products is None or product in self.products

    def utc_bounds(self) -> tuple[datetime, datetime]:
        """Half-open UTC interval ``[start 00:00Z, (end + 1 day) 00:00Z)``."""
        start_utc = datetime(self.start.year, self.start.month, self.start.day, tzinfo=UTC)
        end_excl = datetime(self.end.year, self.end.month, self.end.day, tzinfo=UTC) + timedelta(
            days=1
        )
        return start_utc, end_excl

    def embargo_bounds(self) -> tuple[datetime, datetime]:
        """UTC interval including the symmetric temporal buffer on both ends."""
        start_utc, end_excl = self.utc_bounds()
        delta = timedelta(days=self.buffer_days)
        return start_utc - delta, end_excl + delta


class Wave1HeldOutYear(BaseModel):
    """A verified full held-out UTC calendar year with a >= 7-day gap buffer."""

    model_config = _STRICT

    year: int = Field(ge=1900, le=2200)
    products: tuple[Wave1Product, ...] | None = None
    archive_verified: bool = True
    buffer_days: int = Field(default=MIN_TEMPORAL_GAP_DAYS, ge=MIN_TEMPORAL_GAP_DAYS)
    note: str = ""

    @model_validator(mode="after")
    def _valid(self) -> Wave1HeldOutYear:
        if not self.archive_verified:
            raise ValueError("a full held-out calendar year must have archive_verified=True")
        if self.products is not None:
            if not self.products:
                raise ValueError("products must be None or non-empty")
            if len(set(self.products)) != len(self.products):
                raise ValueError("products must not contain duplicates")
        return self

    def covers(self, product: str) -> bool:
        return self.products is None or product in self.products

    def utc_bounds(self) -> tuple[datetime, datetime]:
        """Half-open UTC interval ``[Jan 1 00:00Z, next Jan 1 00:00Z)``."""
        return (
            datetime(self.year, 1, 1, tzinfo=UTC),
            datetime(self.year + 1, 1, 1, tzinfo=UTC),
        )

    def embargo_bounds(self) -> tuple[datetime, datetime]:
        """UTC interval including the symmetric temporal buffer on both ends."""
        start_utc, end_excl = self.utc_bounds()
        delta = timedelta(days=self.buffer_days)
        return start_utc - delta, end_excl + delta


class Wave1HoldoutManifest(BaseModel):
    """Immutable Stage E0 held-out manifest for Wave-1 (AIES) 4-regime core."""

    model_config = _STRICT

    schema_version: Literal["terraroute-holdout-wave1/1"] = SCHEMA
    stage: Literal["E0"] = "E0"
    prepared: date
    products: tuple[Wave1Product, ...] = WAVE1_PRODUCTS
    excluded_wave2_products: tuple[str, ...] = DEFERRED_WAVE2_PRODUCTS
    min_spatial_separation_km: float = Field(
        default=MIN_SPATIAL_SEPARATION_KM,
        ge=MIN_SPATIAL_SEPARATION_KM,
    )
    min_temporal_gap_days: int = Field(
        default=MIN_TEMPORAL_GAP_DAYS,
        ge=MIN_TEMPORAL_GAP_DAYS,
    )
    region_rule: str = Field(min_length=1)
    development_regions: tuple[SpatialWindow, ...] = Field(min_length=1)
    held_out_regions: tuple[SpatialWindow, ...] = Field(min_length=1)
    region_products: dict[str, tuple[Wave1Product, ...]] = Field(default_factory=dict)
    held_out_years: tuple[Wave1HeldOutYear, ...] = ()
    held_out_spans: tuple[HeldOutTimeSpan, ...] = ()
    tier_a_v2_ranges: tuple[HeldOutRange, ...] = ()
    study1_holdout_sha256s: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _validate_invariants(self) -> Wave1HoldoutManifest:
        if not self.products or len(set(self.products)) != len(self.products):
            raise ValueError("products must be non-empty and free of duplicates")
        missing_excluded = sorted(set(DEFERRED_WAVE2_PRODUCTS) - set(self.excluded_wave2_products))
        if missing_excluded:
            raise ValueError(
                f"excluded_wave2_products must explicitly list deferred Wave-2 products "
                f"{missing_excluded}"
            )
        if set(self.products) & set(self.excluded_wave2_products):
            raise ValueError("products and excluded_wave2_products must be disjoint")

        dev_names = [w.region for w in self.development_regions]
        held_names = [w.region for w in self.held_out_regions]
        all_names = [*dev_names, *held_names]
        if len(set(all_names)) != len(all_names):
            raise ValueError("all development and held-out region names must be distinct")

        for group_label, group in (
            ("development", self.development_regions),
            ("held-out", self.held_out_regions),
        ):
            for idx, first in enumerate(group):
                for second in group[idx + 1 :]:
                    if _boxes_overlap_or_touch(first, second):
                        raise ValueError(
                            f"{group_label} regions {first.region!r} and {second.region!r} "
                            "must not overlap or touch"
                        )

        for dev in self.development_regions:
            for held in self.held_out_regions:
                dist = edge_to_edge_distance_km(dev, held)
                if dist < self.min_spatial_separation_km:
                    raise ValueError(
                        f"spatial block separation between development region {dev.region!r} "
                        f"and held-out region {held.region!r} is {dist:.2f} km, below the "
                        f"required {self.min_spatial_separation_km:.1f} km minimum"
                    )

        known_regions = set(all_names)
        allowed_products = set(self.products)
        for region_name, region_prods in self.region_products.items():
            if region_name not in known_regions:
                raise ValueError(
                    f"region_products names unknown region {region_name!r}"
                )
            if not region_prods or len(set(region_prods)) != len(region_prods):
                raise ValueError(
                    f"region_products[{region_name!r}] must be non-empty without duplicates"
                )
            outside = sorted(set(region_prods) - allowed_products)
            if outside:
                raise ValueError(
                    f"region_products[{region_name!r}] references products outside manifest "
                    f"scope: {outside}"
                )

        if not self.held_out_years and not self.held_out_spans:
            raise ValueError(
                "at least one held_out_years or held_out_spans entry is required"
            )
        for held_year in self.held_out_years:
            if held_year.buffer_days < self.min_temporal_gap_days:
                raise ValueError(
                    f"held-out year {held_year.year} buffer_days={held_year.buffer_days} "
                    f"is below min_temporal_gap_days={self.min_temporal_gap_days}"
                )
            if held_year.products is not None:
                outside = sorted(set(held_year.products) - allowed_products)
                if outside:
                    raise ValueError(
                        f"held-out year {held_year.year} names products outside scope: {outside}"
                    )
        for held_span in self.held_out_spans:
            if held_span.buffer_days < self.min_temporal_gap_days:
                raise ValueError(
                    f"held-out span {held_span.start}..{held_span.end} "
                    f"buffer_days={held_span.buffer_days} is below "
                    f"min_temporal_gap_days={self.min_temporal_gap_days}"
                )
            if held_span.products is not None:
                outside = sorted(set(held_span.products) - allowed_products)
                if outside:
                    raise ValueError(
                        f"held-out span {held_span.start}..{held_span.end} names products "
                        f"outside scope: {outside}"
                    )

        param_names = [rng.parameter for rng in self.tier_a_v2_ranges]
        if len(set(param_names)) != len(param_names):
            raise ValueError("tier_a_v2_ranges parameters must be distinct")

        for digest in self.study1_holdout_sha256s:
            if not _SHA256_HEX.fullmatch(digest):
                raise ValueError(
                    f"study1_holdout_sha256s entry {digest!r} must be 64 lowercase hex chars"
                )
        return self

    def min_block_separation_km(self) -> float:
        """Exact minimum edge-to-edge geodesic separation (km) across all dev/held pairs."""
        return min(
            edge_to_edge_distance_km(dev, held)
            for dev in self.development_regions
            for held in self.held_out_regions
        )

    def canonical_json(self) -> str:
        """Sorted-key, whitespace-free UTF-8 JSON; exact bytes hashed and frozen."""
        return json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )

    def sha256(self) -> str:
        """SHA-256 hex digest of :meth:`canonical_json`."""
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


def _box(
    name: str, lat_min: float, lat_max: float, lon_min: float, lon_max: float
) -> SpatialWindow:
    return SpatialWindow(
        region=name,
        lat_min=lat_min,
        lat_max=lat_max,
        lon_min=lon_min,
        lon_max=lon_max,
    )


def proposed_wave1_manifest(prepared: date = date(2026, 12, 28)) -> Wave1HoldoutManifest:
    """Construct the canonical E0 Wave-1 holdout manifest before any data fetch.

    Covers only the hardened Wave-1 4-regime scope (``tier_a_v2``, ``mrms``,
    ``stage4``, ``hrrr``, ``mur_sst``) with 10 development spatial blocks and
    9 held-out spatial blocks separated by at least ``571.9 km`` edge-to-edge
    geodesic distance (exceeding the ``400 km`` requirement), plus verified
    full calendar year 2026 with a 7-day symmetric temporal gap buffer.
    """
    dev_land = (
        _box("wave1-dev-northern-ca", 39.0, 40.5, -122.5, -121.0),
        _box("wave1-dev-central-rockies", 39.0, 40.5, -106.0, -104.5),
        _box("wave1-dev-southern-plains", 35.0, 36.5, -98.0, -96.5),
        _box("wave1-dev-midwest-cornbelt", 40.5, 42.0, -92.5, -91.0),
        _box("wave1-dev-great-lakes", 41.5, 43.0, -86.0, -84.5),
        _box("wave1-dev-mid-atlantic", 37.0, 38.5, -78.0, -76.5),
        _box("wave1-dev-southeast-piedmont", 33.0, 34.5, -84.0, -82.5),
    )
    dev_coastal = (
        _box("wave1-dev-sst-norcal-upwelling", 38.5, 40.0, -125.0, -123.5),
        _box("wave1-dev-sst-mid-atlantic-bight", 35.5, 37.0, -75.5, -74.0),
        _box("wave1-dev-sst-northern-gulf", 28.5, 30.0, -90.5, -89.0),
    )
    held_land = (
        _box("wave1-held-pacific-nw", 46.0, 47.5, -123.0, -121.5),
        _box("wave1-held-desert-sw", 32.5, 34.0, -112.5, -111.0),
        _box("wave1-held-upper-plains", 46.5, 48.0, -101.5, -100.0),
        _box("wave1-held-gulf-south", 26.5, 28.0, -98.5, -97.0),
        _box("wave1-held-new-england", 44.5, 46.0, -70.0, -68.5),
        _box("wave1-held-south-florida", 25.5, 27.0, -81.5, -80.0),
    )
    held_coastal = (
        _box("wave1-held-sst-gulf-maine", 42.5, 44.0, -69.5, -68.0),
        _box("wave1-held-sst-california-bight", 32.5, 34.0, -119.5, -118.0),
        _box("wave1-held-sst-florida-straits", 23.5, 25.0, -82.0, -80.5),
    )

    land_products: tuple[Wave1Product, ...] = ("mrms", "stage4", "hrrr")
    coastal_products: tuple[Wave1Product, ...] = ("mur_sst", "hrrr")
    region_products: dict[str, tuple[Wave1Product, ...]] = {
        **{w.region: land_products for w in (*dev_land, *held_land)},
        **{w.region: coastal_products for w in (*dev_coastal, *held_coastal)},
    }

    tier_a_v2_ranges = (
        HeldOutRange(
            parameter="spectral_slope_beta",
            low_exclusive=5.0,
            high_inclusive=6.0,
            note="Development draws 1.0 to 5.0; smoother extrapolation fields held out.",
        ),
        HeldOutRange(
            parameter="anisotropy",
            low_exclusive=2.0,
            high_inclusive=4.0,
            note="Development draws 0.5 to 2.0; high meridional-to-zonal anisotropy held out.",
        ),
        HeldOutRange(
            parameter="wet_fraction",
            low_exclusive=0.1,
            high_inclusive=0.3,
            note="Development draws 0.3 to 1.0; sparser intermittent precipitation held out.",
        ),
        HeldOutRange(
            parameter="latitude_center_deg",
            low_exclusive=50.0,
            high_inclusive=65.0,
            note="Development draws 25.0 to 50.0; higher-latitude projection/curvature held out.",
        ),
        HeldOutRange(
            parameter="source_cell_deg",
            low_exclusive=0.25,
            high_inclusive=1.0,
            note="Development draws 0.01 to 0.25; coarser cells with larger curvature leak.",
        ),
    )

    return Wave1HoldoutManifest(
        prepared=prepared,
        products=WAVE1_PRODUCTS,
        excluded_wave2_products=DEFERRED_WAVE2_PRODUCTS,
        min_spatial_separation_km=MIN_SPATIAL_SEPARATION_KM,
        min_temporal_gap_days=MIN_TEMPORAL_GAP_DAYS,
        region_rule=(
            "Partition CONUS land and US coastal waters into macro-separated 1.5-degree "
            "blocks frozen before any fetch so every development-to-held-out block pair "
            "maintains at least 400 km exact edge-to-edge geodesic separation on the "
            "IUGG sphere (realized minimum 571.9 km)."
        ),
        development_regions=(*dev_land, *dev_coastal),
        held_out_regions=(*held_land, *held_coastal),
        region_products=region_products,
        held_out_years=(
            Wave1HeldOutYear(
                year=2026,
                products=WAVE1_REAL_PRODUCTS,
                archive_verified=True,
                buffer_days=MIN_TEMPORAL_GAP_DAYS,
                note=(
                    "Full 2026 calendar year verified in MRMS, Stage IV, HRRR, and MUR SST "
                    "archives with a 7-day boundary buffer (development ends <= "
                    "2025-12-25T00:00Z). "
                    "Keeps Study 1 2026 confirmatory data out of Wave-1 development."
                ),
            ),
        ),
        held_out_spans=(),
        tier_a_v2_ranges=tier_a_v2_ranges,
        study1_holdout_sha256s=STUDY1_CLOSED_HOLDOUT_SHA256S,
        notes=(
            "Stage E0 locks Wave-1 spatial blocks, temporal buffers, and Tier A v2 parameter "
            "ranges strictly before any data fetch or modeling.",
            "Hardened Wave-1 4-regime scope includes tier_a_v2, mrms, stage4, hrrr, and "
            "mur_sst only; Wave-2 products (goes_abi, viirs, ccmp, ceres, toa) are refused.",
            "Numerical NRMSE and physical tolerances are intentionally NOT frozen in E0; they "
            "lock only in Stage E4b after Wave-1 dev/validation tuning completes.",
            "Study 1 manifests (holdout-manifest.json and holdout-manifest.2.json) and "
            "data/confirmatory/ remain permanently closed and byte-identical.",
        ),
    )


def freeze_wave1_manifest(manifest: Wave1HoldoutManifest, directory: str | Path) -> Path:
    """Freeze the Wave-1 E0 manifest as canonical JSON plus ``.sha256`` once."""
    directory = Path(directory)
    path = directory / MANIFEST_NAME
    hash_path = directory / HASH_NAME
    if path.exists() or hash_path.exists():
        raise FileExistsError(
            f"{path} is already frozen; the Wave-1 E0 holdout manifest is frozen once"
        )
    directory.mkdir(parents=True, exist_ok=True)
    canonical_bytes = manifest.canonical_json().encode("utf-8")
    digest = manifest.sha256()
    with path.open("xb") as handle:
        handle.write(canonical_bytes)
    try:
        with hash_path.open("x", encoding="utf-8") as handle:
            handle.write(f"{digest}  {MANIFEST_NAME}\n")
    except BaseException:
        path.unlink()
        raise
    return path


def load_frozen_wave1(directory: str | Path) -> Wave1HoldoutManifest:
    """Load and cryptographically verify the frozen Wave-1 E0 manifest."""
    directory = Path(directory)
    path = directory / MANIFEST_NAME
    hash_path = directory / HASH_NAME
    if not path.is_file():
        raise FileNotFoundError(f"no frozen Wave-1 holdout manifest in {directory}")
    if not hash_path.is_file():
        raise HeldOutDataError(f"{hash_path} is missing; the Wave-1 manifest cannot be verified")
    recorded = hash_path.read_text(encoding="utf-8").split()
    content = path.read_bytes()
    actual_digest = hashlib.sha256(content).hexdigest()
    if recorded != [actual_digest, MANIFEST_NAME]:
        raise HeldOutDataError(f"{path} does not match its recorded sha256 digest")
    manifest = Wave1HoldoutManifest.model_validate_json(content)
    if manifest.canonical_json().encode("utf-8") != content:
        raise HeldOutDataError(f"{path} is not the canonical JSON of its Wave-1 manifest")
    return manifest


def verify_wave1_manifest(directory: str | Path) -> str:
    """Verify the frozen Wave-1 E0 manifest on disk and return its SHA-256 hex digest."""
    return load_frozen_wave1(directory).sha256()


def _require_utc_span(start: datetime, end: datetime | None) -> tuple[datetime, datetime]:
    end_dt = start if end is None else end
    for value in (start, end_dt):
        if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
            raise HeldOutDataError("times must be timezone-aware datetimes (UTC)")
    first, last = start.astimezone(UTC), end_dt.astimezone(UTC)
    if last < first:
        raise HeldOutDataError("the time span ends before it starts")
    return first, last


def _check_temporal_window_against_bounds(
    *,
    product: str,
    first: datetime,
    last: datetime,
    held_start: datetime,
    held_end_excl: datetime,
    buffer_days: int,
    label: str,
) -> None:
    """Refuse overlap with ``[held_start, held_end_excl)`` or gap < ``buffer_days``."""
    gap_required = timedelta(days=buffer_days)
    if last <= held_start:
        elapsed = held_start - last
        if elapsed < gap_required:
            raise HeldOutDataError(
                f"{product} {first.isoformat()} to {last.isoformat()} lies only "
                f"{elapsed.total_seconds() / 86400.0:.2f} days before held-out {label}; "
                f"requires >= {buffer_days}-day temporal gap buffer"
            )
        return
    if first >= held_end_excl:
        elapsed = first - held_end_excl
        if elapsed < gap_required:
            raise HeldOutDataError(
                f"{product} {first.isoformat()} to {last.isoformat()} lies only "
                f"{elapsed.total_seconds() / 86400.0:.2f} days after held-out {label}; "
                f"requires >= {buffer_days}-day temporal gap buffer"
            )
        return
    raise HeldOutDataError(
        f"{product} {first.isoformat()} to {last.isoformat()} overlaps held-out {label}"
    )


class Wave1HoldoutGuard:
    """Fail-closed Stage E0 guard for Wave-1 development estate builders."""

    def __init__(self, manifest: Wave1HoldoutManifest) -> None:
        self.manifest = manifest
        # Defense-in-depth re-check of spatial separation invariant.
        sep = manifest.min_block_separation_km()
        if sep < manifest.min_spatial_separation_km:
            raise HeldOutDataError(
                f"Wave-1 manifest violates spatial separation: {sep:.2f} km < "
                f"{manifest.min_spatial_separation_km:.1f} km"
            )

    def check_product(self, product: str) -> Wave1Product:
        """Refuse deferred Wave-2 products or any product outside manifest scope."""
        validated = validate_wave1_product(product)
        if validated not in self.manifest.products:
            raise HeldOutDataError(
                f"product {validated!r} is not admitted by this Wave-1 manifest"
            )
        return validated

    def check_window(self, window: SpatialWindow, *, product: str | None = None) -> None:
        """Refuse any window matching, overlapping, or within < 400 km of a held-out block."""
        if product is not None:
            self.check_product(product)
        for held in self.manifest.held_out_regions:
            if window.region == held.region:
                raise HeldOutDataError(
                    f"window {window.region!r} is a held-out Wave-1 spatial block"
                )
            distance = edge_to_edge_distance_km(window, held)
            if distance < self.manifest.min_spatial_separation_km:
                raise HeldOutDataError(
                    f"window {window.region!r} is {distance:.2f} km edge-to-edge from "
                    f"held-out block {held.region!r}; requires >= "
                    f"{self.manifest.min_spatial_separation_km:.1f} km separation"
                )

    def check_time(self, product: str, start: datetime, end: datetime | None = None) -> None:
        """Refuse held-out years/spans, < 7-day buffer intrusions, or Wave-2 products."""
        validated = self.check_product(product)
        first, last = _require_utc_span(start, end)
        for held_year in self.manifest.held_out_years:
            if not held_year.covers(validated):
                continue
            held_start, held_end_excl = held_year.utc_bounds()
            _check_temporal_window_against_bounds(
                product=validated,
                first=first,
                last=last,
                held_start=held_start,
                held_end_excl=held_end_excl,
                buffer_days=held_year.buffer_days,
                label=f"year {held_year.year}",
            )
        for held_span in self.manifest.held_out_spans:
            if not held_span.covers(validated):
                continue
            held_start, held_end_excl = held_span.utc_bounds()
            _check_temporal_window_against_bounds(
                product=validated,
                first=first,
                last=last,
                held_start=held_start,
                held_end_excl=held_end_excl,
                buffer_days=held_span.buffer_days,
                label=f"span {held_span.start.isoformat()}..{held_span.end.isoformat()}",
            )

    def check_tier_a_v2(self, parameters: Mapping[str, float]) -> None:
        """Refuse a Tier A v2 draw in a held-out parameter range or missing parameters."""
        for held in self.manifest.tier_a_v2_ranges:
            if held.parameter not in parameters:
                raise HeldOutDataError(
                    f"draw does not state {held.parameter!r}; every held-out Tier A v2 "
                    "parameter must be present"
                )
            value = float(parameters[held.parameter])
            if not math.isfinite(value):
                raise HeldOutDataError(f"{held.parameter} must be finite, got {value}")
            if held.contains(value):
                raise HeldOutDataError(
                    f"{held.parameter}={value} lies in a held-out Wave-1 Tier A v2 range"
                )


__all__ = [
    "DEFERRED_WAVE2_PRODUCTS",
    "HASH_NAME",
    "MANIFEST_NAME",
    "MIN_SPATIAL_SEPARATION_KM",
    "MIN_TEMPORAL_GAP_DAYS",
    "SCHEMA",
    "STUDY1_CLOSED_HOLDOUT_SHA256S",
    "TIER_A_V2_PARAMETERS",
    "WAVE1_PRODUCTS",
    "WAVE1_REAL_PRODUCTS",
    "HeldOutDataError",
    "HeldOutTimeSpan",
    "Wave1HeldOutYear",
    "Wave1HoldoutGuard",
    "Wave1HoldoutManifest",
    "Wave1Product",
    "edge_to_edge_distance_km",
    "freeze_wave1_manifest",
    "great_circle_distance_km",
    "load_frozen_wave1",
    "proposed_wave1_manifest",
    "validate_wave1_product",
    "verify_wave1_manifest",
]
