"""Tier B real-data pilot driver (docs/ROADMAP.md M1).

First real granules through the full Tier B path: fetch -> decode ->
``crop_window`` -> ``TierBEvent`` -> ``TierBSweepWriter`` -> validating
export. This module is the "small pilot driver" that
``notes/tierb-ingestion-design.md`` and ``docs/ROADMAP.md`` describe, not a
new ingestion mechanism -- it only assembles the already-built, already-
Fable-reviewed pieces in ``data.products.common``/``imerg``/``mrms``.

Every fact below that could have been a guess was instead confirmed live on
2026-08-25 and is recorded here with its provenance so a rerun of this
module is not a second live investigation:

- MRMS retention on the public ``noaa-mrms-pds`` bucket is far deeper than
  the ~30-day rolling-window risk that was an open unknown in the design
  doc (HEAD-probed 200 OK from 3 hours old out to 730 days old).
- The real GES DISC daily-final IMERG URL template is
  ``https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGDF.07/
  {YYYY}/{MM}/3B-DAY.MS.MRG.3IMERG.{YYYYMMDD}-S000000-E235959.V07B.nc4``
  (confirmed via the public NASA CMR granule-search API against collection
  ``C2723754864-GES_DISC``, not assumed from memory).
- IMERG Final-run production, as of the same date, has only published
  granules through 2025-09-30 -- roughly 11 months of latency, not the
  ~3.5 months assumed in ``notes/tierb-ingestion-design.md``. Any future
  pilot/scale-up date must be re-confirmed against the live archive rather
  than reusing that older assumption.
- The two registered windows and their pinned events are independently
  confirmed wet (not a degenerate all-dry field) via the public IEM ASOS
  hourly precipitation archive for KOKC and KMSY.

Fable doctrine review (2026-08-25, pre-implementation design gate) required
four fixes, all applied here: (1) crop each granule once and share the
identical trimmed field between the shifted and reconstruction geometry
siblings of one event -- ``TierBSweepWriter``'s spatial-holdout exemption
for geometry siblings requires byte-identical field content
(``_same_observation`` in ``data/products/common.py``), and the
reconstruction geometry's factor-divisibility check
(``TierBEvent._geometry_factor`` / ``_prepare_event``) would otherwise
reject an unpadded crop; (2) windows/timestamps/openers are injectable
parameters with registered production defaults, so offline tests exercise
the real driver path against the checked-in tiny fixtures instead of the
production registry; (3) MRMS and IMERG are written as two independent
sweep exports, not one combined write, so the MRMS leg (zero credentials)
never depends on the IMERG leg (token-gated) and same-timestamp collisions
across products are structurally impossible; (4) the offline IMERG test
must set ``EARTHDATA_TOKEN_ENV`` even with an injected opener, because
``fetch_imerg`` checks for a token on every cache miss regardless of the
opener (deliberate, per its own docstring).

Rubric element: Data Cleaning.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import xarray as xr

from terraroute.data.contract import SweepExportReader
from terraroute.data.products.common import (
    SpatialWindow,
    TierBEvent,
    TierBSweepWriter,
    crop_window,
)
from terraroute.data.products.imerg import (
    cache_path_for_url as _imerg_cache_path_for_url,
)
from terraroute.data.products.imerg import decode_imerg, fetch_imerg
from terraroute.data.products.mrms import build_mrms_url, decode_mrms, fetch_mrms
from terraroute.data.products.mrms import (
    cache_path_for_url as _mrms_cache_path_for_url,
)

MrmsOpener = Callable[[str], bytes]
ImergOpener = Callable[[str], bytes]

# Coordinates carry no scientific meaning beyond: mutually disjoint,
# comfortably inside MRMS's CONUS domain, and >=2 cells per axis at both
# 0.01 deg (MRMS) and 0.1 deg (IMERG) resolution. Chosen to contain a real
# ASOS station so wetness could be independently confirmed (KOKC, KMSY).
SOUTHERN_PLAINS = SpatialWindow(
    region="southern-plains", lat_min=34.9, lat_max=35.9, lon_min=-98.1, lon_max=-97.1
)
GULF_COAST = SpatialWindow(
    region="gulf-coast", lat_min=29.5, lat_max=30.5, lon_min=-90.75, lon_max=-89.75
)

# M2 (2026-08-27): six more windows, chosen for real climate/precipitation-
# regime diversity so region x season family grouping
# (data/family_split.py::tierb_family_key) has real generalization value,
# not just enough distinct labels to clear its own minimum-family count.
# Each station's coordinates were pulled live from IEM's own network
# metadata (mesonet.agron.iastate.edu/geojson/network.php), the same
# authority discover_wet_hours (data/products/asos.py) verifies wetness
# against -- not recalled from memory. Windows are the same +-0.5 deg
# convention as the two pilot windows above, and are far enough apart
# (different states, hundreds of miles) that spatial disjointness from
# every other registered window is obvious without a numeric check.
PACIFIC_NORTHWEST = SpatialWindow(
    region="pacific-northwest", lat_min=46.9, lat_max=47.9, lon_min=-122.8, lon_max=-121.8
)  # KSEA 47.4447,-122.3144 -- maritime, winter-wet
DESERT_SOUTHWEST = SpatialWindow(
    region="desert-southwest", lat_min=32.9, lat_max=33.9, lon_min=-112.5, lon_max=-111.5
)  # KPHX 33.4343,-112.0116 -- arid, summer monsoon
UPPER_MIDWEST = SpatialWindow(
    region="upper-midwest", lat_min=41.5, lat_max=42.5, lon_min=-88.4, lon_max=-87.4
)  # KORD 41.9602,-87.9316 -- continental, convective summer
NORTHEAST_COAST = SpatialWindow(
    region="northeast-coast", lat_min=41.9, lat_max=42.9, lon_min=-71.5, lon_max=-70.5
)  # KBOS 42.3606,-71.0097 -- coastal, nor'easter-prone
HIGH_PLAINS = SpatialWindow(
    region="high-plains", lat_min=39.3, lat_max=40.3, lon_min=-105.2, lon_max=-104.2
)  # KDEN 39.8328,-104.6575 -- semi-arid high elevation
SOUTHEAST = SpatialWindow(
    region="southeast", lat_min=33.1, lat_max=34.1, lon_min=-84.9, lon_max=-83.9
)  # KATL 33.6301,-84.4418 -- humid subtropical

# Every registered region, for callers that want to sample or enumerate
# rather than name one directly (event-selection tooling, tests).
REGISTERED_WINDOWS: tuple[SpatialWindow, ...] = (
    SOUTHERN_PLAINS,
    GULF_COAST,
    PACIFIC_NORTHWEST,
    DESERT_SOUTHWEST,
    UPPER_MIDWEST,
    NORTHEAST_COAST,
    HIGH_PLAINS,
    SOUTHEAST,
)

# The ASOS station each window's wetness is verified against
# (data/products/asos.py), checked in rather than left as comments: this
# mapping's iteration order drives event_selection.py::select_tierb_events's
# RNG consumption, so it is load-bearing for reproducing
# tierb_full_scale.py's frozen event list exactly, not just documentation
# (Fable review, 2026-08-28).
TIERB_STATIONS: dict[SpatialWindow, str] = {
    SOUTHERN_PLAINS: "KOKC",
    GULF_COAST: "KMSY",
    PACIFIC_NORTHWEST: "KSEA",
    DESERT_SOUTHWEST: "KPHX",
    UPPER_MIDWEST: "KORD",
    NORTHEAST_COAST: "KBOS",
    HIGH_PLAINS: "KDEN",
    SOUTHEAST: "KATL",
}

# One archived wet hour per region. Confirmed live 2026-08-25: the exact
# MRMS object exists (S3 HEAD, 200) and the region had measurable
# precipitation in that hour (public IEM ASOS p01i for KOKC/KMSY).
MRMS_PILOT_EVENTS: tuple[tuple[SpatialWindow, datetime], ...] = (
    (SOUTHERN_PLAINS, datetime(2025, 9, 19, 8, 0, tzinfo=UTC)),
    (GULF_COAST, datetime(2025, 9, 25, 10, 0, tzinfo=UTC)),
)

# One archived wet day per region, within IMERG Final's currently published
# coverage (confirmed live 2026-08-25 via CMR granule search: the most
# recent published granule is 2025-09-30).
IMERG_PILOT_EVENTS: tuple[tuple[SpatialWindow, datetime, str], ...] = (
    (
        SOUTHERN_PLAINS,
        datetime(2025, 9, 19, tzinfo=UTC),
        "https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGDF.07/"
        "2025/09/3B-DAY.MS.MRG.3IMERG.20250919-S000000-E235959.V07B.nc4",
    ),
    (
        GULF_COAST,
        datetime(2025, 9, 25, tzinfo=UTC),
        "https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGDF.07/"
        "2025/09/3B-DAY.MS.MRG.3IMERG.20250925-S000000-E235959.V07B.nc4",
    ),
)

RECONSTRUCTION_FACTOR = 2


@dataclass(frozen=True)
class FetchReport:
    """One fetch's provenance for the pilot exit-gate report."""

    identity: str
    payload_bytes: int
    cache_hit: bool
    fetch_s: float
    decode_and_crop_s: float


def _trim_to_factor(field: xr.DataArray, factor: int) -> xr.DataArray:
    """Trim trailing rows/cols so both axes divide evenly by ``factor``.

    Applied once, before either geometry sibling is built -- see the module
    docstring's Fable-fix (1). ``crop_window`` selects by coordinate value,
    not by count, so the cropped cell count is not otherwise controllable
    to parity.
    """

    lat_n = field.sizes["lat"] - (field.sizes["lat"] % factor)
    lon_n = field.sizes["lon"] - (field.sizes["lon"] % factor)
    if lat_n < factor or lon_n < factor:
        raise ValueError(
            f"cropped field {dict(field.sizes)} is too small to trim to a "
            f"factor-{factor} reconstruction geometry"
        )
    return field.isel(lat=slice(0, lat_n), lon=slice(0, lon_n))


def _build_event_pair(
    *,
    product: str,
    region: str,
    timestamp: datetime,
    field: xr.DataArray,
    units: str,
    variable: str,
    fetch_identity: str,
    factor: int,
) -> list[TierBEvent]:
    """Build the shifted + reconstruction siblings from one shared field."""

    trimmed = _trim_to_factor(field, factor)
    shifted = TierBEvent(
        product=product,
        region=region,
        timestamp=timestamp,
        geometry="shifted",
        field=trimmed,
        units=units,
        variable=variable,
        fetch_identity=fetch_identity,
        factor=1,
    )
    reconstruction = TierBEvent(
        product=product,
        region=region,
        timestamp=timestamp,
        geometry="reconstruction",
        field=trimmed,
        units=units,
        variable=variable,
        fetch_identity=fetch_identity,
        factor=factor,
    )
    return [shifted, reconstruction]


def run_mrms_pilot(
    out_dir: str | Path,
    cache_dir: str | Path,
    *,
    events: Sequence[tuple[SpatialWindow, datetime]] = MRMS_PILOT_EVENTS,
    opener: MrmsOpener | None = None,
    factor: int = RECONSTRUCTION_FACTOR,
) -> dict:
    """Run the zero-credential MRMS leg and write one validating export."""

    tier_b_events: list[TierBEvent] = []
    fetch_reports: list[FetchReport] = []
    for window, timestamp in events:
        url = build_mrms_url(timestamp)
        cache_hit = _mrms_cache_path_for_url(url, cache_dir).is_file()

        t0 = time.perf_counter()
        payload = fetch_mrms(timestamp, cache_dir, opener=opener)
        fetch_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        field = decode_mrms(payload)
        cropped = crop_window(field, window)
        decode_s = time.perf_counter() - t0

        tier_b_events.extend(
            _build_event_pair(
                product="mrms",
                region=window.region,
                timestamp=timestamp,
                field=cropped,
                # normalize_mrms_dataarray unconditionally sets a correct
                # units string (see mrms.MRMS_UNITS) -- real GRIB attrs
                # cannot be trusted, so this is a direct access, not a
                # defensive fallback for a case that can happen.
                units=str(field.attrs["units"]),
                variable=str(field.name),
                fetch_identity=url,
                factor=factor,
            )
        )
        fetch_reports.append(FetchReport(url, len(payload), cache_hit, fetch_s, decode_s))

    writer = TierBSweepWriter(
        out_dir,
        sweep_id="tierb-pilot-mrms",
        notes="Tier B real-data pilot (docs/ROADMAP.md M1) - MRMS leg.",
    )
    export_dir = writer.write(tier_b_events)
    return _summarize(export_dir, fetch_reports)


def run_imerg_pilot(
    out_dir: str | Path,
    cache_dir: str | Path,
    *,
    events: Sequence[tuple[SpatialWindow, datetime, str]] = IMERG_PILOT_EVENTS,
    opener: ImergOpener | None = None,
    factor: int = RECONSTRUCTION_FACTOR,
) -> dict:
    """Run the Earthdata-token-gated IMERG leg and write one validating export."""

    tier_b_events: list[TierBEvent] = []
    fetch_reports: list[FetchReport] = []
    for window, timestamp, url in events:
        cache_hit = _imerg_cache_path_for_url(url, cache_dir).is_file()

        t0 = time.perf_counter()
        payload = fetch_imerg(url, cache_dir, opener=opener)
        fetch_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        field = decode_imerg(payload)
        cropped = crop_window(field, window)
        decode_s = time.perf_counter() - t0

        tier_b_events.extend(
            _build_event_pair(
                product="imerg",
                region=window.region,
                timestamp=timestamp,
                field=cropped,
                units=str(field.attrs.get("units", "mm/day")),
                variable=str(field.name),
                fetch_identity=url,
                factor=factor,
            )
        )
        fetch_reports.append(FetchReport(url, len(payload), cache_hit, fetch_s, decode_s))

    writer = TierBSweepWriter(
        out_dir,
        sweep_id="tierb-pilot-imerg",
        notes="Tier B real-data pilot (docs/ROADMAP.md M1) - IMERG leg.",
    )
    export_dir = writer.write(tier_b_events)
    return _summarize(export_dir, fetch_reports)


def run_tierb_pilot(
    out_dir: str | Path,
    cache_dir: str | Path,
    *,
    mrms_events: Sequence[tuple[SpatialWindow, datetime]] = MRMS_PILOT_EVENTS,
    imerg_events: Sequence[tuple[SpatialWindow, datetime, str]] = IMERG_PILOT_EVENTS,
    mrms_opener: MrmsOpener | None = None,
    imerg_opener: ImergOpener | None = None,
) -> dict:
    """Run both Tier B pilot legs as two independent sweep exports.

    Two independent exports (Fable fix (3)), not one combined write: the
    MRMS leg needs no credentials and must be runnable even if the
    Earthdata token is absent or the GES DISC leg fails, and two products
    sharing a registered region can otherwise collide in
    ``TierBSweepWriter._validate_collection``'s same-timestamp overlap
    check if ever pinned to the same instant.
    """

    out_dir = Path(out_dir)
    return {
        "mrms": run_mrms_pilot(out_dir / "mrms", cache_dir, events=mrms_events, opener=mrms_opener),
        "imerg": run_imerg_pilot(
            out_dir / "imerg", cache_dir, events=imerg_events, opener=imerg_opener
        ),
    }


def _summarize(export_dir: Path, fetch_reports: Sequence[FetchReport]) -> dict:
    """Build the ROADMAP M1 exit-gate report: bytes, wall time, size, realized stats."""

    reader = SweepExportReader(export_dir)
    labels = reader.labels
    export_bytes = sum(f.stat().st_size for f in Path(export_dir).rglob("*") if f.is_file())
    realized_field_stats = {
        str(config_id): {
            "mask_fraction": float(group["mask_fraction"].iloc[0]),
            "zero_fraction": float(group["zero_fraction"].iloc[0]),
            "gradient_p50": float(group["gradient_p50"].iloc[0]),
            "gradient_p95": float(group["gradient_p95"].iloc[0]),
            "variogram_range_km": float(group["variogram_range_km"].iloc[0]),
        }
        for config_id, group in labels.groupby("config_id")
    }
    return {
        "export_dir": str(export_dir),
        "schema_version": reader.manifest.schema_version,
        "config_count": int(labels["config_id"].nunique()),
        "label_row_count": int(len(labels)),
        "export_bytes": int(export_bytes),
        "fetches": [
            {
                "identity": report.identity,
                "payload_bytes": report.payload_bytes,
                "cache_hit": report.cache_hit,
                "fetch_s": round(report.fetch_s, 3),
                "decode_and_crop_s": round(report.decode_and_crop_s, 3),
            }
            for report in fetch_reports
        ],
        "realized_field_stats": realized_field_stats,
    }


__all__ = [
    "DESERT_SOUTHWEST",
    "GULF_COAST",
    "HIGH_PLAINS",
    "IMERG_PILOT_EVENTS",
    "MRMS_PILOT_EVENTS",
    "NORTHEAST_COAST",
    "PACIFIC_NORTHWEST",
    "RECONSTRUCTION_FACTOR",
    "REGISTERED_WINDOWS",
    "SOUTHEAST",
    "SOUTHERN_PLAINS",
    "TIERB_STATIONS",
    "UPPER_MIDWEST",
    "FetchReport",
    "run_imerg_pilot",
    "run_mrms_pilot",
    "run_tierb_pilot",
]
