"""Public-domain, Zenodo-redistributable federal in-situ archive adapters.

Wave 1 replaces restricted state Mesonets (OK, NY, KY, West Texas DUAs prohibit
public Zenodo redistribution) and MUR-assimilated ocean buoys (NDBC, TAO, GDP,
whose validation against MUR SST is circular) with strictly anonymous,
public-domain federal archives (17 U.S.C. section 105 / CC0):

* **USDA ARS Micronets** (``usda_ars_micronets``): dense sub-grid gauge clusters
  in USDA Agricultural Research Service experimental watersheds (Little Washita,
  Fort Cobb, Walnut Gulch, Goodwin Creek) where multiple gauges sit inside
  single Stage IV/MRMS cells so intra-cell representativeness variance is
  directly measurable.
* **NOAA USCRN** (``noaa_uscrn``): NOAA NCEI U.S. Climate Reference Network
  hourly precipitation and surface meteorology (``hourly02`` / ``CRNH0203``).
* **NOAA SURFRAD** (``noaa_surfrad``): NOAA GML Surface Radiation Budget
  Network downwelling shortwave radiative flux (``DSWRF``, ``W/m^2``,
  ``flux_extensive``).

Every network boundary is injected via an ``url -> bytes`` :data:`Opener` so
tests stay 100% offline and deterministic. All timestamps are strictly UTC-aware;
naive timestamps are refused fail-closed.
"""

from __future__ import annotations

import csv
import io
import math
import time
import urllib.error
import urllib.request
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Literal

from terraroute.data.contract import QUANTITY_CLASSES, QuantityClass

Opener = Callable[[str], bytes]

LICENSE_CLASS_PUBLIC_DOMAIN: Literal["public_domain_federal"] = "public_domain_federal"

ARS_MICRONET_WATERSHEDS: tuple[str, ...] = (
    "little_washita",
    "fort_cobb",
    "walnut_gulch",
    "goodwin_creek",
)

ARS_MICRONET_URL_TEMPLATE = (
    "https://data.nal.usda.gov/usda-ars-micronets/{watershed}/{station_id}_{year:04d}.csv"
)
USCRN_HOURLY02_URL_TEMPLATE = (
    "https://www.ncei.noaa.gov/pub/data/uscrn/products/hourly02/"
    "{year:04d}/CRNH0203-{year:04d}-{station_id}.txt"
)
SURFRAD_DAILY_URL_TEMPLATE = (
    "https://gml.noaa.gov/aftp/data/radiation/surfrad/{station_dir}/"
    "{year:04d}/{station_code}{yy:02d}{doy:03d}.dat"
)

MISSING_SENTINELS: frozenset[float] = frozenset(
    {-99999.0, -9999.9, -9999.0, -999.9, -999.0, -99.9, -99.0}
)
_STRING_SENTINELS: frozenset[str] = frozenset(
    {"", "M", "NA", "N/A", "NAN", "NULL", "NONE", "-999", "-999.0", "-9999", "-9999.0", "-9999.9"}
)
ARS_PASSING_QC_FLAGS: frozenset[str] = frozenset({"0", "G", "GOOD", "P", "PASS", "OK", "VALID"})

# Physical sanity ceilings/floors for QC range checks.
_MAX_HOURLY_PRECIP_MM = 500.0
_MIN_AIR_TEMP_C = -90.0
_MAX_AIR_TEMP_C = 65.0
_MIN_DSWRF_W_M2 = -20.0  # Allows small nighttime thermopile IR zero-offset.
_MAX_DSWRF_W_M2 = 1500.0

RETRY_STATUSES = frozenset({429, 503})
RETRY_WAITS_S: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0)


class RestrictedNetworkError(ValueError):
    """Raised when a restricted, non-redistributable, or assimilated network is requested."""


class FederalInSituFetchError(RuntimeError):
    """Raised when a federal archive fetch fails or returns an empty/missing station body."""


class FederalInSituDecodeError(ValueError):
    """Raised when downloaded federal in-situ bytes violate schema, QC, or UTC timestamp rules."""


@dataclass(frozen=True)
class NetworkLicenseRecord:
    """Explicit redistribution and license governance record for an in-situ network."""

    network_id: str
    display_name: str
    agency: str
    license_class: Literal["public_domain_federal"]
    zenodo_redistributable: bool
    requires_dua: bool
    archive_base_url: str
    quantity_classes: tuple[QuantityClass, ...]
    citation: str

    def __post_init__(self) -> None:
        if self.license_class != LICENSE_CLASS_PUBLIC_DOMAIN:
            raise RestrictedNetworkError(
                f"network {self.network_id!r} has license_class {self.license_class!r}; "
                f"only {LICENSE_CLASS_PUBLIC_DOMAIN!r} is admitted"
            )
        if not self.zenodo_redistributable or self.requires_dua:
            raise RestrictedNetworkError(
                f"network {self.network_id!r} must be Zenodo-redistributable with no DUA"
            )


@dataclass(frozen=True)
class StationMetadata:
    """Metadata for a single public-domain federal observing station."""

    station_id: str
    network: str
    site_name: str
    lat_deg: float
    lon_deg: float
    elevation_m: float | None = None
    archive_dir: str = ""
    license_class: Literal["public_domain_federal"] = LICENSE_CLASS_PUBLIC_DOMAIN

    def __post_init__(self) -> None:
        require_public_domain_network(self.network)
        if not self.station_id:
            raise ValueError("station_id must be non-empty")
        if not (math.isfinite(self.lat_deg) and -90.0 <= self.lat_deg <= 90.0):
            raise ValueError(f"lat_deg must lie in [-90, 90], got {self.lat_deg!r}")
        if not (math.isfinite(self.lon_deg) and -180.0 <= self.lon_deg <= 360.0):
            raise ValueError(f"lon_deg must lie in [-180, 360], got {self.lon_deg!r}")


@dataclass(frozen=True)
class InSituObservation:
    """One UTC-aligned, license-tagged public-domain federal in-situ observation."""

    network: str
    station_id: str
    timestamp_utc: datetime
    lat_deg: float
    lon_deg: float
    variable: str
    value: float | None
    units: str
    quantity_class: QuantityClass
    qc_flag: str
    qc_passed: bool
    license_class: Literal["public_domain_federal"] = LICENSE_CLASS_PUBLIC_DOMAIN
    watershed: str = ""

    def __post_init__(self) -> None:
        require_public_domain_network(self.network)
        normalized_ts = require_utc_timestamp(self.timestamp_utc)
        object.__setattr__(self, "timestamp_utc", normalized_ts)
        if not self.station_id:
            raise FederalInSituDecodeError("station_id must be non-empty")
        if not (math.isfinite(self.lat_deg) and -90.0 <= self.lat_deg <= 90.0):
            raise FederalInSituDecodeError(f"lat_deg out of range: {self.lat_deg!r}")
        if not (math.isfinite(self.lon_deg) and -180.0 <= self.lon_deg <= 360.0):
            raise FederalInSituDecodeError(f"lon_deg out of range: {self.lon_deg!r}")
        if self.quantity_class not in QUANTITY_CLASSES:
            raise FederalInSituDecodeError(
                f"invalid quantity_class {self.quantity_class!r}; allowed: {QUANTITY_CLASSES}"
            )
        if self.value is not None and not math.isfinite(self.value):
            raise FederalInSituDecodeError(f"observation value must be finite, got {self.value!r}")
        if self.qc_passed and self.value is None:
            raise FederalInSituDecodeError("qc_passed=True requires a finite non-None value")


PUBLIC_DOMAIN_NETWORKS: dict[str, NetworkLicenseRecord] = {
    "usda_ars_micronets": NetworkLicenseRecord(
        network_id="usda_ars_micronets",
        display_name="USDA ARS Experimental Watershed Micronets",
        agency="USDA Agricultural Research Service",
        license_class=LICENSE_CLASS_PUBLIC_DOMAIN,
        zenodo_redistributable=True,
        requires_dua=False,
        archive_base_url="https://data.nal.usda.gov/usda-ars-micronets",
        quantity_classes=("flux_extensive", "smooth_intensive"),
        citation="USDA ARS Experimental Watershed Micronet Archives (Public Domain, U.S. Gov.)",
    ),
    "noaa_uscrn": NetworkLicenseRecord(
        network_id="noaa_uscrn",
        display_name="NOAA U.S. Climate Reference Network (USCRN)",
        agency="NOAA NCEI",
        license_class=LICENSE_CLASS_PUBLIC_DOMAIN,
        zenodo_redistributable=True,
        requires_dua=False,
        archive_base_url="https://www.ncei.noaa.gov/pub/data/uscrn/products/hourly02",
        quantity_classes=("flux_extensive", "smooth_intensive"),
        citation="Diamond et al. (2013), BAMS; NOAA NCEI USCRN Hourly02 (Public Domain).",
    ),
    "noaa_surfrad": NetworkLicenseRecord(
        network_id="noaa_surfrad",
        display_name="NOAA Surface Radiation Budget Network (SURFRAD)",
        agency="NOAA Global Monitoring Laboratory",
        license_class=LICENSE_CLASS_PUBLIC_DOMAIN,
        zenodo_redistributable=True,
        requires_dua=False,
        archive_base_url="https://gml.noaa.gov/aftp/data/radiation/surfrad",
        quantity_classes=("flux_extensive",),
        citation="Augustine et al. (2000), BAMS; NOAA GML SURFRAD Archive (Public Domain).",
    ),
    "noaa_iem_asos": NetworkLicenseRecord(
        network_id="noaa_iem_asos",
        display_name="NOAA/NWS ASOS Surface Observations (IEM Public Archive)",
        agency="NOAA / NWS (mirrored via Iowa Environmental Mesonet)",
        license_class=LICENSE_CLASS_PUBLIC_DOMAIN,
        zenodo_redistributable=True,
        requires_dua=False,
        archive_base_url="https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py",
        quantity_classes=("flux_extensive",),
        citation="NOAA/NWS ASOS hourly precipitation via anonymous IEM archive (Public Domain).",
    ),
}

RESTRICTED_NETWORKS: dict[str, str] = {
    "ok_mesonet": "Oklahoma Mesonet DUA prohibits public Zenodo redistribution.",
    "oklahoma_mesonet": "Oklahoma Mesonet DUA prohibits public Zenodo redistribution.",
    "mesonet_ok": "Oklahoma Mesonet DUA prohibits public Zenodo redistribution.",
    "ny_mesonet": "New York State Mesonet DUA prohibits public Zenodo redistribution.",
    "nys_mesonet": "New York State Mesonet DUA prohibits public Zenodo redistribution.",
    "new_york_mesonet": "New York State Mesonet DUA prohibits public Zenodo redistribution.",
    "ky_mesonet": "Kentucky Mesonet DUA prohibits public Zenodo redistribution.",
    "kentucky_mesonet": "Kentucky Mesonet DUA prohibits public Zenodo redistribution.",
    "wtx_mesonet": "West Texas Mesonet DUA prohibits public Zenodo redistribution.",
    "west_texas_mesonet": "West Texas Mesonet DUA prohibits public Zenodo redistribution.",
    "state_mesonet": "State Mesonet networks carry restrictive DUAs prohibiting redistribution.",
    "ndbc": "NDBC buoys are assimilated into MUR SST; circular validation is prohibited.",
    "ndbc_buoy": "NDBC buoys are assimilated into MUR SST; circular validation is prohibited.",
    "ndbc_buoys": "NDBC buoys are assimilated into MUR SST; circular validation is prohibited.",
    "tao": "TAO/TRITON buoys are assimilated into MUR SST; circular validation is prohibited.",
    "tao_buoy": "TAO/TRITON buoys are assimilated into MUR SST; circular validation is prohibited.",
    "tao_triton": (
        "TAO/TRITON buoys are assimilated into MUR SST; circular validation is prohibited."
    ),
    "gdp": "GDP drifters are assimilated into MUR SST; circular validation is prohibited.",
    "gdp_buoy": "GDP drifters are assimilated into MUR SST; circular validation is prohibited.",
    "gdp_drifter": "GDP drifters are assimilated into MUR SST; circular validation is prohibited.",
    "gdp_drifters": "GDP drifters are assimilated into MUR SST; circular validation is prohibited.",
    "ocean_buoy": "Assimilated ocean buoys are prohibited for MUR SST validation.",
}

_RESTRICTED_SUBSTRINGS: tuple[tuple[str, str], ...] = (
    (
        "mesonet",
        "Restricted state Mesonet networks are excluded from Wave-1 Zenodo redistribution.",
    ),
    ("ndbc", "NDBC buoys are assimilated into MUR SST; circular validation is prohibited."),
    ("tao", "TAO/TRITON buoys are assimilated into MUR SST; circular validation is prohibited."),
    ("gdp", "GDP drifters are assimilated into MUR SST; circular validation is prohibited."),
    ("buoy", "Assimilated ocean buoys are prohibited for MUR SST validation."),
    ("drifter", "Assimilated ocean drifters are prohibited for MUR SST validation."),
)

def normalize_network_id(network_id: str) -> str:
    """Normalize a network identifier to lowercase underscore form."""
    if not isinstance(network_id, str) or not network_id.strip():
        raise RestrictedNetworkError("network_id must be a non-empty string")
    return network_id.strip().lower().replace("-", "_").replace(" ", "_").replace("/", "_")


def require_public_domain_network(network_id: str) -> NetworkLicenseRecord:
    """Return the governance record for ``network_id`` or fail closed.

    Deterministically refuses restricted state Mesonets (OK, NY, KY, WTX),
    MUR-assimilated ocean buoys (NDBC, TAO, GDP), and any network outside
    :data:`PUBLIC_DOMAIN_NETWORKS`.
    """
    normalized = normalize_network_id(network_id)
    if normalized in PUBLIC_DOMAIN_NETWORKS:
        return PUBLIC_DOMAIN_NETWORKS[normalized]
    if normalized in RESTRICTED_NETWORKS:
        raise RestrictedNetworkError(
            f"network {network_id!r} refused: {RESTRICTED_NETWORKS[normalized]}"
        )
    for token, reason in _RESTRICTED_SUBSTRINGS:
        if token in normalized:
            raise RestrictedNetworkError(f"network {network_id!r} refused: {reason}")
    raise RestrictedNetworkError(
        f"network {network_id!r} is not in the public_domain_federal registry; "
        f"admitted networks: {sorted(PUBLIC_DOMAIN_NETWORKS)}"
    )


def is_public_domain_network(network_id: str) -> bool:
    """Return True iff ``network_id`` is registered as ``public_domain_federal``."""
    try:
        require_public_domain_network(network_id)
        return True
    except RestrictedNetworkError:
        return False


SURFRAD_STATIONS: dict[str, StationMetadata] = {
    "bon": StationMetadata(
        station_id="bon",
        network="noaa_surfrad",
        site_name="Bondville, IL",
        lat_deg=40.05192,
        lon_deg=-88.37309,
        elevation_m=230.0,
        archive_dir="Bondville_IL",
    ),
    "dra": StationMetadata(
        station_id="dra",
        network="noaa_surfrad",
        site_name="Desert Rock, NV",
        lat_deg=36.62373,
        lon_deg=-116.01947,
        elevation_m=1007.0,
        archive_dir="Desert_Rock_NV",
    ),
    "fpk": StationMetadata(
        station_id="fpk",
        network="noaa_surfrad",
        site_name="Fort Peck, MT",
        lat_deg=48.30783,
        lon_deg=-105.10170,
        elevation_m=634.0,
        archive_dir="Fort_Peck_MT",
    ),
    "gwn": StationMetadata(
        station_id="gwn",
        network="noaa_surfrad",
        site_name="Goodwin Creek, MS",
        lat_deg=34.25470,
        lon_deg=-89.87290,
        elevation_m=98.0,
        archive_dir="Goodwin_Creek_MS",
    ),
    "psu": StationMetadata(
        station_id="psu",
        network="noaa_surfrad",
        site_name="Penn State, PA",
        lat_deg=40.72012,
        lon_deg=-77.93085,
        elevation_m=376.0,
        archive_dir="Penn_State_PA",
    ),
    "sxf": StationMetadata(
        station_id="sxf",
        network="noaa_surfrad",
        site_name="Sioux Falls, SD",
        lat_deg=43.73403,
        lon_deg=-96.62328,
        elevation_m=473.0,
        archive_dir="Sioux_Falls_SD",
    ),
    "tbl": StationMetadata(
        station_id="tbl",
        network="noaa_surfrad",
        site_name="Table Mountain, CO",
        lat_deg=40.12498,
        lon_deg=-105.23680,
        elevation_m=1689.0,
        archive_dir="Boulder_CO",
    ),
}


def require_utc_timestamp(ts: datetime) -> datetime:
    """Validate that ``ts`` is timezone-aware and return it normalized to UTC.

    Naive timestamps are refused fail-closed to prevent local-time / DST
    misalignment against UTC gridded products.
    """
    if not isinstance(ts, datetime) or ts.tzinfo is None or ts.utcoffset() is None:
        raise FederalInSituDecodeError(
            f"naive timestamp refused ({ts!r}); timezone-aware UTC datetime is required"
        )
    return ts.astimezone(UTC)


def parse_strict_utc_iso(raw: str) -> datetime:
    """Parse an ISO-8601 timestamp string requiring an explicit timezone designator."""
    text = raw.strip()
    if not text:
        raise FederalInSituDecodeError("empty timestamp string")
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise FederalInSituDecodeError(f"unparseable ISO-8601 timestamp: {raw!r}") from exc
    return require_utc_timestamp(parsed)


def align_timestamp_to_utc_hour(
    ts: datetime,
    *,
    tolerance_minutes: int = 0,
) -> datetime | None:
    """Align a UTC-aware timestamp to the nearest UTC hour within ``tolerance_minutes``.

    Returns ``None`` if ``ts`` lies farther than ``tolerance_minutes`` from the
    nearest top-of-hour UTC instant. Refuses naive timestamps and negative
    tolerances.
    """
    if tolerance_minutes < 0 or tolerance_minutes > 30:
        raise ValueError("tolerance_minutes must lie in [0, 30]")
    utc_ts = require_utc_timestamp(ts)
    floor_hour = utc_ts.replace(minute=0, second=0, microsecond=0)
    ceil_hour = floor_hour + timedelta(hours=1)
    diff_floor = abs((utc_ts - floor_hour).total_seconds())
    diff_ceil = abs((ceil_hour - utc_ts).total_seconds())
    nearest, offset_s = (
        (floor_hour, diff_floor) if diff_floor <= diff_ceil else (ceil_hour, diff_ceil)
    )
    if offset_s <= tolerance_minutes * 60.0:
        return nearest
    return None


def filter_valid_observations(
    observations: Sequence[InSituObservation],
) -> list[InSituObservation]:
    """Return only QC-passed observations with finite numeric values."""
    return [obs for obs in observations if obs.qc_passed and obs.value is not None]


def _is_missing_numeric(value: float) -> bool:
    if not math.isfinite(value):
        return True
    return any(
        math.isclose(value, sentinel, rel_tol=0.0, abs_tol=1e-6)
        for sentinel in MISSING_SENTINELS
    )


def _validate_ars_watershed(watershed: str) -> str:
    normalized = normalize_network_id(watershed)
    if normalized in RESTRICTED_NETWORKS or any(
        tok in normalized for tok, _ in _RESTRICTED_SUBSTRINGS
    ):
        raise RestrictedNetworkError(
            f"watershed/network {watershed!r} is restricted and refused; "
            f"allowed USDA ARS Micronet watersheds: {ARS_MICRONET_WATERSHEDS}"
        )
    if normalized not in ARS_MICRONET_WATERSHEDS:
        raise ValueError(
            f"unknown USDA ARS Micronet watershed {watershed!r}; "
            f"allowed: {ARS_MICRONET_WATERSHEDS}"
        )
    return normalized


# ---------------------------------------------------------------------------
# USDA ARS Micronets (dense sub-grid gauge clusters)
# ---------------------------------------------------------------------------


def build_ars_micronet_url(watershed: str, station_id: str, year: int) -> str:
    """Return the anonymous public-domain USDA ARS Micronet CSV archive URL."""
    ws = _validate_ars_watershed(watershed)
    if not station_id or not station_id.strip():
        raise ValueError("station_id must be non-empty")
    if year < 1950 or year > 2100:
        raise ValueError(f"year must be in [1950, 2100], got {year!r}")
    return ARS_MICRONET_URL_TEMPLATE.format(
        watershed=ws,
        station_id=station_id.strip(),
        year=year,
    )


def fetch_ars_micronet_csv(
    watershed: str,
    station_id: str,
    year: int,
    *,
    opener: Opener | None = None,
) -> bytes:
    """Fetch raw CSV bytes for one USDA ARS Micronet station-year."""
    url = build_ars_micronet_url(watershed, station_id, year)
    return _fetch_bytes(url, label=f"USDA ARS Micronet ({watershed}/{station_id})", opener=opener)


def parse_ars_micronet_csv(
    csv_bytes: bytes,
    *,
    expected_watershed: str | None = None,
) -> list[InSituObservation]:
    """Parse USDA ARS Micronet hourly precipitation CSV bytes.

    Required columns:
    ``station_id,watershed,timestamp_utc,lat_deg,lon_deg,precip_mm,qc_flag``.

    Naive timestamps fail closed with :class:`FederalInSituDecodeError`.
    Sentinels, failing QC flags, and out-of-range precipitation values are
    preserved as records with ``value=None`` and ``qc_passed=False`` so
    callers can audit missingness and QC rejection rates explicitly.
    """
    expected_ws = (
        _validate_ars_watershed(expected_watershed) if expected_watershed is not None else None
    )
    try:
        text = csv_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise FederalInSituDecodeError(f"ARS Micronet CSV is not valid UTF-8: {exc}") from exc

    reader = csv.DictReader(io.StringIO(text))
    required = {
        "station_id",
        "watershed",
        "timestamp_utc",
        "lat_deg",
        "lon_deg",
        "precip_mm",
        "qc_flag",
    }
    if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
        raise FederalInSituDecodeError(
            f"ARS Micronet CSV missing required columns {sorted(required)}; "
            f"got {reader.fieldnames!r}"
        )

    observations: list[InSituObservation] = []
    for idx, row in enumerate(reader, start=2):
        if None in row or any(row[col] is None for col in required):
            raise FederalInSituDecodeError(f"ARS Micronet CSV row {idx} is malformed: {row!r}")
        station_id = str(row["station_id"]).strip()
        ws = _validate_ars_watershed(str(row["watershed"]))
        if expected_ws is not None and ws != expected_ws:
            raise FederalInSituDecodeError(
                f"ARS Micronet row {idx} has watershed {ws!r}, expected {expected_ws!r}"
            )
        ts_utc = parse_strict_utc_iso(str(row["timestamp_utc"]))
        try:
            lat_deg = float(str(row["lat_deg"]).strip())
            lon_deg = float(str(row["lon_deg"]).strip())
        except ValueError as exc:
            raise FederalInSituDecodeError(
                f"ARS Micronet row {idx} has invalid lat/lon: {row!r}"
            ) from exc

        raw_val = str(row["precip_mm"]).strip()
        qc_flag = str(row["qc_flag"]).strip() or "MISSING"
        qc_upper = qc_flag.upper()

        value: float | None
        qc_passed: bool
        if raw_val.upper() in _STRING_SENTINELS:
            value = None
            qc_passed = False
            qc_flag = "MISSING"
        else:
            try:
                parsed_val = float(raw_val)
            except ValueError as exc:
                raise FederalInSituDecodeError(
                    f"ARS Micronet row {idx} has unparseable precip_mm: {raw_val!r}"
                ) from exc
            if _is_missing_numeric(parsed_val):
                value = None
                qc_passed = False
                qc_flag = "MISSING"
            elif parsed_val < 0.0 or parsed_val > _MAX_HOURLY_PRECIP_MM:
                value = None
                qc_passed = False
                qc_flag = "RANGE_FAIL"
            elif qc_upper not in ARS_PASSING_QC_FLAGS:
                value = None
                qc_passed = False
            else:
                value = parsed_val
                qc_passed = True

        observations.append(
            InSituObservation(
                network="usda_ars_micronets",
                station_id=station_id,
                timestamp_utc=ts_utc,
                lat_deg=lat_deg,
                lon_deg=lon_deg,
                variable="precip_mm",
                value=value,
                units="mm",
                quantity_class="flux_extensive",
                qc_flag=qc_flag,
                qc_passed=qc_passed,
                watershed=ws,
            )
        )
    return observations


def load_ars_micronet_cluster(
    watershed: str,
    station_ids: Sequence[str],
    year: int,
    *,
    opener: Opener | None = None,
    allow_missing_stations: bool = True,
) -> tuple[list[InSituObservation], list[str]]:
    """Fetch and parse a multi-gauge USDA ARS Micronet cluster.

    Returns ``(observations, missing_stations)``. When ``allow_missing_stations``
    is True, stations that fail fetch or return header-only/zero-row archives
    are recorded in ``missing_stations`` rather than aborting the cluster.
    Raises :class:`FederalInSituFetchError` if every requested station is
    missing or if ``allow_missing_stations`` is False and any station fails.
    """
    ws = _validate_ars_watershed(watershed)
    ids = [sid.strip() for sid in station_ids if sid and sid.strip()]
    if not ids:
        raise ValueError("station_ids must contain at least one non-empty station ID")

    all_obs: list[InSituObservation] = []
    missing_stations: list[str] = []
    for sid in ids:
        try:
            payload = fetch_ars_micronet_csv(ws, sid, year, opener=opener)
            parsed = parse_ars_micronet_csv(payload, expected_watershed=ws)
            if not parsed:
                raise FederalInSituFetchError(
                    f"no observations returned for ARS Micronet station {ws}/{sid} ({year})"
                )
            all_obs.extend(parsed)
        except FederalInSituFetchError:
            if not allow_missing_stations:
                raise
            missing_stations.append(sid)

    if not all_obs:
        raise FederalInSituFetchError(
            f"all requested ARS Micronet stations failed or returned empty data for {ws}: "
            f"{missing_stations}"
        )
    return all_obs, missing_stations


# ---------------------------------------------------------------------------
# NOAA USCRN (hourly02 / CRNH0203)
# ---------------------------------------------------------------------------


def build_uscrn_url(station_id: str, year: int) -> str:
    """Return the anonymous public-domain NOAA NCEI USCRN hourly02 URL."""
    if not station_id or not station_id.strip():
        raise ValueError("station_id must be non-empty")
    if year < 2000 or year > 2100:
        raise ValueError(f"year must be in [2000, 2100], got {year!r}")
    return USCRN_HOURLY02_URL_TEMPLATE.format(year=year, station_id=station_id.strip())


def fetch_uscrn_hourly02(
    station_id: str,
    year: int,
    *,
    opener: Opener | None = None,
) -> bytes:
    """Fetch raw whitespace-delimited NOAA USCRN ``CRNH0203`` hourly02 bytes."""
    url = build_uscrn_url(station_id, year)
    return _fetch_bytes(url, label=f"NOAA USCRN ({station_id}/{year})", opener=opener)


def _parse_uscrn_utc(utc_date_str: str, utc_time_str: str) -> datetime:
    if len(utc_date_str) != 8 or not utc_date_str.isdigit():
        raise FederalInSituDecodeError(f"invalid USCRN UTC_DATE: {utc_date_str!r}")
    if len(utc_time_str) != 4 or not utc_time_str.isdigit():
        raise FederalInSituDecodeError(f"invalid USCRN UTC_TIME: {utc_time_str!r}")
    year = int(utc_date_str[0:4])
    month = int(utc_date_str[4:6])
    day = int(utc_date_str[6:8])
    hour = int(utc_time_str[0:2])
    minute = int(utc_time_str[2:4])
    try:
        base_day = datetime(year, month, day, tzinfo=UTC)
    except ValueError as exc:
        raise FederalInSituDecodeError(
            f"invalid USCRN calendar date: {utc_date_str!r}"
        ) from exc
    if hour == 24 and minute == 0:
        return base_day + timedelta(days=1)
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise FederalInSituDecodeError(f"invalid USCRN UTC_TIME: {utc_time_str!r}")
    return base_day + timedelta(hours=hour, minutes=minute)


def parse_uscrn_hourly02(
    raw_bytes: bytes,
    *,
    variable: Literal["precip_mm", "t2m_c", "dswrf_w_m2"] = "precip_mm",
) -> list[InSituObservation]:
    """Parse official NOAA NCEI USCRN ``CRNH0203`` (hourly02) fixed-column text.

    Expected whitespace columns (standard NCEI ``CRNH0203`` layout, >= 12 fields):
    ``0:WBANNO 1:UTC_DATE 2:UTC_TIME 3:LST_DATE 4:LST_TIME 5:CRX_VN
    6:LONGITUDE 7:LATITUDE 8:T_CALC 9:P_CALC 10:SOLARAD 11:SOLARAD_FLAG ...``

    Handles NCEI's ``2400`` end-of-day UTC convention (mapped to next-day
    ``00:00Z``), missing sentinels (``-9999.0`` / ``-99999.0``), and
    ``SOLARAD_FLAG`` (``0`` = good).
    """
    if variable not in ("precip_mm", "t2m_c", "dswrf_w_m2"):
        raise ValueError(
            f"unsupported USCRN variable {variable!r}; "
            "expected 'precip_mm', 't2m_c', or 'dswrf_w_m2'"
        )
    try:
        text = raw_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise FederalInSituDecodeError(f"USCRN payload is not valid UTF-8: {exc}") from exc

    var_spec: dict[str, tuple[int, int | None, str, QuantityClass, float, float]] = {
        "t2m_c": (8, None, "degC", "smooth_intensive", _MIN_AIR_TEMP_C, _MAX_AIR_TEMP_C),
        "precip_mm": (9, None, "mm", "flux_extensive", 0.0, _MAX_HOURLY_PRECIP_MM),
        "dswrf_w_m2": (10, 11, "W/m^2", "flux_extensive", _MIN_DSWRF_W_M2, _MAX_DSWRF_W_M2),
    }
    val_idx, flag_idx, units, qclass, lo, hi = var_spec[variable]

    observations: list[InSituObservation] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        if len(parts) < 12:
            raise FederalInSituDecodeError(
                f"USCRN line {line_no} has {len(parts)} columns, expected >= 12"
            )
        station_id = parts[0]
        ts_utc = _parse_uscrn_utc(parts[1], parts[2])
        try:
            lon_deg = float(parts[6])
            lat_deg = float(parts[7])
            parsed_val = float(parts[val_idx])
        except ValueError as exc:
            raise FederalInSituDecodeError(
                f"USCRN line {line_no} contains non-numeric coordinate or value"
            ) from exc

        raw_flag = parts[flag_idx] if flag_idx is not None else "0"
        if _is_missing_numeric(parsed_val):
            value: float | None = None
            qc_passed = False
            qc_flag = "MISSING"
        elif flag_idx is not None and raw_flag != "0":
            value = None
            qc_passed = False
            qc_flag = raw_flag
        elif parsed_val < lo or parsed_val > hi:
            value = None
            qc_passed = False
            qc_flag = "RANGE_FAIL"
        else:
            value = parsed_val
            qc_passed = True
            qc_flag = raw_flag

        observations.append(
            InSituObservation(
                network="noaa_uscrn",
                station_id=station_id,
                timestamp_utc=ts_utc,
                lat_deg=lat_deg,
                lon_deg=lon_deg,
                variable=variable,
                value=value,
                units=units,
                quantity_class=qclass,
                qc_flag=qc_flag,
                qc_passed=qc_passed,
            )
        )
    if not observations:
        raise FederalInSituFetchError("USCRN payload contained zero observation rows")
    return observations


# ---------------------------------------------------------------------------
# NOAA SURFRAD (DSWRF, W/m^2, flux_extensive)
# ---------------------------------------------------------------------------


def build_surfrad_url(station_code: str, day: date) -> str:
    """Return the anonymous public-domain NOAA GML SURFRAD daily ``.dat`` URL."""
    code = station_code.strip().lower()
    if code not in SURFRAD_STATIONS:
        raise ValueError(
            f"unknown SURFRAD station_code {station_code!r}; "
            f"known stations: {sorted(SURFRAD_STATIONS)}"
        )
    meta = SURFRAD_STATIONS[code]
    doy = day.timetuple().tm_yday
    return SURFRAD_DAILY_URL_TEMPLATE.format(
        station_dir=meta.archive_dir,
        year=day.year,
        station_code=code,
        yy=day.year % 100,
        doy=doy,
    )


def fetch_surfrad_daily(
    station_code: str,
    day: date,
    *,
    opener: Opener | None = None,
) -> bytes:
    """Fetch raw NOAA GML SURFRAD daily ASCII ``.dat`` bytes."""
    url = build_surfrad_url(station_code, day)
    return _fetch_bytes(
        url,
        label=f"NOAA SURFRAD ({station_code}/{day.isoformat()})",
        opener=opener,
    )


def parse_surfrad_dat(
    raw_bytes: bytes,
    *,
    station_code: str | None = None,
) -> list[InSituObservation]:
    """Parse a NOAA GML SURFRAD daily ``.dat`` file for ``DSWRF`` (``W/m^2``).

    Header line 1 holds the station name; line 2 holds ``lat lon elev version``.
    Data lines carry whitespace columns starting with:
    ``0:year 1:jday 2:month 3:day 4:hour 5:min 6:dt 7:zen 8:dw_solar 9:qc_dwsolar``.

    ``dw_solar`` is downwelling shortwave radiative flux (``dswrf_w_m2``,
    ``W/m^2``, ``flux_extensive``). Missing sentinels (``-9999.9``) and non-zero
    ``qc_dwsolar`` flags produce ``value=None`` with ``qc_passed=False``.
    """
    try:
        text = raw_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise FederalInSituDecodeError(f"SURFRAD payload is not valid UTF-8: {exc}") from exc

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 3:
        raise FederalInSituDecodeError(
            "SURFRAD .dat payload must contain a 2-line header and at least one data row"
        )
    station_header = lines[0]
    header_parts = lines[1].split()
    if len(header_parts) < 3:
        raise FederalInSituDecodeError(
            f"SURFRAD header line 2 must contain 'lat lon elev ...'; got {lines[1]!r}"
        )
    try:
        lat_deg = float(header_parts[0])
        lon_deg = float(header_parts[1])
    except ValueError as exc:
        raise FederalInSituDecodeError(
            f"SURFRAD header coordinates are not numeric: {lines[1]!r}"
        ) from exc

    resolved_id = (
        station_code.strip().lower()
        if station_code is not None and station_code.strip()
        else station_header.lower().replace(" ", "_")
    )

    observations: list[InSituObservation] = []
    for row_idx, line in enumerate(lines[2:], start=3):
        parts = line.split()
        if len(parts) < 10:
            raise FederalInSituDecodeError(
                f"SURFRAD data line {row_idx} has {len(parts)} columns, expected >= 10"
            )
        try:
            year = int(parts[0])
            jday = int(parts[1])
            month = int(parts[2])
            day_of_month = int(parts[3])
            hour = int(parts[4])
            minute = int(parts[5])
            dw_solar = float(parts[8])
            qc_code = int(parts[9])
        except ValueError as exc:
            raise FederalInSituDecodeError(
                f"SURFRAD data line {row_idx} has unparseable fields: {line!r}"
            ) from exc

        try:
            ts_utc = datetime(year, month, day_of_month, hour, minute, tzinfo=UTC)
        except ValueError as exc:
            raise FederalInSituDecodeError(
                f"SURFRAD data line {row_idx} has invalid UTC date/time"
            ) from exc
        if ts_utc.timetuple().tm_yday != jday:
            raise FederalInSituDecodeError(
                f"SURFRAD data line {row_idx} jday={jday} disagrees with "
                f"{year:04d}-{month:02d}-{day_of_month:02d}"
            )

        if _is_missing_numeric(dw_solar):
            value: float | None = None
            qc_passed = False
            qc_flag = "MISSING"
        elif qc_code != 0:
            value = None
            qc_passed = False
            qc_flag = str(qc_code)
        elif dw_solar < _MIN_DSWRF_W_M2 or dw_solar > _MAX_DSWRF_W_M2:
            value = None
            qc_passed = False
            qc_flag = "RANGE_FAIL"
        else:
            value = dw_solar
            qc_passed = True
            qc_flag = "0"

        observations.append(
            InSituObservation(
                network="noaa_surfrad",
                station_id=resolved_id,
                timestamp_utc=ts_utc,
                lat_deg=lat_deg,
                lon_deg=lon_deg,
                variable="dswrf_w_m2",
                value=value,
                units="W/m^2",
                quantity_class="flux_extensive",
                qc_flag=qc_flag,
                qc_passed=qc_passed,
            )
        )
    return observations


def aggregate_surfrad_hourly(
    observations: Sequence[InSituObservation],
    *,
    min_valid_samples: int = 10,
    hour_convention: Literal["trailing_end", "hour_start"] = "trailing_end",
) -> list[InSituObservation]:
    """Aggregate sub-hourly NOAA SURFRAD ``DSWRF`` observations to UTC hourly means.

    * ``hour_convention="trailing_end"`` (default): bins samples in
      ``[H - 1h, H)`` (``00:00..00:59`` -> ``01:00Z``), matching hourly NWP
      trailing-window radiative flux output (e.g., HRRR ``DSWRF``).
    * ``hour_convention="hour_start"``: bins ``[H, H + 1h)`` to ``H``.

    Bins with fewer than ``min_valid_samples`` QC-passed observations are
    emitted with ``value=None``, ``qc_passed=False``, and
    ``qc_flag="INSUFFICIENT_SAMPLES"``.
    """
    if min_valid_samples < 1:
        raise ValueError("min_valid_samples must be at least 1")
    if hour_convention not in ("trailing_end", "hour_start"):
        raise ValueError(
            f"unknown hour_convention {hour_convention!r}; expected 'trailing_end' or 'hour_start'"
        )

    grouped: dict[tuple[str, datetime], list[InSituObservation]] = defaultdict(list)
    for obs in observations:
        if obs.network != "noaa_surfrad":
            raise RestrictedNetworkError(
                f"aggregate_surfrad_hourly expects network='noaa_surfrad', got {obs.network!r}"
            )
        utc_ts = require_utc_timestamp(obs.timestamp_utc)
        floor_hour = utc_ts.replace(minute=0, second=0, microsecond=0)
        bin_hour = (
            floor_hour + timedelta(hours=1)
            if hour_convention == "trailing_end"
            else floor_hour
        )
        grouped[(obs.station_id, bin_hour)].append(obs)

    hourly: list[InSituObservation] = []
    for (station_id, bin_hour), items in sorted(grouped.items()):
        valid_vals = [item.value for item in items if item.qc_passed and item.value is not None]
        first = items[0]
        if len(valid_vals) >= min_valid_samples:
            hourly.append(
                InSituObservation(
                    network="noaa_surfrad",
                    station_id=station_id,
                    timestamp_utc=bin_hour,
                    lat_deg=first.lat_deg,
                    lon_deg=first.lon_deg,
                    variable="dswrf_w_m2",
                    value=float(sum(valid_vals) / len(valid_vals)),
                    units="W/m^2",
                    quantity_class="flux_extensive",
                    qc_flag="0",
                    qc_passed=True,
                )
            )
        else:
            hourly.append(
                InSituObservation(
                    network="noaa_surfrad",
                    station_id=station_id,
                    timestamp_utc=bin_hour,
                    lat_deg=first.lat_deg,
                    lon_deg=first.lon_deg,
                    variable="dswrf_w_m2",
                    value=None,
                    units="W/m^2",
                    quantity_class="flux_extensive",
                    qc_flag="INSUFFICIENT_SAMPLES",
                    qc_passed=False,
                )
            )
    return hourly


def _fetch_bytes(url: str, *, label: str, opener: Opener | None) -> bytes:
    open_bytes = opener or _stdlib_open
    try:
        payload = open_bytes(url)
    except Exception as exc:
        raise FederalInSituFetchError(f"{label} request {url!r} failed: {exc}") from exc
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError(f"{label} opener must return bytes-like; got {type(payload).__name__}")
    raw = bytes(payload)
    if not raw:
        raise FederalInSituFetchError(f"{label} request {url!r} returned an empty payload")
    return raw


def _stdlib_open(url: str) -> bytes:
    waits = iter(RETRY_WAITS_S)
    while True:
        try:
            with urllib.request.urlopen(url, timeout=30.0) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            wait = next(waits, None) if error.code in RETRY_STATUSES else None
            if wait is None:
                raise
            time.sleep(_retry_delay_s((error.headers or {}).get("Retry-After"), wait))


def _retry_delay_s(retry_after: str | None, fallback: float) -> float:
    if retry_after is None:
        return fallback
    try:
        return max(0.0, float(retry_after))
    except ValueError:
        return fallback


__all__ = [
    "ARS_MICRONET_URL_TEMPLATE",
    "ARS_MICRONET_WATERSHEDS",
    "ARS_PASSING_QC_FLAGS",
    "LICENSE_CLASS_PUBLIC_DOMAIN",
    "MISSING_SENTINELS",
    "PUBLIC_DOMAIN_NETWORKS",
    "RESTRICTED_NETWORKS",
    "RETRY_STATUSES",
    "RETRY_WAITS_S",
    "SURFRAD_DAILY_URL_TEMPLATE",
    "SURFRAD_STATIONS",
    "USCRN_HOURLY02_URL_TEMPLATE",
    "FederalInSituDecodeError",
    "FederalInSituFetchError",
    "InSituObservation",
    "NetworkLicenseRecord",
    "Opener",
    "RestrictedNetworkError",
    "StationMetadata",
    "aggregate_surfrad_hourly",
    "align_timestamp_to_utc_hour",
    "build_ars_micronet_url",
    "build_surfrad_url",
    "build_uscrn_url",
    "fetch_ars_micronet_csv",
    "fetch_surfrad_daily",
    "fetch_uscrn_hourly02",
    "filter_valid_observations",
    "is_public_domain_network",
    "load_ars_micronet_cluster",
    "normalize_network_id",
    "parse_ars_micronet_csv",
    "parse_strict_utc_iso",
    "parse_surfrad_dat",
    "parse_uscrn_hourly02",
    "require_public_domain_network",
    "require_utc_timestamp",
]
