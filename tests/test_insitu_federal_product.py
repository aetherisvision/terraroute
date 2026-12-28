"""Offline deterministic tests for public-domain federal in-situ archive adapters."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta, timezone

import pytest

from terraroute.data.products.insitu_federal import (
    ARS_MICRONET_WATERSHEDS,
    LICENSE_CLASS_PUBLIC_DOMAIN,
    PUBLIC_DOMAIN_NETWORKS,
    SURFRAD_STATIONS,
    FederalInSituDecodeError,
    FederalInSituFetchError,
    InSituObservation,
    RestrictedNetworkError,
    aggregate_surfrad_hourly,
    align_timestamp_to_utc_hour,
    build_ars_micronet_url,
    build_surfrad_url,
    build_uscrn_url,
    fetch_ars_micronet_csv,
    fetch_surfrad_daily,
    fetch_uscrn_hourly02,
    filter_valid_observations,
    is_public_domain_network,
    load_ars_micronet_cluster,
    parse_ars_micronet_csv,
    parse_strict_utc_iso,
    parse_surfrad_dat,
    parse_uscrn_hourly02,
    require_public_domain_network,
    require_utc_timestamp,
)

# ---------------------------------------------------------------------------
# Offline deterministic fixtures
# ---------------------------------------------------------------------------

ARS_MICRONET_CSV = (
    b"station_id,watershed,timestamp_utc,lat_deg,lon_deg,precip_mm,qc_flag\n"
    b"LW110,little_washita,2025-05-15T18:00:00Z,34.912,-98.081,12.4,0\n"
    b"LW111,little_washita,2025-05-15T13:00:00-05:00,34.918,-98.075,14.8,GOOD\n"
    b"LW112,little_washita,2025-05-15T18:00:00Z,34.915,-98.079,9.2,BAD\n"
    b"LW113,little_washita,2025-05-15T18:00:00Z,34.914,-98.077,-999.0,0\n"
    b"LW114,little_washita,2025-05-15T18:00:00Z,34.916,-98.076,M,0\n"
    b"LW115,little_washita,2025-05-15T18:00:00Z,34.917,-98.074,-0.5,0\n"
)

USCRN_HOURLY02_BYTES = (
    # WBANNO UTC_DATE UTC_TIME LST_DATE LST_TIME CRX_VN LON LAT T_CALC P_CALC SOLARAD FLAG
    b"53974 20250515 1800 20250515 1200 2.622 -97.521 35.420 24.5 6.4 620.0 0\n"
    b"53974 20250515 1900 20250515 1300 2.622 -97.521 35.420 -9999.0 -9999.0 -99999.0 0\n"
    b"53974 20250515 2000 20250515 1400 2.622 -97.521 35.420 23.1 -1.2 480.0 1\n"
    b"53974 20250515 2400 20250515 1800 2.622 -97.521 35.420 19.8 0.0 12.0 0\n"
)

SURFRAD_DAT_BYTES = (
    b"Bondville\n"
    b"40.05192 -88.37309 230 1\n"
    b"2025 135 5 15 17 0 17.000 22.1 700.0 0\n"
    b"2025 135 5 15 17 15 17.250 21.8 720.0 0\n"
    b"2025 135 5 15 17 30 17.500 21.5 740.0 0\n"
    b"2025 135 5 15 17 45 17.750 21.3 800.0 1\n"
    b"2025 135 5 15 17 50 17.833 21.2 -9999.9 0\n"
    b"2025 135 5 15 18 0 18.000 21.0 1800.0 0\n"
    b"2025 135 5 15 18 15 18.250 21.2 760.0 0\n"
)


# ---------------------------------------------------------------------------
# License registry & restricted network refusal
# ---------------------------------------------------------------------------


def test_public_domain_registry_admits_only_zenodo_redistributable_federal_networks():
    assert set(PUBLIC_DOMAIN_NETWORKS) == {
        "usda_ars_micronets",
        "noaa_uscrn",
        "noaa_surfrad",
        "noaa_iem_asos",
    }
    for net_id in PUBLIC_DOMAIN_NETWORKS:
        rec = require_public_domain_network(net_id)
        assert rec.license_class == LICENSE_CLASS_PUBLIC_DOMAIN
        assert rec.zenodo_redistributable is True
        assert rec.requires_dua is False
        assert is_public_domain_network(net_id) is True


@pytest.mark.parametrize(
    "restricted_name",
    [
        "ok_mesonet",
        "Oklahoma Mesonet",
        "ny_mesonet",
        "NYS-Mesonet",
        "ky_mesonet",
        "Kentucky Mesonet",
        "wtx_mesonet",
        "West Texas Mesonet",
        "ndbc",
        "NDBC_Buoys",
        "tao",
        "TAO/TRITON",
        "gdp",
        "GDP_Drifters",
        "ocean_buoy",
        "private_vendor_network",
    ],
)
def test_restricted_state_mesonets_and_assimilated_buoys_are_deterministically_refused(
    restricted_name: str,
):
    assert is_public_domain_network(restricted_name) is False
    with pytest.raises(RestrictedNetworkError):
        require_public_domain_network(restricted_name)


# ---------------------------------------------------------------------------
# Strict UTC timestamp validation & alignment
# ---------------------------------------------------------------------------


def test_require_utc_timestamp_refuses_naive_and_normalizes_offsets():
    with pytest.raises(FederalInSituDecodeError, match="naive timestamp"):
        require_utc_timestamp(datetime(2025, 5, 15, 18, 0))

    cdt = timezone(timedelta(hours=-5))
    aware_local = datetime(2025, 5, 15, 13, 0, tzinfo=cdt)
    assert require_utc_timestamp(aware_local) == datetime(2025, 5, 15, 18, 0, tzinfo=UTC)


def test_parse_strict_utc_iso_refuses_naive_iso_strings():
    assert parse_strict_utc_iso("2025-05-15T18:00:00Z") == datetime(
        2025, 5, 15, 18, 0, tzinfo=UTC
    )
    assert parse_strict_utc_iso("2025-05-15T13:00:00-05:00") == datetime(
        2025, 5, 15, 18, 0, tzinfo=UTC
    )
    with pytest.raises(FederalInSituDecodeError, match="naive timestamp"):
        parse_strict_utc_iso("2025-05-15T18:00:00")
    with pytest.raises(FederalInSituDecodeError, match="naive timestamp"):
        parse_strict_utc_iso("2025-05-15 18:00:00")


def test_align_timestamp_to_utc_hour_enforces_tolerance_and_refuses_naive():
    assert align_timestamp_to_utc_hour(
        datetime(2025, 5, 15, 17, 55, tzinfo=UTC), tolerance_minutes=10
    ) == datetime(2025, 5, 15, 18, 0, tzinfo=UTC)
    assert (
        align_timestamp_to_utc_hour(
            datetime(2025, 5, 15, 17, 45, tzinfo=UTC), tolerance_minutes=10
        )
        is None
    )
    with pytest.raises(FederalInSituDecodeError, match="naive timestamp"):
        align_timestamp_to_utc_hour(datetime(2025, 5, 15, 18, 0))


# ---------------------------------------------------------------------------
# USDA ARS Micronets
# ---------------------------------------------------------------------------


def test_ars_micronet_url_and_restricted_watershed_refusal():
    for ws in ARS_MICRONET_WATERSHEDS:
        url = build_ars_micronet_url(ws, "ST01", 2025)
        assert url == f"https://data.nal.usda.gov/usda-ars-micronets/{ws}/ST01_2025.csv"

    with pytest.raises(RestrictedNetworkError):
        build_ars_micronet_url("ok_mesonet", "NRMN", 2025)
    with pytest.raises(ValueError, match="unknown USDA ARS Micronet watershed"):
        build_ars_micronet_url("unknown_basin", "ST01", 2025)


def test_parse_ars_micronet_csv_handles_qc_sentinels_offsets_and_range_failures():
    obs = parse_ars_micronet_csv(ARS_MICRONET_CSV, expected_watershed="little_washita")
    assert len(obs) == 6
    by_id = {o.station_id: o for o in obs}

    assert by_id["LW110"].qc_passed is True
    assert by_id["LW110"].value == pytest.approx(12.4)
    assert by_id["LW110"].quantity_class == "flux_extensive"
    assert by_id["LW110"].license_class == LICENSE_CLASS_PUBLIC_DOMAIN

    # Offset -05:00 normalized cleanly to 18:00 UTC.
    assert by_id["LW111"].qc_passed is True
    assert by_id["LW111"].timestamp_utc == datetime(2025, 5, 15, 18, 0, tzinfo=UTC)
    assert by_id["LW111"].value == pytest.approx(14.8)

    # QC failure, numeric sentinel, string sentinel, and negative range failure.
    assert by_id["LW112"].qc_passed is False and by_id["LW112"].value is None
    assert by_id["LW112"].qc_flag == "BAD"
    assert by_id["LW113"].qc_passed is False and by_id["LW113"].value is None
    assert by_id["LW113"].qc_flag == "MISSING"
    assert by_id["LW114"].qc_passed is False and by_id["LW114"].value is None
    assert by_id["LW114"].qc_flag == "MISSING"
    assert by_id["LW115"].qc_passed is False and by_id["LW115"].value is None
    assert by_id["LW115"].qc_flag == "RANGE_FAIL"

    valid = filter_valid_observations(obs)
    assert [o.station_id for o in valid] == ["LW110", "LW111"]


def test_parse_ars_micronet_csv_refuses_naive_timestamps_and_restricted_watersheds():
    naive_csv = (
        b"station_id,watershed,timestamp_utc,lat_deg,lon_deg,precip_mm,qc_flag\n"
        b"LW110,little_washita,2025-05-15 18:00:00,34.912,-98.081,12.4,0\n"
    )
    with pytest.raises(FederalInSituDecodeError, match="naive timestamp"):
        parse_ars_micronet_csv(naive_csv)

    restricted_csv = (
        b"station_id,watershed,timestamp_utc,lat_deg,lon_deg,precip_mm,qc_flag\n"
        b"NRMN,ok_mesonet,2025-05-15T18:00:00Z,35.22,-97.44,5.0,0\n"
    )
    with pytest.raises(RestrictedNetworkError):
        parse_ars_micronet_csv(restricted_csv)


def test_load_ars_micronet_cluster_handles_missing_and_header_only_stations():
    good_csv = (
        b"station_id,watershed,timestamp_utc,lat_deg,lon_deg,precip_mm,qc_flag\n"
        b"LW110,little_washita,2025-05-15T18:00:00Z,34.912,-98.081,12.4,0\n"
    )
    header_only_csv = b"station_id,watershed,timestamp_utc,lat_deg,lon_deg,precip_mm,qc_flag\n"

    def fake_opener(url: str) -> bytes:
        if "LW110_" in url:
            return good_csv
        if "LW_EMPTY_" in url:
            return header_only_csv
        raise ConnectionError("404 station offline")

    obs, missing = load_ars_micronet_cluster(
        "little_washita",
        ["LW110", "LW_EMPTY", "LW_OFFLINE"],
        2025,
        opener=fake_opener,
        allow_missing_stations=True,
    )
    assert len(obs) == 1
    assert obs[0].station_id == "LW110"
    assert missing == ["LW_EMPTY", "LW_OFFLINE"]

    with pytest.raises(FederalInSituFetchError):
        load_ars_micronet_cluster(
            "little_washita",
            ["LW110", "LW_OFFLINE"],
            2025,
            opener=fake_opener,
            allow_missing_stations=False,
        )

    with pytest.raises(FederalInSituFetchError, match="all requested ARS Micronet stations failed"):
        load_ars_micronet_cluster(
            "little_washita",
            ["LW_EMPTY", "LW_OFFLINE"],
            2025,
            opener=fake_opener,
            allow_missing_stations=True,
        )


def test_fetch_ars_micronet_csv_uses_injected_opener_and_rejects_empty():
    payload = fetch_ars_micronet_csv(
        "fort_cobb", "FC01", 2025, opener=lambda _url: ARS_MICRONET_CSV
    )
    assert payload == ARS_MICRONET_CSV
    with pytest.raises(FederalInSituFetchError, match="empty payload"):
        fetch_ars_micronet_csv("fort_cobb", "FC01", 2025, opener=lambda _url: b"")


# ---------------------------------------------------------------------------
# NOAA USCRN
# ---------------------------------------------------------------------------


def test_uscrn_url_fetch_and_parse_precip_temp_and_solarad():
    url = build_uscrn_url("OK_Stillwater_2_W", 2025)
    assert url == (
        "https://www.ncei.noaa.gov/pub/data/uscrn/products/hourly02/"
        "2025/CRNH0203-2025-OK_Stillwater_2_W.txt"
    )
    raw = fetch_uscrn_hourly02("OK_Stillwater_2_W", 2025, opener=lambda _u: USCRN_HOURLY02_BYTES)

    precip = parse_uscrn_hourly02(raw, variable="precip_mm")
    assert len(precip) == 4
    assert precip[0].qc_passed is True and precip[0].value == pytest.approx(6.4)
    assert precip[0].quantity_class == "flux_extensive"
    assert precip[1].qc_passed is False and precip[1].qc_flag == "MISSING"
    assert precip[2].qc_passed is False and precip[2].qc_flag == "RANGE_FAIL"
    # 2400 UTC rolls cleanly to next-day 00:00Z.
    assert precip[3].timestamp_utc == datetime(2025, 5, 16, 0, 0, tzinfo=UTC)
    assert precip[3].qc_passed is True and precip[3].value == pytest.approx(0.0)

    t2m = parse_uscrn_hourly02(raw, variable="t2m_c")
    assert t2m[0].quantity_class == "smooth_intensive"
    assert t2m[0].value == pytest.approx(24.5)
    assert t2m[1].qc_passed is False and t2m[1].value is None

    solar = parse_uscrn_hourly02(raw, variable="dswrf_w_m2")
    assert solar[0].qc_passed is True and solar[0].value == pytest.approx(620.0)
    assert solar[1].qc_passed is False and solar[1].qc_flag == "MISSING"
    # Non-zero SOLARAD_FLAG=1 fails QC cleanly.
    assert solar[2].qc_passed is False and solar[2].qc_flag == "1" and solar[2].value is None


# ---------------------------------------------------------------------------
# NOAA SURFRAD (DSWRF)
# ---------------------------------------------------------------------------


def test_surfrad_url_fetch_parse_and_hourly_aggregation():
    assert set(SURFRAD_STATIONS) == {"bon", "dra", "fpk", "gwn", "psu", "sxf", "tbl"}
    url = build_surfrad_url("bon", date(2025, 5, 15))
    assert url == "https://gml.noaa.gov/aftp/data/radiation/surfrad/Bondville_IL/2025/bon25135.dat"

    raw = fetch_surfrad_daily("bon", date(2025, 5, 15), opener=lambda _u: SURFRAD_DAT_BYTES)
    obs = parse_surfrad_dat(raw, station_code="bon")
    assert len(obs) == 7
    assert all(o.variable == "dswrf_w_m2" and o.units == "W/m^2" for o in obs)
    assert all(o.quantity_class == "flux_extensive" for o in obs)

    # First 3 valid, 4th QC flag=1, 5th sentinel -9999.9, 6th range fail 1800, 7th valid.
    assert [o.qc_passed for o in obs] == [True, True, True, False, False, False, True]
    assert obs[3].qc_flag == "1" and obs[3].value is None
    assert obs[4].qc_flag == "MISSING" and obs[4].value is None
    assert obs[5].qc_flag == "RANGE_FAIL" and obs[5].value is None

    # Aggregate with min_valid_samples=3 under trailing_end convention:
    # 17:00..17:59 -> 18:00Z (3 valid: 700, 720, 740 -> mean 720.0)
    # 18:00..18:59 -> 19:00Z (1 valid -> INSUFFICIENT_SAMPLES)
    hourly = aggregate_surfrad_hourly(obs, min_valid_samples=3, hour_convention="trailing_end")
    assert len(hourly) == 2
    assert hourly[0].timestamp_utc == datetime(2025, 5, 15, 18, 0, tzinfo=UTC)
    assert hourly[0].qc_passed is True
    assert hourly[0].value == pytest.approx(720.0)

    assert hourly[1].timestamp_utc == datetime(2025, 5, 15, 19, 0, tzinfo=UTC)
    assert hourly[1].qc_passed is False
    assert hourly[1].qc_flag == "INSUFFICIENT_SAMPLES"
    assert hourly[1].value is None


def test_surfrad_parse_rejects_jday_mismatch_and_naive_observation_init():
    bad_jday = (
        b"Bondville\n"
        b"40.05192 -88.37309 230 1\n"
        b"2025 999 5 15 17 0 17.000 22.1 700.0 0\n"
    )
    with pytest.raises(FederalInSituDecodeError, match="jday=999"):
        parse_surfrad_dat(bad_jday, station_code="bon")

    with pytest.raises(FederalInSituDecodeError, match="naive timestamp"):
        InSituObservation(
            network="noaa_surfrad",
            station_id="bon",
            timestamp_utc=datetime(2025, 5, 15, 18, 0),
            lat_deg=40.05,
            lon_deg=-88.37,
            variable="dswrf_w_m2",
            value=700.0,
            units="W/m^2",
            quantity_class="flux_extensive",
            qc_flag="0",
            qc_passed=True,
        )
