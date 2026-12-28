"""Offline tests for the IEM ASOS wet-hour discovery client."""

from __future__ import annotations

import email.message
import time
import urllib.error
import urllib.request
from datetime import UTC, date, datetime

import pytest

from terraroute.data.products import asos
from terraroute.data.products.asos import (
    ASOSDecodeError,
    ASOSFetchError,
    build_asos_url,
    discover_wet_hours,
    fetch_asos_hourly_precip,
    mrms_hour_for_observation,
    parse_asos_precip,
)

# A real response shape (station renamed OKC per IEM convention, dropping the
# leading K), including one declared-missing (M) and one trace (T) reading --
# both of which real archive months contain and neither of which the pilot's
# hand-verification happened to exercise.
REAL_SHAPED_CSV = (
    b"station,valid,p01i\n"
    b"OKC,2025-09-19 06:52,0.00\n"
    b"OKC,2025-09-19 07:52,M\n"
    b"OKC,2025-09-19 08:52,0.24\n"
    b"OKC,2025-09-19 09:52,0.01\n"
    b"OKC,2025-09-19 10:52,T\n"
    b"OKC,2025-09-19 11:52,0.00\n"
)


def test_build_asos_url_uses_exact_archive_pattern():
    url = build_asos_url("KOKC", date(2025, 9, 19), date(2025, 9, 19))

    assert url == (
        "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
        "?station=KOKC&data=p01i"
        "&year1=2025&month1=9&day1=19"
        "&year2=2025&month2=9&day2=19"
        "&tz=Etc/UTC&format=onlycomma&latlon=no&missing=M&trace=T&direct=no&report_type=3"
    )


def test_build_asos_url_rejects_an_inverted_range():
    with pytest.raises(ValueError, match="end must not be before start"):
        build_asos_url("KOKC", date(2025, 9, 19), date(2025, 9, 18))


def test_build_asos_url_rejects_an_empty_station():
    with pytest.raises(ValueError, match="station must be non-empty"):
        build_asos_url("", date(2025, 9, 19), date(2025, 9, 19))


def test_fetch_asos_hourly_precip_uses_the_injected_opener():
    calls: list[str] = []

    def opener(url: str) -> bytes:
        calls.append(url)
        return REAL_SHAPED_CSV

    payload = fetch_asos_hourly_precip("KOKC", date(2025, 9, 19), date(2025, 9, 19), opener=opener)

    assert payload == REAL_SHAPED_CSV
    assert len(calls) == 1
    assert "station=KOKC" in calls[0]


def test_fetch_asos_hourly_precip_wraps_a_transport_failure():
    def failing_opener(_url: str) -> bytes:
        raise ConnectionError("offline")

    with pytest.raises(ASOSFetchError, match="failed"):
        fetch_asos_hourly_precip(
            "KOKC", date(2025, 9, 19), date(2025, 9, 19), opener=failing_opener
        )


def test_fetch_asos_hourly_precip_rejects_an_empty_payload():
    with pytest.raises(ASOSFetchError, match="empty payload"):
        fetch_asos_hourly_precip(
            "KOKC", date(2025, 9, 19), date(2025, 9, 19), opener=lambda _url: b""
        )


def test_parse_asos_precip_decodes_missing_trace_and_numeric_readings():
    observations = parse_asos_precip(REAL_SHAPED_CSV)

    assert observations == [
        (datetime(2025, 9, 19, 6, 52, tzinfo=UTC), 0.00),
        (datetime(2025, 9, 19, 7, 52, tzinfo=UTC), None),
        (datetime(2025, 9, 19, 8, 52, tzinfo=UTC), 0.24),
        (datetime(2025, 9, 19, 9, 52, tzinfo=UTC), 0.01),
        (datetime(2025, 9, 19, 10, 52, tzinfo=UTC), 0.0),
        (datetime(2025, 9, 19, 11, 52, tzinfo=UTC), 0.00),
    ]


def test_parse_asos_precip_rejects_a_wrong_header():
    with pytest.raises(ASOSDecodeError, match="not the expected"):
        parse_asos_precip(b"station,valid,tmpf\nOKC,2025-09-19 08:52,72.00\n")


def test_parse_asos_precip_rejects_an_unparseable_amount():
    with pytest.raises(ASOSDecodeError, match="p01i"):
        parse_asos_precip(b"station,valid,p01i\nOKC,2025-09-19 08:52,not-a-number\n")


def test_parse_asos_precip_rejects_an_unparseable_timestamp():
    with pytest.raises(ASOSDecodeError, match="valid"):
        parse_asos_precip(b"station,valid,p01i\nOKC,not-a-timestamp,0.24\n")


def test_discover_wet_hours_excludes_missing_trace_and_below_threshold():
    hours = discover_wet_hours(
        "KOKC",
        date(2025, 9, 19),
        date(2025, 9, 19),
        opener=lambda _url: REAL_SHAPED_CSV,
    )

    # 0.24" and 0.01" both clear the default 0.01" threshold; the missing
    # (M) and trace (T) hours, and the two 0.00" hours, do not.
    assert hours == [
        datetime(2025, 9, 19, 8, 52, tzinfo=UTC),
        datetime(2025, 9, 19, 9, 52, tzinfo=UTC),
    ]


def test_discover_wet_hours_respects_a_stricter_threshold():
    hours = discover_wet_hours(
        "KOKC",
        date(2025, 9, 19),
        date(2025, 9, 19),
        min_precip_in=0.1,
        opener=lambda _url: REAL_SHAPED_CSV,
    )

    assert hours == [datetime(2025, 9, 19, 8, 52, tzinfo=UTC)]


@pytest.mark.parametrize("min_precip_in", [-0.01, 0.0, 0.005, 0.0099])
def test_discover_wet_hours_rejects_a_threshold_below_the_trace_precision_floor(
    min_precip_in,
):
    # T (trace) always decodes to exactly 0.0 (parse_asos_precip), so a
    # threshold below the archive's 0.01" precision floor could never
    # actually distinguish a real trace hour from a dry one -- rejected
    # rather than silently under-delivering on what it claims to find.
    with pytest.raises(ValueError, match="0.01"):
        discover_wet_hours(
            "KOKC",
            date(2025, 9, 19),
            date(2025, 9, 19),
            min_precip_in=min_precip_in,
            opener=lambda _url: REAL_SHAPED_CSV,
        )


def test_discover_wet_hours_raises_rather_than_returning_empty_for_an_unknown_station():
    # Confirmed live against the real archive (2026-08-28): an unknown
    # station ID returns HTTP 200 with a header-only, zero-row CSV body --
    # indistinguishable from "no rain" unless this is checked explicitly.
    header_only = b"station,valid,p01i\n"

    with pytest.raises(ASOSFetchError, match="no observations"):
        discover_wet_hours(
            "ZZZZ",
            date(2025, 9, 19),
            date(2025, 9, 19),
            opener=lambda _url: header_only,
        )


def test_mrms_hour_for_observation_rounds_a_routine_ob_up_to_the_next_hour():
    # The real, live-confirmed case this exists for: the pilot's own
    # southern-plains ASOS cross-check observation, 2025-09-19 08:52Z,
    # overlaps MRMS's 09:00Z accumulation hour by 52 minutes and its
    # 08:00Z hour by only 8 -- it maps to 09:00Z, not 08:00Z.
    assert mrms_hour_for_observation(datetime(2025, 9, 19, 8, 52, tzinfo=UTC)) == datetime(
        2025, 9, 19, 9, 0, tzinfo=UTC
    )


def test_mrms_hour_for_observation_leaves_an_on_the_hour_reading_alone():
    assert mrms_hour_for_observation(datetime(2025, 9, 19, 8, 0, tzinfo=UTC)) == datetime(
        2025, 9, 19, 8, 0, tzinfo=UTC
    )


def test_mrms_hour_for_observation_rounds_down_before_the_half_hour():
    assert mrms_hour_for_observation(datetime(2025, 9, 19, 8, 29, tzinfo=UTC)) == datetime(
        2025, 9, 19, 8, 0, tzinfo=UTC
    )


def test_mrms_hour_for_observation_rounds_up_at_and_past_the_half_hour():
    assert mrms_hour_for_observation(datetime(2025, 9, 19, 8, 30, tzinfo=UTC)) == datetime(
        2025, 9, 19, 9, 0, tzinfo=UTC
    )
    assert mrms_hour_for_observation(datetime(2025, 9, 19, 8, 31, tzinfo=UTC)) == datetime(
        2025, 9, 19, 9, 0, tzinfo=UTC
    )


def test_mrms_hour_for_observation_carries_across_a_day_boundary():
    assert mrms_hour_for_observation(datetime(2025, 9, 19, 23, 52, tzinfo=UTC)) == datetime(
        2025, 9, 20, 0, 0, tzinfo=UTC
    )


# The IEM answers a burst of requests with HTTP 429, which the station check
# and the MRMS discovery both produce. The production seam waits and retries.


def _throttled(url: str, retry_after: str | None = None) -> urllib.error.HTTPError:
    headers = email.message.Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return urllib.error.HTTPError(url, 429, "Too Many Requests", headers, None)


class _Reply:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def __enter__(self) -> _Reply:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def read(self) -> bytes:
        return self.payload


def _scripted_urlopen(replies: list[object], calls: list[str]):
    def fake_urlopen(url: str, timeout: float):
        calls.append(url)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    return fake_urlopen


def test_stdlib_open_retries_a_throttled_reply_after_a_pause(monkeypatch):
    url = build_asos_url("KLAX", date(2025, 6, 1), date(2025, 6, 1))
    calls: list[str] = []
    naps: list[float] = []
    replies = [_throttled(url), _throttled(url, retry_after="3"), _Reply(REAL_SHAPED_CSV)]
    monkeypatch.setattr(urllib.request, "urlopen", _scripted_urlopen(replies, calls))
    monkeypatch.setattr(time, "sleep", naps.append)

    assert asos._stdlib_open(url) == REAL_SHAPED_CSV
    assert calls == [url, url, url]
    assert naps == [asos.RETRY_WAITS_S[0], 3.0], "backoff first, then the server's Retry-After"


def test_stdlib_open_raises_a_client_error_at_once(monkeypatch):
    url = build_asos_url("KLAX", date(2025, 6, 1), date(2025, 6, 1))
    calls: list[str] = []
    naps: list[float] = []
    not_found = urllib.error.HTTPError(url, 404, "Not Found", email.message.Message(), None)
    monkeypatch.setattr(urllib.request, "urlopen", _scripted_urlopen([not_found], calls))
    monkeypatch.setattr(time, "sleep", naps.append)

    with pytest.raises(urllib.error.HTTPError):
        asos._stdlib_open(url)
    assert calls == [url] and naps == []


def test_stdlib_open_gives_up_after_the_last_wait(monkeypatch):
    url = build_asos_url("KLAX", date(2025, 6, 1), date(2025, 6, 1))
    calls: list[str] = []
    naps: list[float] = []
    replies = [_throttled(url) for _ in range(len(asos.RETRY_WAITS_S) + 1)]
    monkeypatch.setattr(urllib.request, "urlopen", _scripted_urlopen(replies, calls))
    monkeypatch.setattr(time, "sleep", naps.append)

    with pytest.raises(urllib.error.HTTPError):
        asos._stdlib_open(url)
    assert len(calls) == len(asos.RETRY_WAITS_S) + 1
    assert naps == list(asos.RETRY_WAITS_S)


def test_asos_declares_public_domain_federal_provenance():
    from terraroute.data.products.insitu_federal import (
        LICENSE_CLASS_PUBLIC_DOMAIN,
        require_public_domain_network,
    )

    assert asos.NETWORK_ID == "noaa_iem_asos"
    assert asos.LICENSE_CLASS == LICENSE_CLASS_PUBLIC_DOMAIN
    assert asos.ZENODO_REDISTRIBUTABLE is True
    record = require_public_domain_network(asos.NETWORK_ID)
    assert record.license_class == asos.LICENSE_CLASS
    assert record.zenodo_redistributable is True
