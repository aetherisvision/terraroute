"""Unit and behavioral tests for :mod:`terraroute.logging_utils`."""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path

import pytest

from terraroute.logging_utils import JsonLogFormatter, configure_structured_logging


def test_configure_structured_logging_emits_json_stream() -> None:
    """Given a stream logger, emitting a record produces one structured JSON object."""
    stream = io.StringIO()
    logger = configure_structured_logging(
        "terraroute.test.stream",
        level=logging.INFO,
        stream=stream,
        trace_id="trace-wave1-001",
    )

    logger.info("Stage E1 started", extra={"event": "stage_e1_start", "regime": "tier-a-v2"})

    lines = [line for line in stream.getvalue().splitlines() if line.strip()]
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["severity"] == "INFO"
    assert payload["logger"] == "terraroute.test.stream"
    assert payload["message"] == "Stage E1 started"
    assert payload["event"] == "stage_e1_start"
    assert payload["trace_id"] == "trace-wave1-001"
    assert payload["context"]["regime"] == "tier-a-v2"
    assert "timestamp" in payload


def test_configure_structured_logging_rotates_bounded_file(tmp_path: Path) -> None:
    """Given a log_file with max_bytes and backup_count, rotation bounds disk usage."""
    log_file = tmp_path / "logs" / "terraroute.jsonl"
    stream = io.StringIO()
    logger = configure_structured_logging(
        "terraroute.test.rotating",
        level=logging.INFO,
        stream=stream,
        log_file=log_file,
        max_bytes=256,
        backup_count=2,
    )

    for idx in range(25):
        logger.info("iteration %02d payload=%s", idx, "x" * 60, extra={"event": "iter"})

    for handler in logger.handlers:
        handler.flush()

    assert log_file.is_file()
    rotated = sorted(log_file.parent.glob("terraroute.jsonl.*"))
    assert 1 <= len(rotated) <= 2

    # Every written line in the active file must be valid JSON.
    active_lines = [line for line in log_file.read_text(encoding="utf-8").splitlines() if line]
    assert active_lines
    for line in active_lines:
        parsed = json.loads(line)
        assert parsed["severity"] == "INFO"
        assert parsed["event"] == "iter"


def test_configure_structured_logging_replaces_handlers_without_duplication() -> None:
    """Re-configuring the same logger name must not attach duplicate handlers."""
    stream_first = io.StringIO()
    stream_second = io.StringIO()
    configure_structured_logging("terraroute.test.reconfig", stream=stream_first)
    logger = configure_structured_logging("terraroute.test.reconfig", stream=stream_second)

    logger.warning("single line expected", extra={"event": "reconfig_check"})

    assert stream_first.getvalue() == ""
    lines = [line for line in stream_second.getvalue().splitlines() if line.strip()]
    assert len(lines) == 1
    assert json.loads(lines[0])["severity"] == "WARNING"


def test_configure_structured_logging_captures_exception_context() -> None:
    """Exceptions logged via exc_info=True are serialized under the error key."""
    stream = io.StringIO()
    logger = configure_structured_logging("terraroute.test.exc", stream=stream)

    try:
        raise RuntimeError("boom-context")
    except RuntimeError:
        logger.exception("failed operation", extra={"event": "op_failed"})

    payload = json.loads(stream.getvalue().strip())
    assert payload["severity"] == "ERROR"
    assert payload["event"] == "op_failed"
    assert "RuntimeError: boom-context" in payload["exception"]


def test_configure_structured_logging_rejects_invalid_rotation_bounds(tmp_path: Path) -> None:
    """Non-positive max_bytes or negative backup_count fail closed with ValueError."""
    log_file = tmp_path / "app.jsonl"
    with pytest.raises(ValueError, match="max_bytes"):
        configure_structured_logging("terraroute.test.bad1", log_file=log_file, max_bytes=0)
    with pytest.raises(ValueError, match="backup_count"):
        configure_structured_logging("terraroute.test.bad2", log_file=log_file, backup_count=-1)


def test_json_log_formatter_redacts_secret_like_context_keys() -> None:
    """Secret-like extra keys (token, password, secret, api_key) are redacted."""
    formatter = JsonLogFormatter(trace_id="trace-redaction")
    record = logging.LogRecord(
        name="terraroute.test.redact",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="auth step",
        args=(),
        exc_info=None,
    )
    record.event = "auth_check"
    record.access_token = "ya29.super-secret-value"
    record.api_key = "sk-live-secret"
    record.regime = "hrrr"

    payload = json.loads(formatter.format(record))
    assert payload["context"]["access_token"] == "[REDACTED]"
    assert payload["context"]["api_key"] == "[REDACTED]"
    assert payload["context"]["regime"] == "hrrr"
