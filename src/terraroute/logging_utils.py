"""Structured, bounded JSON logging utilities for TerraRoute.

Provides a lightweight stdlib-only logging formatter and configuration helper
that emits single-line JSON log records to stdout (or a caller-supplied stream)
and optionally attaches a size-bounded :class:`logging.handlers.RotatingFileHandler`.
Secret-like context keys (such as tokens, passwords, or API keys) are redacted
before serialization so credentials never leak into logs.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, TextIO

DEFAULT_MAX_BYTES = 10 * 1024 * 1024
DEFAULT_BACKUP_COUNT = 5

_STANDARD_RECORD_ATTRS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "taskName",
        "thread",
        "threadName",
    }
)

_SENSITIVE_KEY_TOKENS = ("token", "secret", "password", "passwd", "api_key", "apikey", "credential")


def _is_sensitive_key(key: str) -> bool:
    """Return True when ``key`` looks like a credential or secret field name."""
    lowered = key.lower()
    return any(tok in lowered for tok in _SENSITIVE_KEY_TOKENS)


def _safe_json_value(value: Any) -> Any:
    """Convert arbitrary extra values into JSON-serializable primitives."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, (list, tuple)):
        return [_safe_json_value(item) for item in value]
    if isinstance(value, dict):
        return {
            str(k): "[REDACTED]" if _is_sensitive_key(str(k)) else _safe_json_value(v)
            for k, v in value.items()
        }
    return str(value)


class JsonLogFormatter(logging.Formatter):
    """Format :class:`logging.LogRecord` instances as single-line JSON objects.

    Attributes:
        trace_id: Optional correlation or trace identifier attached to every record.
    """

    def __init__(self, *, trace_id: str | None = None) -> None:
        """Initialize the formatter with an optional correlation ``trace_id``."""
        super().__init__()
        self.trace_id = trace_id

    def format(self, record: logging.LogRecord) -> str:
        """Serialize ``record`` into a bounded single-line JSON string.

        Args:
            record: Standard library log record to format.

        Returns:
            JSON string containing ``timestamp`` (UTC ISO-8601), ``severity``,
            ``logger``, ``message``, optional ``event``, optional ``trace_id``,
            redacted ``context`` extras, and formatted ``exception`` text when present.
        """
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "severity": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        event = getattr(record, "event", None)
        if event is not None:
            payload["event"] = str(event)

        record_trace = getattr(record, "trace_id", None) or self.trace_id
        if record_trace is not None:
            payload["trace_id"] = str(record_trace)

        context: dict[str, Any] = {}
        for key, value in record.__dict__.items():
            if key in _STANDARD_RECORD_ATTRS or key in ("event", "trace_id"):
                continue
            if key.startswith("_"):
                continue
            context[key] = "[REDACTED]" if _is_sensitive_key(key) else _safe_json_value(value)
        if context:
            payload["context"] = context

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def configure_structured_logging(
    logger_name: str = "terraroute",
    *,
    level: int = logging.INFO,
    stream: TextIO | None = None,
    log_file: Path | str | None = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
    backup_count: int = DEFAULT_BACKUP_COUNT,
    trace_id: str | None = None,
    propagate: bool = False,
) -> logging.Logger:
    """Configure a logger with structured JSON stdout and optional rotating file output.

    Existing handlers on ``logger_name`` are closed and replaced so repeated calls
    remain idempotent without duplicate log lines.

    Args:
        logger_name: Dotted logger name to configure.
        level: Minimum logging level (for example ``logging.INFO``).
        stream: Target text stream for console output (defaults to ``sys.stdout``).
        log_file: Optional file path for a size-bounded :class:`RotatingFileHandler`.
        max_bytes: Maximum size in bytes before rotating ``log_file`` (must be ``> 0``).
        backup_count: Number of rotated backup files to retain (must be ``>= 0``).
        trace_id: Optional default correlation/trace ID included on every record.
        propagate: Whether to propagate records to ancestor loggers (default ``False``).

    Returns:
        The configured :class:`logging.Logger` instance.

    Raises:
        ValueError: If ``max_bytes <= 0`` or ``backup_count < 0``.
    """
    if max_bytes <= 0:
        raise ValueError(f"max_bytes must be positive, got {max_bytes}")
    if backup_count < 0:
        raise ValueError(f"backup_count must be non-negative, got {backup_count}")

    logger = logging.getLogger(logger_name)
    for existing in list(logger.handlers):
        logger.removeHandler(existing)
        existing.close()

    formatter = JsonLogFormatter(trace_id=trace_id)

    stream_handler = logging.StreamHandler(stream if stream is not None else sys.stdout)
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_path,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.setLevel(level)
    logger.propagate = propagate
    return logger
