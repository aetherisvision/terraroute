#!/usr/bin/env python3
"""Stage E4b post-validation preregistration assembler and one-shot freezer for AMS AIES.

Builds, cross-checks, and freezes ``wave1_aies_preregistration.json`` and its
``sha256sum -c`` sidecar strictly from:

1. The cryptographically verified Stage E0 holdout manifest
   (``data/holdout/holdout-wave1.json``).
2. Stage E1 development estate ``manifest.json`` SHA-256 digests and family split
   metadata (``event_index.json``), without opening any held-out ``test`` rows.
3. Stage E2-E4a ``e2_validation_report.json`` records containing pinned GBDT
   quantile-ensemble SHA-256s, H4 applicability-envelope SHA-256s, and
   train-anchored scale-normalized ``NRMSE`` tolerance grids.

Enforces Study 1 immutability (never touching ``data/holdout/holdout-manifest*.json``,
``data/preregistration/preregistration.json*``, or ``data/confirmatory/``) and
structured bounded JSON logging with optional log-file rotation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, date, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from terraroute.data.family_split import read_split_assignments
from terraroute.study.confirmatory_wave1 import guard_study1_immutability
from terraroute.study.features.frame import SPLIT_FRACTIONS, SPLIT_SALT, assign_split
from terraroute.study.holdout_wave1 import Wave1HoldoutManifest, load_frozen_wave1
from terraroute.study.preregistration import (
    WAVE1_FILE_NAME,
    WAVE1_HASH_NAME,
    WAVE1_MIN_CALIBRATION_FAMILIES,
    WAVE1_SCHEMA,
    WAVE1_SYNTHETIC_EXTENDED_ESTATES,
    PreregistrationError,
    Wave1Preregistration,
    build_wave1_preregistration,
    cross_check_wave1,
    freeze_wave1,
    load_frozen_wave1_preregistration,
)

DEFAULT_HOLDOUT_DIR = Path("data/holdout")
DEFAULT_OUT_DIR = Path("data/preregistration")
DEFAULT_ESTATES_GCS_PREFIX = "gs://av-terraroute-wave1-data/estates/wave1"
DEFAULT_MODELS_GCS_PREFIX = "gs://av-terraroute-wave1-data/models/wave1"
DEFAULT_REGIMES: tuple[str, ...] = (
    "tier-a-v2",
    "mrms",
    "stage4",
    "hrrr",
    "mur-sst",
    "satellite-swath",
)
DEFAULT_SIGNED_BY = ("Marston S. Ward, Ph.D., CCM",)
DEFAULT_LOG_MAX_BYTES = 5 * 1024 * 1024
DEFAULT_LOG_BACKUP_COUNT = 3
MAX_LOG_FIELD_CHARS = 512

_METADATA_TOKEN_URL = (
    "http://metadata.google.internal/computeMetadata/v1/instance/"
    "service-accounts/default/token"
)
_SENSITIVE_FIELD_TOKENS = (
    "token",
    "secret",
    "password",
    "authorization",
    "credential",
    "private_key",
    "api_key",
)
_LEAKAGE_ROW_KEYS = ("test_rows", "held_out_rows", "test_families", "held_out_families")


class _JsonLogFormatter(logging.Formatter):
    """Render structured log records as single-line bounded JSON."""

    def __init__(self, *, default_correlation_id: str | None = None) -> None:
        super().__init__()
        self._default_correlation_id = default_correlation_id

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "severity": record.levelname,
            "logger": record.name,
            "event": getattr(record, "event_name", record.getMessage()),
        }
        corr_id = getattr(record, "correlation_id", None) or self._default_correlation_id
        if corr_id:
            payload["correlation_id"] = corr_id
        extra_fields = getattr(record, "structured_fields", None)
        if isinstance(extra_fields, Mapping):
            payload.update(extra_fields)
        return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def _is_sensitive_key(key: str) -> bool:
    """Return True if ``key`` matches a secret/credential token pattern."""
    lowered = key.strip().lower()
    return any(tok in lowered for tok in _SENSITIVE_FIELD_TOKENS)


def _bound_field_value(value: Any) -> Any:
    """Bound string or collection values for safe structured JSON logging."""
    if isinstance(value, str):
        return value[:MAX_LOG_FIELD_CHARS]
    if isinstance(value, Path):
        return value.name[:MAX_LOG_FIELD_CHARS]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return [_bound_field_value(item) for item in list(value)[:32]]
    if isinstance(value, Mapping):
        return {
            str(k): _bound_field_value(v)
            for k, v in list(value.items())[:32]
            if not _is_sensitive_key(str(k))
        }
    return str(value)[:MAX_LOG_FIELD_CHARS]


class _DynamicStderrHandler(logging.StreamHandler):  # type: ignore[type-arg]
    """StreamHandler resolving ``sys.stderr`` dynamically per emit (pytest capsys safe)."""

    @property
    def stream(self) -> Any:
        return sys.stderr

    @stream.setter
    def stream(self, value: Any) -> None:
        pass


def configure_structured_logging(
    *,
    logger_name: str = "terraroute.e4b",
    log_file: Path | None = None,
    correlation_id: str | None = None,
    max_bytes: int = DEFAULT_LOG_MAX_BYTES,
    backup_count: int = DEFAULT_LOG_BACKUP_COUNT,
) -> logging.Logger:
    """Configure a structured JSON logger with stderr output and optional file rotation.

    Parameters
    ----------
    logger_name:
        Logger namespace identifier.
    log_file:
        Optional path for bounded ``RotatingFileHandler`` JSON output.
    correlation_id:
        Optional trace/correlation identifier attached to log records.
    max_bytes:
        Maximum log file size in bytes before rotation (default 5 MiB).
    backup_count:
        Number of rotated log files retained (default 3).
    """
    log = logging.getLogger(logger_name)
    log.setLevel(logging.INFO)
    log.propagate = False
    for existing in list(log.handlers):
        log.removeHandler(existing)
        if isinstance(existing, logging.FileHandler):
            existing.close()

    formatter = _JsonLogFormatter(default_correlation_id=correlation_id)
    stream_handler = _DynamicStderrHandler()
    stream_handler.setFormatter(formatter)
    log.addHandler(stream_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        rotating = RotatingFileHandler(
            log_file,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        rotating.setFormatter(formatter)
        log.addHandler(rotating)

    return log


def log_event(
    log: logging.Logger,
    event: str,
    *,
    level: int = logging.INFO,
    correlation_id: str | None = None,
    **fields: Any,
) -> None:
    """Emit a structured JSON log event while stripping sensitive keys and bounding values."""
    safe_fields = {
        key: _bound_field_value(val)
        for key, val in fields.items()
        if not _is_sensitive_key(key)
    }
    log.log(
        level,
        event,
        extra={
            "event_name": event,
            "correlation_id": correlation_id,
            "structured_fields": safe_fields,
        },
    )


def fetch_gcs_access_token(
    *,
    opener: Callable[..., Any] | None = None,
    timeout: float = 10.0,
) -> str:
    """Fetch a fresh OAuth2 access token from GCE metadata (with gcloud CLI fallback).

    Never logs or echoes the returned credential.
    """
    open_fn = opener or urllib.request.urlopen
    req = urllib.request.Request(
        _METADATA_TOKEN_URL,
        headers={"Metadata-Flavor": "Google"},
    )
    try:
        with open_fn(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        token = payload.get("access_token")
        if isinstance(token, str) and token:
            return token
        raise RuntimeError("GCE metadata server returned empty access_token")
    except Exception as meta_err:
        if opener is not None:
            raise RuntimeError(f"Failed to fetch GCE metadata access token: {meta_err}") from None
        proc = subprocess.run(
            ["gcloud", "auth", "print-access-token"],
            capture_output=True,
            text=True,
            check=False,
        )
        token = proc.stdout.strip()
        if proc.returncode == 0 and token:
            return token
        raise RuntimeError(
            "Unable to obtain GCS OAuth2 token from GCE metadata or gcloud auth"
        ) from None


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


def fetch_gcs_bytes(
    bucket: str,
    object_name: str,
    *,
    access_token: str,
    opener: Callable[..., Any] | None = None,
    timeout: float = 30.0,
) -> bytes:
    """Download raw object bytes from ``gs://bucket/object_name`` via GCS JSON API."""
    open_fn = opener or urllib.request.urlopen
    encoded = urllib.parse.quote(object_name.lstrip("/"), safe="")
    url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{encoded}?alt=media"
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {access_token}"},
    )
    with open_fn(req, timeout=timeout) as resp:
        return bytes(resp.read())


def estate_to_regime_slug(estate: str) -> str:
    """Convert canonical underscore estate identifier (``tier_a_v2``) to directory slug."""
    return estate.replace("_", "-")


def resolve_local_regime_dir(root: Path, estate: str) -> Path:
    """Locate ``<root>/<slug>`` or ``<root>/<estate>`` on local disk."""
    slug_dir = root / estate_to_regime_slug(estate)
    if slug_dir.is_dir():
        return slug_dir
    under_dir = root / estate
    if under_dir.is_dir():
        return under_dir
    raise PreregistrationError(
        f"Missing local directory for estate {estate!r} under {root.name}"
    )


def assert_zero_held_out_leakage(payload: Mapping[str, Any], *, context: str) -> None:
    """Fail closed if a Stage E1/E2-E4a artifact references held-out ``test`` rows."""
    if payload.get("confirmatory") is not None:
        raise PreregistrationError(
            f"{context}: confirmatory held-out stamp detected during Stage E4b freeze"
        )
    for key in _LEAKAGE_ROW_KEYS:
        val = payload.get(key)
        if isinstance(val, (int, float)) and val > 0:
            raise PreregistrationError(
                f"{context}: forbidden held-out/test field {key}={val!r} present in E4b input"
            )
    splits = payload.get("splits")
    if isinstance(splits, Sequence) and not isinstance(splits, str) and "test" in splits:
        raise PreregistrationError(
            f"{context}: forbidden 'test' split referenced in Stage E4b input"
        )


def count_calibration_families_from_event_index(event_index: Mapping[str, Any]) -> int:
    """Count distinct families assigned to ``calibration`` via deterministic ``assign_split``.

    Inspects metadata keys only (zero outcome labels, zero pair files, zero held-out rows).
    """
    families: set[str] = set()
    for entry in event_index.values():
        if isinstance(entry, Mapping):
            fam = entry.get("family")
            if isinstance(fam, str) and fam:
                families.add(fam)
    return sum(1 for fam in families if assign_split(fam) == "calibration")


def _canonical_sha256(value: Any) -> str:
    """Compute SHA-256 hex digest of compact sorted-key JSON."""
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validation_predictions_pin_from_report(report: Mapping[str, Any]) -> str:
    """Extract or deterministically derive the 64-hex validation prediction pin from a report."""
    gbdt = report.get("gbdt")
    if not isinstance(gbdt, Mapping):
        raise PreregistrationError("e2_validation_report.json lacks 'gbdt' mapping")
    explicit = gbdt.get("validation_predictions_sha256")
    if isinstance(explicit, str) and len(explicit) == 64:
        return explicit
    summary_keys = (
        "val_mae",
        "val_mean_q10",
        "val_mean_q50",
        "val_mean_q90",
        "val_pinball_50",
        "val_pinball_90",
        "val_raw_coverage_90",
        "constrained_h1_eval",
    )
    pinned_metrics = {k: gbdt[k] for k in summary_keys if k in gbdt}
    if not pinned_metrics:
        raise PreregistrationError("gbdt report lacks validation prediction summary metrics")
    return _canonical_sha256(pinned_metrics)


def _hypotheses_spec() -> list[dict[str, Any]]:
    """Return canonical Wave-1 AMS AIES Holm-Bonferroni hypothesis definitions."""
    return [
        {
            "id": "H1",
            "statistic": (
                "Paired whole-family cluster-bootstrap mean scale-normalized NRMSE reduction "
                "of calibrated_terraroute below baseline comparators on complete configs."
            ),
            "comparison": "fixed, physics_rule, and geostatistical baselines",
            "pass_rule": (
                "Positive error reduction (> h1_min_effect) across comparators with "
                "Holm-Bonferroni adjusted one-sided p <= 0.05."
            ),
            "opportunity_check": None,
        },
        {
            "id": "H2",
            "statistic": (
                "Empirical family-clustered coverage of strictly one-sided split-family CQR "
                "90% upper error bounds."
            ),
            "comparison": "Preregistered lower equivalence bound (1 - alpha - coverage_margin).",
            "pass_rule": (
                "Empirical coverage > 0.85 across declared estates with Holm-Bonferroni "
                "adjusted one-sided p <= 0.05."
            ),
            "opportunity_check": None,
        },
        {
            "id": "H3",
            "statistic": (
                "Selective tolerance-violation rate under non-negative LTT/RCPS margins "
                "(lambda >= 0) across every non-vacuous tolerance level."
            ),
            "comparison": "Preregistered upper risk bound (alpha + risk_margin = 0.15).",
            "pass_rule": (
                "Violation rate < 0.15 on every non-vacuous level (execution share >= 0.05) "
                "with Holm-Bonferroni adjusted one-sided p <= 0.05."
            ),
            "opportunity_check": None,
        },
        {
            "id": "H4",
            "statistic": (
                "Intersection-union test of (i) in-envelope 90% CQR coverage and "
                "(ii) out-of-envelope minus in-envelope miscoverage selectivity."
            ),
            "comparison": "In-envelope coverage > 0.85 and OOD miscoverage excess > 0.0.",
            "pass_rule": (
                "Both intersection-union subtests favourable with Holm-Bonferroni adjusted "
                "one-sided p <= 0.05."
            ),
            "opportunity_check": (
                "Non-empty in-envelope and out-of-envelope strata with in_envelope_share >= 0.05."
            ),
        },
        {
            "id": "H6a",
            "statistic": (
                "Cross-projection / projected-CRS routing NRMSE gain over fixed baseline and "
                "calibrated 90% CQR coverage."
            ),
            "comparison": "Routing gain > 0.0 over fixed baseline and coverage > 0.85.",
            "pass_rule": (
                "Both cross-projection routing and coverage subtests pass with "
                "Holm-Bonferroni adjusted one-sided p <= 0.05."
            ),
            "opportunity_check": None,
        },
    ]


def _extract_completion_date(reports: Mapping[str, Mapping[str, Any]], fallback: date) -> date:
    """Determine latest ``finished_at_utc`` date across Stage E2-E4a reports."""
    dates: list[date] = []
    for rep in reports.values():
        raw = rep.get("finished_at_utc")
        if isinstance(raw, str) and raw:
            try:
                dates.append(datetime.fromisoformat(raw).astimezone(UTC).date())
            except ValueError:
                continue
    return max(dates) if dates else fallback


def build_e4b_preregistration_payload(
    manifest: Wave1HoldoutManifest,
    reports: Mapping[str, Mapping[str, Any]],
    *,
    estate_manifest_hashes: Mapping[str, str],
    calibration_family_counts: Mapping[str, int],
    prepared: date,
    estates_order: Sequence[str] | None = None,
    signed_by: Sequence[str] = DEFAULT_SIGNED_BY,
    bootstrap_resamples: int = 2000,
    bootstrap_seed: int = 20261228,
) -> dict[str, Any]:
    """Construct the raw Stage E4b ``Wave1Preregistration`` payload dictionary.

    Validates report completeness and zero held-out leakage before returning a
    dictionary ready for :func:`build_wave1_preregistration`.
    """
    estates_seq = tuple(estates_order) if estates_order is not None else tuple(manifest.products)
    missing_reports = [e for e in estates_seq if e not in reports]
    if missing_reports:
        raise PreregistrationError(
            f"Missing Stage E2-E4a validation report(s) for estate(s): {missing_reports}"
        )

    report_digests: dict[str, str] = {}
    estate_pins: list[dict[str, Any]] = []
    tolerances: list[dict[str, Any]] = []
    saved_gbdt_pins: list[dict[str, Any]] = []
    envelope_pins: dict[str, dict[str, Any]] = {}

    for estate in estates_seq:
        rep = reports[estate]
        slug = estate_to_regime_slug(estate)
        assert_zero_held_out_leakage(rep, context=f"e2_validation_report[{estate}]")
        report_digests[estate] = _canonical_sha256(rep)

        rep_manifest_sha = rep.get("estate_manifest_sha256")
        verified_manifest_sha = estate_manifest_hashes.get(estate) or rep_manifest_sha
        if not isinstance(verified_manifest_sha, str) or len(verified_manifest_sha) != 64:
            raise PreregistrationError(
                f"Estate {estate!r} lacks a valid 64-hex estate_manifest_sha256"
            )
        if (
            isinstance(rep_manifest_sha, str)
            and rep_manifest_sha != verified_manifest_sha
        ):
            raise PreregistrationError(
                f"Estate {estate!r} manifest sha256 mismatch between E1 manifest "
                f"({verified_manifest_sha}) and E2 report ({rep_manifest_sha})"
            )

        n_cal_fams = calibration_family_counts.get(estate)
        if n_cal_fams is None:
            raise PreregistrationError(
                f"Estate {estate!r} lacks calibration family count for Stage E4b gate"
            )
        if n_cal_fams < WAVE1_MIN_CALIBRATION_FAMILIES:
            raise PreregistrationError(
                f"Estate {estate!r} has only {n_cal_fams} calibration families; "
                f"Stage E4b requires >= {WAVE1_MIN_CALIBRATION_FAMILIES}"
            )

        val_scale_raw = rep.get("validation_scale", 1.0)
        val_scale = float(val_scale_raw) if isinstance(val_scale_raw, (int, float)) else 1.0
        val_scale_name = str(rep.get("validation_scale_name", "pre_exec_source_std"))
        estate_pins.append(
            {
                "estate": estate,
                "sha256": verified_manifest_sha,
                "validation_scale": val_scale,
                "validation_scale_name": val_scale_name,
                "n_calibration_families": int(n_cal_fams),
            }
        )

        raw_levels = rep.get("recommended_e4b_nrmse_tolerances")
        if not isinstance(raw_levels, Sequence) or isinstance(raw_levels, str) or not raw_levels:
            raise PreregistrationError(
                f"Estate {estate!r} lacks recommended_e4b_nrmse_tolerances in E2 report"
            )
        tolerances.append(
            {
                "estate": estate,
                "outcome": "nrmse",
                "scale_normalized": True,
                "normalization_basis": "pre_exec_source_std",
                "levels": [float(x) for x in raw_levels],
                "semantics": [],
            }
        )

        gbdt = rep.get("gbdt")
        if not isinstance(gbdt, Mapping):
            raise PreregistrationError(f"Estate {estate!r} report missing 'gbdt' block")
        gbdt_artifact = str(gbdt.get("artifact", "gbdt_quantile_ensemble.pkl"))
        gbdt_sha = gbdt.get("sha256")
        if not isinstance(gbdt_sha, str) or len(gbdt_sha) != 64:
            raise PreregistrationError(f"Estate {estate!r} gbdt lacks valid 64-hex sha256")
        val_pred_sha = validation_predictions_pin_from_report(rep)
        saved_gbdt_pins.append(
            {
                "estate": estate,
                "seed": 0,
                "file": f"{slug}/{gbdt_artifact}",
                "sha256": gbdt_sha,
                "validation_predictions_sha256": val_pred_sha,
            }
        )

        h4_block = rep.get("h4_envelope")
        if not isinstance(h4_block, Mapping):
            raise PreregistrationError(f"Estate {estate!r} report missing 'h4_envelope' block")
        env_artifact = str(h4_block.get("artifact", "h4_envelope.json"))
        env_sha = h4_block.get("sha256")
        if not isinstance(env_sha, str) or len(env_sha) != 64:
            raise PreregistrationError(f"Estate {estate!r} h4_envelope lacks valid 64-hex sha256")
        envelope_pins[estate] = {
            "estate": estate,
            "seed": 0,
            "file": f"{slug}/{env_artifact}",
            "sha256": env_sha,
            "validation_predictions_sha256": _canonical_sha256(
                {"estate": estate, "envelope_sha256": env_sha}
            ),
        }

    anchor_estate = estates_seq[0]
    completed_on = _extract_completion_date(reports, fallback=prepared)
    validation_summary_sha256 = _canonical_sha256(report_digests)

    return {
        "schema_version": WAVE1_SCHEMA,
        "prepared": prepared.isoformat(),
        "signed_by": list(signed_by),
        "validation_gate": {
            "stage": "E4b",
            "validation_status": "completed",
            "validation_completed_on": completed_on.isoformat(),
            "validation_summary_sha256": validation_summary_sha256,
            "calibration_started": False,
        },
        "holdout_wave1_sha256": manifest.sha256(),
        "estates": estate_pins,
        "hypotheses": _hypotheses_spec(),
        "alpha": 0.10,
        "coverage_levels": [0.90],
        "metrics": {
            "nrmse": 1e-8,
            "conservation_defect_rel": 1e-12,
        },
        "tolerances": tolerances,
        "scores": {
            "primary": "cqr",
            "secondary": "locally_weighted",
            "comparison": "constant_radius",
            "family_statement": (
                "Strictly one-sided split family-level CQR with K_g >= 30 calibration "
                "families per stratum (equal weight 1 / (K_g + 1) per family)."
            ),
            "per_estate": [
                {
                    "estate": estate,
                    "chosen": "cqr",
                    "event_unit": "config_id",
                    "family_unit": "family",
                }
                for estate in estates_seq
            ],
        },
        "decision": {
            "margin_grid": [0.0, 0.05, 0.10, 0.25, 0.50, 1.00],
            "loss": (
                "One-sided selective execute-and-violate indicator controlled via "
                "LTT/RCPS family-cluster Clopper-Pearson upper confidence bounds."
            ),
            "cost_order": ["nearest", "bilinear", "bicubic", "conservative"],
        },
        "ladder": {
            "baselines": {estate: "fixed_bilinear" for estate in estates_seq},
            "rungs": [
                {
                    "name": "calibrated_terraroute",
                    "module": "terraroute.study.baselines.gradient_boosting",
                    "settings": {"ensemble_seeds": "0,1,2", "max_iter": 200},
                    "seeds": [0],
                    "estates": list(estates_seq),
                    "saved": saved_gbdt_pins,
                    "seed_aggregate": "single",
                }
            ],
            "upper_quantile": {
                "name": "cqr_upper_quantile",
                "module": "terraroute.study.calibration.upper_quantile",
                "settings": {"max_iter": 120},
                "seeds": [0],
                "estates": list(estates_seq),
                "saved": [],
                "seed_aggregate": "single",
            },
        },
        "split": {
            "salt": SPLIT_SALT,
            "fractions": dict(SPLIT_FRACTIONS),
        },
        "analysis": {
            "order": "holm",
            "bootstrap_unit": "family",
            "bootstrap_resamples": bootstrap_resamples,
            "bootstrap_seed": bootstrap_seed,
        },
        "envelope": {
            "in_analysis": True,
            "method": "ledoit_wolf_mahalanobis_plus_ensemble_spread",
            "deterministic_vetoes": [
                "crs_datum_mismatch",
                "unrotated_grid_relative_vector",
                "forbidden_quantity_operator",
                "unseen_src_crs",
                "unseen_dst_crs",
            ],
            "model_pin": envelope_pins[anchor_estate],
            "statement": (
                "Three-part pre-execution H4 applicability gate combining deterministic "
                "CRS/datum/vector/quantity vetoes, Yeo-Johnson Ledoit-Wolf shrinkage "
                "Mahalanobis OOD distance, and split-family calibrated epistemic spread."
            ),
        },
        "confirmatory_tests": {
            "familywise_alpha": 0.05,
            "sided": "one-sided",
            "holm_family": ["H1", "H2", "H3", "H4", "H6a"],
            "coverage_margin": 0.05,
            "risk_margin": 0.05,
            "selective_risk_delta": 0.05,
            "min_families": WAVE1_MIN_CALIBRATION_FAMILIES,
            "min_execution_share": 0.05,
            "h1_min_effect": 0.0,
            "h2_unit": "family",
            "h3_levels": "every_non_vacuous",
            "h1_rungs": {estate: "calibrated_terraroute" for estate in estates_seq},
        },
    }


def _resolve_target_estates(
    manifest: Wave1HoldoutManifest,
    *,
    regimes: Sequence[str] | None,
    local_estates_dir: Path | None,
    local_models_dir: Path | None,
) -> tuple[str, ...]:
    """Resolve the ordered list of canonical underscore estate names to freeze."""
    if regimes is not None:
        return tuple(dict.fromkeys(r.strip().replace("-", "_") for r in regimes if r.strip()))
    resolved = list(manifest.products)
    if local_estates_dir is not None and local_models_dir is not None:
        for ext in WAVE1_SYNTHETIC_EXTENDED_ESTATES:
            if ext in resolved:
                continue
            slug = estate_to_regime_slug(ext)
            has_est = (local_estates_dir / slug).is_dir() or (local_estates_dir / ext).is_dir()
            has_mod = (local_models_dir / slug).is_dir() or (local_models_dir / ext).is_dir()
            if has_est and has_mod:
                resolved.append(ext)
    return tuple(resolved)


def _collect_inputs(
    manifest: Wave1HoldoutManifest,
    *,
    estates: Sequence[str] | None = None,
    local_estates_dir: Path | None,
    local_models_dir: Path | None,
    estates_gcs_prefix: str,
    models_gcs_prefix: str,
    opener: Callable[..., Any] | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, str], dict[str, int]]:
    """Collect Stage E2-E4a reports, Stage E1 manifest hashes, and calibration family counts.

    Never opens label tables, pair shards, or held-out ``test`` rows.
    """
    access_token: str | None = None
    if local_models_dir is None or local_estates_dir is None:
        access_token = fetch_gcs_access_token(opener=opener)

    reports: dict[str, dict[str, Any]] = {}
    manifest_hashes: dict[str, str] = {}
    cal_family_counts: dict[str, int] = {}

    mod_bucket, mod_prefix = (
        parse_gcs_uri(models_gcs_prefix) if local_models_dir is None else ("", "")
    )
    est_bucket, est_prefix = (
        parse_gcs_uri(estates_gcs_prefix) if local_estates_dir is None else ("", "")
    )

    target_estates = tuple(estates) if estates is not None else tuple(manifest.products)
    for estate in target_estates:
        slug = estate_to_regime_slug(estate)

        # 1. Load Stage E2-E4a validation report (plus verify local H4 envelope sha256 if local).
        if local_models_dir is not None:
            mod_dir = resolve_local_regime_dir(local_models_dir, estate)
            rep_path = mod_dir / "e2_validation_report.json"
            if not rep_path.is_file():
                raise PreregistrationError(f"Missing validation report: {rep_path.name}")
            report = json.loads(rep_path.read_text(encoding="utf-8"))
            h4_meta = report.get("h4_envelope", {})
            if isinstance(h4_meta, Mapping):
                env_file = mod_dir / str(h4_meta.get("artifact", "h4_envelope.json"))
                if not env_file.is_file():
                    raise PreregistrationError(
                        f"Missing H4 envelope artifact for {estate!r}: {env_file.name}"
                    )
                actual_env_sha = hashlib.sha256(env_file.read_bytes()).hexdigest()
                if actual_env_sha != h4_meta.get("sha256"):
                    raise PreregistrationError(
                        f"H4 envelope {env_file.name} for {estate!r} does not match pinned sha256"
                    )
        else:
            assert access_token is not None
            rep_obj = (
                f"{mod_prefix}/{slug}/e2_validation_report.json"
                if mod_prefix
                else f"{slug}/e2_validation_report.json"
            )
            rep_bytes = fetch_gcs_bytes(
                mod_bucket, rep_obj, access_token=access_token, opener=opener
            )
            report = json.loads(rep_bytes.decode("utf-8"))

        assert_zero_held_out_leakage(report, context=f"e2_validation_report[{estate}]")
        reports[estate] = report

        # 2. Verify Stage E1 development estate manifest SHA-256 & calibration family count.
        if local_estates_dir is not None:
            est_dir = resolve_local_regime_dir(local_estates_dir, estate)
            man_path = est_dir / "manifest.json"
            if not man_path.is_file():
                raise PreregistrationError(f"Missing estate manifest for {estate!r}")
            man_bytes = man_path.read_bytes()
            man_json = json.loads(man_bytes.decode("utf-8"))
            assert_zero_held_out_leakage(man_json, context=f"estate_manifest[{estate}]")
            manifest_hashes[estate] = hashlib.sha256(man_bytes).hexdigest()

            split_csv = est_dir / "split_assignments.csv"
            idx_path = est_dir / "event_index.json"
            if split_csv.is_file():
                frozen_splits = read_split_assignments(split_csv)
                cal_rows = frozen_splits.loc[frozen_splits["split"] == "calibration"]
                cal_family_counts[estate] = int(cal_rows["family_key"].nunique())
            elif isinstance(report.get("calibration_families"), int):
                cal_family_counts[estate] = int(report["calibration_families"])
            elif idx_path.is_file():
                idx_json = json.loads(idx_path.read_text(encoding="utf-8"))
                cal_family_counts[estate] = count_calibration_families_from_event_index(idx_json)
            elif isinstance(report.get("validation_families"), int):
                cal_family_counts[estate] = int(report["validation_families"])
        else:
            assert access_token is not None
            man_obj = (
                f"{est_prefix}/{slug}/manifest.json"
                if est_prefix
                else f"{slug}/manifest.json"
            )
            man_bytes = fetch_gcs_bytes(
                est_bucket, man_obj, access_token=access_token, opener=opener
            )
            man_json = json.loads(man_bytes.decode("utf-8"))
            assert_zero_held_out_leakage(man_json, context=f"estate_manifest[{estate}]")
            manifest_hashes[estate] = hashlib.sha256(man_bytes).hexdigest()

            if isinstance(report.get("calibration_families"), int):
                cal_family_counts[estate] = int(report["calibration_families"])
            else:
                idx_obj = (
                    f"{est_prefix}/{slug}/event_index.json"
                    if est_prefix
                    else f"{slug}/event_index.json"
                )
                idx_bytes = fetch_gcs_bytes(
                    est_bucket, idx_obj, access_token=access_token, opener=opener
                )
                idx_json = json.loads(idx_bytes.decode("utf-8"))
                cal_family_counts[estate] = count_calibration_families_from_event_index(idx_json)

    return reports, manifest_hashes, cal_family_counts


def assemble_and_freeze_e4b(
    *,
    holdout_dir: Path = DEFAULT_HOLDOUT_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    local_estates_dir: Path | None = None,
    local_models_dir: Path | None = None,
    estates_gcs_prefix: str = DEFAULT_ESTATES_GCS_PREFIX,
    models_gcs_prefix: str = DEFAULT_MODELS_GCS_PREFIX,
    regimes: Sequence[str] | None = None,
    prepared: date | None = None,
    signed_by: Sequence[str] = DEFAULT_SIGNED_BY,
    bootstrap_resamples: int = 2000,
    bootstrap_seed: int = 20261228,
    dry_run: bool = False,
    opener: Callable[..., Any] | None = None,
    logger: logging.Logger | None = None,
    correlation_id: str | None = None,
) -> Wave1Preregistration:
    """Assemble, cross-check, and (unless ``dry_run=True``) freeze Stage E4b preregistration.

    Enforces Study 1 immutability via :func:`guard_study1_immutability`, verifies
    zero held-out ``test`` row access, cross-checks all holdout/estate/model pins
    via :func:`cross_check_wave1`, freezes once via :func:`freeze_wave1`, and
    re-verifies the written file via :func:`load_frozen_wave1_preregistration`.
    """
    log = logger or logging.getLogger("terraroute.e4b")
    corr_id = correlation_id or f"e4b-{uuid.uuid4().hex[:12]}"

    target_json = Path(out_dir) / WAVE1_FILE_NAME
    guard_study1_immutability(target_json)

    manifest = load_frozen_wave1(holdout_dir)
    target_estates = _resolve_target_estates(
        manifest,
        regimes=regimes,
        local_estates_dir=local_estates_dir,
        local_models_dir=local_models_dir,
    )
    log_event(
        log,
        "e0_holdout_verified",
        correlation_id=corr_id,
        holdout_sha256=manifest.sha256(),
        products=list(target_estates),
    )

    reports, manifest_hashes, cal_counts = _collect_inputs(
        manifest,
        estates=target_estates,
        local_estates_dir=local_estates_dir,
        local_models_dir=local_models_dir,
        estates_gcs_prefix=estates_gcs_prefix,
        models_gcs_prefix=models_gcs_prefix,
        opener=opener,
    )

    effective_prepared = prepared or datetime.now(UTC).date()
    payload = build_e4b_preregistration_payload(
        manifest,
        reports,
        estate_manifest_hashes=manifest_hashes,
        calibration_family_counts=cal_counts,
        prepared=effective_prepared,
        estates_order=target_estates,
        signed_by=signed_by,
        bootstrap_resamples=bootstrap_resamples,
        bootstrap_seed=bootstrap_seed,
    )
    document = build_wave1_preregistration(payload)

    cross_check_wave1(
        document,
        holdout_dir=holdout_dir,
        estates_hashes=manifest_hashes,
        models_dir=local_models_dir,
    )
    log_event(
        log,
        "e4b_cross_check_passed",
        correlation_id=corr_id,
        preregistration_sha256=document.sha256(),
        dry_run=dry_run,
    )

    if dry_run:
        return document

    written_path = freeze_wave1(
        document,
        out_dir,
        holdout_dir=holdout_dir,
        estates_hashes=manifest_hashes,
        models_dir=local_models_dir,
    )
    reloaded = load_frozen_wave1_preregistration(out_dir)
    if reloaded != document:
        raise PreregistrationError(
            "Reloaded Wave-1 E4b preregistration did not match frozen document"
        )

    log_event(
        log,
        "e4b_preregistration_frozen",
        correlation_id=corr_id,
        file_name=written_path.name,
        hash_file_name=WAVE1_HASH_NAME,
        preregistration_sha256=reloaded.sha256(),
    )
    return reloaded


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for Stage E4b preregistration freezing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--holdout-dir",
        type=Path,
        default=DEFAULT_HOLDOUT_DIR,
        help="Directory holding frozen Stage E0 holdout-wave1.json and .sha256.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Destination directory for wave1_aies_preregistration.json and .sha256.",
    )
    parser.add_argument(
        "--estates-gcs-prefix",
        default=DEFAULT_ESTATES_GCS_PREFIX,
        help="GCS prefix holding Stage E1 sharded estates (<prefix>/<regime>/).",
    )
    parser.add_argument(
        "--models-gcs-prefix",
        default=DEFAULT_MODELS_GCS_PREFIX,
        help="GCS prefix holding Stage E2-E4a models and e2_validation_report.json.",
    )
    parser.add_argument(
        "--local-estates-dir",
        type=Path,
        default=None,
        help="Read Stage E1 estate manifests/indices from local disk instead of GCS.",
    )
    parser.add_argument(
        "--local-models-dir",
        type=Path,
        default=None,
        help="Read Stage E2-E4a reports and model artifacts from local disk instead of GCS.",
    )
    parser.add_argument(
        "--regimes",
        nargs="+",
        default=None,
        help=(
            "Explicit Wave-1 regimes to freeze (default: E0 products plus satellite-swath "
            "when staged locally; pass DEFAULT_REGIMES including satellite-swath for GCS)."
        ),
    )
    parser.add_argument(
        "--prepared",
        type=date.fromisoformat,
        default=None,
        help="ISO date YYYY-MM-DD stamped on the frozen preregistration (default: UTC today).",
    )
    parser.add_argument(
        "--signed-by",
        nargs="+",
        default=list(DEFAULT_SIGNED_BY),
        help="Signer name(s) recorded in signed_by.",
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261228)
    parser.add_argument(
        "--log-file",
        type=Path,
        default=None,
        help="Optional bounded RotatingFileHandler JSONL log path.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print canonical SHA-256 summary without writing frozen files.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Stage E4b post-validation preregistration freeze."""
    args = build_parser().parse_args(argv)
    corr_id = f"e4b-{uuid.uuid4().hex[:12]}"
    log = configure_structured_logging(
        logger_name="terraroute.e4b",
        log_file=args.log_file,
        correlation_id=corr_id,
    )
    doc = assemble_and_freeze_e4b(
        holdout_dir=args.holdout_dir,
        out_dir=args.out_dir,
        local_estates_dir=args.local_estates_dir,
        local_models_dir=args.local_models_dir,
        estates_gcs_prefix=args.estates_gcs_prefix,
        models_gcs_prefix=args.models_gcs_prefix,
        regimes=args.regimes,
        prepared=args.prepared,
        signed_by=tuple(args.signed_by),
        bootstrap_resamples=args.bootstrap_resamples,
        bootstrap_seed=args.bootstrap_seed,
        dry_run=args.dry_run,
        logger=log,
        correlation_id=corr_id,
    )
    summary = {
        "schema_version": doc.schema_version,
        "stage": doc.validation_gate.stage,
        "dry_run": bool(args.dry_run),
        "holdout_wave1_sha256": doc.holdout_wave1_sha256,
        "validation_summary_sha256": doc.validation_gate.validation_summary_sha256,
        "preregistration_sha256": doc.sha256(),
        "estates": [pin.estate for pin in doc.estates],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
