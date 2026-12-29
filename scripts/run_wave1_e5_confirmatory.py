#!/usr/bin/env python3
"""Stage E5 one-shot confirmatory evaluator and immutable record runner for AMS AIES.

Executes the preregistered confirmatory evaluation in three strict fail-closed phases:

1. **Phase A (Zero Held-Out Access Preflight & Split Calibration):**
   - Enforces Study 1 immutability via :func:`guard_study1_immutability` before any I/O.
   - Verifies the frozen Stage E4b preregistration file, its ``.sha256`` sidecar, the
     caller-supplied ``--preregistration-sha256`` pin, and the Stage E0 holdout
     manifest before touching any held-out ``test`` rows.
   - Verifies every pinned Stage E1 estate manifest SHA-256 and Stage E2-E4a GBDT /
     H4 envelope SHA-256 before unpickling or scoring.
   - Calibrates split-family one-sided CQR bounds (H2), non-negative LTT/RCPS
     selective-risk margins (H3), and the 3-part applicability envelope (H4)
     strictly on disjoint ``train`` and ``calibration`` splits.
2. **Phase B (Held-Out Confirmatory Evaluation):**
   - Opens held-out ``test`` rows once, verifies strict family disjointness against
     ``train``/``validation``/``calibration``, and evaluates H1, H2, H3, H4, H6a
     with Holm-Bonferroni familywise control, the locked 5-rung ablation ladder,
     and pre-execution active wet/frontal vs. dry/flat stratification.
3. **Phase C (Write-Once Record & Fresh-Token GCS Upload):**
   - Writes canonical JSON + ``.sha256`` once via :func:`write_wave1_confirmatory_record`
     and uploads both artifacts to ``gs://av-terraroute-wave1-confirmatory/`` using a
     freshly fetched GCE metadata OAuth2 access token immediately before upload
     (never reusing a startup download token) with ``ifGenerationMatch=0``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import pickle
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from terraroute.data.family_split import read_event_index
from terraroute.study.baselines import expected_error
from terraroute.study.baselines.expected_error import UnsupportedVectorFieldError
from terraroute.study.baselines.gradient_boosting import QuantileBoostedModel
from terraroute.study.baselines.physics_rule import (
    PhysicalConstraints,
    admissible_row_mask,
    wave1_physics_rule,
)
from terraroute.study.calibration import risk_control
from terraroute.study.calibration.cqr import SplitFamilyCqr
from terraroute.study.calibration.run import calibrate_wave1_estate
from terraroute.study.calibration.upper_quantile import UpperQuantile
from terraroute.study.confirmatory_wave1 import (
    ABLATION_LADDER,
    DEFAULT_FLAT_STD_EPS,
    PRIMARY_RUNG,
    Wave1EstateInput,
    Wave1EvaluationConfig,
    evaluate_wave1_confirmatory,
    guard_study1_immutability,
    write_wave1_confirmatory_record,
)
from terraroute.study.envelope.ensemble_spread import ThreePartApplicabilityEnvelope
from terraroute.study.features.frame import (
    LADDER_CATEGORICAL_INPUTS,
    LADDER_NUMERIC_INPUTS,
    LadderFrame,
    load_ladder_frame,
)
from terraroute.study.preregistration import (
    WAVE1_FILE_NAME,
    PreregistrationError,
    Wave1Preregistration,
    cross_check_wave1,
    load_frozen_wave1_preregistration,
)

RECORD_SCHEMA = "terraroute-e5-confirmatory-record/1"
RECORD_FILE_NAME = "wave1_confirmatory_record.json"
DEFAULT_PREREGISTRATION_PATH = Path("data/preregistration") / WAVE1_FILE_NAME
DEFAULT_HOLDOUT_DIR = Path("data/holdout")
DEFAULT_ESTATES_GCS_PREFIX = "gs://av-terraroute-wave1-data/estates/wave1"
DEFAULT_MODELS_GCS_PREFIX = "gs://av-terraroute-wave1-data/models/wave1"
DEFAULT_OUTPUT_GCS_PREFIX = "gs://av-terraroute-wave1-confirmatory/wave1"
DEFAULT_REGIMES: tuple[str, ...] = (
    "tier-a-v2",
    "mrms",
    "stage4",
    "hrrr",
    "mur-sst",
    "satellite-swath",
)
DEFAULT_OUT_DIR = Path("/tmp/terraroute-e5-confirmatory")
DEFAULT_LOG_MAX_BYTES = 5 * 1024 * 1024
DEFAULT_LOG_BACKUP_COUNT = 3
MAX_LOG_FIELD_CHARS = 512

_METADATA_TOKEN_URL = (
    "http://metadata.google.internal/computeMetadata/v1/instance/"
    "service-accounts/default/token"
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SENSITIVE_FIELD_TOKENS = (
    "token",
    "secret",
    "password",
    "authorization",
    "credential",
    "private_key",
    "api_key",
)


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
    """Return True when ``key`` carries a secret, token, or credential identifier."""
    lowered = key.strip().lower()
    return any(tok in lowered for tok in _SENSITIVE_FIELD_TOKENS)


def _bound_field_value(value: Any) -> Any:
    """Bound string and collection payloads for safe structured logging."""
    if isinstance(value, str):
        return value[:MAX_LOG_FIELD_CHARS]
    if isinstance(value, Path):
        return value.name[:MAX_LOG_FIELD_CHARS]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return [_bound_field_value(v) for v in list(value)[:32]]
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
    logger_name: str = "terraroute.e5",
    log_file: Path | None = None,
    correlation_id: str | None = None,
    max_bytes: int = DEFAULT_LOG_MAX_BYTES,
    backup_count: int = DEFAULT_LOG_BACKUP_COUNT,
) -> logging.Logger:
    """Configure structured JSON logging with stderr output and optional file rotation."""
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
    """Emit a bounded JSON log event while stripping any secret/token fields."""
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


def fetch_metadata_access_token(
    *,
    opener: Callable[..., Any] | None = None,
    timeout: float = 10.0,
) -> str:
    """Fetch a fresh OAuth2 access token from the GCE/Vertex AI metadata server."""
    open_fn = opener or urllib.request.urlopen
    req = urllib.request.Request(
        _METADATA_TOKEN_URL,
        headers={"Metadata-Flavor": "Google"},
    )
    with open_fn(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    token = payload.get("access_token")
    if not isinstance(token, str) or not token:
        raise RuntimeError("GCE metadata server returned empty access_token")
    return token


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


def list_gcs_objects(
    bucket: str,
    prefix: str,
    *,
    access_token: str,
    opener: Callable[..., Any] | None = None,
    timeout: float = 30.0,
) -> list[str]:
    """List all object names under ``gs://bucket/prefix`` via GCS JSON API."""
    open_fn = opener or urllib.request.urlopen
    norm_prefix = prefix.strip("/") + "/" if prefix.strip("/") else ""
    objects: list[str] = []
    page_token: str | None = None
    while True:
        params: dict[str, str] = {"prefix": norm_prefix}
        if page_token:
            params["pageToken"] = page_token
        query = urllib.parse.urlencode(params)
        url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o?{query}"
        req = urllib.request.Request(
            url,
            headers={"Authorization": f"Bearer {access_token}"},
        )
        with open_fn(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        for item in payload.get("items", []):
            name = item.get("name")
            if isinstance(name, str) and not name.endswith("/"):
                objects.append(name)
        page_token = payload.get("nextPageToken")
        if not page_token:
            break
    return sorted(objects)


def download_gcs_prefix(
    gcs_prefix: str,
    local_dir: Path,
    *,
    access_token: str,
    include_pairs: bool = False,
    opener: Callable[..., Any] | None = None,
    timeout: float = 120.0,
) -> list[Path]:
    """Download objects under ``gcs_prefix`` to ``local_dir`` (skipping raw pair shards)."""
    open_fn = opener or urllib.request.urlopen
    bucket, prefix = parse_gcs_uri(gcs_prefix)
    objects = list_gcs_objects(bucket, prefix, access_token=access_token, opener=opener)
    if not objects:
        raise RuntimeError(f"No objects found under {gcs_prefix}")
    strip_prefix = prefix.strip("/") + "/" if prefix.strip("/") else ""
    downloaded: list[Path] = []
    for obj in objects:
        rel = obj[len(strip_prefix) :] if obj.startswith(strip_prefix) else obj
        if not include_pairs and rel.startswith("pairs/") and rel.endswith((".nc", ".zarr.zip")):
            continue
        dest = local_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        encoded = urllib.parse.quote(obj, safe="")
        url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{encoded}?alt=media"
        req = urllib.request.Request(
            url,
            headers={"Authorization": f"Bearer {access_token}"},
        )
        with open_fn(req, timeout=timeout) as resp:
            dest.write_bytes(resp.read())
        downloaded.append(dest)
    return downloaded


def upload_file_to_gcs(
    local_path: Path,
    bucket: str,
    object_name: str,
    *,
    access_token: str,
    if_generation_match: int | None = 0,
    opener: Callable[..., Any] | None = None,
    retries: int = 3,
    timeout: float = 120.0,
) -> str:
    """Upload a single file to GCS via JSON media upload API with write-once precondition."""
    open_fn = opener or urllib.request.urlopen
    data = local_path.read_bytes()
    content_type = (
        "application/json" if local_path.suffix == ".json" else "text/plain; charset=utf-8"
    )
    query_params: dict[str, str] = {"uploadType": "media", "name": object_name.lstrip("/")}
    if if_generation_match is not None:
        query_params["ifGenerationMatch"] = str(if_generation_match)
    query = urllib.parse.urlencode(query_params)
    url = f"https://storage.googleapis.com/upload/storage/v1/b/{bucket}/o?{query}"
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(
            url,
            data=data,
            method="POST",
            headers={
                "Authorization": f"Bearer {access_token}",
                "Content-Type": content_type,
                "Content-Length": str(len(data)),
            },
        )
        try:
            with open_fn(req, timeout=timeout) as resp:
                resp.read()
            return f"gs://{bucket}/{object_name.lstrip('/')}"
        except (urllib.error.URLError, OSError) as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(2.0**attempt)
    raise RuntimeError(
        f"Failed to upload {local_path.name} to gs://{bucket}/{object_name}: {last_err}"
    )


def estate_to_regime_slug(estate: str) -> str:
    """Convert canonical underscore estate name (``tier_a_v2``) to directory slug."""
    return estate.replace("_", "-")


def resolve_local_regime_dir(root: Path, estate: str) -> Path:
    """Locate ``<root>/<slug>`` or ``<root>/<estate>`` on local disk."""
    slug_dir = root / estate_to_regime_slug(estate)
    if slug_dir.is_dir():
        return slug_dir
    under_dir = root / estate
    if under_dir.is_dir():
        return under_dir
    raise FileNotFoundError(f"Missing regime directory for {estate!r} under {root.name}")


def verify_and_load_preregistration(
    preregistration_path: Path,
    expected_sha256: str,
    *,
    holdout_dir: Path,
) -> Wave1Preregistration:
    """Verify frozen E4b preregistration file, sidecar, SHA-256 flag, and E0 holdout link."""
    if not _SHA256_RE.fullmatch(expected_sha256):
        raise PreregistrationError(
            "expected --preregistration-sha256 must be a 64-character lowercase hex digest"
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


def _load_verified_gbdt_ensemble(
    model_path: Path,
    expected_sha256: str,
) -> list[QuantileBoostedModel]:
    """Verify GBDT pickle bytes against ``expected_sha256`` before deserializing."""
    if not model_path.is_file():
        raise PreregistrationError(f"Missing pinned GBDT model file: {model_path.name}")
    raw = model_path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected_sha256:
        raise PreregistrationError(
            f"Pinned GBDT model {model_path.name} sha256 {actual} != expected {expected_sha256}"
        )
    payload = pickle.loads(raw)  # noqa: S301, bytes verified against frozen SHA-256 pin first
    if not isinstance(payload, Mapping) or not isinstance(payload.get("models"), list):
        raise PreregistrationError(f"Malformed GBDT ensemble payload in {model_path.name}")
    models = payload["models"]
    if not models or not all(isinstance(m, QuantileBoostedModel) for m in models):
        raise PreregistrationError(
            f"GBDT ensemble in {model_path.name} contains invalid member types"
        )
    return models


def _predict_ensemble_quantiles(
    models: Sequence[QuantileBoostedModel],
    frame: LadderFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Predict ``(q10_mean, q50_mean, q90_mean, q50_member_matrix)`` across ensemble seeds."""
    q10_list: list[np.ndarray] = []
    q50_list: list[np.ndarray] = []
    q90_list: list[np.ndarray] = []
    for member in models:
        preds = member.predict_quantiles(frame)
        q10_list.append(preds["q10"].to_numpy(dtype=float))
        q50_list.append(preds["q50"].to_numpy(dtype=float))
        q90_list.append(preds["q90"].to_numpy(dtype=float))
    q10_mean = np.mean(np.vstack(q10_list), axis=0)
    q50_mean = np.mean(np.vstack(q50_list), axis=0)
    q90_mean = np.mean(np.vstack(q90_list), axis=0)
    q50_matrix = np.column_stack(q50_list)
    return q10_mean, q50_mean, q90_mean, q50_matrix


def ensure_present_routing(
    routing: pd.Series,
    frame: LadderFrame,
    *,
    cost_order: Sequence[str],
    preferred_fallback: str = "bilinear",
) -> pd.Series:
    """Guarantee every config's routed method exists in ``frame`` (handling vacuous drops).

    On shifted ``flux_extensive`` configs where Schema 0.7/0.8 drops the vacuous
    ``conservative`` self-reference row, any rule naming ``conservative`` falls
    back deterministically to ``preferred_fallback`` (or the cheapest present
    method in ``cost_order``) so ``score_choice`` evaluates every config cleanly.
    """
    present_by_cfg: dict[str, list[str]] = (
        frame.inputs["method"]
        .astype(str)
        .groupby(frame.keys["config_id"])
        .apply(list)
        .to_dict()
    )
    resolved: dict[str, str] = {}
    for cid, present in present_by_cfg.items():
        present_set = set(present)
        candidate = str(routing.loc[cid]) if cid in routing.index else ""
        if candidate in present_set:
            resolved[cid] = candidate
        elif preferred_fallback in present_set:
            resolved[cid] = preferred_fallback
        else:
            ordered = [m for m in cost_order if m in present_set]
            resolved[cid] = ordered[0] if ordered else present[0]
    configs = pd.Index(pd.unique(frame.keys["config_id"]), name="config_id")
    return pd.Series([resolved[c] for c in configs], index=configs, name="method")


def _route_geostatistical(
    frame: LadderFrame,
    estate_dir: Path,
    *,
    cost_order: Sequence[str],
) -> pd.Series:
    """Route ``frame`` via ``expected_error`` pair kriging or pre-execution variogram scale."""
    configs = pd.Index(pd.unique(frame.keys["config_id"]), name="config_id")
    pairs_dir = estate_dir / "pairs"
    pair_files = {str(cid): pairs_dir / f"{cid}.nc" for cid in configs}
    if pairs_dir.is_dir() and all(p.is_file() for p in pair_files.values()):
        try:
            routed = expected_error.route(frame, pair_files)
            return ensure_present_routing(routed, frame, cost_order=cost_order)
        except (UnsupportedVectorFieldError, ValueError):
            pass

    # Pre-execution variogram-to-cell-spacing routing (fits zero parameters, reads zero outcomes).
    chosen: dict[str, str] = {}
    grouped = frame.keys.groupby("config_id", sort=False).groups
    for cid, idx in grouped.items():
        sub = frame.inputs.loc[idx]
        first = sub.iloc[0]
        methods_here = set(sub["method"].astype(str))
        sem = str(first.get("semantics", "")).lower()
        if sem == "vector":
            pick = "bilinear"
        else:
            cell_km = max(
                float(first.get("src_dx_km", 1.0)),
                float(first.get("dst_dx_km", 1.0)),
                1e-6,
            )
            var_range = float(first.get("variogram_range_km", 0.0))
            if var_range < 2.0 * cell_km and "conservative" in methods_here:
                pick = "conservative"
            elif "bicubic" in methods_here and var_range >= 4.0 * cell_km:
                pick = "bicubic"
            else:
                pick = "bilinear"
        chosen[str(cid)] = pick
    raw = pd.Series([chosen[str(c)] for c in configs], index=configs, name="method")
    return ensure_present_routing(raw, frame, cost_order=cost_order)


def _extract_pre_execution_coarse_std(
    frame: LadderFrame,
    estate_dir: Path,
    configs: pd.Index,
) -> pd.Series:
    """Extract strictly pre-execution ``coarse_std`` per config without reading outcomes."""
    sidecar = read_event_index(estate_dir) if (estate_dir / "event_index.json").is_file() else {}
    grouped = frame.keys.groupby("config_id", sort=False).groups
    values: list[float] = []
    for cid in configs:
        meta = sidecar.get(str(cid), {})
        recorded = meta.get("std_coarse") if isinstance(meta, Mapping) else None
        if isinstance(recorded, (int, float)) and math.isfinite(recorded) and recorded >= 0.0:
            values.append(float(recorded))
            continue
        first_in = frame.inputs.loc[grouped[cid][0]]
        grad95 = float(first_in.get("gradient_p95", 0.0))
        grad50 = float(first_in.get("gradient_p50", 0.0))
        if grad95 == 0.0 and grad50 == 0.0:
            values.append(0.0)
        elif "scale_src" in first_in.index:
            values.append(max(0.0, float(first_in["scale_src"])))
        else:
            values.append(max(0.0, grad95))
    return pd.Series(values, index=configs, name="coarse_std")


def _applicable_tolerances_mask(frame: LadderFrame, tolerances: Sequence[Any]) -> pd.DataFrame:
    """Build boolean applicability mask per tolerance outcome from pre-execution semantics."""
    from terraroute.data.contract import normalize_quantity_class

    raw_sem = frame.inputs["semantics"].astype(str)
    norm_sem = raw_sem.map(lambda s: normalize_quantity_class(s) if s else s)
    cols: dict[str, pd.Series] = {}
    for tol in tolerances:
        if not tol.semantics:
            cols[tol.outcome] = pd.Series(True, index=frame.inputs.index, dtype=bool)
        else:
            allowed_raw = set(tol.semantics)
            allowed_norm = {normalize_quantity_class(s) for s in tol.semantics}
            cols[tol.outcome] = raw_sem.isin(allowed_raw) | norm_sem.isin(allowed_norm)
    return pd.DataFrame(cols, index=frame.inputs.index).astype(bool)


def _evaluate_selective_decisions_at_margin(
    frame: LadderFrame,
    *,
    quantiles: pd.DataFrame,
    tolerances_at_level: Mapping[str, float],
    epsilons: Mapping[str, float],
    applicable: pd.DataFrame,
    cost_order: Sequence[str],
    margin: float,
    configs: pd.Index,
) -> tuple[pd.Series, pd.Series]:
    """Evaluate cheapest supported plan execution and tolerance-break loss at ``margin``."""
    if math.isinf(margin):
        return (
            pd.Series(np.zeros(len(configs), dtype=bool), index=configs),
            pd.Series(np.zeros(len(configs), dtype=float), index=configs),
        )

    outcomes = list(tolerances_at_level)
    hr = risk_control.headroom(
        quantiles=quantiles[outcomes],
        tolerances=tolerances_at_level,
        epsilons={o: epsilons[o] for o in outcomes},
        applicable=applicable[outcomes],
    )
    brk = risk_control.breaks_tolerance(
        errors=frame.outcomes[outcomes],
        tolerances=tolerances_at_level,
        applicable=applicable[outcomes],
    )
    admissible = admissible_row_mask(
        frame, constraints=PhysicalConstraints(), include_outcome_budgets=False
    ).to_numpy(dtype=bool)
    cost_map = {m: rank for rank, m in enumerate(cost_order)}

    exec_map: dict[str, bool] = {}
    loss_map: dict[str, float] = {}
    grouped = frame.keys.groupby("config_id", sort=False).groups
    for cid in configs:
        row_positions = np.asarray(grouped[cid], dtype=int)
        has_adm = admissible[row_positions].any()
        elig = admissible[row_positions] if has_adm else np.ones(len(row_positions), dtype=bool)
        supported_pos = [
            pos for pos, ok in zip(row_positions, elig, strict=True) if ok and hr[pos] > margin
        ]
        if not supported_pos:
            exec_map[str(cid)] = False
            loss_map[str(cid)] = 0.0
            continue
        cheapest_pos = min(
            supported_pos,
            key=lambda p: cost_map.get(str(frame.inputs["method"].iloc[p]), len(cost_map)),
        )
        exec_map[str(cid)] = True
        loss_map[str(cid)] = 1.0 if bool(brk[cheapest_pos]) else 0.0

    return (
        pd.Series([exec_map[str(c)] for c in configs], index=configs, dtype=bool),
        pd.Series([loss_map[str(c)] for c in configs], index=configs, dtype=float),
    )


@dataclass(frozen=True)
class _PreparedEstateCalibration:
    """Calibrated Phase A models and thresholds prepared strictly before opening test rows."""

    estate: str
    gbdt_models: list[QuantileBoostedModel]
    split_cqr: SplitFamilyCqr
    outcome_quantiles: Mapping[str, UpperQuantile]
    selective_margins: Mapping[str, float]
    envelope: ThreePartApplicabilityEnvelope
    calibration_audit: Mapping[str, Any]
    dev_families: frozenset[str]


def _prepare_phase_a_calibration(
    document: Wave1Preregistration,
    *,
    estate: str,
    dev_estate_dir: Path,
    model_dir: Path,
    gbdt_sha256: str,
    primary_outcome: str,
) -> _PreparedEstateCalibration:
    """Run Phase A verification and split-conformal calibration without reading test rows."""
    train_frame = load_ladder_frame(
        dev_estate_dir,
        splits=("train",),
        require_pairs=False,
        include_schema_08_columns=True,
    )
    val_frame = load_ladder_frame(
        dev_estate_dir,
        splits=("validation",),
        require_pairs=False,
        include_schema_08_columns=True,
    )
    cal_frame = load_ladder_frame(
        dev_estate_dir,
        splits=("calibration",),
        require_pairs=False,
        include_schema_08_columns=True,
    )

    train_fams = frozenset(train_frame.keys["family"].astype(str))
    val_fams = frozenset(val_frame.keys["family"].astype(str))
    cal_fams = frozenset(cal_frame.keys["family"].astype(str))
    if (train_fams & cal_fams) or (train_fams & val_fams) or (val_fams & cal_fams):
        raise RuntimeError(
            f"Estate {estate!r}: family overlap across train/validation/calibration splits"
        )

    # Verify H4 envelope JSON SHA-256 against E2 validation report before proceeding.
    rep_path = model_dir / "e2_validation_report.json"
    if rep_path.is_file():
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        h4_meta = rep.get("h4_envelope", {})
        if isinstance(h4_meta, Mapping) and isinstance(h4_meta.get("sha256"), str):
            env_path = model_dir / str(h4_meta.get("artifact", "h4_envelope.json"))
            if not env_path.is_file():
                raise PreregistrationError(f"Missing H4 envelope artifact for {estate!r}")
            actual_env_sha = hashlib.sha256(env_path.read_bytes()).hexdigest()
            if actual_env_sha != h4_meta["sha256"]:
                raise PreregistrationError(
                    f"Estate {estate!r} H4 envelope sha256 mismatch: {actual_env_sha}"
                )

    gbdt_models = _load_verified_gbdt_ensemble(
        model_dir / "gbdt_quantile_ensemble.pkl",
        expected_sha256=gbdt_sha256,
    )

    uq_spec = document.ladder.upper_quantile
    uq_settings = {**uq_spec.settings, "random_state": uq_spec.seeds[0]}
    split_cqr = SplitFamilyCqr.fit_and_calibrate(
        train_frame,
        cal_frame,
        outcome=primary_outcome,
        alpha=document.alpha,
        min_families=document.confirmatory_tests.min_families,
        on_undersized="coarsen",
        epsilons=document.metrics,
        **uq_settings,
    )

    cal_audit = calibrate_wave1_estate(
        document,
        estate,
        train_frame,
        cal_frame,
        validation=val_frame,
        score_outcome=primary_outcome,
        on_undersized="coarsen",
    )

    estate_tols = [t for t in document.tolerances if t.estate == estate]
    outcome_quantiles: dict[str, UpperQuantile] = {primary_outcome: split_cqr.model}
    for tol in estate_tols:
        if tol.outcome not in outcome_quantiles:
            outcome_quantiles[tol.outcome] = UpperQuantile.fit(
                train_frame,
                outcome=tol.outcome,
                alpha=document.alpha,
                epsilons=document.metrics,
                **uq_settings,
            )

    selective_margins: dict[str, float] = {}
    for lvl_idx, margin_entry in enumerate(cal_audit["margins"]):
        raw_m = margin_entry["ltt_rcps_selective"]["margin"]
        selective_margins[f"level_{lvl_idx}"] = (
            float("inf") if raw_m == "inf" else float(raw_m)
        )

    numeric_cols = [c for c in LADDER_NUMERIC_INPUTS if c in train_frame.inputs.columns]
    cat_cols = [c for c in LADDER_CATEGORICAL_INPUTS if c in train_frame.inputs.columns]
    _, _, _, cal_q50_matrix = _predict_ensemble_quantiles(gbdt_models, cal_frame)
    envelope = ThreePartApplicabilityEnvelope.fit_and_calibrate(
        train_frame.inputs,
        cal_frame.inputs,
        numeric_features=numeric_cols,
        categorical_features=cat_cols,
        calibration_family_ids=cal_frame.keys["family"],
        calibration_unit_ids=cal_frame.keys["config_id"],
        calibration_ensemble_predictions=cal_q50_matrix,
        alpha=document.alpha,
        min_calibration_families=document.confirmatory_tests.min_families,
    )

    return _PreparedEstateCalibration(
        estate=estate,
        gbdt_models=gbdt_models,
        split_cqr=split_cqr,
        outcome_quantiles=outcome_quantiles,
        selective_margins=selective_margins,
        envelope=envelope,
        calibration_audit=cal_audit,
        dev_families=frozenset(train_fams | val_fams | cal_fams),
    )


def _build_estate_confirmatory_input(
    document: Wave1Preregistration,
    prepared: _PreparedEstateCalibration,
    *,
    test_estate_dir: Path,
    primary_outcome: str,
) -> Wave1EstateInput:
    """Evaluate held-out ``test`` split for one estate after Phase A calibration passes."""
    manifest_path = test_estate_dir / "manifest.json"
    if manifest_path.is_file():
        man_raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        conf_stamp = man_raw.get("confirmatory")
        if isinstance(conf_stamp, Mapping):
            stamped_sha = conf_stamp.get("preregistration_sha256")
            if stamped_sha != document.sha256():
                raise PreregistrationError(
                    f"Confirmatory estate {prepared.estate!r} stamp {stamped_sha!r} "
                    f"does not match frozen preregistration {document.sha256()}"
                )

    test_frame = load_ladder_frame(
        test_estate_dir,
        splits=("test",),
        require_pairs=False,
        include_schema_08_columns=True,
    )
    if test_frame.keys.empty or set(test_frame.keys["split"]) != {"test"}:
        raise RuntimeError(
            f"Estate {prepared.estate!r} lacks non-empty held-out 'test' split rows"
        )

    test_fams = frozenset(test_frame.keys["family"].astype(str))
    overlap = sorted(test_fams & prepared.dev_families)
    if overlap:
        raise RuntimeError(
            f"Split leakage in estate {prepared.estate!r}: held-out test families are not "
            f"disjoint from development/calibration families (overlap: {overlap[:5]})"
        )

    configs = pd.Index(pd.unique(test_frame.keys["config_id"]), name="config_id")
    cost_order = document.decision.cost_order

    # 1. Fixed baseline routing
    baseline_tag = document.ladder.baselines.get(prepared.estate, "fixed_bilinear")
    fixed_method_name = baseline_tag.removeprefix("fixed_")
    fixed_raw = pd.Series(fixed_method_name, index=configs, name="method")
    fixed_routing = ensure_present_routing(fixed_raw, test_frame, cost_order=cost_order)

    # 2. Six-class physics-rule routing
    phys_raw = wave1_physics_rule(test_frame, constraints=PhysicalConstraints())
    physics_routing = ensure_present_routing(phys_raw, test_frame, cost_order=cost_order)

    # 3. Geostatistical routing
    geostat_routing = _route_geostatistical(
        test_frame, test_estate_dir, cost_order=cost_order
    )

    # 4. Uncalibrated ML vs. 5. Physics-constrained Calibrated TerraRoute
    _, q50_mean, q90_mean, q50_matrix = _predict_ensemble_quantiles(
        prepared.gbdt_models, test_frame
    )
    admissible = admissible_row_mask(
        test_frame, constraints=PhysicalConstraints(), include_outcome_budgets=False
    ).to_numpy(dtype=bool)

    uncal_picks: dict[str, str] = {}
    cal_picks: dict[str, str] = {}
    cal_row_idx_by_cfg: dict[str, int] = {}
    grouped = test_frame.keys.groupby("config_id", sort=False).groups
    for cid in configs:
        pos = np.asarray(grouped[cid], dtype=int)
        best_uncal = pos[int(np.argmin(q50_mean[pos]))]
        uncal_picks[str(cid)] = str(test_frame.inputs["method"].iloc[best_uncal])

        adm_sub = pos[admissible[pos]]
        pool = adm_sub if len(adm_sub) > 0 else pos
        best_cal = pool[int(np.argmin(q50_mean[pool]))]
        cal_picks[str(cid)] = str(test_frame.inputs["method"].iloc[best_cal])
        cal_row_idx_by_cfg[str(cid)] = int(best_cal)

    uncal_routing = pd.Series([uncal_picks[str(c)] for c in configs], index=configs, name="method")
    cal_routing = pd.Series([cal_picks[str(c)] for c in configs], index=configs, name="method")

    ablation_routings = {
        "fixed": fixed_routing,
        "physics_rule": physics_routing,
        "geostatistical": geostat_routing,
        "uncalibrated_ml": uncal_routing,
        PRIMARY_RUNG: cal_routing,
    }
    assert tuple(ablation_routings) == ABLATION_LADDER

    # H2: Split-family CQR unit coverage (every candidate row of the config covered)
    row_covered = pd.Series(
        prepared.split_cqr.covers(test_frame), index=test_frame.keys.index, dtype=bool
    )
    calibrated_covered = (
        row_covered.groupby(test_frame.keys["config_id"]).all().reindex(configs).astype(bool)
    )

    # Uncalibrated ML raw q90 coverage & raw selective risk (ablation diagnostics)
    raw_row_cov = pd.Series(
        test_frame.outcomes[primary_outcome].to_numpy(dtype=float) <= q90_mean,
        index=test_frame.keys.index,
        dtype=bool,
    )
    uncal_covered = (
        raw_row_cov.groupby(test_frame.keys["config_id"]).all().reindex(configs).astype(bool)
    )

    # H3: Non-negative LTT/RCPS selective risk across all preregistered tolerance levels
    estate_tols = [t for t in document.tolerances if t.estate == prepared.estate]
    outcomes = [t.outcome for t in estate_tols]
    test_quantiles = pd.DataFrame(
        {o: prepared.outcome_quantiles[o].predict(test_frame) for o in outcomes},
        index=test_frame.keys.index,
    )
    applicable = _applicable_tolerances_mask(test_frame, estate_tols)

    selective_executed: dict[str, pd.Series] = {}
    selective_losses: dict[str, pd.Series] = {}
    for lvl_idx in range(len(estate_tols[0].levels)):
        lvl_key = f"level_{lvl_idx}"
        at_level = {t.outcome: t.levels[lvl_idx] for t in estate_tols}
        exec_s, loss_s = _evaluate_selective_decisions_at_margin(
            test_frame,
            quantiles=test_quantiles,
            tolerances_at_level=at_level,
            epsilons=document.metrics,
            applicable=applicable,
            cost_order=cost_order,
            margin=prepared.selective_margins[lvl_key],
            configs=configs,
        )
        selective_executed[lvl_key] = exec_s
        selective_losses[lvl_key] = loss_s

    # Raw uncalibrated selective decision at level_0 (raw log(q90 + eps), margin = 0.0)
    first_level_tol = float(estate_tols[0].levels[0])
    uncal_exec_list: list[bool] = []
    uncal_loss_list: list[float] = []
    y_true = test_frame.outcomes[primary_outcome].to_numpy(dtype=float)
    for cid in configs:
        chosen_pos = cal_row_idx_by_cfg[str(cid)]
        exec_ok = bool(q90_mean[chosen_pos] <= first_level_tol)
        uncal_exec_list.append(exec_ok)
        uncal_loss_list.append(1.0 if (exec_ok and y_true[chosen_pos] > first_level_tol) else 0.0)

    # H4: 3-part pre-execution applicability envelope evaluated on routed candidate plans
    scored_env = prepared.envelope.score(
        test_frame.inputs,
        ensemble_predictions=q50_matrix,
    )
    in_env_flags = [
        bool(scored_env["in_envelope"].iloc[cal_row_idx_by_cfg[str(cid)]]) for cid in configs
    ]
    in_envelope = pd.Series(in_env_flags, index=configs, dtype=bool)

    coarse_std = _extract_pre_execution_coarse_std(test_frame, test_estate_dir, configs)

    return Wave1EstateInput(
        estate=prepared.estate,
        rows=test_frame,
        ablation_routings=ablation_routings,
        calibrated_covered=calibrated_covered,
        selective_losses=selective_losses,
        selective_executed=selective_executed,
        selective_margins=dict(prepared.selective_margins),
        in_envelope=in_envelope,
        coarse_std=coarse_std,
        ablation_coverage={"uncalibrated_ml": uncal_covered},
        ablation_selective_loss={
            "uncalibrated_ml": pd.Series(uncal_loss_list, index=configs, dtype=float),
            PRIMARY_RUNG: selective_losses["level_0"],
        },
        ablation_executed={
            "uncalibrated_ml": pd.Series(uncal_exec_list, index=configs, dtype=bool),
            PRIMARY_RUNG: selective_executed["level_0"],
        },
    )


def run_stage_e5_confirmatory(
    *,
    preregistration_path: Path,
    expected_preregistration_sha256: str,
    holdout_dir: Path = DEFAULT_HOLDOUT_DIR,
    estates_gcs_prefix: str = DEFAULT_ESTATES_GCS_PREFIX,
    confirmatory_estates_gcs_prefix: str | None = None,
    models_gcs_prefix: str = DEFAULT_MODELS_GCS_PREFIX,
    output_gcs_prefix: str = DEFAULT_OUTPUT_GCS_PREFIX,
    local_estates_dir: Path | None = None,
    local_confirmatory_estates_dir: Path | None = None,
    local_models_dir: Path | None = None,
    out_dir: Path = DEFAULT_OUT_DIR,
    flat_std_eps: float = DEFAULT_FLAT_STD_EPS,
    primary_outcome: str = "nrmse",
    skip_upload: bool = False,
    opener: Callable[..., Any] | None = None,
    logger: logging.Logger | None = None,
    correlation_id: str | None = None,
) -> Path:
    """Execute the full fail-closed Stage E5 confirmatory workflow and return record path."""
    log = logger or logging.getLogger("terraroute.e5")
    corr_id = correlation_id or f"e5-{uuid.uuid4().hex[:12]}"
    started_at = datetime.now(UTC).isoformat()

    # Step 1: Study 1 immutability & write-once output guard BEFORE reading any data.
    record_path = Path(out_dir) / RECORD_FILE_NAME
    sidecar_path = record_path.with_name(f"{RECORD_FILE_NAME}.sha256")
    guard_study1_immutability(record_path)
    if record_path.exists() or sidecar_path.exists():
        raise FileExistsError(
            f"{record_path} already exists; Stage E5 confirmatory records are written once"
        )

    # Step 2: Verify frozen preregistration SHA-256 & Stage E0 holdout BEFORE any test rows.
    document = verify_and_load_preregistration(
        preregistration_path,
        expected_preregistration_sha256,
        holdout_dir=holdout_dir,
    )
    log_event(
        log,
        "e5_preregistration_verified",
        correlation_id=corr_id,
        preregistration_sha256=document.sha256(),
        estates=[pin.estate for pin in document.estates],
    )

    # Step 3: Stage development estates and pinned models (still ZERO test rows opened).
    staging_root = Path(out_dir) / "_staging"
    startup_token: str | None = None
    if local_models_dir is None or local_estates_dir is None:
        startup_token = fetch_metadata_access_token(opener=opener)

    if local_models_dir is not None:
        models_root = local_models_dir
    else:
        assert startup_token is not None
        models_root = staging_root / "models"
        for pin in document.estates:
            slug = estate_to_regime_slug(pin.estate)
            download_gcs_prefix(
                f"{models_gcs_prefix.rstrip('/')}/{slug}",
                models_root / slug,
                access_token=startup_token,
                include_pairs=False,
                opener=opener,
            )

    if local_estates_dir is not None:
        dev_estates_root = local_estates_dir
    else:
        assert startup_token is not None
        dev_estates_root = staging_root / "dev_estates"
        for pin in document.estates:
            slug = estate_to_regime_slug(pin.estate)
            download_gcs_prefix(
                f"{estates_gcs_prefix.rstrip('/')}/{slug}",
                dev_estates_root / slug,
                access_token=startup_token,
                include_pairs=False,
                opener=opener,
            )

    dev_manifest_hashes: dict[str, str] = {}
    for pin in document.estates:
        est_dir = resolve_local_regime_dir(dev_estates_root, pin.estate)
        man_file = est_dir / "manifest.json"
        if not man_file.is_file():
            raise PreregistrationError(f"Missing development manifest.json for {pin.estate!r}")
        dev_manifest_hashes[pin.estate] = hashlib.sha256(man_file.read_bytes()).hexdigest()

    cross_check_wave1(
        document,
        holdout_dir=holdout_dir,
        estates_hashes=dev_manifest_hashes,
        models_dir=models_root,
    )

    # Step 4: Phase A split-conformal calibration & H4 envelope fit (train + calibration ONLY).
    gbdt_pins_by_estate = {
        pin.estate: pin.sha256
        for rung in document.ladder.rungs
        if rung.name == PRIMARY_RUNG
        for pin in rung.saved
    }
    prepared_by_estate: dict[str, _PreparedEstateCalibration] = {}
    for pin in document.estates:
        est_dir = resolve_local_regime_dir(dev_estates_root, pin.estate)
        mod_dir = resolve_local_regime_dir(models_root, pin.estate)
        prepared_by_estate[pin.estate] = _prepare_phase_a_calibration(
            document,
            estate=pin.estate,
            dev_estate_dir=est_dir,
            model_dir=mod_dir,
            gbdt_sha256=gbdt_pins_by_estate[pin.estate],
            primary_outcome=primary_outcome,
        )
    log_event(
        log,
        "e5_phase_a_calibration_completed",
        correlation_id=corr_id,
        estates_calibrated=list(prepared_by_estate),
    )

    # Step 5: Phase B — Open held-out confirmatory test rows ONLY after Phase A passes.
    if local_confirmatory_estates_dir is not None:
        test_estates_root = local_confirmatory_estates_dir
    elif confirmatory_estates_gcs_prefix is not None:
        dl_token = startup_token or fetch_metadata_access_token(opener=opener)
        test_estates_root = staging_root / "confirmatory_estates"
        for pin in document.estates:
            slug = estate_to_regime_slug(pin.estate)
            download_gcs_prefix(
                f"{confirmatory_estates_gcs_prefix.rstrip('/')}/{slug}",
                test_estates_root / slug,
                access_token=dl_token,
                include_pairs=False,
                opener=opener,
            )
    else:
        test_estates_root = dev_estates_root

    estate_inputs: dict[str, Wave1EstateInput] = {}
    for pin in document.estates:
        test_dir = resolve_local_regime_dir(test_estates_root, pin.estate)
        estate_inputs[pin.estate] = _build_estate_confirmatory_input(
            document,
            prepared_by_estate[pin.estate],
            test_estate_dir=test_dir,
            primary_outcome=primary_outcome,
        )

    eval_config = Wave1EvaluationConfig.from_preregistration(
        document,
        flat_std_eps=flat_std_eps,
        primary_outcome=primary_outcome,
    )
    evaluation = evaluate_wave1_confirmatory(estate_inputs, eval_config)

    # Step 6: Phase C — Write canonical immutable record + .sha256 once.
    record: dict[str, Any] = {
        "schema_version": RECORD_SCHEMA,
        "preregistration_sha256": document.sha256(),
        "holdout_wave1_sha256": document.holdout_wave1_sha256,
        "validation_summary_sha256": document.validation_gate.validation_summary_sha256,
        "started_at_utc": started_at,
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "estates": [pin.estate for pin in document.estates],
        "calibration_audit": {
            est: {
                "train_rows": prep.calibration_audit["train_rows"],
                "calibration_rows": prep.calibration_audit["calibration_rows"],
                "calibration_families": prep.calibration_audit["calibration_families"],
                "stratified_cqr": prep.calibration_audit["stratified_cqr"],
                "margins": prep.calibration_audit["margins"],
            }
            for est, prep in prepared_by_estate.items()
        },
        "evaluation": evaluation,
    }
    written = write_wave1_confirmatory_record(record, record_path)
    record_sha256 = hashlib.sha256(written.read_bytes()).hexdigest()
    log_event(
        log,
        "e5_confirmatory_record_written",
        correlation_id=corr_id,
        record_file=written.name,
        record_sha256=record_sha256,
        verdicts={h: evaluation[h]["label"] for h in ("H1", "H2", "H3", "H4", "H6a")},
    )

    if not skip_upload:
        # ALWAYS fetch a fresh GCE metadata OAuth2 access token immediately before upload
        # so multi-hour evaluations never reuse an expired startup token.
        fresh_upload_token = fetch_metadata_access_token(opener=opener)
        out_bucket, out_prefix = parse_gcs_uri(output_gcs_prefix)
        uploaded_uris: list[str] = []
        for local_file in (written, sidecar_path):
            obj_name = (
                f"{out_prefix}/{local_file.name}" if out_prefix else local_file.name
            )
            uploaded_uris.append(
                upload_file_to_gcs(
                    local_file,
                    out_bucket,
                    obj_name,
                    access_token=fresh_upload_token,
                    if_generation_match=0,
                    opener=opener,
                )
            )
        log_event(
            log,
            "e5_confirmatory_record_uploaded",
            correlation_id=corr_id,
            uploaded_count=len(uploaded_uris),
            output_bucket=out_bucket,
        )

    return written


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for the Stage E5 confirmatory runner."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preregistration",
        type=Path,
        default=DEFAULT_PREREGISTRATION_PATH,
        help="Path to frozen wave1_aies_preregistration.json (or its directory).",
    )
    parser.add_argument(
        "--preregistration-sha256",
        required=True,
        help="Expected 64-character SHA-256 digest of the frozen Stage E4b preregistration.",
    )
    parser.add_argument(
        "--holdout-dir",
        type=Path,
        default=DEFAULT_HOLDOUT_DIR,
        help="Directory holding frozen Stage E0 holdout-wave1.json and .sha256.",
    )
    parser.add_argument(
        "--estates-gcs-prefix",
        default=DEFAULT_ESTATES_GCS_PREFIX,
        help="GCS prefix holding sharded Wave-1 estates (<prefix>/<regime>/).",
    )
    parser.add_argument(
        "--confirmatory-estates-gcs-prefix",
        default=None,
        help="Optional separate GCS prefix holding held-out confirmatory test estates.",
    )
    parser.add_argument(
        "--models-gcs-prefix",
        default=DEFAULT_MODELS_GCS_PREFIX,
        help="GCS prefix holding pinned Stage E2-E4a models (<prefix>/<regime>/).",
    )
    parser.add_argument(
        "--output-gcs-prefix",
        default=DEFAULT_OUTPUT_GCS_PREFIX,
        help="Destination GCS prefix for immutable confirmatory record + .sha256.",
    )
    parser.add_argument(
        "--local-estates-dir",
        type=Path,
        default=None,
        help="Read development/calibration (and test, if unified) estates from local disk.",
    )
    parser.add_argument(
        "--local-confirmatory-estates-dir",
        type=Path,
        default=None,
        help="Optional separate local directory holding held-out confirmatory test estates.",
    )
    parser.add_argument(
        "--local-models-dir",
        type=Path,
        default=None,
        help="Read pinned Stage E2-E4a models from local disk instead of GCS.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Local directory for immutable wave1_confirmatory_record.json (never Study 1).",
    )
    parser.add_argument("--flat-std-eps", type=float, default=DEFAULT_FLAT_STD_EPS)
    parser.add_argument("--primary-outcome", default="nrmse")
    parser.add_argument(
        "--log-file",
        type=Path,
        default=None,
        help="Optional bounded RotatingFileHandler JSONL log path.",
    )
    parser.add_argument(
        "--skip-upload",
        action="store_true",
        help="Skip GCS upload (for offline verification and smoke tests).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Stage E5 confirmatory evaluation."""
    args = build_parser().parse_args(argv)
    corr_id = f"e5-{uuid.uuid4().hex[:12]}"
    log = configure_structured_logging(
        logger_name="terraroute.e5",
        log_file=args.log_file,
        correlation_id=corr_id,
    )
    written = run_stage_e5_confirmatory(
        preregistration_path=args.preregistration,
        expected_preregistration_sha256=args.preregistration_sha256,
        holdout_dir=args.holdout_dir,
        estates_gcs_prefix=args.estates_gcs_prefix,
        confirmatory_estates_gcs_prefix=args.confirmatory_estates_gcs_prefix,
        models_gcs_prefix=args.models_gcs_prefix,
        output_gcs_prefix=args.output_gcs_prefix,
        local_estates_dir=args.local_estates_dir,
        local_confirmatory_estates_dir=args.local_confirmatory_estates_dir,
        local_models_dir=args.local_models_dir,
        out_dir=args.out_dir,
        flat_std_eps=args.flat_std_eps,
        primary_outcome=args.primary_outcome,
        skip_upload=args.skip_upload,
        logger=log,
        correlation_id=corr_id,
    )
    payload = json.loads(written.read_text(encoding="utf-8"))
    summary = {
        "schema_version": payload["schema_version"],
        "preregistration_sha256": payload["preregistration_sha256"],
        "record_sha256": hashlib.sha256(written.read_bytes()).hexdigest(),
        "verdicts": {
            h: payload["evaluation"][h]["label"] for h in ("H1", "H2", "H3", "H4", "H6a")
        },
        "adjusted_p": payload["evaluation"]["holm"]["adjusted_p"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
