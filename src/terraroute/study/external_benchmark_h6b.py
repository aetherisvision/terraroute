"""Blind pre-hashed external verification harness (H6b) for CERFACS and MIRA suites.

Implements the two-phase cryptographic commitment protocol required by H6b for
untouched external ESMF Mesh benchmark suites:
- **CERFACS** (`10.5281/zenodo.5343166`)
- **MIRA** (`10.5281/zenodo.5518065`)

Phase 1 (:func:`freeze_blind_predictions`) writes a deterministically sorted
``predictions.parquet``, its ``predictions.sha256`` checksum sidecar, and a
self-verifying ``commitment_manifest.json`` *before* reference error tables are
opened. Any attempt to include reference error columns or overwrite an existing
commitment fails closed.

Phase 2 (:func:`evaluate_blind_commitment`) verifies the SHA-256 commitment
against ``predictions.parquet`` and ``predictions.sha256`` *before* reading or
joining ``reference_df``, then computes H6b routing skill and calibrated
coverage metrics.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

H6B_COMMITMENT_SCHEMA_VERSION: Literal["terraroute.h6b.commitment.v1"] = (
    "terraroute.h6b.commitment.v1"
)
PREDICTIONS_FILENAME = "predictions.parquet"
PREDICTIONS_SHA256_FILENAME = "predictions.sha256"
COMMITMENT_MANIFEST_FILENAME = "commitment_manifest.json"
_HASH_CHUNK_BYTES = 1024 * 1024

EXTERNAL_BENCHMARK_SUITES: dict[str, dict[str, str]] = {
    "cerfacs": {
        "title": "CERFACS ESMF Mesh Regridding Benchmark Suite",
        "doi": "10.5281/zenodo.5343166",
        "topology": "esmf_mesh",
    },
    "mira": {
        "title": "MIRA ESMF Mesh Regridding Benchmark Suite",
        "doi": "10.5281/zenodo.5518065",
        "topology": "esmf_mesh",
    },
}

REQUIRED_PREDICTION_COLUMNS: tuple[str, ...] = (
    "case_id",
    "method",
    "pred_q10",
    "pred_q50",
    "pred_q90",
    "cqr_upper",
)
FORBIDDEN_BLIND_COLUMNS: frozenset[str] = frozenset(
    {
        "actual_error",
        "actual_nrmse",
        "reference_error",
        "true_error",
        "observed_error",
    }
)
REQUIRED_REFERENCE_COLUMNS: tuple[str, ...] = ("case_id", "method", "actual_error")

logger = logging.getLogger("terraroute.study.external_benchmark_h6b")


class CommitmentIntegrityError(ValueError):
    """Raised fail-closed when a blind H6b commitment fails SHA-256 verification."""


class BlindCommitmentManifest(BaseModel):
    """Immutable SHA-256-bound manifest for a frozen blind H6b prediction set."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["terraroute.h6b.commitment.v1"] = H6B_COMMITMENT_SCHEMA_VERSION
    suite_name: str = Field(min_length=1)
    suite_doi: str = Field(min_length=1)
    suite_title: str = Field(min_length=1)
    topology: str = Field(min_length=1)
    created_utc: str = Field(min_length=1)
    row_count: int = Field(ge=1)
    case_count: int = Field(ge=1)
    methods: tuple[str, ...] = Field(min_length=1)
    predictions_filename: str = PREDICTIONS_FILENAME
    predictions_sha256: str = Field(min_length=64, max_length=64)
    manifest_sha256: str = Field(min_length=64, max_length=64)


@dataclass(frozen=True)
class BlindCommitmentRecord:
    """Return value from :func:`freeze_blind_predictions`."""

    commitment_path: Path
    predictions_path: Path
    sha256_path: Path
    suite_name: str
    suite_doi: str
    predictions_sha256: str
    manifest_sha256: str
    row_count: int
    case_count: int


@dataclass(frozen=True)
class H6bEvaluationResult:
    """Verified H6b external benchmark routing skill and calibrated coverage metrics.

    All error and regret metrics are dimensionless (matching the suite's NRMSE
    or normalized error scale); coverage and hit rates lie in ``[0, 1]``.
    """

    suite_name: str
    suite_doi: str
    predictions_sha256: str
    n_cases: int
    n_rows: int
    mean_selected_error: float
    mean_oracle_error: float
    mean_baseline_error: float
    mean_regret: float
    routing_skill: float
    oracle_hit_rate: float
    cqr_upper_coverage: float
    q90_upper_coverage: float
    central_interval_coverage: float
    in_envelope_cqr_coverage: float
    evaluation_sha256: str


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    """Serialize ``payload`` into deterministic UTF-8 JSON bytes for hashing."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _sha256_file(path: Path) -> str:
    """Compute the lowercase hex SHA-256 digest of a file on disk."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_digest(manifest_payload: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 over manifest fields excluding ``manifest_sha256``."""
    body = {k: v for k, v in manifest_payload.items() if k != "manifest_sha256"}
    return hashlib.sha256(_canonical_json_bytes(body)).hexdigest()


def _safe_member_path(commitment_dir: Path, filename: str) -> Path:
    """Resolve ``filename`` inside ``commitment_dir`` and refuse path traversal."""
    if not filename or "/" in filename or "\\" in filename or filename in (".", ".."):
        raise CommitmentIntegrityError(f"Unsafe commitment artifact filename: {filename!r}")
    root = commitment_dir.resolve()
    candidate = (root / filename).resolve()
    if candidate.parent != root:
        raise CommitmentIntegrityError(f"Commitment artifact escapes directory: {filename!r}")
    return candidate


def _normalize_suite_name(suite_name: str) -> str:
    """Validate and normalize an H6b external suite identifier."""
    normalized = suite_name.strip().lower()
    if normalized not in EXTERNAL_BENCHMARK_SUITES:
        allowed = ", ".join(sorted(EXTERNAL_BENCHMARK_SUITES))
        raise ValueError(
            f"Unknown H6b external benchmark suite {suite_name!r}; expected one of: {allowed}"
        )
    return normalized


def _validate_blind_predictions_frame(predictions_df: pd.DataFrame) -> pd.DataFrame:
    """Validate blindness, schema, finiteness, and key uniqueness of predictions."""
    if predictions_df.empty:
        raise ValueError("predictions_df must be non-empty")

    leaked = sorted(FORBIDDEN_BLIND_COLUMNS.intersection(predictions_df.columns))
    if leaked:
        raise ValueError(
            f"Blind commitment refused: predictions_df contains reference column(s) {leaked}"
        )

    missing = [col for col in REQUIRED_PREDICTION_COLUMNS if col not in predictions_df.columns]
    if missing:
        raise ValueError(f"predictions_df missing required column(s): {missing}")

    frame = predictions_df.copy()
    frame["case_id"] = frame["case_id"].astype(str)
    frame["method"] = frame["method"].astype(str)
    if frame.duplicated(subset=["case_id", "method"]).any():
        raise ValueError("predictions_df contains duplicate (case_id, method) rows")

    for col in ("pred_q10", "pred_q50", "pred_q90", "cqr_upper"):
        values = frame[col].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"predictions_df column {col!r} contains non-finite values")
        frame[col] = values

    if "in_envelope" in frame.columns:
        frame["in_envelope"] = frame["in_envelope"].astype(bool)

    return frame.sort_values(by=["case_id", "method"], kind="mergesort").reset_index(drop=True)


def freeze_blind_predictions(
    predictions_df: pd.DataFrame,
    suite_name: str,
    output_dir: Path | str,
) -> BlindCommitmentRecord:
    """Freeze blind H6b predictions with immutable SHA-256 commitment artifacts.

    Writes ``predictions.parquet``, ``predictions.sha256``, and
    ``commitment_manifest.json`` into ``output_dir``. Refuses to overwrite an
    existing commitment and refuses DataFrames containing reference error columns.

    Args:
        predictions_df: Blind pre-execution predictions containing
            ``case_id``, ``method``, ``pred_q10``, ``pred_q50``, ``pred_q90``,
            ``cqr_upper`` (and optional ``in_envelope``).
        suite_name: External benchmark suite key (``"cerfacs"`` or ``"mira"``).
        output_dir: Destination directory for the frozen commitment artifacts.

    Returns:
        Frozen :class:`BlindCommitmentRecord` describing the written artifacts.

    Raises:
        ValueError: If ``suite_name`` is unknown, required columns are missing,
            reference columns are leaked, or numeric values are non-finite.
        FileExistsError: If commitment artifacts already exist in ``output_dir``.
    """
    suite_key = _normalize_suite_name(suite_name)
    suite_meta = EXTERNAL_BENCHMARK_SUITES[suite_key]
    clean_df = _validate_blind_predictions_frame(predictions_df)

    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)

    predictions_path = dest / PREDICTIONS_FILENAME
    sha256_path = dest / PREDICTIONS_SHA256_FILENAME
    manifest_path = dest / COMMITMENT_MANIFEST_FILENAME

    for existing in (predictions_path, sha256_path, manifest_path):
        if existing.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing blind commitment artifact: {existing.name}"
            )

    clean_df.to_parquet(predictions_path, index=False)
    predictions_sha256 = _sha256_file(predictions_path)
    sha256_path.write_text(f"{predictions_sha256}  {PREDICTIONS_FILENAME}\n", encoding="utf-8")

    case_count = int(clean_df["case_id"].nunique())
    methods = sorted(clean_df["method"].unique().tolist())

    manifest_body: dict[str, Any] = {
        "schema_version": H6B_COMMITMENT_SCHEMA_VERSION,
        "suite_name": suite_key,
        "suite_doi": suite_meta["doi"],
        "suite_title": suite_meta["title"],
        "topology": suite_meta["topology"],
        "created_utc": datetime.now(tz=UTC).isoformat(),
        "row_count": int(len(clean_df)),
        "case_count": case_count,
        "methods": methods,
        "predictions_filename": PREDICTIONS_FILENAME,
        "predictions_sha256": predictions_sha256,
    }
    manifest_body["manifest_sha256"] = _manifest_digest(manifest_body)
    manifest = BlindCommitmentManifest.model_validate(manifest_body)
    manifest_path.write_bytes(_canonical_json_bytes(manifest.model_dump(mode="json")))

    logger.info(
        "Froze blind H6b prediction commitment",
        extra={
            "event": "h6b_commitment_frozen",
            "suite_name": suite_key,
            "suite_doi": suite_meta["doi"],
            "row_count": manifest.row_count,
            "case_count": manifest.case_count,
            "predictions_sha256": predictions_sha256,
        },
    )
    return BlindCommitmentRecord(
        commitment_path=manifest_path,
        predictions_path=predictions_path,
        sha256_path=sha256_path,
        suite_name=suite_key,
        suite_doi=suite_meta["doi"],
        predictions_sha256=predictions_sha256,
        manifest_sha256=manifest.manifest_sha256,
        row_count=manifest.row_count,
        case_count=manifest.case_count,
    )


def _verify_and_load_commitment(
    commitment_path: Path | str,
) -> tuple[BlindCommitmentManifest, pd.DataFrame]:
    """Verify SHA-256 integrity of a frozen commitment fail-closed and load predictions."""
    path = Path(commitment_path)
    manifest_path = path / COMMITMENT_MANIFEST_FILENAME if path.is_dir() else path
    if not manifest_path.is_file():
        raise CommitmentIntegrityError(f"Missing commitment manifest: {manifest_path.name}")

    commitment_dir = manifest_path.parent
    try:
        raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = BlindCommitmentManifest.model_validate(raw_manifest)
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        raise CommitmentIntegrityError(f"Malformed commitment manifest: {exc}") from exc

    expected_manifest_digest = _manifest_digest(manifest.model_dump(mode="json"))
    if not hmac.compare_digest(manifest.manifest_sha256, expected_manifest_digest):
        logger.warning(
            "H6b commitment manifest SHA-256 mismatch",
            extra={"event": "h6b_tamper_detected", "artifact": COMMITMENT_MANIFEST_FILENAME},
        )
        raise CommitmentIntegrityError(
            "Commitment manifest SHA-256 mismatch; manifest may have been tampered with."
        )

    sha256_path = _safe_member_path(commitment_dir, PREDICTIONS_SHA256_FILENAME)
    if not sha256_path.is_file():
        raise CommitmentIntegrityError(f"Missing checksum file: {PREDICTIONS_SHA256_FILENAME}")

    sha_tokens = sha256_path.read_text(encoding="utf-8").strip().split()
    if len(sha_tokens) < 2 or sha_tokens[1] != manifest.predictions_filename:
        raise CommitmentIntegrityError(
            f"Malformed {PREDICTIONS_SHA256_FILENAME} sidecar file"
        )
    if not hmac.compare_digest(sha_tokens[0], manifest.predictions_sha256):
        logger.warning(
            "H6b predictions.sha256 disagrees with manifest",
            extra={"event": "h6b_tamper_detected", "artifact": PREDICTIONS_SHA256_FILENAME},
        )
        raise CommitmentIntegrityError(
            f"{PREDICTIONS_SHA256_FILENAME} digest does not match commitment manifest."
        )

    predictions_path = _safe_member_path(commitment_dir, manifest.predictions_filename)
    if not predictions_path.is_file():
        raise CommitmentIntegrityError(
            f"Missing frozen predictions file: {manifest.predictions_filename}"
        )

    actual_predictions_sha256 = _sha256_file(predictions_path)
    if not hmac.compare_digest(actual_predictions_sha256, manifest.predictions_sha256):
        logger.warning(
            "H6b predictions.parquet SHA-256 mismatch",
            extra={"event": "h6b_tamper_detected", "artifact": manifest.predictions_filename},
        )
        raise CommitmentIntegrityError(
            f"SHA-256 mismatch for {manifest.predictions_filename}; predictions were modified."
        )

    predictions_df = pd.read_parquet(predictions_path)
    if len(predictions_df) != manifest.row_count:
        raise CommitmentIntegrityError(
            f"Frozen row count {len(predictions_df)} disagrees with manifest {manifest.row_count}"
        )
    return manifest, predictions_df


def _validate_reference_frame(reference_df: pd.DataFrame) -> pd.DataFrame:
    """Validate external reference error table schema, finiteness, and key uniqueness."""
    if reference_df.empty:
        raise ValueError("reference_df must be non-empty")
    missing = [col for col in REQUIRED_REFERENCE_COLUMNS if col not in reference_df.columns]
    if missing:
        raise ValueError(f"reference_df missing required column(s): {missing}")

    ref = reference_df[list(REQUIRED_REFERENCE_COLUMNS)].copy()
    ref["case_id"] = ref["case_id"].astype(str)
    ref["method"] = ref["method"].astype(str)
    if ref.duplicated(subset=["case_id", "method"]).any():
        raise ValueError("reference_df contains duplicate (case_id, method) rows")

    actual = ref["actual_error"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(actual)):
        raise ValueError("reference_df 'actual_error' contains non-finite values")
    ref["actual_error"] = actual
    return ref


def evaluate_blind_commitment(
    commitment_path: Path | str,
    reference_df: pd.DataFrame,
) -> H6bEvaluationResult:
    """Verify a frozen blind H6b commitment and score it against reference errors.

    Performs fail-closed SHA-256 verification of ``commitment_manifest.json``,
    ``predictions.sha256``, and ``predictions.parquet`` *before* validating or
    joining ``reference_df``.

    Args:
        commitment_path: Path to ``commitment_manifest.json`` or its directory.
        reference_df: Untouched external reference table with columns
            ``case_id``, ``method``, and ``actual_error``.

    Returns:
        Frozen :class:`H6bEvaluationResult` with routing skill and calibrated
        coverage metrics plus a deterministic ``evaluation_sha256``.

    Raises:
        CommitmentIntegrityError: If SHA-256 or manifest verification fails.
        ValueError: If ``reference_df`` is malformed or has no matching cases.
    """
    manifest, predictions_df = _verify_and_load_commitment(commitment_path)
    ref = _validate_reference_frame(reference_df)

    merged = predictions_df.merge(ref, on=["case_id", "method"], how="inner", validate="one_to_one")
    if merged.empty:
        raise ValueError("No overlapping (case_id, method) rows between commitment and reference")

    selected_errors: list[float] = []
    oracle_errors: list[float] = []
    baseline_errors: list[float] = []
    oracle_hits: list[float] = []

    for _, group in merged.groupby("case_id", sort=True):
        ordered = group.sort_values(by=["pred_q50", "method"], kind="mergesort")
        selected_err = float(ordered.iloc[0]["actual_error"])
        oracle_err = float(group["actual_error"].min())
        baseline_err = float(group["actual_error"].mean())

        selected_errors.append(selected_err)
        oracle_errors.append(oracle_err)
        baseline_errors.append(baseline_err)
        oracle_hits.append(1.0 if abs(selected_err - oracle_err) <= 1e-12 else 0.0)

    mean_selected = float(np.mean(selected_errors))
    mean_oracle = float(np.mean(oracle_errors))
    mean_baseline = float(np.mean(baseline_errors))
    mean_regret = mean_selected - mean_oracle

    denom = mean_baseline - mean_oracle
    if denom > 1e-15:
        routing_skill = float(1.0 - (mean_regret / denom))
    else:
        routing_skill = 1.0 if mean_regret <= 1e-15 else 0.0

    actual = merged["actual_error"].to_numpy(dtype=np.float64)
    q10 = merged["pred_q10"].to_numpy(dtype=np.float64)
    q90 = merged["pred_q90"].to_numpy(dtype=np.float64)
    cqr_upper = merged["cqr_upper"].to_numpy(dtype=np.float64)

    cqr_upper_cov = float(np.mean(actual <= cqr_upper))
    q90_upper_cov = float(np.mean(actual <= q90))
    central_cov = float(np.mean((actual >= q10) & (actual <= q90)))

    if "in_envelope" in merged.columns:
        in_env_mask = merged["in_envelope"].to_numpy(dtype=bool)
        if np.any(in_env_mask):
            in_env_cqr_cov = float(np.mean(actual[in_env_mask] <= cqr_upper[in_env_mask]))
        else:
            in_env_cqr_cov = float("nan")
    else:
        in_env_cqr_cov = cqr_upper_cov

    summary_payload = {
        "suite_name": manifest.suite_name,
        "suite_doi": manifest.suite_doi,
        "predictions_sha256": manifest.predictions_sha256,
        "n_cases": len(selected_errors),
        "n_rows": int(len(merged)),
        "mean_selected_error": mean_selected,
        "mean_oracle_error": mean_oracle,
        "mean_baseline_error": mean_baseline,
        "mean_regret": mean_regret,
        "routing_skill": routing_skill,
        "oracle_hit_rate": float(np.mean(oracle_hits)),
        "cqr_upper_coverage": cqr_upper_cov,
        "q90_upper_coverage": q90_upper_cov,
        "central_interval_coverage": central_cov,
        "in_envelope_cqr_coverage": in_env_cqr_cov,
    }
    eval_sha256 = hashlib.sha256(
        json.dumps(summary_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    logger.info(
        "Evaluated verified blind H6b commitment",
        extra={
            "event": "h6b_commitment_evaluated",
            "suite_name": manifest.suite_name,
            "suite_doi": manifest.suite_doi,
            "n_cases": len(selected_errors),
            "routing_skill": routing_skill,
            "cqr_upper_coverage": cqr_upper_cov,
            "evaluation_sha256": eval_sha256,
        },
    )
    return H6bEvaluationResult(
        suite_name=manifest.suite_name,
        suite_doi=manifest.suite_doi,
        predictions_sha256=manifest.predictions_sha256,
        n_cases=len(selected_errors),
        n_rows=int(len(merged)),
        mean_selected_error=mean_selected,
        mean_oracle_error=mean_oracle,
        mean_baseline_error=mean_baseline,
        mean_regret=mean_regret,
        routing_skill=routing_skill,
        oracle_hit_rate=float(np.mean(oracle_hits)),
        cqr_upper_coverage=cqr_upper_cov,
        q90_upper_coverage=q90_upper_cov,
        central_interval_coverage=central_cov,
        in_envelope_cqr_coverage=in_env_cqr_cov,
        evaluation_sha256=eval_sha256,
    )
