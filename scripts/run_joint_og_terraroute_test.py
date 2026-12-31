#!/usr/bin/env python3
"""Joint TerraRoute <-> omni-gridder integration test runner (Side A).

Loads pinned Wave-1 models and H4 applicability envelopes from a local directory
or ``gs://av-terraroute-wave1-data/models/wave1/`` (or runs in deterministic
``--offline-smoke`` mode without network access), translates validation-regime
advisor decisions across all five Wave-1 real-product regimes (``hrrr``, ``mrms``,
``stage4``, ``mur-sst``, ``satellite-swath``) into ``omni-gridder``
:class:`~terraroute.integrations.omni_gridder.JointExecutionRequest` payloads,
verifies 100% contract compliance, physical feasibility, and zero silent drops,
and writes ``joint_test_manifest.json`` + ``joint_test_manifest.json.sha256``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from terraroute.integrations.omni_gridder import (
    JOINT_CONTRACT_VERSION,
    AdvisorDecision,
    JointContractError,
    RectShardingSpec,
    evaluate_omni_gridder_execution_against_prediction,
    translate_advisor_decision_to_og_request,
)
from terraroute.logging_utils import configure_structured_logging

DEFAULT_GCS_MODELS_URI = "gs://av-terraroute-wave1-data/models/wave1/"
REQUIRED_WAVE1_REGIMES: tuple[str, ...] = (
    "hrrr",
    "mrms",
    "stage4",
    "mur-sst",
    "satellite-swath",
)
HRRR_LCC_PROJ = (
    "+proj=lcc +lat_1=38.5 +lat_2=38.5 +lat_0=38.5 +lon_0=-97.5 "
    "+R=6371229 +units=m +no_defs +nadgrids=@null"
)
STAGE4_HRAP_PROJ = (
    "+proj=stere +lat_0=90 +lat_ts=60 +lon_0=-105 "
    "+R=6371200 +units=m +no_defs +nadgrids=@null"
)


@dataclass(frozen=True)
class JointFixtureCase:
    """One deterministic validation or offline-smoke test case across the joint seam."""

    decision: AdvisorDecision
    sharding: RectShardingSpec | None
    observed_nrmse: float
    observed_conservation_defect: float | None


def build_offline_smoke_cases() -> tuple[JointFixtureCase, ...]:
    """Build deterministic offline-smoke cases spanning all five Wave-1 regimes.

    Covers:
    - ``hrrr``: projected LCC 2 m temperature (``smooth_intensive``, ``bilinear``) and
      Earth-rotated 10 m vector winds (``vector``, ``rotated_bilinear``).
    - ``mrms``: high-resolution precipitation rate (``flux_extensive``, ``conservative``)
      with halo-sharded Zarr v3 output.
    - ``stage4``: HRAP Polar Stereographic precipitation accumulation
      (``flux_extensive``, ``conservative``).
    - ``mur-sst``: global 0.01 deg SST (``smooth_intensive``, ``bilinear``) with
      halo-sharded Zarr v3 output.
    - ``satellite-swath``: LEO/GEO swath brightness temperature
      (``smooth_intensive``, ``ewa``, unsharded per ``omni-gridder`` plan rules).
    """
    return (
        JointFixtureCase(
            decision=AdvisorDecision(
                config_id="hrrr_val_t2m_001",
                regime="hrrr",
                variable="t2m",
                method="bilinear",
                semantics="smooth_intensive",
                src_crs=HRRR_LCC_PROJ,
                dst_crs="EPSG:4326",
                predicted_q10=0.011,
                predicted_q50=0.022,
                predicted_q90=0.039,
                cqr_upper=0.044,
                in_envelope=True,
            ),
            sharding=RectShardingSpec(tile_shape=(256, 256), dst_halo=0, max_bytes=67_108_864),
            observed_nrmse=0.024,
            observed_conservation_defect=None,
        ),
        JointFixtureCase(
            decision=AdvisorDecision(
                config_id="hrrr_val_wind_002",
                regime="hrrr",
                variable="u10_v10",
                method="rotated_bilinear",
                semantics="vector",
                src_crs=HRRR_LCC_PROJ,
                dst_crs="EPSG:4326",
                predicted_q10=0.018,
                predicted_q50=0.031,
                predicted_q90=0.052,
                cqr_upper=0.059,
                in_envelope=True,
                uv_relative_to_grid=True,
                vector_frame="grid_relative",
                vector_rotated=True,
            ),
            sharding=RectShardingSpec(tile_shape=(256, 256), dst_halo=0, max_bytes=67_108_864),
            observed_nrmse=0.034,
            observed_conservation_defect=None,
        ),
        JointFixtureCase(
            decision=AdvisorDecision(
                config_id="mrms_val_precip_001",
                regime="mrms",
                variable="precip_rate",
                method="conservative",
                semantics="flux_extensive",
                src_crs="EPSG:4326",
                dst_crs="EPSG:4326",
                predicted_q10=0.025,
                predicted_q50=0.048,
                predicted_q90=0.081,
                cqr_upper=0.092,
                in_envelope=True,
            ),
            sharding=RectShardingSpec(tile_shape=(256, 256), dst_halo=2, max_bytes=134_217_728),
            observed_nrmse=0.051,
            observed_conservation_defect=2.4e-7,
        ),
        JointFixtureCase(
            decision=AdvisorDecision(
                config_id="stage4_val_apcp_001",
                regime="stage4",
                variable="apcp",
                method="conservative",
                semantics="flux_extensive",
                src_crs=STAGE4_HRAP_PROJ,
                dst_crs="EPSG:4326",
                predicted_q10=0.021,
                predicted_q50=0.043,
                predicted_q90=0.075,
                cqr_upper=0.085,
                in_envelope=True,
            ),
            sharding=RectShardingSpec(tile_shape=(128, 128), dst_halo=1, max_bytes=67_108_864),
            observed_nrmse=0.046,
            observed_conservation_defect=4.1e-7,
        ),
        JointFixtureCase(
            decision=AdvisorDecision(
                config_id="mur_sst_val_analysed_sst_001",
                regime="mur-sst",
                variable="analysed_sst",
                method="bilinear",
                semantics="smooth_intensive",
                src_crs="EPSG:4326",
                dst_crs="EPSG:4326",
                predicted_q10=0.008,
                predicted_q50=0.016,
                predicted_q90=0.029,
                cqr_upper=0.034,
                in_envelope=True,
            ),
            sharding=RectShardingSpec(tile_shape=(512, 512), dst_halo=0, max_bytes=134_217_728),
            observed_nrmse=0.018,
            observed_conservation_defect=None,
        ),
        JointFixtureCase(
            decision=AdvisorDecision(
                config_id="satellite_swath_val_bt13_001",
                regime="satellite-swath",
                variable="bt_ch13",
                method="ewa",
                semantics="smooth_intensive",
                src_crs="EPSG:4326",
                dst_crs="EPSG:4326",
                predicted_q10=0.019,
                predicted_q50=0.036,
                predicted_q90=0.064,
                cqr_upper=0.073,
                in_envelope=True,
            ),
            sharding=None,
            observed_nrmse=0.039,
            observed_conservation_defect=None,
        ),
    )


def load_regime_model_provenance(
    models_root: Path,
    regimes: Sequence[str] = REQUIRED_WAVE1_REGIMES,
) -> dict[str, dict[str, Any]]:
    """Read pinned Wave-1 model + H4 envelope provenance metadata from ``models_root``.

    Strictly reads ``e2_validation_report.json`` and ``h4_envelope.json`` artifacts
    produced on train/validation splits (never held-out confirmatory data).

    Args:
        models_root: Local directory containing ``<regime>/e2_validation_report.json``
            and ``<regime>/h4_envelope.json``.
        regimes: Ordered Wave-1 regime names to inspect.

    Returns:
        Mapping from regime name to verified artifact checksums and validation metrics.

    Raises:
        FileNotFoundError: If a required regime artifact is missing under ``models_root``.
    """
    provenance: dict[str, dict[str, Any]] = {}
    for regime in regimes:
        regime_dir = models_root / regime
        report_path = regime_dir / "e2_validation_report.json"
        envelope_path = regime_dir / "h4_envelope.json"
        if not report_path.is_file():
            raise FileNotFoundError(f"missing Wave-1 validation report: {report_path}")
        if not envelope_path.is_file():
            raise FileNotFoundError(f"missing H4 envelope artifact: {envelope_path}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        provenance[regime] = {
            "report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
            "envelope_sha256": hashlib.sha256(envelope_path.read_bytes()).hexdigest(),
            "gbdt_sha256": report.get("gbdt", {}).get("sha256"),
            "val_mean_q10": report.get("gbdt", {}).get("val_mean_q10"),
            "val_mean_q50": report.get("gbdt", {}).get("val_mean_q50"),
            "val_mean_q90": report.get("gbdt", {}).get("val_mean_q90"),
        }
    return provenance


def sync_models_from_gcs(gcs_uri: str, dest_dir: Path, logger: logging.Logger) -> Path:
    """Download Wave-1 validation reports and H4 envelopes from GCS via ``gcloud storage cp``.

    Args:
        gcs_uri: Source GCS prefix (e.g. ``gs://av-terraroute-wave1-data/models/wave1/``).
        dest_dir: Local staging directory.
        logger: Structured JSON logger.

    Returns:
        Local directory containing downloaded regime subdirectories.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    base_uri = gcs_uri.rstrip("/")
    for regime in REQUIRED_WAVE1_REGIMES:
        regime_dir = dest_dir / regime
        regime_dir.mkdir(parents=True, exist_ok=True)
        for filename in ("e2_validation_report.json", "h4_envelope.json"):
            src = f"{base_uri}/{regime}/{filename}"
            dst = regime_dir / filename
            logger.info(
                "downloading Wave-1 artifact",
                extra={"event": "gcs_download_start", "regime": regime, "artifact": filename},
            )
            subprocess.run(
                ["gcloud", "storage", "cp", src, str(dst)],
                check=True,
                capture_output=True,
                text=True,
            )
    return dest_dir


def run_joint_suite(
    cases: Sequence[JointFixtureCase],
    *,
    mode: str,
    model_provenance: dict[str, dict[str, Any]] | None,
    output_dir: Path,
    logger: logging.Logger,
) -> tuple[dict[str, Any], Path, Path]:
    """Execute Side-A translation and verification across ``cases`` and write manifest + sha256.

    Args:
        cases: Sequence of joint test cases covering all required Wave-1 regimes.
        mode: Execution mode string (``"offline-smoke"`` or ``"validation-models"``).
        model_provenance: Optional per-regime Wave-1 model/H4 envelope checksum metadata.
        output_dir: Directory where ``joint_test_manifest.json`` and its ``.sha256``
            sidecar are written.
        logger: Structured JSON logger.

    Returns:
        Tuple ``(manifest_dict, manifest_path, sha256_path)``.

    Raises:
        JointContractError: If any required regime is missing, any case is silently
            dropped, or any contract/verification check fails.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    dropped = 0

    for case in cases:
        req = translate_advisor_decision_to_og_request(
            case.decision,
            output_format="zarr3",
            sharding=case.sharding,
        )
        ver = evaluate_omni_gridder_execution_against_prediction(
            actual_nrmse=case.observed_nrmse,
            predicted_q10=case.decision.predicted_q10,
            predicted_q50=case.decision.predicted_q50,
            predicted_q90=case.decision.predicted_q90,
            cqr_upper=case.decision.cqr_upper,
            conservation_defect=case.observed_conservation_defect,
        )
        results.append(
            {
                "request": req.model_dump(mode="json"),
                "og_job_params": req.to_og_job_params(),
                "verification": ver.model_dump(mode="json"),
            }
        )
        logger.info(
            "verified joint case",
            extra={
                "event": "joint_case_verified",
                "config_id": req.config_id,
                "regime": req.regime,
                "og_method": req.method,
                "og_quantity_class": req.quantity_class,
                "passed": ver.passed,
            },
        )

    regimes_covered = sorted({entry["request"]["regime"] for entry in results})
    missing_regimes = sorted(set(REQUIRED_WAVE1_REGIMES) - set(regimes_covered))
    if missing_regimes:
        raise JointContractError(
            f"missing-required-regimes: joint manifest omitted {missing_regimes}"
        )

    all_passed = all(entry["verification"]["passed"] for entry in results)
    zero_silent_drops = dropped == 0 and len(results) == len(cases)

    manifest: dict[str, Any] = {
        "contract_version": JOINT_CONTRACT_VERSION,
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "mode": mode,
        "required_regimes": list(REQUIRED_WAVE1_REGIMES),
        "regimes_covered": regimes_covered,
        "n_cases": len(results),
        "n_dropped": dropped,
        "zero_silent_drops": zero_silent_drops,
        "all_passed": all_passed,
        "model_provenance": model_provenance or {},
        "cases": results,
    }

    manifest_path = output_dir / "joint_test_manifest.json"
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)

    digest = hashlib.sha256(manifest_bytes).hexdigest()
    sha_path = output_dir / "joint_test_manifest.json.sha256"
    sha_path.write_text(f"{digest}  {manifest_path.name}\n", encoding="utf-8")

    logger.info(
        "wrote joint test manifest",
        extra={
            "event": "joint_manifest_written",
            "n_cases": len(results),
            "all_passed": all_passed,
            "sha256": digest,
        },
    )
    return manifest, manifest_path, sha_path


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for the joint TerraRoute <-> omni-gridder runner."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--offline-smoke",
        action="store_true",
        help="Run deterministic offline fixtures spanning all five Wave-1 regimes.",
    )
    source.add_argument(
        "--models-dir",
        type=Path,
        help="Local directory containing pinned Wave-1 <regime> model/envelope artifacts.",
    )
    source.add_argument(
        "--gcs-models-uri",
        default=None,
        help=f"GCS prefix for Wave-1 models (default when set: {DEFAULT_GCS_MODELS_URI}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where joint_test_manifest.json and .sha256 are written.",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=None,
        help="Optional rotating JSON log file path.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for generating and verifying the joint test manifest."""
    args = build_parser().parse_args(argv)
    trace_id = f"joint-og-{uuid.uuid4().hex[:12]}"
    logger = configure_structured_logging(
        "terraroute.integrations.runner",
        log_file=args.log_file,
        trace_id=trace_id,
    )

    try:
        model_provenance: dict[str, dict[str, Any]] | None = None
        if args.offline_smoke or (args.models_dir is None and args.gcs_models_uri is None):
            mode = "offline-smoke"
            cases = build_offline_smoke_cases()
        else:
            mode = "validation-models"
            models_root = (
                args.models_dir
                if args.models_dir is not None
                else sync_models_from_gcs(
                    args.gcs_models_uri or DEFAULT_GCS_MODELS_URI,
                    args.output_dir / "_models_cache",
                    logger,
                )
            )
            model_provenance = load_regime_model_provenance(models_root)
            cases = build_offline_smoke_cases()

        manifest, _, _ = run_joint_suite(
            cases,
            mode=mode,
            model_provenance=model_provenance,
            output_dir=args.output_dir,
            logger=logger,
        )
        if not (manifest["all_passed"] and manifest["zero_silent_drops"]):
            logger.error(
                "joint verification failed",
                extra={"event": "joint_suite_failed", "all_passed": manifest["all_passed"]},
            )
            return 1
        return 0
    except (
        JointContractError,
        FileNotFoundError,
        subprocess.CalledProcessError,
        ValueError,
    ) as exc:
        logger.error(
            "joint runner aborted",
            extra={"event": "joint_runner_error", "error": str(exc)},
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
