#!/usr/bin/env python3
"""Stage E2-E4a Vertex AI Spot training, validation, and H4 envelope runner.

Downloads a sharded Schema 0.8 Wave-1 estate from
``gs://av-terraroute-wave1-data/estates/wave1/<regime>/`` (or reads a local
directory for offline tests), fits a multi-seed ``QuantileBoostedModel``
ensemble ``(q10, q50, q90)`` (plus optional CUDA T4 ``CnnModel.fit_wave1``),
computes train-anchored ``NRMSE`` validation tolerance candidates, calibrates
the 3-part H4 ``ThreePartApplicabilityEnvelope`` strictly on train/validation
families (never touching held-out data), and uploads model + validation
artifacts to ``gs://av-terraroute-wave1-data/models/wave1/<regime>/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import pickle
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from terraroute.study.baselines.cnn import CnnModel
from terraroute.study.baselines.gradient_boosting import QuantileBoostedModel
from terraroute.study.baselines.physics_rule import (
    PhysicalConstraints,
    admissible_row_mask,
    score_constrained_choice,
    wave1_physics_rule,
)
from terraroute.study.calibration.compare import pinball_loss
from terraroute.study.calibration.tolerance_levels import wave1_nrmse_tolerance
from terraroute.study.envelope.ensemble_spread import ThreePartApplicabilityEnvelope
from terraroute.study.features.frame import (
    LADDER_CATEGORICAL_INPUTS,
    LADDER_NUMERIC_INPUTS,
    load_ladder_frame,
)

logger = logging.getLogger("terraroute.e2")

DEFAULT_BUCKET = "gs://av-terraroute-wave1-data"
DEFAULT_REGIMES: tuple[str, ...] = (
    "tier-a-v2",
    "mrms",
    "hrrr",
    "stage4",
    "mur-sst",
    "satellite-swath",
)
_METADATA_TOKEN_URL = (
    "http://metadata.google.internal/computeMetadata/v1/instance/"
    "service-accounts/default/token"
)


def fetch_metadata_access_token(
    *,
    opener: Callable[..., Any] | None = None,
    timeout: float = 10.0,
) -> str:
    """Obtain an OAuth2 access token from the GCE/Vertex AI metadata server."""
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
    """Download objects under ``gcs_prefix`` to ``local_dir``."""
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
    opener: Callable[..., Any] | None = None,
    retries: int = 3,
    timeout: float = 120.0,
) -> str:
    """Upload a single file to GCS via JSON media upload API with retries."""
    open_fn = opener or urllib.request.urlopen
    data = local_path.read_bytes()
    content_type = (
        "application/json"
        if local_path.suffix == ".json"
        else "application/octet-stream"
    )
    encoded_name = urllib.parse.quote(object_name, safe="")
    url = (
        f"https://storage.googleapis.com/upload/storage/v1/b/{bucket}/o"
        f"?uploadType=media&name={encoded_name}"
    )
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
            return f"gs://{bucket}/{object_name}"
        except (urllib.error.URLError, OSError) as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(2.0**attempt)
    raise RuntimeError(
        f"Failed to upload {local_path.name} to gs://{bucket}/{object_name}: {last_err}"
    )


def upload_directory_to_gcs(
    local_dir: Path,
    gcs_prefix: str,
    *,
    access_token: str,
    opener: Callable[..., Any] | None = None,
) -> list[str]:
    """Upload all files under ``local_dir`` to ``gcs_prefix``."""
    files = sorted(p for p in local_dir.rglob("*") if p.is_file())
    bucket, prefix = parse_gcs_uri(gcs_prefix)
    uploaded: list[str] = []
    for path in files:
        rel = path.relative_to(local_dir).as_posix()
        obj_name = f"{prefix}/{rel}" if prefix else rel
        uploaded.append(
            upload_file_to_gcs(
                path,
                bucket,
                obj_name,
                access_token=access_token,
                opener=opener,
            )
        )
    return uploaded


def _sha256_file(path: Path) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of ``path``."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _active_outcome_column(outcomes: pd.DataFrame, preferred: str) -> str:
    """Select ``preferred`` outcome column when populated, otherwise fall back to ``rmse``."""
    if preferred in outcomes.columns and outcomes[preferred].notna().any():
        return preferred
    if "rmse" in outcomes.columns and outcomes["rmse"].notna().any():
        return "rmse"
    raise RuntimeError(f"Neither {preferred!r} nor 'rmse' has finite observations")


def train_and_validate_regime(
    regime: str,
    estate_dir: Path,
    out_dir: Path,
    *,
    outcome: str = "nrmse",
    seeds: Sequence[int] = (0, 1, 2),
    max_iter: int = 200,
    train_cnn: bool = False,
    cnn_max_epochs: int = 120,
) -> dict[str, Any]:
    """Run Stage E2-E4a training, validation scoring, and H4 envelope calibration."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train_frame = load_ladder_frame(
        estate_dir,
        splits=("train",),
        require_pairs=train_cnn,
        include_schema_08_columns=True,
    )
    val_frame = load_ladder_frame(
        estate_dir,
        splits=("validation",),
        require_pairs=train_cnn,
        include_schema_08_columns=True,
    )
    if len(train_frame.keys) == 0 or len(val_frame.keys) == 0:
        raise RuntimeError(
            f"Estate {regime!r} requires non-empty train and validation splits "
            f"(got train={len(train_frame.keys)}, val={len(val_frame.keys)})"
        )

    target_col = _active_outcome_column(train_frame.outcomes, outcome)

    # 1. Fit multi-seed QuantileBoostedModel ensemble on train split ONLY
    models: list[QuantileBoostedModel] = []
    q50_preds: list[np.ndarray] = []
    q90_preds: list[np.ndarray] = []
    q10_preds: list[np.ndarray] = []
    for seed in seeds:
        model = QuantileBoostedModel.fit(
            train_frame,
            outcome=target_col,
            quantiles=(0.1, 0.5, 0.9),
            max_iter=max_iter,
            random_state=seed,
            include_schema_08=True,
        )
        models.append(model)
        preds = model.predict_quantiles(val_frame)
        q10_preds.append(preds["q10"].to_numpy(dtype=float))
        q50_preds.append(preds["q50"].to_numpy(dtype=float))
        q90_preds.append(preds["q90"].to_numpy(dtype=float))

    q10_mean = np.mean(np.vstack(q10_preds), axis=0)
    q50_mean = np.mean(np.vstack(q50_preds), axis=0)
    q90_mean = np.mean(np.vstack(q90_preds), axis=0)
    val_y = val_frame.outcomes[target_col].to_numpy(dtype=float)
    finite = np.isfinite(val_y) & np.isfinite(q50_mean) & np.isfinite(q90_mean)

    val_pinball_90 = float(np.mean(pinball_loss(val_y[finite], q90_mean[finite], alpha=0.1)))
    val_pinball_50 = float(np.mean(pinball_loss(val_y[finite], q50_mean[finite], alpha=0.5)))
    val_raw_coverage_90 = float(np.mean(val_y[finite] <= q90_mean[finite]))
    val_mae = float(np.mean(np.abs(val_y[finite] - q50_mean[finite])))

    # Constraint-aware H1 validation comparison (GBDT q50 vs Wave-1 physics rule)
    # Apply physical admissibility mask before picking argmin q50 so GBDT never
    # routes to physically forbidden operators (e.g. non-conservative on flux_extensive).
    constraints = PhysicalConstraints()
    admissible = admissible_row_mask(val_frame, constraints=constraints).to_numpy(dtype=bool)
    penalized_q50 = np.where(admissible, q50_mean, np.inf)
    val_scored = pd.DataFrame(
        {
            "config_id": val_frame.keys["config_id"].to_numpy(),
            "method": val_frame.inputs["method"].to_numpy(),
            "_pred_gbdt_q50": penalized_q50,
        }
    )
    gbdt_choice = (
        val_scored.sort_values("_pred_gbdt_q50")
        .groupby("config_id", sort=False)["method"]
        .first()
    )
    physics_choice = wave1_physics_rule(val_frame, constraints=constraints)
    present_pairs = set(
        zip(
            val_frame.keys["config_id"].to_numpy(),
            val_frame.inputs["method"].to_numpy(),
            strict=True,
        )
    )
    scorable_configs = [
        cid
        for cid in physics_choice.index
        if (cid, str(physics_choice.loc[cid])) in present_pairs
        and cid in gbdt_choice.index
        and (cid, str(gbdt_choice.loc[cid])) in present_pairs
    ]
    if scorable_configs:
        keep_mask = val_frame.keys["config_id"].isin(scorable_configs).to_numpy()
        h1_frame = type(val_frame)(
            keys=val_frame.keys.loc[keep_mask].reset_index(drop=True),
            inputs=val_frame.inputs.loc[keep_mask].reset_index(drop=True),
            outcomes=val_frame.outcomes.loc[keep_mask].reset_index(drop=True),
            splits=val_frame.splits,
        )
        gbdt_eval = score_constrained_choice(
            h1_frame,
            gbdt_choice.loc[scorable_configs],
            outcome=target_col,
            constraints=constraints,
        )
        physics_eval = score_constrained_choice(
            h1_frame,
            physics_choice.loc[scorable_configs],
            outcome=target_col,
            constraints=constraints,
        )
    else:
        gbdt_eval = {"n_configs": 0.0}
        physics_eval = {"n_configs": 0.0}

    # Save pickled GBDT ensemble with SHA-256
    gbdt_path = out_dir / "gbdt_quantile_ensemble.pkl"
    with gbdt_path.open("wb") as fh:
        pickle.dump(
            {
                "regime": regime,
                "outcome": target_col,
                "seeds": tuple(seeds),
                "models": models,
            },
            fh,
        )
    gbdt_sha256 = _sha256_file(gbdt_path)

    # 2. Optional T4 GPU multi-seed CNN training
    cnn_artifacts: list[dict[str, Any]] = []
    if train_cnn:
        pair_map: dict[str, Path] = {}
        pairs_dir = estate_dir / "pairs"
        if pairs_dir.is_dir():
            for nc_path in sorted(pairs_dir.glob("*.nc")):
                pair_map[nc_path.stem] = nc_path
        if pair_map:
            for seed in seeds:
                cnn_model = CnnModel.fit_wave1(
                    train_frame,
                    pair_map,
                    outcome=target_col,
                    seed=seed,
                    max_epochs=cnn_max_epochs,
                    device="auto",
                    include_schema_08=True,
                )
                ckpt_path = out_dir / f"cnn_wave1_seed{seed}.pt"
                cnn_model.save(ckpt_path)
                cnn_artifacts.append(
                    {
                        "seed": seed,
                        "device": str(cnn_model.device),
                        "checkpoint": ckpt_path.name,
                        "sha256": _sha256_file(ckpt_path),
                    }
                )
        else:
            logger.warning("Skipping CNN: no per-case .nc pair files found in %s", pairs_dir)

    # 3. Train-anchored NRMSE tolerance candidates (strictly from train split)
    estate_slug = regime.replace("-", "_")
    try:
        wave1_tol, _ = wave1_nrmse_tolerance(estate_slug, train_frame)
        nrmse_tolerances = [float(x) for x in wave1_tol.levels]
    except Exception as exc:
        logger.warning("Fallback NRMSE tolerance grid for %s: %s", regime, exc)
        nrmse_tolerances = [0.05, 0.15, 0.30]

    # 4. Calibrate 3-part H4 applicability envelope on train + validation families
    numeric_cols = [c for c in LADDER_NUMERIC_INPUTS if c in train_frame.inputs.columns]
    cat_cols = [c for c in LADDER_CATEGORICAL_INPUTS if c in train_frame.inputs.columns]
    n_val_families = int(val_frame.keys["family"].nunique())
    min_cal_families = min(30, max(2, n_val_families))
    ensemble_matrix = np.column_stack(q50_preds)
    envelope = ThreePartApplicabilityEnvelope.fit_and_calibrate(
        train_frame.inputs,
        val_frame.inputs,
        numeric_features=numeric_cols,
        categorical_features=cat_cols,
        calibration_family_ids=val_frame.keys["family"],
        calibration_unit_ids=val_frame.keys["config_id"],
        calibration_ensemble_predictions=ensemble_matrix,
        alpha=0.1,
        min_calibration_families=min_cal_families,
    )
    envelope_path = out_dir / "h4_envelope.json"
    envelope_path.write_text(json.dumps(envelope.to_dict(), indent=2, sort_keys=True) + "\n")
    envelope_sha256 = _sha256_file(envelope_path)

    manifest_path = estate_dir / "manifest.json"
    estate_manifest_sha256 = _sha256_file(manifest_path) if manifest_path.is_file() else None

    report: dict[str, Any] = {
        "regime": regime,
        "outcome": target_col,
        "train_rows": int(len(train_frame.keys)),
        "validation_rows": int(len(val_frame.keys)),
        "train_families": int(train_frame.keys["family"].nunique()),
        "validation_families": n_val_families,
        "estate_manifest_sha256": estate_manifest_sha256,
        "gbdt": {
            "artifact": gbdt_path.name,
            "sha256": gbdt_sha256,
            "seeds": list(seeds),
            "max_iter": max_iter,
            "val_mae": val_mae,
            "val_pinball_50": val_pinball_50,
            "val_pinball_90": val_pinball_90,
            "val_raw_coverage_90": val_raw_coverage_90,
            "val_mean_q10": float(np.mean(q10_mean[finite])),
            "val_mean_q50": float(np.mean(q50_mean[finite])),
            "val_mean_q90": float(np.mean(q90_mean[finite])),
            "constrained_h1_eval": {k: float(v) for k, v in gbdt_eval.items()},
            "physics_rule_h1_eval": {k: float(v) for k, v in physics_eval.items()},
        },
        "cnn_artifacts": cnn_artifacts,
        "recommended_e4b_nrmse_tolerances": nrmse_tolerances,
        "h4_envelope": {
            "artifact": envelope_path.name,
            "sha256": envelope_sha256,
            "min_calibration_families": min_cal_families,
        },
    }
    report_path = out_dir / "e2_validation_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for the Stage E2-E4a training runner."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--regime",
        required=True,
        choices=DEFAULT_REGIMES,
        help="Wave-1 regime to train and validate.",
    )
    parser.add_argument(
        "--gcs-bucket",
        default=os.environ.get("TERRAROUTE_WAVE1_BUCKET", DEFAULT_BUCKET),
        help="GCS bucket holding estates/wave1/<regime>/ and models/wave1/<regime>/.",
    )
    parser.add_argument(
        "--local-estate-dir",
        type=Path,
        default=None,
        help="Read estate from a local directory instead of downloading from GCS.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Local output directory for trained models & validation reports.",
    )
    parser.add_argument("--outcome", default="nrmse")
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument("--train-cnn", action="store_true")
    parser.add_argument("--cnn-max-epochs", type=int, default=120)
    parser.add_argument("--skip-upload", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute Stage E2-E4a training, validation scoring, H4 calibration, and upload.

    Args:
        argv: Optional CLI argument list; defaults to ``sys.argv[1:]`` when ``None``.

    Returns:
        Process exit code (``0`` on success).
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = build_parser().parse_args(argv)
    started_at = datetime.now(UTC).isoformat()

    access_token: str | None = None
    if args.local_estate_dir is None or not args.skip_upload:
        access_token = fetch_metadata_access_token()

    if args.local_estate_dir is not None:
        estate_dir = args.local_estate_dir
    else:
        assert access_token is not None
        estate_dir = Path(f"/tmp/terraroute-e2-data/{args.regime}")
        gcs_estate = f"{args.gcs_bucket.rstrip('/')}/estates/wave1/{args.regime}"
        logger.info("Downloading %s -> %s", gcs_estate, estate_dir)
        files = download_gcs_prefix(
            gcs_estate,
            estate_dir,
            access_token=access_token,
            include_pairs=args.train_cnn,
        )
        logger.info("Downloaded %d estate files", len(files))

    out_dir = args.out_dir or Path(f"/tmp/terraroute-e2-models/{args.regime}")
    report = train_and_validate_regime(
        args.regime,
        estate_dir,
        out_dir,
        outcome=args.outcome,
        max_iter=args.max_iter,
        train_cnn=args.train_cnn,
        cnn_max_epochs=args.cnn_max_epochs,
    )
    report["started_at_utc"] = started_at
    report["finished_at_utc"] = datetime.now(UTC).isoformat()
    (out_dir / "e2_validation_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )

    if not args.skip_upload:
        # Always refresh metadata OAuth2 token right before upload (60-minute TTL).
        upload_token = fetch_metadata_access_token()
        gcs_models = f"{args.gcs_bucket.rstrip('/')}/models/wave1/{args.regime}"
        uploaded = upload_directory_to_gcs(out_dir, gcs_models, access_token=upload_token)
        report["gcs_models_prefix"] = gcs_models
        report["uploaded_objects"] = len(uploaded)
        (out_dir / "e2_validation_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n"
        )
        bucket, prefix = parse_gcs_uri(gcs_models)
        upload_file_to_gcs(
            out_dir / "e2_validation_report.json",
            bucket,
            f"{prefix}/e2_validation_report.json",
            access_token=upload_token,
        )
        logger.info("Uploaded %d model/validation artifacts to %s", len(uploaded), gcs_models)

    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
