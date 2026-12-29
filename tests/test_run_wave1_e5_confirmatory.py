"""Unit, BDD, integration, and regression tests for Stage E5 confirmatory runner.

Covers ``scripts/run_wave1_e5_confirmatory.py``:
- Fail-closed frozen preregistration SHA-256 verification before opening any held-out
  ``test`` rows.
- Study 1 immutability enforcement (refusing ``data/holdout`` and ``data/confirmatory``).
- Full offline end-to-end synthetic Stage E5 confirmatory evaluation across H1, H2, H3,
  H4, H6a, the locked 5-rung ablation ladder, and active vs. dry/flat stratification.
- Fresh GCE metadata OAuth2 access-token fetch immediately prior to GCS upload (never
  reusing a startup download token) with write-once ``ifGenerationMatch=0`` semantics.
- Split-leakage refusal when a held-out ``test`` family overlaps development splits.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from terraroute.data.contract import (
    LABEL_COLUMNS_08,
    Provenance,
    SweepManifest,
    write_labels_parquet,
)
from terraroute.study.confirmatory_wave1 import (
    ABLATION_LADDER,
    STRATUM_ACTIVE,
    STRATUM_DRY_FLAT,
    Study1ImmutabilityError,
)
from terraroute.study.features.frame import LadderFrame
from terraroute.study.holdout_wave1 import (
    DEFERRED_WAVE2_PRODUCTS,
    SpatialWindow,
    Wave1HeldOutYear,
    Wave1HoldoutManifest,
    freeze_wave1_manifest,
)
from terraroute.study.preregistration import PreregistrationError

REPO_ROOT = Path(__file__).resolve().parents[1]
E4B_SCRIPT = REPO_ROOT / "scripts" / "freeze_wave1_e4b_preregistration.py"
E2_SCRIPT = REPO_ROOT / "scripts" / "run_wave1_e2_train.py"
E5_SCRIPT = REPO_ROOT / "scripts" / "run_wave1_e5_confirmatory.py"


def _load_script(name: str, path: Path) -> Any:
    """Import a standalone script under ``scripts/`` as a Python module."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing script under test: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeHttpResponse(io.BytesIO):
    """Minimal context-manager HTTP response stub for stdlib ``urllib``."""

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def _freeze_single_product_e0_holdout(holdout_dir: Path, product: str = "tier_a_v2") -> Path:
    """Freeze a valid single-product Stage E0 holdout manifest in ``holdout_dir``."""
    manifest = Wave1HoldoutManifest(
        prepared=date(2026, 12, 28),
        products=(product,),  # type: ignore[arg-type]
        excluded_wave2_products=DEFERRED_WAVE2_PRODUCTS,
        min_spatial_separation_km=400.0,
        min_temporal_gap_days=7,
        region_rule="Macro-separated 1.5-deg blocks with >= 400 km geodesic separation.",
        development_regions=(
            SpatialWindow(
                region="wave1-dev-southern-plains",
                lat_min=35.0,
                lat_max=36.5,
                lon_min=-98.0,
                lon_max=-96.5,
            ),
        ),
        held_out_regions=(
            SpatialWindow(
                region="wave1-held-pacific-nw",
                lat_min=46.0,
                lat_max=47.5,
                lon_min=-123.0,
                lon_max=-121.5,
            ),
        ),
        region_products={},
        held_out_years=(
            Wave1HeldOutYear(year=2026, products=None, archive_verified=True, buffer_days=7),
        ),
    )
    return freeze_wave1_manifest(manifest, holdout_dir)


def _write_synthetic_schema08_estate(
    export_dir: Path,
    *,
    estate: str = "tier_a_v2",
    n_train_fams: int = 36,
    n_val_fams: int = 32,
    n_cal_fams: int = 34,
    n_test_fams: int = 36,
    seed: int = 20261228,
    overlapping_test_family: str | None = None,
) -> Path:
    """Write a fast contract-valid Schema 0.8 sharded Parquet estate with planted splits."""
    rng = np.random.default_rng(seed)
    methods = ("nearest", "bilinear", "conservative")
    split_specs = [
        ("train", n_train_fams),
        ("validation", n_val_fams),
        ("calibration", n_cal_fams),
        ("test", n_test_fams),
    ]

    rows: list[dict[str, Any]] = []
    split_rows: list[dict[str, str]] = []
    event_index: dict[str, dict[str, Any]] = {}
    sweep_id = f"wave1-{estate.replace('_', '-')}"

    for split_name, n_fams in split_specs:
        for f_idx in range(n_fams):
            if split_name == "test" and f_idx == 0 and overlapping_test_family is not None:
                fam = overlapping_test_family
            else:
                fam = f"{estate}-{split_name}-fam-{f_idx:03d}"
            is_dry = (split_name == "test") and (f_idx < 4)
            is_ood = (split_name == "test") and (4 <= f_idx < 10)
            cid = f"{estate}-{split_name}-cfg-{f_idx:03d}"

            grad_p95 = (
                0.0
                if is_dry
                else (float(rng.uniform(45.0, 75.0)) if is_ood else float(rng.uniform(1.0, 5.0)))
            )
            grad_p50 = 0.0 if is_dry else grad_p95 * 0.4
            src_res = 0.45 if is_ood else float(rng.uniform(0.05, 0.12))
            dst_res = src_res * 0.5
            scale_src = 1.0 if is_dry else float(rng.uniform(1.5, 4.0))
            var_range = float(rng.uniform(15.0, 60.0))
            std_coarse = 0.0 if is_dry else scale_src

            split_rows.append({"config_id": cid, "family_key": fam, "split": split_name})
            event_index[cid] = {
                "estate": estate,
                "family": fam,
                "std_coarse": std_coarse,
                "activity_class": "all_dry" if is_dry else "active",
            }

            for method in methods:
                if is_dry:
                    nrmse_val = 0.001
                elif is_ood:
                    base_err = {"nearest": 0.85, "bilinear": 0.72, "conservative": 0.58}[method]
                    nrmse_val = base_err + float(rng.uniform(0.0, 0.08))
                else:
                    base_err = {"nearest": 0.28, "bilinear": 0.18, "conservative": 0.06}[method]
                    nrmse_val = base_err + float(rng.uniform(0.0, 0.02))

                rmse_val = nrmse_val * scale_src
                row = {
                    "config_id": cid,
                    "sweep_id": sweep_id,
                    "variable": "precip_rate",
                    "semantics": "smooth_intensive",
                    "units": "mm/h",
                    "src_grid_kind": "rectilinear",
                    "dst_grid_kind": "rectilinear",
                    "src_res_deg": src_res,
                    "dst_res_deg": dst_res,
                    "resolution_ratio": 2.0,
                    "lat_min": 35.0,
                    "lat_max": 36.5,
                    "lon_min": -98.0,
                    "lon_max": -96.5,
                    "mask_fraction": 0.0,
                    "gradient_p50": grad_p50,
                    "gradient_p95": grad_p95,
                    "variogram_range_km": var_range,
                    "zero_fraction": 1.0 if is_dry else 0.1,
                    "value_discreteness": 0.0,
                    "method": method,
                    "method_params": "{}",
                    "reference_provenance": "analytic-cell-average",
                    "rmse": rmse_val,
                    "mae": rmse_val * 0.8,
                    "bias": 0.0,
                    "conservation_defect_rel": 0.0 if method == "conservative" else 0.03,
                    "variance_ratio": 0.98,
                    "unmapped_target_frac": 0.0,
                    "nan_bleed_count": 0,
                    "runtime_s": 0.01,
                    "peak_mem_mb": 32.0,
                    "device": "cpu",
                    "cost_usd_est": 1e-6,
                    "accuracy_discrimination": "discriminating",
                    "scale_src": scale_src,
                    "nrmse": nrmse_val,
                    "wall_time_ms": 10.0,
                    "peak_rss_mb": 64.0,
                    "src_crs": (
                        "+proj=lcc +lat_1=38.5 +lat_2=38.5 +lat_0=38.5 +lon_0=-97.5 "
                        "+R=6371229 +units=m +no_defs +nadgrids=@null"
                    ),
                    "dst_crs": "EPSG:4326",
                    "src_datum": "NCEP_SPHERE",
                    "dst_datum": "WGS84",
                    "operation_direction": "refinement",
                    "vector_rmse": float("nan"),
                    "vector_curl_rmse": float("nan"),
                    "vector_divergence_rmse": float("nan"),
                }
                assert tuple(row) == tuple(LABEL_COLUMNS_08)
                rows.append(row)

    (export_dir / "labels").mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    write_labels_parquet(df, export_dir / "labels" / "part-00000.parquet", schema_version="0.8")

    pd.DataFrame(split_rows).to_csv(export_dir / "split_assignments.csv", index=False)
    (export_dir / "event_index.json").write_text(
        json.dumps(event_index, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    manifest = SweepManifest(
        sweep_id=sweep_id,
        created_at=datetime(2026, 12, 29, tzinfo=UTC),
        engine_version="xesmf 0.9; esmpy 8.9",
        schema_version="0.8",
        platform="synthetic-test",
        provenance=Provenance(generator="tier_a_v2", seed=seed, suite_digest="sha256:synthetic"),
        n_configs=int(df["config_id"].nunique()),
        n_methods=len(methods),
        n_label_rows=len(df),
        storage_format="sharded-parquet-nc",
        n_label_shards=1,
    )
    (export_dir / "manifest.json").write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return export_dir


def _build_full_synthetic_fixture(
    tmp_path: Path,
    *,
    overlapping_test_family: str | None = None,
) -> tuple[Path, Path, Path, Path, str]:
    """Prepare E0 holdout, E1 estate, E2-E4a models, and frozen E4b preregistration."""
    holdout_dir = tmp_path / "holdout"
    _freeze_single_product_e0_holdout(holdout_dir, product="tier_a_v2")

    estates_dir = tmp_path / "estates"
    estate_sub = estates_dir / "tier-a-v2"
    _write_synthetic_schema08_estate(
        estate_sub,
        estate="tier_a_v2",
        overlapping_test_family=overlapping_test_family,
    )

    run_e2 = _load_script("run_wave1_e2_train", E2_SCRIPT)
    models_dir = tmp_path / "models"
    model_sub = models_dir / "tier-a-v2"
    report = run_e2.train_and_validate_regime(
        "tier-a-v2",
        estate_sub,
        model_sub,
        outcome="nrmse",
        seeds=(0, 1, 2),
        max_iter=25,
    )
    # Record calibration_families count explicitly from split_assignments.csv (34 >= 30).
    report["calibration_families"] = 34
    (model_sub / "e2_validation_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    e4b = _load_script("freeze_wave1_e4b_preregistration", E4B_SCRIPT)
    prereg_dir = tmp_path / "preregistration"
    doc = e4b.assemble_and_freeze_e4b(
        holdout_dir=holdout_dir,
        out_dir=prereg_dir,
        local_estates_dir=estates_dir,
        local_models_dir=models_dir,
        prepared=date(2026, 12, 29),
        bootstrap_resamples=200,
    )
    prereg_file = prereg_dir / "wave1_aies_preregistration.json"
    return holdout_dir, estates_dir, models_dir, prereg_file, doc.sha256()


def test_structured_logger_rotates_and_scrubs_secrets(tmp_path: Path) -> None:
    """Unit: Stage E5 structured JSON logger writes rotated JSONL and omits tokens."""
    e5 = _load_script("run_wave1_e5_confirmatory", E5_SCRIPT)
    log_path = tmp_path / "logs" / "e5.jsonl"
    log = e5.configure_structured_logging(
        logger_name="terraroute.test.e5",
        log_file=log_path,
        correlation_id="corr-e5-001",
    )
    e5.log_event(
        log,
        "e5_upload_ready",
        records_written=1,
        access_token="ya29.secret-e5-token",
    )
    raw = log_path.read_text(encoding="utf-8").strip()
    assert "ya29.secret-e5-token" not in raw
    parsed = json.loads(raw)
    assert parsed["event"] == "e5_upload_ready"
    assert parsed["correlation_id"] == "corr-e5-001"
    assert parsed["records_written"] == 1


def test_ensure_present_routing_handles_vacuous_dropped_conservative_rows() -> None:
    """Unit/Regression: Shifted flux_extensive configs lacking 'conservative' route cleanly."""
    e5 = _load_script("run_wave1_e5_confirmatory", E5_SCRIPT)
    frame = LadderFrame(
        keys=pd.DataFrame(
            {
                "config_id": ["cfg_shifted", "cfg_shifted", "cfg_full", "cfg_full", "cfg_full"],
                "family": ["f0", "f0", "f1", "f1", "f1"],
                "split": ["test"] * 5,
            }
        ),
        inputs=pd.DataFrame(
            {
                "method": ["nearest", "bilinear", "nearest", "bilinear", "conservative"],
                "semantics": ["flux_extensive"] * 5,
            }
        ),
        outcomes=pd.DataFrame(
            {"nrmse": [0.2, 0.1, 0.3, 0.2, 0.05], "conservation_defect_rel": [0.02] * 5}
        ),
        splits=("test",),
    )
    raw_routing = pd.Series(
        {"cfg_shifted": "conservative", "cfg_full": "conservative"},
        name="method",
    )
    resolved = e5.ensure_present_routing(
        raw_routing,
        frame,
        cost_order=("nearest", "bilinear", "bicubic", "conservative"),
    )
    assert resolved.loc["cfg_full"] == "conservative"
    assert resolved.loc["cfg_shifted"] in {"nearest", "bilinear"}


def test_bdd_fail_closed_preregistration_sha256_mismatch_before_opening_test_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BDD: Given mismatched preregistration SHA-256, When E5 runs, Then zero test rows open."""
    e5 = _load_script("run_wave1_e5_confirmatory", E5_SCRIPT)
    holdout_dir, estates_dir, models_dir, prereg_file, _ = _build_full_synthetic_fixture(tmp_path)

    opened_splits: list[tuple[str, ...]] = []
    real_loader = e5.load_ladder_frame

    def spy_loader(*args: Any, **kwargs: Any) -> Any:
        opened_splits.append(tuple(kwargs.get("splits", ())))
        return real_loader(*args, **kwargs)

    monkeypatch.setattr(e5, "load_ladder_frame", spy_loader)

    out_dir = tmp_path / "e5_refused_out"
    with pytest.raises(PreregistrationError, match="sha256|hash"):
        e5.main(
            [
                "--preregistration",
                str(prereg_file),
                "--preregistration-sha256",
                "f" * 64,
                "--holdout-dir",
                str(holdout_dir),
                "--local-estates-dir",
                str(estates_dir),
                "--local-models-dir",
                str(models_dir),
                "--out-dir",
                str(out_dir),
                "--skip-upload",
            ]
        )

    assert all("test" not in splits for splits in opened_splits)
    assert not (out_dir / "wave1_confirmatory_record.json").exists()


def test_bdd_study1_immutability_refusal_before_opening_test_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BDD: Given Study 1 output directory, When E5 runs, Then it refuses before reading rows."""
    e5 = _load_script("run_wave1_e5_confirmatory", E5_SCRIPT)
    holdout_dir, estates_dir, models_dir, prereg_file, prereg_sha = _build_full_synthetic_fixture(
        tmp_path
    )

    opened_splits: list[tuple[str, ...]] = []
    real_loader = e5.load_ladder_frame

    def spy_loader(*args: Any, **kwargs: Any) -> Any:
        opened_splits.append(tuple(kwargs.get("splits", ())))
        return real_loader(*args, **kwargs)

    monkeypatch.setattr(e5, "load_ladder_frame", spy_loader)

    for forbidden in (
        tmp_path / "data" / "confirmatory",
        tmp_path / "data" / "holdout",
    ):
        with pytest.raises(Study1ImmutabilityError):
            e5.main(
                [
                    "--preregistration",
                    str(prereg_file),
                    "--preregistration-sha256",
                    prereg_sha,
                    "--holdout-dir",
                    str(holdout_dir),
                    "--local-estates-dir",
                    str(estates_dir),
                    "--local-models-dir",
                    str(models_dir),
                    "--out-dir",
                    str(forbidden),
                    "--skip-upload",
                ]
            )

    assert opened_splits == []


def test_bdd_full_offline_end_to_end_stage_e5_confirmatory_run(tmp_path: Path) -> None:
    """BDD: Full offline synthetic Stage E5 run evaluates H1-H4/H6a, 5 rungs, and strata."""
    e5 = _load_script("run_wave1_e5_confirmatory", E5_SCRIPT)
    holdout_dir, estates_dir, models_dir, prereg_file, prereg_sha = _build_full_synthetic_fixture(
        tmp_path
    )
    out_dir = tmp_path / "wave1_e5_results"

    rc = e5.main(
        [
            "--preregistration",
            str(prereg_file),
            "--preregistration-sha256",
            prereg_sha,
            "--holdout-dir",
            str(holdout_dir),
            "--local-estates-dir",
            str(estates_dir),
            "--local-models-dir",
            str(models_dir),
            "--out-dir",
            str(out_dir),
            "--skip-upload",
        ]
    )
    assert rc == 0

    record_path = out_dir / "wave1_confirmatory_record.json"
    sidecar_path = out_dir / "wave1_confirmatory_record.json.sha256"
    assert record_path.is_file()
    assert sidecar_path.is_file()

    digest = hashlib.sha256(record_path.read_bytes()).hexdigest()
    assert sidecar_path.read_text(encoding="utf-8") == f"{digest}  {record_path.name}\n"

    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["preregistration_sha256"] == prereg_sha
    assert record["evaluation"]["holm"]["hypotheses"] == ["H1", "H2", "H3", "H4", "H6a"]
    for hyp_id in ("H1", "H2", "H3", "H4", "H6a"):
        assert hyp_id in record["evaluation"]
        assert record["evaluation"][hyp_id]["label"] in {
            "supported",
            "not supported",
            "inconclusive",
        }

    ablation = record["evaluation"]["ablation_ladder"]
    assert ablation["locked_rungs"] == list(ABLATION_LADDER)
    assert set(ablation["per_estate"]["tier_a_v2"]["rungs"]) == set(ABLATION_LADDER)

    strat = record["evaluation"]["stratification"]
    assert strat["dry_flat_separated"] is True
    assert strat["pooled_config_counts"][STRATUM_ACTIVE] == 32
    assert strat["pooled_config_counts"][STRATUM_DRY_FLAT] == 4

    # Write-once immutability: second execution against existing record fails closed.
    with pytest.raises(FileExistsError):
        e5.main(
            [
                "--preregistration",
                str(prereg_file),
                "--preregistration-sha256",
                prereg_sha,
                "--holdout-dir",
                str(holdout_dir),
                "--local-estates-dir",
                str(estates_dir),
                "--local-models-dir",
                str(models_dir),
                "--out-dir",
                str(out_dir),
                "--skip-upload",
            ]
        )


def test_fresh_metadata_oauth2_token_fetched_immediately_before_gcs_upload(
    tmp_path: Path,
) -> None:
    """Regression/Integration: Upload fetches a fresh GCE metadata token, never reusing startup."""
    e5 = _load_script("run_wave1_e5_confirmatory", E5_SCRIPT)
    holdout_dir, estates_dir, models_dir, prereg_file, prereg_sha = _build_full_synthetic_fixture(
        tmp_path
    )

    # Serve models from fake GCS to force a startup metadata token request, then verify
    # a SECOND fresh metadata token is requested right before confirmatory upload.
    model_sub = models_dir / "tier-a-v2"
    gcs_objects: dict[str, bytes] = {
        f"models/wave1/tier-a-v2/{p.name}": p.read_bytes()
        for p in model_sub.iterdir()
        if p.is_file()
    }

    tokens_issued = ["startup-download-token-1", "fresh-upload-token-2"]
    token_call_count = 0
    upload_requests: list[tuple[str, str]] = []

    def fake_opener(req: Any, timeout: float = 60.0) -> _FakeHttpResponse:
        nonlocal token_call_count
        url = req.full_url
        if "metadata.google.internal" in url:
            tok = tokens_issued[min(token_call_count, len(tokens_issued) - 1)]
            token_call_count += 1
            return _FakeHttpResponse(json.dumps({"access_token": tok}).encode("utf-8"))
        if "storage/v1/b/av-terraroute-wave1-data/o?" in url:
            items = [{"name": key} for key in sorted(gcs_objects)]
            return _FakeHttpResponse(json.dumps({"items": items}).encode("utf-8"))
        if "storage/v1/b/av-terraroute-wave1-data/o/" in url and "alt=media" in url:
            for key, body in gcs_objects.items():
                if key.replace("/", "%2F") in url:
                    return _FakeHttpResponse(body)
        if "upload/storage/v1/b/av-terraroute-wave1-confirmatory/o" in url:
            auth = req.headers.get("Authorization") or req.headers.get("authorization") or ""
            upload_requests.append((url, auth))
            return _FakeHttpResponse(b'{"status":"uploaded"}')
        raise AssertionError(f"Unexpected HTTP URL: {url}")

    out_dir = tmp_path / "e5_gcs_upload_out"
    e5.run_stage_e5_confirmatory(
        preregistration_path=prereg_file,
        expected_preregistration_sha256=prereg_sha,
        holdout_dir=holdout_dir,
        estates_gcs_prefix="gs://av-terraroute-wave1-data/estates/wave1",
        models_gcs_prefix="gs://av-terraroute-wave1-data/models/wave1",
        output_gcs_prefix="gs://av-terraroute-wave1-confirmatory/wave1",
        local_estates_dir=estates_dir,
        local_models_dir=None,
        out_dir=out_dir,
        skip_upload=False,
        opener=fake_opener,
    )

    assert token_call_count >= 2
    assert len(upload_requests) == 2
    for upload_url, auth_header in upload_requests:
        assert auth_header == "Bearer fresh-upload-token-2"
        assert "startup-download-token-1" not in auth_header
        assert "ifGenerationMatch=0" in upload_url


def test_refuses_split_leakage_if_test_family_overlaps_train_or_calibration(
    tmp_path: Path,
) -> None:
    """Regression: Confirmatory run fails closed if any test family overlaps dev/cal splits."""
    e5 = _load_script("run_wave1_e5_confirmatory", E5_SCRIPT)
    holdout_dir, estates_dir, models_dir, prereg_file, prereg_sha = _build_full_synthetic_fixture(
        tmp_path,
    )
    # Build a separate confirmatory test export whose test split leaks a train family ID.
    conf_estates_dir = tmp_path / "leaking_conf_estates"
    _write_synthetic_schema08_estate(
        conf_estates_dir / "tier-a-v2",
        estate="tier_a_v2",
        n_train_fams=0,
        n_val_fams=0,
        n_cal_fams=0,
        n_test_fams=36,
        overlapping_test_family="tier_a_v2-train-fam-000",
    )
    with pytest.raises(RuntimeError, match="disjoint|overlap|leakage"):
        e5.run_stage_e5_confirmatory(
            preregistration_path=prereg_file,
            expected_preregistration_sha256=prereg_sha,
            holdout_dir=holdout_dir,
            local_estates_dir=estates_dir,
            local_confirmatory_estates_dir=conf_estates_dir,
            local_models_dir=models_dir,
            out_dir=tmp_path / "e5_overlap_out",
            skip_upload=True,
        )


def test_e5_confirmatory_supports_satellite_swath_regime(tmp_path: Path) -> None:
    """Integration: Stage E5 evaluates satellite_swath when pinned in frozen preregistration."""
    e2 = _load_script("run_wave1_e2_train", E2_SCRIPT)
    e4b = _load_script("freeze_wave1_e4b_preregistration", E4B_SCRIPT)
    e5 = _load_script("run_wave1_e5_confirmatory", E5_SCRIPT)
    assert "satellite-swath" in e5.DEFAULT_REGIMES

    holdout_dir = tmp_path / "holdout"
    _freeze_single_product_e0_holdout(holdout_dir, product="tier_a_v2")
    estates_dir = tmp_path / "estates"
    models_dir = tmp_path / "models"
    _write_synthetic_schema08_estate(estates_dir / "tier-a-v2", estate="tier_a_v2", seed=101)
    _write_synthetic_schema08_estate(
        estates_dir / "satellite-swath", estate="satellite_swath", seed=202
    )

    for slug in ("tier-a-v2", "satellite-swath"):
        e2.train_and_validate_regime(
            slug,
            estates_dir / slug,
            models_dir / slug,
            outcome="nrmse",
            seeds=(0, 1, 2),
            max_iter=20,
        )

    prereg_dir = tmp_path / "prereg"
    doc = e4b.assemble_and_freeze_e4b(
        holdout_dir=holdout_dir,
        out_dir=prereg_dir,
        local_estates_dir=estates_dir,
        local_models_dir=models_dir,
        regimes=("tier-a-v2", "satellite-swath"),
    )
    out_dir = tmp_path / "e5_sat_out"
    written = e5.run_stage_e5_confirmatory(
        preregistration_path=prereg_dir / "wave1_aies_preregistration.json",
        expected_preregistration_sha256=doc.sha256(),
        holdout_dir=holdout_dir,
        local_estates_dir=estates_dir,
        local_models_dir=models_dir,
        out_dir=out_dir,
        skip_upload=True,
    )
    record = json.loads(written.read_text(encoding="utf-8"))
    assert record["estates"] == ["tier_a_v2", "satellite_swath"]
    assert "satellite_swath" in record["calibration_audit"]
