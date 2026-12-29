"""Unit, BDD, integration, and regression tests for Stage E4b preregistration freezer.

Covers ``scripts/freeze_wave1_e4b_preregistration.py``:
- Structured bounded JSON logging with ``RotatingFileHandler`` and zero token leakage.
- Fail-closed anti-leakage checks rejecting any held-out ``test`` row or confirmatory stamp.
- Validation gate and minimum calibration-family (``K >= 30``) checks.
- End-to-end offline freeze, canonical SHA-256 verification, ``cross_check_wave1``, and
  ``sha256sum -c`` parity in ``tmp_path`` without modifying Study 1 records.
- GCS HTTP metadata/report download integration via injected fake opener.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from terraroute.study import preregistration
from terraroute.study.confirmatory_wave1 import Study1ImmutabilityError
from terraroute.study.features.frame import SPLIT_SALT
from terraroute.study.holdout_wave1 import WAVE1_PRODUCTS, load_frozen_wave1

REPO_ROOT = Path(__file__).resolve().parents[1]
HOLDOUT_DIR = REPO_ROOT / "data" / "holdout"
SCRIPT_PATH = REPO_ROOT / "scripts" / "freeze_wave1_e4b_preregistration.py"


def _load_freezer_module() -> Any:
    """Import ``scripts/freeze_wave1_e4b_preregistration.py`` dynamically."""
    if not SCRIPT_PATH.is_file():
        raise FileNotFoundError(f"Missing script under test: {SCRIPT_PATH}")
    spec = importlib.util.spec_from_file_location("freeze_wave1_e4b_preregistration", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _FakeHttpResponse(io.BytesIO):
    """Minimal context-manager HTTP response stub for stdlib ``urllib``."""

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def _calibration_family_names(prefix: str, target_cal_count: int = 34) -> list[str]:
    """Generate deterministic family IDs whose ``assign_split`` yields >= target_cal_count."""
    from terraroute.study.features.frame import assign_split

    cal_fams: list[str] = []
    other_fams: list[str] = []
    idx = 0
    while len(cal_fams) < target_cal_count or len(other_fams) < 60:
        fam = f"{prefix}-fam-{idx:04d}"
        if assign_split(fam) == "calibration":
            if len(cal_fams) < target_cal_count:
                cal_fams.append(fam)
        elif len(other_fams) < 60:
            other_fams.append(fam)
        idx += 1
    return [*other_fams, *cal_fams]


def _stage_synthetic_e1_and_e2_artifacts(
    base_dir: Path,
    *,
    cal_families_per_estate: int = 34,
) -> tuple[Path, Path, dict[str, str]]:
    """Create synthetic Stage E1 estate manifests/indices and Stage E2-E4a model reports."""
    estates_dir = base_dir / "estates"
    models_dir = base_dir / "models"
    manifest_hashes: dict[str, str] = {}

    tolerances_map = {
        "tier_a_v2": [0.28, 0.44, 0.63],
        "mrms": [0.05, 0.15, 0.30],
        "stage4": [0.0048, 0.21, 0.39],
        "hrrr": [0.024, 0.20, 0.34],
        "mur_sst": [0.0099, 0.032, 0.075],
    }

    for estate in WAVE1_PRODUCTS:
        slug = estate.replace("_", "-")
        est_sub = estates_dir / slug
        mod_sub = models_dir / slug
        est_sub.mkdir(parents=True, exist_ok=True)
        mod_sub.mkdir(parents=True, exist_ok=True)

        manifest_payload = {
            "sweep_id": f"wave1-{slug}",
            "schema_version": "0.8",
            "n_configs": 200,
            "n_methods": 3,
            "n_label_rows": 600,
        }
        manifest_path = est_sub / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest_payload, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        manifest_hashes[estate] = manifest_sha

        families = _calibration_family_names(slug, target_cal_count=cal_families_per_estate)
        event_index = {
            f"{slug}-cfg-{idx:04d}": {"estate": estate, "family": fam}
            for idx, fam in enumerate(families)
        }
        (est_sub / "event_index.json").write_text(
            json.dumps(event_index, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        gbdt_bytes = f"gbdt-ensemble-{slug}".encode()
        gbdt_path = mod_sub / "gbdt_quantile_ensemble.pkl"
        gbdt_path.write_bytes(gbdt_bytes)
        gbdt_sha = hashlib.sha256(gbdt_bytes).hexdigest()

        env_payload = {"schema_version": "terraroute-h4-envelope/1", "regime": slug, "alpha": 0.1}
        env_path = mod_sub / "h4_envelope.json"
        env_path.write_text(json.dumps(env_payload, sort_keys=True) + "\n", encoding="utf-8")
        env_sha = hashlib.sha256(env_path.read_bytes()).hexdigest()

        report = {
            "regime": slug,
            "outcome": "nrmse",
            "train_rows": 900,
            "validation_rows": 300,
            "train_families": 90,
            "validation_families": 32,
            "calibration_families": cal_families_per_estate,
            "estate_manifest_sha256": manifest_sha,
            "started_at_utc": "2026-12-28T21:00:00+00:00",
            "finished_at_utc": "2026-12-29T00:06:10+00:00",
            "gbdt": {
                "artifact": "gbdt_quantile_ensemble.pkl",
                "sha256": gbdt_sha,
                "seeds": [0, 1, 2],
                "max_iter": 200,
                "val_mae": 0.031,
                "val_mean_q10": 0.04,
                "val_mean_q50": 0.12,
                "val_mean_q90": 0.18,
                "val_pinball_50": 0.016,
                "val_pinball_90": 0.011,
                "val_raw_coverage_90": 0.89,
                "constrained_h1_eval": {"mean_nrmse": 0.06, "mean_regret": 0.0003},
            },
            "h4_envelope": {
                "artifact": "h4_envelope.json",
                "sha256": env_sha,
                "min_calibration_families": 30,
            },
            "recommended_e4b_nrmse_tolerances": tolerances_map[estate],
        }
        (mod_sub / "e2_validation_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    return estates_dir, models_dir, manifest_hashes


def test_structured_logger_rotates_and_never_leaks_tokens(tmp_path: Path) -> None:
    """Unit: structured JSON logging writes bounded rotated logs without secrets."""
    freezer = _load_freezer_module()
    log_path = tmp_path / "logs" / "e4b.jsonl"
    log = freezer.configure_structured_logging(
        logger_name="terraroute.test.e4b",
        log_file=log_path,
        correlation_id="corr-e4b-001",
    )
    freezer.log_event(
        log,
        "e4b_preflight_checked",
        correlation_id="corr-e4b-001",
        estates_count=5,
        access_token="ya29.super-secret-token",
    )
    content = log_path.read_text(encoding="utf-8").strip()
    assert "ya29.super-secret-token" not in content
    record = json.loads(content)
    assert record["event"] == "e4b_preflight_checked"
    assert record["correlation_id"] == "corr-e4b-001"
    assert record["estates_count"] == 5
    assert record["severity"] == "INFO"


def test_bdd_end_to_end_offline_freeze_verifies_all_pins(tmp_path: Path) -> None:
    """BDD: Given verified E0 holdout + E1/E2-E4a reports, When frozen, Then E4b verifies."""
    freezer = _load_freezer_module()
    estates_dir, models_dir, manifest_hashes = _stage_synthetic_e1_and_e2_artifacts(tmp_path)
    out_dir = tmp_path / "preregistration"

    rc = freezer.main(
        [
            "--holdout-dir",
            str(HOLDOUT_DIR),
            "--local-estates-dir",
            str(estates_dir),
            "--local-models-dir",
            str(models_dir),
            "--out-dir",
            str(out_dir),
            "--prepared",
            "2026-12-29",
        ]
    )
    assert rc == 0

    frozen_json = out_dir / preregistration.WAVE1_FILE_NAME
    frozen_sha = out_dir / preregistration.WAVE1_HASH_NAME
    assert frozen_json.is_file()
    assert frozen_sha.is_file()

    loaded = preregistration.load_frozen_wave1_preregistration(out_dir)
    assert loaded.schema_version == preregistration.WAVE1_SCHEMA
    assert loaded.validation_gate.stage == "E4b"
    assert loaded.validation_gate.validation_status == "completed"
    assert loaded.validation_gate.calibration_started is False
    assert loaded.holdout_wave1_sha256 == load_frozen_wave1(HOLDOUT_DIR).sha256()
    assert loaded.split.salt == SPLIT_SALT

    preregistration.cross_check_wave1(
        loaded,
        holdout_dir=HOLDOUT_DIR,
        estates_hashes=manifest_hashes,
        models_dir=models_dir,
    )

    if shutil.which("sha256sum") is not None:
        proc = subprocess.run(
            ["sha256sum", "-c", preregistration.WAVE1_HASH_NAME],
            cwd=out_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0
        assert proc.stdout.strip() == f"{preregistration.WAVE1_FILE_NAME}: OK"


def test_bdd_dry_run_validates_without_writing_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """BDD: Given --dry-run, When invoked, Then SHA-256 summary prints and disk stays clean."""
    freezer = _load_freezer_module()
    estates_dir, models_dir, _ = _stage_synthetic_e1_and_e2_artifacts(tmp_path)
    out_dir = tmp_path / "dry_prereg"

    rc = freezer.main(
        [
            "--holdout-dir",
            str(HOLDOUT_DIR),
            "--local-estates-dir",
            str(estates_dir),
            "--local-models-dir",
            str(models_dir),
            "--out-dir",
            str(out_dir),
            "--prepared",
            "2026-12-29",
            "--dry-run",
        ]
    )
    assert rc == 0
    assert not out_dir.exists()
    summary = json.loads(capsys.readouterr().out)
    assert summary["dry_run"] is True
    assert len(summary["preregistration_sha256"]) == 64


def test_anti_leakage_refuses_reports_or_estates_touching_held_out_test_rows(
    tmp_path: Path,
) -> None:
    """Regression: Any E2 report or estate carrying test rows or confirmatory stamp fails closed."""
    freezer = _load_freezer_module()
    estates_dir, models_dir, _ = _stage_synthetic_e1_and_e2_artifacts(tmp_path)

    # Inject forbidden held-out test row count into one validation report.
    bad_report_path = models_dir / "hrrr" / "e2_validation_report.json"
    bad_report = json.loads(bad_report_path.read_text(encoding="utf-8"))
    bad_report["test_rows"] = 120
    bad_report_path.write_text(json.dumps(bad_report), encoding="utf-8")

    with pytest.raises(preregistration.PreregistrationError, match="held-out|test"):
        freezer.assemble_and_freeze_e4b(
            holdout_dir=HOLDOUT_DIR,
            out_dir=tmp_path / "out_leak",
            local_estates_dir=estates_dir,
            local_models_dir=models_dir,
        )


def test_refuses_undersized_calibration_families_and_tampered_models(tmp_path: Path) -> None:
    """Regression: Estates with < 30 calibration families or tampered model bytes fail closed."""
    freezer = _load_freezer_module()
    estates_dir, models_dir, _ = _stage_synthetic_e1_and_e2_artifacts(
        tmp_path / "undersized", cal_families_per_estate=12
    )
    with pytest.raises(preregistration.PreregistrationError, match="30"):
        freezer.assemble_and_freeze_e4b(
            holdout_dir=HOLDOUT_DIR,
            out_dir=tmp_path / "out_small",
            local_estates_dir=estates_dir,
            local_models_dir=models_dir,
        )

    # Valid family count, but tampered GBDT pickle bytes on disk.
    est_ok, mod_ok, _ = _stage_synthetic_e1_and_e2_artifacts(
        tmp_path / "tampered", cal_families_per_estate=34
    )
    (mod_ok / "mrms" / "gbdt_quantile_ensemble.pkl").write_bytes(b"corrupted-bytes")
    with pytest.raises(preregistration.PreregistrationError, match="sha256"):
        freezer.assemble_and_freeze_e4b(
            holdout_dir=HOLDOUT_DIR,
            out_dir=tmp_path / "out_tampered",
            local_estates_dir=est_ok,
            local_models_dir=mod_ok,
        )


def test_freeze_once_and_study1_immutability_guards(tmp_path: Path) -> None:
    """Regression: Refuses overwriting frozen E4b record and refuses Study 1 directories."""
    freezer = _load_freezer_module()
    estates_dir, models_dir, _ = _stage_synthetic_e1_and_e2_artifacts(tmp_path)

    for forbidden in (
        tmp_path / "data" / "holdout",
        tmp_path / "data" / "confirmatory",
    ):
        with pytest.raises(Study1ImmutabilityError):
            freezer.assemble_and_freeze_e4b(
                holdout_dir=HOLDOUT_DIR,
                out_dir=forbidden,
                local_estates_dir=estates_dir,
                local_models_dir=models_dir,
            )

    out_dir = tmp_path / "frozen_once"
    freezer.assemble_and_freeze_e4b(
        holdout_dir=HOLDOUT_DIR,
        out_dir=out_dir,
        local_estates_dir=estates_dir,
        local_models_dir=models_dir,
    )
    with pytest.raises(FileExistsError):
        freezer.assemble_and_freeze_e4b(
            holdout_dir=HOLDOUT_DIR,
            out_dir=out_dir,
            local_estates_dir=estates_dir,
            local_models_dir=models_dir,
        )


def test_gcs_report_fetch_integration_via_injected_opener(tmp_path: Path) -> None:
    """Integration: Fetches E2 reports and E1 manifests/event_index from GCS via HTTP opener."""
    freezer = _load_freezer_module()
    estates_dir, models_dir, _ = _stage_synthetic_e1_and_e2_artifacts(tmp_path / "staged")

    object_bytes: dict[str, bytes] = {}
    for estate in WAVE1_PRODUCTS:
        slug = estate.replace("_", "-")
        object_bytes[f"models/wave1/{slug}/e2_validation_report.json"] = (
            models_dir / slug / "e2_validation_report.json"
        ).read_bytes()
        object_bytes[f"estates/wave1/{slug}/manifest.json"] = (
            estates_dir / slug / "manifest.json"
        ).read_bytes()
        object_bytes[f"estates/wave1/{slug}/event_index.json"] = (
            estates_dir / slug / "event_index.json"
        ).read_bytes()

    def fake_opener(req: Any, timeout: float = 30.0) -> _FakeHttpResponse:
        url = req.full_url
        if "metadata.google.internal" in url:
            return _FakeHttpResponse(json.dumps({"access_token": "tok-e4b"}).encode("utf-8"))
        for obj_key, payload in object_bytes.items():
            encoded = obj_key.replace("/", "%2F")
            if encoded in url and "alt=media" in url:
                return _FakeHttpResponse(payload)
        raise AssertionError(f"Unexpected URL requested: {url}")

    out_dir = tmp_path / "gcs_frozen"
    doc = freezer.assemble_and_freeze_e4b(
        holdout_dir=HOLDOUT_DIR,
        out_dir=out_dir,
        models_gcs_prefix="gs://av-terraroute-wave1-data/models/wave1",
        estates_gcs_prefix="gs://av-terraroute-wave1-data/estates/wave1",
        opener=fake_opener,
    )
    assert doc.validation_gate.stage == "E4b"
    assert preregistration.load_frozen_wave1_preregistration(out_dir) == doc


def test_e4b_freeze_includes_satellite_swath_regime_cleanly(tmp_path: Path) -> None:
    """Integration: Stage E4b freezes all 5 E0 products plus satellite_swath when staged."""
    freezer = _load_freezer_module()
    assert "satellite-swath" in freezer.DEFAULT_REGIMES
    estates_dir, models_dir, manifest_hashes = _stage_synthetic_e1_and_e2_artifacts(tmp_path)

    # Add synthetic satellite-swath estate & model artifacts with >= 40 calibration families.
    sat_est = estates_dir / "satellite-swath"
    sat_mod = models_dir / "satellite-swath"
    sat_est.mkdir(parents=True, exist_ok=True)
    sat_mod.mkdir(parents=True, exist_ok=True)
    sat_manifest = sat_est / "manifest.json"
    sat_manifest.write_text(
        json.dumps(
            {
                "sweep_id": "wave1-satellite-swath",
                "schema_version": "0.8",
                "n_configs": 256,
                "n_methods": 3,
                "n_label_rows": 768,
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    sat_sha = hashlib.sha256(sat_manifest.read_bytes()).hexdigest()
    manifest_hashes["satellite_swath"] = sat_sha

    split_lines = ["config_id,family_key,split"]
    for idx in range(44):
        split_lines.append(f"sat-cal-{idx:03d},sat-cal-fam-{idx:03d},calibration")
    (sat_est / "split_assignments.csv").write_text("\n".join(split_lines) + "\n", encoding="utf-8")

    gbdt_bytes = b"gbdt-ensemble-satellite-swath"
    (sat_mod / "gbdt_quantile_ensemble.pkl").write_bytes(gbdt_bytes)
    gbdt_sha = hashlib.sha256(gbdt_bytes).hexdigest()

    env_path = sat_mod / "h4_envelope.json"
    env_path.write_text(
        json.dumps(
            {"schema_version": "terraroute-h4-envelope/1", "regime": "satellite-swath"},
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    env_sha = hashlib.sha256(env_path.read_bytes()).hexdigest()

    sat_report = {
        "regime": "satellite-swath",
        "outcome": "nrmse",
        "train_rows": 384,
        "validation_rows": 132,
        "train_families": 128,
        "validation_families": 44,
        "calibration_families": 44,
        "estate_manifest_sha256": sat_sha,
        "started_at_utc": "2026-12-29T18:00:00+00:00",
        "finished_at_utc": "2026-12-29T18:10:00+00:00",
        "gbdt": {
            "artifact": "gbdt_quantile_ensemble.pkl",
            "sha256": gbdt_sha,
            "seeds": [0, 1, 2],
            "max_iter": 200,
            "val_mae": 0.025,
            "val_mean_q10": 0.03,
            "val_mean_q50": 0.09,
            "val_mean_q90": 0.14,
            "val_pinball_50": 0.012,
            "val_pinball_90": 0.008,
            "val_raw_coverage_90": 0.90,
            "constrained_h1_eval": {"mean_nrmse": 0.05, "mean_regret": 0.0002},
        },
        "h4_envelope": {
            "artifact": "h4_envelope.json",
            "sha256": env_sha,
            "min_calibration_families": 30,
        },
        "recommended_e4b_nrmse_tolerances": [0.04, 0.12, 0.25],
    }
    (sat_mod / "e2_validation_report.json").write_text(
        json.dumps(sat_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    out_dir = tmp_path / "prereg_with_sat"
    doc = freezer.assemble_and_freeze_e4b(
        holdout_dir=HOLDOUT_DIR,
        out_dir=out_dir,
        local_estates_dir=estates_dir,
        local_models_dir=models_dir,
        regimes=freezer.DEFAULT_REGIMES,
        prepared=None,
    )
    estates_frozen = [pin.estate for pin in doc.estates]
    assert "satellite_swath" in estates_frozen
    assert len(estates_frozen) == 6
    preregistration.cross_check_wave1(
        doc,
        holdout_dir=HOLDOUT_DIR,
        estates_hashes=manifest_hashes,
        models_dir=models_dir,
    )
