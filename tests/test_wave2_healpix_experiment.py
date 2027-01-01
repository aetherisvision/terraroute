"""Unit, BDD, and integration tests for the Wave 2A HEALPix confirmatory experiment.

Verifies:
- End-to-end ``--smoke`` execution of ``scripts/run_wave2_healpix_experiment.py``.
- Strict disjointness (zero family leakage) across ``train``, ``validation``,
  ``calibration``, and ``confirmatory`` splits.
- Validation scored parquet schema parity for ``model-metrics`` diagnostics.
- Exact SHA-256 record integrity and zero absolute local workstation paths.
- Zero GPL ``healpy`` imports in the experiment runner.
- Verified ``terraroute.advisor.v1`` bundle reload parity and polar-cap chordal
  vs. boundary-densified area defect summary.
"""

from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from terraroute.advisor_bundle import load_and_verify_advisor_v1_bundle

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_wave2_healpix_experiment.py"


def _load_experiment_module():
    """Import ``scripts/run_wave2_healpix_experiment.py`` dynamically for testing."""
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_wave2_healpix_experiment as exp_mod

    return exp_mod


def test_script_has_zero_gpl_healpy_imports() -> None:
    """Given the MIT/Apache license boundary, the experiment script never imports healpy."""
    assert SCRIPT_PATH.is_file(), f"Expected script at {SCRIPT_PATH}"
    tree = ast.parse(SCRIPT_PATH.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "healpy" not in imported


def test_smoke_experiment_end_to_end_and_zero_leakage(tmp_path: Path) -> None:
    """Given --smoke mode, the runner produces leak-free splits, verified bundle, and record."""
    exp_mod = _load_experiment_module()
    output_dir = tmp_path / "healpix_smoke"
    figure_path = tmp_path / "eda_map_healpix.png"
    record_path = tmp_path / "wave2_healpix_record.json"

    exit_code = exp_mod.main(
        [
            "--smoke",
            "--output-dir",
            str(output_dir),
            "--figure-path",
            str(figure_path),
            "--record-path",
            str(record_path),
        ]
    )
    assert exit_code == 0

    # 1. Estate parquet & strict disjoint family splits
    estate_path = output_dir / "healpix_estate.parquet"
    assert estate_path.is_file()
    estate = pd.read_parquet(estate_path)
    expected_splits = {"train", "validation", "calibration", "confirmatory"}
    assert set(estate["split"].unique()) == expected_splits

    split_families = {
        split: set(grp["family"].unique()) for split, grp in estate.groupby("split")
    }
    split_names = sorted(split_families)
    for i, left in enumerate(split_names):
        for right in split_names[i + 1 :]:
            overlap = split_families[left] & split_families[right]
            assert not overlap, f"Family leakage between {left} and {right}: {overlap}"

    # 4 operators per family configuration
    expected_ops = {
        "ud_grade",
        "bilinear_healpix",
        "healpix_conservative_chordal",
        "healpix_conservative_densified",
    }
    assert set(estate["operator"].unique()) == expected_ops
    assert len(estate) == sum(len(fams) for fams in split_families.values()) * 4

    # 2. Validation scored parquet schema for Leon model-metrics verification
    val_path = output_dir / "healpix_validation_scored.parquet"
    assert val_path.is_file()
    val_df = pd.read_parquet(val_path)
    required_val_cols = {
        "split",
        "regime",
        "family",
        "nrmse",
        "q10",
        "q50",
        "q90",
        "y_high_err",
        "p_high_err",
        "p_baseline_res",
        "y_exceed_q90",
        "p_exceed_q90",
    }
    assert required_val_cols.issubset(set(val_df.columns))
    assert set(val_df["split"].unique()) == {"validation"}
    assert set(val_df["regime"].unique()) == {"healpix"}
    assert np.all(val_df["q10"] >= 0.0)
    assert np.all(val_df["q10"] <= val_df["q50"] + 1e-12)
    assert np.all(val_df["q50"] <= val_df["q90"] + 1e-12)

    # 3. Record JSON & SHA-256 sidecar integrity + zero absolute host paths
    assert record_path.is_file()
    sha_path = Path(f"{record_path}.sha256")
    assert sha_path.is_file()

    record_bytes = record_path.read_bytes()
    actual_sha = hashlib.sha256(record_bytes).hexdigest()
    recorded_sha = sha_path.read_text(encoding="utf-8").strip().split()[0]
    assert actual_sha == recorded_sha

    record_text = record_bytes.decode("utf-8")
    assert ("/" + "Users/") not in record_text
    record = json.loads(record_text)
    assert record["schema_version"] == "terraroute.wave2.healpix.confirmatory.v1"
    assert record["splits"]["counts"]["total_families"] == 24
    assert record["polar_chordal_defect"]["chordal_densify_1_max_defect_frac"] > 0.095
    assert record["polar_chordal_defect"]["densified_8_max_defect_frac"] < 0.003
    assert record["polar_chordal_defect"]["defect_reduction_factor"] > 40.0

    # 4. Advisor v1 bundle reload parity
    bundle_dir = output_dir / "advisor_bundle"
    verified = load_and_verify_advisor_v1_bundle(bundle_dir)
    assert verified.manifest.sha256_digest == record["advisor_bundle"]["manifest_sha256"]

    feature_cols = list(verified.manifest.feature_names)
    conf_df = estate[estate["split"] == "confirmatory"].reset_index(drop=True)
    x_conf = exp_mod.build_feature_matrix(conf_df, feature_cols)
    bundle_preds = verified.predict_calibrated(x_conf)
    assert bundle_preds["q50"].shape == (len(conf_df),)
    assert np.all(np.isfinite(bundle_preds["cqr_upper"]))
    assert bundle_preds["in_envelope"].dtype == np.bool_

    # 5. Publication figure exists and is non-empty PNG
    assert figure_path.is_file()
    png_bytes = figure_path.read_bytes()
    assert len(png_bytes) > 5_000
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
