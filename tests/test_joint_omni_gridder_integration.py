"""TDD unit, BDD, integration, and regression tests for the TerraRoute <-> omni-gridder bridge.

Covers:
1. Complete TerraRoute-to-omni-gridder method, quantity-class, OutputFormat::Zarr3,
   RectShardingRequest, and ``OG_NETCDF_HDF5_BACKEND=rust`` schema translation.
2. Fail-closed physical admissibility refusals (non-conservative ``flux_extensive``,
   non-discrete ``categorical``, non-monotone ``bounded_fraction``, unrotated ``vector``
   winds, H4 OOD envelope veto without explicit override, and non-plan-backed sharding).
3. Post-execution verification via ``evaluate_omni_gridder_execution_against_prediction``
   with deterministic SHA-256 provenance.
4. Full offline end-to-end CLI round-trip via ``scripts/run_joint_og_terraroute_test.py``
   generating and verifying ``joint_test_manifest.json`` + ``.sha256`` across all five
   Wave-1 regimes (``hrrr``, ``mrms``, ``stage4``, ``mur-sst``, ``satellite-swath``).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest
from pydantic import ValidationError

from terraroute.integrations import (
    JOINT_CONTRACT_VERSION,
    OG_NETCDF_HDF5_BACKEND_ENV,
    OG_PURE_RUST_HDF5_BACKEND,
    OMNI_GRIDDER_METHODS,
    OMNI_GRIDDER_OUTPUT_FORMATS,
    OMNI_GRIDDER_QUANTITY_CLASSES,
    TERRAROUTE_TO_OG_METHOD,
    AdvisorDecision,
    JointContractError,
    JointExecutionRequest,
    JointVerificationResult,
    RectShardingSpec,
    evaluate_omni_gridder_execution_against_prediction,
    map_semantics_to_og_quantity_class,
    map_terraroute_method_to_og,
    translate_advisor_decision_to_og_request,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER_SCRIPT = REPO_ROOT / "scripts" / "run_joint_og_terraroute_test.py"


def _load_runner_module() -> ModuleType:
    """Import ``scripts/run_joint_og_terraroute_test.py`` as a module for CLI testing."""
    spec = importlib.util.spec_from_file_location("run_joint_og_terraroute_test", RUNNER_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _base_decision(**overrides: object) -> AdvisorDecision:
    """Build a valid baseline Wave-1 advisor decision with optional overrides."""
    payload: dict[str, object] = {
        "config_id": "hrrr_t2m_001",
        "regime": "hrrr",
        "variable": "t2m",
        "method": "bilinear",
        "semantics": "smooth_intensive",
        "src_crs": "EPSG:4326",
        "dst_crs": "EPSG:4326",
        "predicted_q10": 0.012,
        "predicted_q50": 0.024,
        "predicted_q90": 0.041,
        "cqr_upper": 0.048,
        "in_envelope": True,
    }
    payload.update(overrides)
    return AdvisorDecision(**payload)


# ---------------------------------------------------------------------------
# Unit tests: exact omni-gridder wire schema mapping
# ---------------------------------------------------------------------------


def test_every_terraroute_operator_maps_to_valid_og_method() -> None:
    """Every registered TerraRoute operator maps cleanly to an omni-gridder wire method."""
    expected_operators = (
        "nearest",
        "nearest_s2d",
        "kdtree_nearest",
        "mode",
        "largest_area_fraction",
        "bilinear",
        "patch",
        "bicubic",
        "rotated_bilinear",
        "vector_bilinear",
        "conservative",
        "conservative_normed",
        "monotone_conservative",
        "curvilinear_conservative",
        "rotated_conservative",
        "vector_conservative",
        "conservative2",
        "bucket_average",
        "ewa",
        "spherical_harmonic",
        "ud_grade",
        "healpix_conservative",
        "bilinear_healpix",
    )
    for op in expected_operators:
        mapped = map_terraroute_method_to_og(op)
        assert mapped in OMNI_GRIDDER_METHODS
        assert mapped == TERRAROUTE_TO_OG_METHOD[op]

    with pytest.raises(JointContractError, match="unsupported-method"):
        map_terraroute_method_to_og("nonexistent_regridder")


@pytest.mark.parametrize(
    ("semantics", "expected_tr", "expected_og"),
    [
        ("smooth_intensive", "smooth_intensive", "intensive"),
        ("flux_extensive", "flux_extensive", "extensive"),
        ("cell_total", "cell_total", "cell-total"),
        ("bounded_fraction", "bounded_fraction", "intensive"),
        ("categorical", "categorical", "categorical"),
        ("vector", "vector", "intensive"),
        ("intensive", "smooth_intensive", "intensive"),
        ("extensive", "flux_extensive", "extensive"),
    ],
)
def test_quantity_class_mapping_matches_og_wire_vocabulary(
    semantics: str,
    expected_tr: str,
    expected_og: str,
) -> None:
    """Schema 0.8 quantity classes and legacy semantics map to exact omni-gridder wire names."""
    tr_class, og_class = map_semantics_to_og_quantity_class(semantics)
    assert tr_class == expected_tr
    assert og_class == expected_og
    assert og_class in OMNI_GRIDDER_QUANTITY_CLASSES


def test_translate_produces_zarr3_sharded_request_with_rust_hdf5_pin() -> None:
    """Translation emits exact Zarr3, RectShardingRequest, and pure-Rust HDF5 env pin."""
    decision = _base_decision(
        config_id="mrms_precip_001",
        regime="mrms",
        variable="precip_rate",
        method="conservative",
        semantics="flux_extensive",
    )
    sharding = RectShardingSpec(tile_shape=(256, 256), dst_halo=2, max_bytes=64 * 1024 * 1024)
    req = translate_advisor_decision_to_og_request(
        decision,
        output_format="zarr3",
        sharding=sharding,
    )
    assert isinstance(req, JointExecutionRequest)
    assert req.contract_version == JOINT_CONTRACT_VERSION
    assert req.method == "conservative"
    assert req.quantity_class == "extensive"
    assert req.terraroute_quantity_class == "flux_extensive"
    assert req.output_format == "zarr3"
    assert req.output_format in OMNI_GRIDDER_OUTPUT_FORMATS
    assert req.env[OG_NETCDF_HDF5_BACKEND_ENV] == OG_PURE_RUST_HDF5_BACKEND
    assert len(req.provenance_sha256) == 64

    params = req.to_og_job_params()
    assert params["method"] == "conservative"
    assert params["quantity_class"] == "extensive"
    assert params["output_format"] == "zarr3"
    assert params["sharding"] == {
        "tile_shape": [256, 256],
        "dst_halo": 2,
        "max_bytes": 64 * 1024 * 1024,
    }


def test_regression_rect_sharding_rejects_halo_alias_and_tiny_max_bytes() -> None:
    """Regression (og#978 F2): RectShardingRequest forbids 'halo' and max_bytes < 32."""
    with pytest.raises(ValidationError):
        RectShardingSpec.model_validate({"tile_shape": [128, 128], "halo": 1})

    with pytest.raises(ValidationError):
        RectShardingSpec(tile_shape=(128, 128), dst_halo=0, max_bytes=16)

    with pytest.raises(ValidationError):
        RectShardingSpec(tile_shape=(0, 128), dst_halo=0)


def test_regression_refuses_non_rust_hdf5_backend_override() -> None:
    """Regression: extra_env cannot silently downgrade OG_NETCDF_HDF5_BACKEND from rust."""
    decision = _base_decision()
    with pytest.raises(JointContractError, match="hdf5-backend-pin-violation"):
        translate_advisor_decision_to_og_request(
            decision,
            extra_env={OG_NETCDF_HDF5_BACKEND_ENV: "libnetcdf"},
        )


# ---------------------------------------------------------------------------
# BDD tests: fail-closed physical admissibility & H4 envelope veto
# ---------------------------------------------------------------------------


def test_bdd_given_flux_extensive_with_bilinear_when_translated_then_refused() -> None:
    """Given flux_extensive precipitation with bilinear, translation fails closed."""
    decision = _base_decision(
        config_id="stage4_apcp_bad",
        regime="stage4",
        variable="apcp",
        method="bilinear",
        semantics="flux_extensive",
    )
    with pytest.raises(JointContractError, match="inadmissible-non-conservative-flux"):
        translate_advisor_decision_to_og_request(decision)


def test_bdd_given_unrotated_vector_wind_when_translated_then_refused() -> None:
    """Given unrotated scalar winds on vector quantity, translation fails closed."""
    scalar_wind = _base_decision(
        config_id="hrrr_wind_scalar_bad",
        regime="hrrr",
        variable="u10_v10",
        method="scalar_bilinear",
        semantics="vector",
    )
    with pytest.raises(JointContractError, match="inadmissible-unrotated-vector"):
        translate_advisor_decision_to_og_request(scalar_wind)

    grid_rel_unrotated = _base_decision(
        config_id="hrrr_wind_gridrel_bad",
        regime="hrrr",
        variable="u10_v10",
        method="bilinear",
        semantics="vector",
        uv_relative_to_grid=True,
        vector_rotated=False,
    )
    with pytest.raises(JointContractError, match="inadmissible-unrotated-vector"):
        translate_advisor_decision_to_og_request(grid_rel_unrotated)

    rotated_wind = _base_decision(
        config_id="hrrr_wind_rotated_ok",
        regime="hrrr",
        variable="u10_v10",
        method="rotated_bilinear",
        semantics="vector",
        uv_relative_to_grid=True,
        vector_rotated=True,
    )
    req = translate_advisor_decision_to_og_request(rotated_wind)
    assert req.method == "bilinear"
    assert req.vector_rotation_applied is True


def test_bdd_given_categorical_and_bounded_fraction_inadmissible_then_refused() -> None:
    """Given non-discrete categorical or non-monotone bounded_fraction, translation refuses."""
    bad_cat = _base_decision(
        config_id="cat_bad",
        variable="land_cover",
        method="bilinear",
        semantics="categorical",
    )
    with pytest.raises(JointContractError, match="inadmissible-non-discrete-categorical"):
        translate_advisor_decision_to_og_request(bad_cat)

    bad_frac = _base_decision(
        config_id="frac_bad",
        variable="cloud_fraction",
        method="bicubic",
        semantics="bounded_fraction",
    )
    with pytest.raises(JointContractError, match="inadmissible-non-monotone-bounded-fraction"):
        translate_advisor_decision_to_og_request(bad_frac)


def test_bdd_given_ood_input_without_override_then_vetoed_else_explicitly_flagged() -> None:
    """Given out-of-envelope H4 decision, translation vetoes unless override + reason provided."""
    ood_no_override = _base_decision(in_envelope=False)
    with pytest.raises(JointContractError, match="ood-envelope-veto"):
        translate_advisor_decision_to_og_request(ood_no_override)

    ood_missing_reason = _base_decision(in_envelope=False, allow_ood_override=True)
    with pytest.raises(JointContractError, match="ood-envelope-veto"):
        translate_advisor_decision_to_og_request(ood_missing_reason)

    ood_with_override = _base_decision(
        in_envelope=False,
        allow_ood_override=True,
        ood_override_reason="controlled stress test outside H4 envelope",
    )
    req = translate_advisor_decision_to_og_request(ood_with_override)
    assert req.in_envelope is False
    assert req.ood_override_applied is True


def test_bdd_given_non_plan_backed_sharding_method_or_cell_total_then_refused() -> None:
    """Given sharding on EWA or cell_total, translation mirrors omni-gridder refusal."""
    sharding = RectShardingSpec(tile_shape=(64, 64), dst_halo=0)
    ewa_decision = _base_decision(
        config_id="swath_ewa_001",
        regime="satellite-swath",
        variable="bt_ch13",
        method="ewa",
        semantics="smooth_intensive",
    )
    with pytest.raises(JointContractError, match="shard-method-not-plan-backed"):
        translate_advisor_decision_to_og_request(ewa_decision, sharding=sharding)

    cell_total_decision = _base_decision(
        config_id="mass_total_001",
        variable="column_mass",
        method="conservative",
        semantics="cell_total",
    )
    with pytest.raises(JointContractError, match="shard-variable-stage-unsupported"):
        translate_advisor_decision_to_og_request(cell_total_decision, sharding=sharding)


# ---------------------------------------------------------------------------
# Verification helper tests
# ---------------------------------------------------------------------------


def test_evaluate_execution_against_prediction_pass_and_fail_with_sha256() -> None:
    """Verification helper scores CQR upper, q10-q90 coverage, conservation, and provenance."""
    ok = evaluate_omni_gridder_execution_against_prediction(
        actual_nrmse=0.026,
        predicted_q10=0.015,
        predicted_q50=0.025,
        predicted_q90=0.040,
        cqr_upper=0.045,
        conservation_defect=1.2e-6,
    )
    assert isinstance(ok, JointVerificationResult)
    assert ok.passed is True
    assert ok.within_q10_q90 is True
    assert ok.within_cqr_upper is True
    assert ok.conservation_passed is True
    assert ok.failure_reasons == ()
    assert len(ok.provenance_sha256) == 64

    # Deterministic provenance digest
    ok_repeat = evaluate_omni_gridder_execution_against_prediction(
        actual_nrmse=0.026,
        predicted_q10=0.015,
        predicted_q50=0.025,
        predicted_q90=0.040,
        cqr_upper=0.045,
        conservation_defect=1.2e-6,
    )
    assert ok.provenance_sha256 == ok_repeat.provenance_sha256

    failed = evaluate_omni_gridder_execution_against_prediction(
        actual_nrmse=0.072,
        predicted_q10=0.015,
        predicted_q50=0.025,
        predicted_q90=0.040,
        cqr_upper=0.045,
        conservation_defect=5.0e-3,
    )
    assert failed.passed is False
    assert failed.within_q10_q90 is False
    assert failed.within_cqr_upper is False
    assert failed.conservation_passed is False
    assert len(failed.failure_reasons) == 2


# ---------------------------------------------------------------------------
# Integration test: offline CLI runner round-trip
# ---------------------------------------------------------------------------


def test_integration_offline_smoke_generates_verified_joint_manifest(tmp_path: Path) -> None:
    """Offline CLI runner generates manifest + sha256 spanning all 5 Wave-1 regimes."""
    runner = _load_runner_module()
    log_file = tmp_path / "joint_runner.jsonl"
    rc = runner.main(
        [
            "--offline-smoke",
            "--output-dir",
            str(tmp_path),
            "--log-file",
            str(log_file),
        ]
    )
    assert rc == 0

    manifest_path = tmp_path / "joint_test_manifest.json"
    sha_path = tmp_path / "joint_test_manifest.json.sha256"
    assert manifest_path.is_file()
    assert sha_path.is_file()
    assert log_file.is_file()

    expected_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    recorded_sha = sha_path.read_text(encoding="utf-8").strip().split()[0]
    assert recorded_sha == expected_sha

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["contract_version"] == JOINT_CONTRACT_VERSION
    assert manifest["mode"] == "offline-smoke"
    assert manifest["zero_silent_drops"] is True
    assert manifest["all_passed"] is True

    regimes_seen = {entry["request"]["regime"] for entry in manifest["cases"]}
    assert regimes_seen == {"hrrr", "mrms", "stage4", "mur-sst", "satellite-swath"}
    assert manifest["n_cases"] == len(manifest["cases"]) >= 5
    assert manifest["n_dropped"] == 0

    for entry in manifest["cases"]:
        req = JointExecutionRequest.model_validate(entry["request"])
        ver = JointVerificationResult.model_validate(entry["verification"])
        assert req.env[OG_NETCDF_HDF5_BACKEND_ENV] == OG_PURE_RUST_HDF5_BACKEND
        assert ver.passed is True

    # Verify structured JSON log output is valid JSONL
    log_lines = [line for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert log_lines
    parsed_logs = [json.loads(line) for line in log_lines]
    assert any(rec.get("event") == "joint_manifest_written" for rec in parsed_logs)
