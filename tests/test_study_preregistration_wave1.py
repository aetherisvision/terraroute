"""Stage E4b Wave-1 post-validation preregistration schema, gate, pins, and freeze."""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from pydantic import ValidationError

from terraroute.study import preregistration
from terraroute.study.features.frame import SPLIT_FRACTIONS, SPLIT_SALT
from terraroute.study.holdout_wave1 import DEFERRED_WAVE2_PRODUCTS, load_frozen_wave1

DATA = Path(__file__).resolve().parents[1] / "data"
HOLDOUT = DATA / "holdout"
PREREG = DATA / "preregistration"
WAVE1_HOLDOUT_SHA256 = load_frozen_wave1(HOLDOUT).sha256()

TEXT = {"statistic": "s", "comparison": "c", "pass_rule": "p"}
ESTATES = ("tier_a_v2", "mrms", "stage4", "hrrr", "mur_sst")


def _pin(estate: str, seed: int, file_path: str) -> dict[str, object]:
    return {
        "estate": estate,
        "seed": seed,
        "file": file_path,
        "sha256": hashlib.sha256(file_path.encode()).hexdigest(),
        "validation_predictions_sha256": hashlib.sha256(f"pred:{file_path}".encode()).hexdigest(),
    }


def _valid_values() -> dict[str, object]:
    return {
        "prepared": "2027-01-15",
        "signed_by": ["Marston S. Ward, Ph.D."],
        "validation_gate": {
            "stage": "E4b",
            "validation_status": "completed",
            "validation_completed_on": "2027-01-14",
            "validation_summary_sha256": "a" * 64,
            "calibration_started": False,
        },
        "holdout_wave1_sha256": WAVE1_HOLDOUT_SHA256,
        "estates": [
            {
                "estate": estate,
                "sha256": hashlib.sha256(f"estate:{estate}".encode()).hexdigest(),
                "validation_scale": 1.25,
                "validation_scale_name": "pre_exec_source_std",
                "n_calibration_families": 40,
            }
            for estate in ESTATES
        ],
        "hypotheses": [
            {"id": "H1", **TEXT},
            {"id": "H2", **TEXT},
            {"id": "H3", **TEXT},
            {"id": "H4", **TEXT, "opportunity_check": "ood_rate_above_min_share"},
            {"id": "H6a", **TEXT},
        ],
        "alpha": 0.1,
        "coverage_levels": [0.9],
        "metrics": {"nrmse": 1e-8, "conservation_defect_rel": 1e-12},
        "tolerances": [
            *[
                {
                    "estate": estate,
                    "outcome": "nrmse",
                    "scale_normalized": True,
                    "normalization_basis": "pre_exec_source_std",
                    "levels": [0.1, 0.25, 0.5],
                    "semantics": [],
                }
                for estate in ESTATES
            ],
            {
                "estate": "mrms",
                "outcome": "conservation_defect_rel",
                "scale_normalized": False,
                "normalization_basis": "pre_exec_source_l1_integral",
                "levels": [0.001, 0.01, 0.05],
                "semantics": ["flux_extensive"],
            },
        ],
        "scores": {
            "primary": "cqr",
            "secondary": "locally_weighted",
            "comparison": "constant_radius",
            "family_statement": "Split family-level CQR with K_g >= 30 families per stratum.",
            "per_estate": [
                {
                    "estate": estate,
                    "chosen": "cqr",
                    "event_unit": "config_id",
                    "family_unit": "family",
                }
                for estate in ESTATES
            ],
        },
        "decision": {
            "margin_grid": [0.0, 0.05, 0.1, 0.25, 0.5, 1.0],
            "loss": "One-sided selective execute-and-violate indicator with LTT/RCPS bound.",
            "cost_order": ["nearest", "bilinear", "bicubic", "conservative"],
        },
        "ladder": {
            "baselines": {estate: "fixed_bilinear" for estate in ESTATES},
            "rungs": [
                {
                    "name": "rung 3 gbdt",
                    "module": "terraroute.study.baselines.gradient_boosting",
                    "settings": {"max_iter": 120},
                    "seeds": [0],
                    "estates": list(ESTATES),
                    "saved": [
                        _pin(estate, 0, f"wave1/rung3-{estate}-seed0.bin") for estate in ESTATES
                    ],
                    "seed_aggregate": "single",
                }
            ],
            "upper_quantile": {
                "name": "upper quantile",
                "module": "terraroute.study.calibration.upper_quantile",
                "settings": {"max_iter": 120},
                "seeds": [0],
                "estates": list(ESTATES),
                "saved": [
                    _pin(estate, 0, f"wave1/uq-{estate}-seed0.bin") for estate in ESTATES
                ],
                "seed_aggregate": "single",
            },
        },
        "split": {"salt": SPLIT_SALT, "fractions": dict(SPLIT_FRACTIONS)},
        "analysis": {
            "order": "holm",
            "bootstrap_unit": "family",
            "bootstrap_resamples": 2000,
            "bootstrap_seed": 20270115,
        },
        "envelope": {
            "in_analysis": True,
            "method": "ledoit_wolf_mahalanobis_plus_ensemble_spread",
            "deterministic_vetoes": [
                "crs_datum_mismatch",
                "unrotated_grid_relative_vector",
            ],
            "model_pin": _pin("tier_a_v2", 0, "wave1/envelope-h4-seed0.bin"),
            "statement": "Two-stage Ledoit-Wolf Mahalanobis + ensemble spread applicability gate.",
        },
        "confirmatory_tests": {
            "familywise_alpha": 0.05,
            "sided": "one-sided",
            "holm_family": ["H1", "H2", "H3", "H4", "H6a"],
            "coverage_margin": 0.05,
            "risk_margin": 0.05,
            "selective_risk_delta": 0.05,
            "min_families": 30,
            "min_execution_share": 0.05,
            "h1_min_effect": 0.0,
            "h2_unit": "family",
            "h3_levels": "every_non_vacuous",
            "h1_rungs": {estate: "rung 3 gbdt" for estate in ESTATES},
        },
    }


def _mutate(base: dict[str, object], **changes: object) -> dict[str, object]:
    values = copy.deepcopy(base)
    for path, value in changes.items():
        *parents, last = path.split("__")
        target = values
        for key in parents:
            target = target[int(key) if key.isdigit() else key]
        target[last] = value
    return values


def _build(**changes: object) -> preregistration.Wave1Preregistration:
    return preregistration.build_wave1_preregistration(_mutate(_valid_values(), **changes))


def _write_models(tmp_path: Path, doc: preregistration.Wave1Preregistration) -> Path:
    folder = tmp_path / "models"
    pins = [
        pin
        for model in (*doc.ladder.rungs, doc.ladder.upper_quantile)
        for pin in model.saved
    ]
    if doc.envelope.model_pin is not None:
        pins.append(doc.envelope.model_pin)
    for pin in pins:
        target = folder / pin.file
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(pin.file.encode())
    return folder


def _estate_hashes(doc: preregistration.Wave1Preregistration) -> dict[str, str]:
    return {pin.estate: pin.sha256 for pin in doc.estates}


def test_study1_frozen_preregistration_is_untouched_and_wave1_frozen_verifies() -> None:
    study1 = preregistration.load_frozen(PREREG)
    assert study1.schema_version == preregistration.SCHEMA
    assert (PREREG / preregistration.WAVE1_FILE_NAME).exists()
    assert (PREREG / preregistration.WAVE1_HASH_NAME).exists()
    wave1 = preregistration.load_frozen_wave1_preregistration(PREREG)
    assert wave1.schema_version == preregistration.WAVE1_SCHEMA
    assert wave1.validation_gate.stage == "E4b"
    assert wave1.validation_gate.validation_status == "completed"
    assert {pin.estate for pin in wave1.estates} == {
        "hrrr",
        "stage4",
        "mrms",
        "mur_sst",
        "satellite_swath",
        "tier_a_v2",
    }


def test_e0_template_is_unfreezable_until_post_validation_e4b() -> None:
    template = preregistration.wave1_preregistration_template(
        holdout_wave1_sha256=WAVE1_HOLDOUT_SHA256
    )
    assert template["schema_version"] == preregistration.WAVE1_SCHEMA
    assert template["validation_gate"]["stage"] == "E0"
    assert template["validation_gate"]["validation_status"] == "pending"
    assert template["tolerances"] == []
    with pytest.raises(preregistration.PreregistrationError, match="premature"):
        preregistration.build_wave1_preregistration(template)


@pytest.mark.parametrize("stage", ["E0", "E1", "E2", "E3", "E4a"])
def test_validation_gate_refuses_pre_e4b_stages(stage: str) -> None:
    with pytest.raises(preregistration.PreregistrationError, match="premature"):
        _build(validation_gate__stage=stage)
    raw = _mutate(_valid_values(), validation_gate__stage=stage)
    with pytest.raises(ValidationError, match="E4b"):
        preregistration.Wave1Preregistration.model_validate_json(json.dumps(raw))


@pytest.mark.parametrize("status", ["pending", "in_progress"])
def test_validation_gate_refuses_incomplete_validation(status: str) -> None:
    with pytest.raises(preregistration.PreregistrationError, match="validation_status"):
        _build(validation_gate__validation_status=status)


def test_validation_gate_refuses_post_calibration_freeze() -> None:
    with pytest.raises(preregistration.PreregistrationError, match="calibration"):
        _build(validation_gate__calibration_started=True)


def test_wave1_preregistration_round_trips_and_hashes_canonically() -> None:
    doc = _build()
    canonical = doc.canonical_json()
    reloaded = preregistration.Wave1Preregistration.model_validate_json(canonical)
    assert reloaded == doc
    assert reloaded.canonical_json() == canonical
    assert doc.sha256() == hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    assert json.loads(canonical)["schema_version"] == preregistration.WAVE1_SCHEMA


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"hypotheses__4__id": "H1"}, "H6a"),
        ({"hypotheses__3__opportunity_check": None}, "opportunity_check"),
        ({"confirmatory_tests__holm_family": ["H2", "H1", "H3", "H4", "H6a"]}, "order"),
        ({"confirmatory_tests__holm_family": ["H1", "H1"]}, "order"),
        ({"confirmatory_tests__min_families": 29}, "greater than or equal to 30"),
        ({"estates__0__n_calibration_families": 10}, "greater than or equal to 30"),
        ({"tolerances__0__scale_normalized": False}, "scale_normalized=True"),
        ({"tolerances__0__normalization_basis": "reference_field_std"}, "pre-execution"),
        ({"tolerances__0__normalization_basis": "analytic_truth_iqr"}, "pre-execution"),
        ({"decision__margin_grid": [-0.05, 0.0, 0.5]}, "non-negative"),
        ({"envelope__in_analysis": False}, "envelope.in_analysis"),
        ({"envelope__model_pin": None}, "model_pin"),
        ({"analysis__order": "fixed"}, "analysis.order must be holm"),
        ({"metrics": {"conservation_defect_rel": 1e-12}}, "nrmse"),
    ],
)
def test_wave1_schema_invariants_fail_closed(changes: dict[str, object], match: str) -> None:
    with pytest.raises(preregistration.PreregistrationError, match=match):
        _build(**changes)


@pytest.mark.parametrize("product", DEFERRED_WAVE2_PRODUCTS)
def test_wave1_preregistration_refuses_deferred_wave2_products(product: str) -> None:
    with pytest.raises(preregistration.PreregistrationError):
        _build(estates__0__estate=product)


def test_cross_check_freeze_and_load_verify_all_pins(tmp_path: Path) -> None:
    doc = _build()
    models_dir = _write_models(tmp_path, doc)
    estates_hashes = _estate_hashes(doc)

    preregistration.cross_check_wave1(
        doc,
        holdout_dir=HOLDOUT,
        estates_hashes=estates_hashes,
        models_dir=models_dir,
    )

    out_dir = tmp_path / "frozen"
    written = preregistration.freeze_wave1(
        doc,
        out_dir,
        holdout_dir=HOLDOUT,
        estates_hashes=estates_hashes,
        models_dir=models_dir,
    )
    assert written == out_dir / preregistration.WAVE1_FILE_NAME
    assert hashlib.sha256(written.read_bytes()).hexdigest() == doc.sha256()
    assert preregistration.load_frozen_wave1_preregistration(out_dir) == doc

    with pytest.raises(FileExistsError, match="frozen once"):
        preregistration.freeze_wave1(
            doc,
            out_dir,
            holdout_dir=HOLDOUT,
            estates_hashes=estates_hashes,
            models_dir=models_dir,
        )

    if shutil.which("sha256sum") is not None:
        done = subprocess.run(
            ["sha256sum", "-c", preregistration.WAVE1_HASH_NAME],
            cwd=out_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        assert done.returncode == 0
        assert done.stdout.strip() == f"{preregistration.WAVE1_FILE_NAME}: OK"


def test_cross_check_wave1_refuses_mismatched_holdout_estate_and_model_hashes(
    tmp_path: Path,
) -> None:
    doc = _build()
    models_dir = _write_models(tmp_path, doc)
    estates_hashes = _estate_hashes(doc)

    # Wrong E0 holdout hash.
    bad_holdout = _build(holdout_wave1_sha256="0" * 64)
    with pytest.raises(preregistration.PreregistrationError, match="holdout manifest"):
        preregistration.cross_check_wave1(
            bad_holdout, holdout_dir=HOLDOUT, estates_hashes=estates_hashes, models_dir=models_dir
        )

    # Wrong estate hash.
    bad_estates = {**estates_hashes, "mrms": "f" * 64}
    with pytest.raises(preregistration.PreregistrationError, match="mrms"):
        preregistration.cross_check_wave1(
            doc, holdout_dir=HOLDOUT, estates_hashes=bad_estates, models_dir=models_dir
        )

    # Tampered H4 envelope model file.
    assert doc.envelope.model_pin is not None
    (models_dir / doc.envelope.model_pin.file).write_bytes(b"tampered-envelope")
    with pytest.raises(preregistration.PreregistrationError, match="envelope model"):
        preregistration.cross_check_wave1(
            doc, holdout_dir=HOLDOUT, estates_hashes=estates_hashes, models_dir=models_dir
        )

    # Tampered ladder rung model file.
    (models_dir / doc.ladder.rungs[0].saved[0].file).write_bytes(b"tampered-rung")
    with pytest.raises(preregistration.PreregistrationError) as refusal:
        preregistration.cross_check_wave1(
            doc, holdout_dir=HOLDOUT, estates_hashes=estates_hashes, models_dir=models_dir
        )
    assert "envelope model" in str(refusal.value)
    assert "saved model" in str(refusal.value)


def test_loader_refuses_tampered_or_non_canonical_wave1_preregistration(tmp_path: Path) -> None:
    doc = _build()
    out_dir = tmp_path / "frozen"
    written = preregistration.freeze_wave1(doc, out_dir, holdout_dir=HOLDOUT)

    # Reformat out of canonical JSON even with updated sha256 -> refused.
    pretty = json.dumps(json.loads(written.read_text(encoding="utf-8")), indent=2)
    written.write_text(pretty, encoding="utf-8")
    digest = hashlib.sha256(pretty.encode("utf-8")).hexdigest()
    (out_dir / preregistration.WAVE1_HASH_NAME).write_text(
        f"{digest}  {preregistration.WAVE1_FILE_NAME}\n", encoding="utf-8"
    )
    with pytest.raises(preregistration.PreregistrationError, match="canonical"):
        preregistration.load_frozen_wave1_preregistration(out_dir)

    # Hash mismatch -> refused.
    written.write_bytes(doc.canonical_json().encode("utf-8"))
    (out_dir / preregistration.WAVE1_HASH_NAME).write_text(
        f"{'0' * 64}  {preregistration.WAVE1_FILE_NAME}\n", encoding="utf-8"
    )
    with pytest.raises(preregistration.PreregistrationError, match="recorded hash"):
        preregistration.load_frozen_wave1_preregistration(out_dir)

    # Missing hash file -> refused.
    (out_dir / preregistration.WAVE1_HASH_NAME).unlink()
    with pytest.raises(preregistration.PreregistrationError, match="missing"):
        preregistration.load_frozen_wave1_preregistration(out_dir)
