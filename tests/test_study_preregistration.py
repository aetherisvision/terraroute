"""Tests of the preregistration document, its one hash, its freeze and its cross-checks.

The planted document is not a proposal. Its values are placeholders that
agree with the repository where the cross-checks compare them.
"""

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
from terraroute.study.holdout import load_chain

DATA = Path(__file__).resolve().parents[1] / "data"
ESTATES, HOLDOUT = DATA / "estates", DATA / "holdout"
ESTATES_SHA256 = hashlib.sha256((ESTATES / "SHA256SUMS").read_bytes()).hexdigest()
TEXT = {"statistic": "s", "comparison": "c", "pass_rule": "p"}
PIN = {
    "estate": "tier-a",
    "seed": 0,
    "file": "models/rung-3-tier-a-seed0.bin",
    "sha256": "1" * 64,
    "validation_predictions_sha256": "2" * 64,
}
MODEL = {"module": "terraroute.study.baselines.gradient_boosting", "seeds": [0]}
VALUES = {
    "prepared": "2026-11-21",
    "signed_by": ["Á reviewer"],
    "hypotheses": [
        {"id": "H1", **TEXT},
        {"id": "H2", **TEXT},
        {"id": "H3", **TEXT},
        {"id": "H4", **TEXT, "opportunity_check": "o"},
    ],
    "alpha": 0.1,
    "coverage_levels": [0.9],
    "metrics": {"rmse": 1e-8, "conservation_defect_rel": 1e-12},
    "tolerances": [{"estate": "tier-a", "outcome": "rmse", "levels": [0.02, 0.05]}],
    "scores": {
        "primary": "cqr",
        "secondary": "locally_weighted",
        "comparison": "constant_radius",
        "family_statement": "f",
        "per_estate": [
            {
                "estate": "tier-a",
                "chosen": "cqr",
                "event_unit": "config_id",
                "family_unit": "family",
            }
        ],
    },
    "decision": {"margin_grid": [0.0, 0.5], "loss": "l", "cost_order": ["nearest", "bilinear"]},
    "ladder": {
        "baselines": {"tier-a": "fixed_bilinear"},
        "rungs": [
            {
                "name": "rung 3",
                **MODEL,
                "settings": {"max_iter": 60},
                "estates": ["tier-a"],
                "saved": [PIN],
            }
        ],
        "upper_quantile": {"name": "upper quantile", **MODEL, "estates": ["tier-a"]},
    },
    "split": {"salt": SPLIT_SALT, "fractions": dict(SPLIT_FRACTIONS)},
    "development_estates_sha256": ESTATES_SHA256,
    "holdout_sha256s": [manifest.sha256() for manifest in load_chain(HOLDOUT)],
    "held_out_draw": {
        "statement": "d",
        "mrms_spans": [{"start": "2024-01-01", "end": "2025-12-31", "regions": "held_out"}],
        "imerg_span": {"start": "2024-01-01", "end": "2025-09-30"},
        "imerg_run": "final",
        "tier_a_events_per_design": 100,
        "tier_a_seed": 1,
        "tier_a_parameter_designs": [["anisotropy"], ["anisotropy", "wet_fraction"]],
    },
    "analysis": {
        "order": "holm",
        "bootstrap_unit": "family",
        "bootstrap_resamples": 2000,
        "bootstrap_seed": 0,
    },
    "envelope": {"in_analysis": False, "statement": "e"},
    "confirmatory_tests": {
        "familywise_alpha": 0.05,
        "sided": "one-sided",
        "holm_family": ["H1", "H2", "H3", "H4"],
        "coverage_margin": 0.05,
        "risk_margin": 0.05,
        "min_families": 10,
        "min_execution_share": 0.05,
        "h1_min_effect": 0.0,
        "h3_levels": "every_non_vacuous",
        "h2_unit": "family",
        "h1_rungs": {"tier-a": "rung 3"},
    },
}


def _document(**changes) -> preregistration.Preregistration:
    values = copy.deepcopy(VALUES)
    for path, value in changes.items():
        *parents, last = path.split("__")
        target = values
        for key in parents:
            target = target[int(key) if key.isdigit() else key]
        target[last] = value
    return preregistration.Preregistration.model_validate_json(json.dumps(values))


def _check(document: preregistration.Preregistration) -> None:
    preregistration.cross_check(document, estates_dir=ESTATES, holdout_dir=HOLDOUT)


def _models(tmp_path: Path, document: preregistration.Preregistration) -> Path:
    """A folder with every file the document pins, holding the bytes each pin names."""
    folder = tmp_path / "saved"
    for model in (*document.ladder.rungs, document.ladder.upper_quantile):
        for pin in model.saved:
            (folder / pin.file).parent.mkdir(parents=True, exist_ok=True)
            (folder / pin.file).write_bytes(pin.file.encode())
    return folder


def _pinned(**changes) -> preregistration.Preregistration:
    """The planted document with each pin's sha256 set to that of ``_models``' bytes."""
    document = _document(**changes)
    pins = [
        {**pin.model_dump(), "sha256": hashlib.sha256(pin.file.encode()).hexdigest()}
        for pin in document.ladder.rungs[0].saved
    ]
    return _document(**{**changes, "ladder__rungs__0__saved": pins})


def _freeze(document: preregistration.Preregistration, directory: Path) -> Path:
    return preregistration.freeze(document, directory, estates_dir=ESTATES, holdout_dir=HOLDOUT)


def test_the_hash_is_that_of_the_canonical_json_and_survives_a_round_trip():
    document = _document()
    canonical = document.canonical_json()

    again = preregistration.Preregistration.model_validate_json(canonical)

    assert again == document
    assert again.canonical_json() == canonical
    assert document.sha256() == hashlib.sha256(canonical.encode()).hexdigest()
    assert json.loads(canonical)["schema_version"] == preregistration.SCHEMA
    again_as_text = json.dumps(
        json.loads(canonical), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    assert canonical == again_as_text
    assert "Á reviewer" in canonical


def test_a_changed_value_changes_the_hash():
    assert _document(analysis__bootstrap_resamples=1000).sha256() != _document().sha256()


def test_the_frozen_file_and_the_document_have_one_hash(tmp_path):
    document = _document()

    path = _freeze(document, tmp_path)

    assert hashlib.sha256(path.read_bytes()).hexdigest() == document.sha256()
    recorded = (tmp_path / preregistration.HASH_NAME).read_text()
    assert recorded == f"{document.sha256()}  {preregistration.FILE_NAME}\n"
    assert preregistration.load_frozen(tmp_path) == document


@pytest.mark.skipif(shutil.which("sha256sum") is None, reason="sha256sum is not installed")
def test_sha256sum_verifies_a_frozen_file(tmp_path):
    _freeze(_document(), tmp_path)

    done = subprocess.run(
        ["sha256sum", "-c", preregistration.HASH_NAME], cwd=tmp_path, capture_output=True, text=True
    )

    assert done.returncode == 0
    assert done.stdout.strip() == f"{preregistration.FILE_NAME}: OK"


@pytest.mark.parametrize("present", [preregistration.FILE_NAME, preregistration.HASH_NAME])
def test_a_second_freeze_is_refused_and_leaves_the_record_as_it_was(tmp_path, present):
    (tmp_path / present).write_text("kept")

    with pytest.raises(FileExistsError, match="frozen once"):
        _freeze(_document(), tmp_path)

    assert sorted(p.name for p in tmp_path.iterdir()) == [present]
    assert (tmp_path / present).read_text() == "kept"


def test_the_loader_refuses_an_edited_file(tmp_path):
    path = _freeze(_document(), tmp_path)
    path.write_text(_document(analysis__bootstrap_resamples=1000).canonical_json())

    with pytest.raises(preregistration.PreregistrationError, match="recorded hash"):
        preregistration.load_frozen(tmp_path)


def test_the_loader_refuses_a_file_and_hash_edited_together_out_of_canonical_form(tmp_path):
    path = _freeze(_document(), tmp_path)
    spaced = json.dumps(json.loads(path.read_text()), indent=2)
    path.write_text(spaced)
    digest = hashlib.sha256(spaced.encode()).hexdigest()
    (tmp_path / preregistration.HASH_NAME).write_text(f"{digest}  {preregistration.FILE_NAME}\n")

    with pytest.raises(preregistration.PreregistrationError, match="canonical"):
        preregistration.load_frozen(tmp_path)


def test_the_loader_refuses_a_missing_hash_file_and_an_empty_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        preregistration.load_frozen(tmp_path)
    _freeze(_document(), tmp_path)
    (tmp_path / preregistration.HASH_NAME).unlink()

    with pytest.raises(preregistration.PreregistrationError, match="missing"):
        preregistration.load_frozen(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({"unknown": 1}, id="unknown-field"),
        pytest.param({"scores__unknown": 1}, id="unknown-nested-field"),
        pytest.param({"alpha": 0.0}, id="alpha-zero"),
        pytest.param({"alpha": 1.0}, id="alpha-one"),
        pytest.param({"alpha": "0.1"}, id="alpha-as-text"),
        pytest.param({"coverage_levels": [1.0]}, id="coverage-of-one"),
        pytest.param({"hypotheses__3__opportunity_check": None}, id="h4-without-its-check"),
        pytest.param({"hypotheses__0__id": "H2"}, id="hypotheses-out-of-order"),
        pytest.param({"tolerances__0__levels": [0.05, 0.02]}, id="tolerances-decreasing"),
        pytest.param({"tolerances__0__levels": [0.0, 0.02]}, id="tolerance-of-zero"),
        pytest.param({"tolerances__0__semantics": "extensive"}, id="semantics-as-text"),
        pytest.param({"decision__margin_grid": [0.5, 0.5]}, id="margin-grid-repeated"),
        pytest.param({"held_out_draw__tier_a_seed": 0}, id="development-seed"),
        pytest.param({"prepared": "21 Nov 2026"}, id="date-not-iso"),
        pytest.param({"prepared": "2026-02-30"}, id="date-not-in-the-calendar"),
        pytest.param({"held_out_draw__imerg_span__end": "2023-01-01"}, id="span-reversed"),
        pytest.param({"held_out_draw__mrms_spans__0__regions": "some"}, id="unknown-regions"),
        pytest.param({"held_out_draw__tier_a_seed": -5}, id="negative-seed"),
        pytest.param({"ladder__rungs__0__seeds": []}, id="model-without-a-seed"),
        pytest.param({"coverage_levels": [0.8]}, id="coverage-without-one-minus-alpha"),
        pytest.param({"coverage_levels": [0.9, 0.8]}, id="coverage-decreasing"),
        pytest.param({"hypotheses__3__opportunity_check": ""}, id="h4-check-empty"),
        pytest.param({"holdout_sha256s": ["abc"]}, id="chain-hash-not-hex"),
        pytest.param({"decision__cost_order": ["nearest", "nearest"]}, id="method-twice"),
        pytest.param({"ladder__baselines": {"mrms": "b"}}, id="baseline-of-an-unscored-estate"),
        pytest.param({"tolerances__0__estate": "mrms"}, id="tolerance-of-an-unscored-estate"),
        pytest.param({"development_estates_sha256": "ABC"}, id="hash-not-hex"),
        pytest.param({"analysis__order": "bonferroni"}, id="unknown-order"),
    ],
)
def test_a_document_with_an_unknown_field_or_an_invalid_value_is_refused(changes):
    with pytest.raises(ValidationError):
        _document(**changes)


def test_a_missing_field_is_refused():
    values = {name: value for name, value in VALUES.items() if name != "alpha"}
    with pytest.raises(ValidationError, match="alpha"):
        preregistration.Preregistration.model_validate_json(json.dumps(values))


def test_the_planted_document_agrees_with_the_repository():
    _check(_document())


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"development_estates_sha256": "0" * 64}, "SHA256SUMS"),
        ({"holdout_sha256s": ["0" * 64]}, "held-out chain"),
        ({"holdout_sha256s": VALUES["holdout_sha256s"][:1]}, "held-out chain"),
        ({"split__salt": "another-salt"}, "split rule"),
        ({"split__fractions": {"train": 0.5, "validation": 0.25, "calibration": 0.25}}, "split"),
        ({"held_out_draw__tier_a_parameter_designs": [["viscosity"]]}, "viscosity"),
        ({"scores__primary": "bootstrap"}, "bootstrap"),
        ({"scores__per_estate__0__chosen": "bootstrap"}, "bootstrap"),
        ({"metrics": {"rmse": 1e-6}}, "epsilon"),
        ({"metrics": {"mae": 1e-8}}, "epsilon"),
        ({"tolerances__0__outcome": "mae"}, "no metric"),
        ({"ladder__rungs__0__module": "terraroute.study.no_such_rung"}, "no_such_rung"),
        ({"ladder__rungs__0__module": "json"}, "outside"),
        ({"scores__per_estate__0__event_unit": "event_id"}, "unit"),
        ({"scores__per_estate__0__family_unit": "region"}, "unit"),
        ({"ladder__upper_quantile__module": "terraroute.no_such_model"}, "no_such_model"),
    ],
)
def test_a_document_that_disagrees_with_the_repository_is_refused(changes, message):
    with pytest.raises(preregistration.PreregistrationError, match=message):
        _check(_document(**changes))


def test_every_disagreement_is_named_in_one_refusal():
    document = _document(split__salt="another-salt", scores__primary="bootstrap")

    with pytest.raises(preregistration.PreregistrationError) as refusal:
        _check(document)

    assert "split rule" in str(refusal.value)
    assert "bootstrap" in str(refusal.value)


@pytest.mark.parametrize("value", ["NaN", "Infinity"])
def test_a_number_that_is_not_finite_is_refused(value):
    text = json.dumps(VALUES).replace('"alpha": 0.1', f'"alpha": {value}')
    assert value in text
    with pytest.raises(ValidationError):
        preregistration.Preregistration.model_validate_json(text)
    with pytest.raises(ValidationError):
        _document(tolerances__0__levels=[0.02, float(value)])


def test_tolerances_and_scores_are_given_once_and_with_matching_levels():
    first = VALUES["tolerances"][0]
    per_estate = VALUES["scores"]["per_estate"]
    defect = {**first, "outcome": "conservation_defect_rel"}

    _document(tolerances=[first, defect])
    with pytest.raises(ValidationError, match="twice"):
        _document(tolerances=[first, first])
    with pytest.raises(ValidationError, match="twice"):
        _document(scores__per_estate=[*per_estate, per_estate[0]])
    with pytest.raises(ValidationError, match="same number"):
        _document(tolerances=[first, {**defect, "levels": [0.01]}])


def test_freeze_refuses_a_document_that_disagrees_with_the_repository(tmp_path):
    with pytest.raises(preregistration.PreregistrationError, match="split rule"):
        _freeze(_document(split__salt="another-salt"), tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_a_freeze_that_cannot_write_its_hash_leaves_nothing_behind(tmp_path):
    (tmp_path / preregistration.HASH_NAME).symlink_to(tmp_path / "absent" / "target")

    with pytest.raises(OSError):
        _freeze(_document(), tmp_path)

    assert not (tmp_path / preregistration.FILE_NAME).exists()


def test_the_loader_refuses_a_hash_recorded_for_another_file_name(tmp_path):
    _freeze(_document(), tmp_path)
    recorded = tmp_path / preregistration.HASH_NAME
    recorded.write_text(recorded.read_text().replace(preregistration.FILE_NAME, "other.json"))

    with pytest.raises(preregistration.PreregistrationError, match="recorded hash"):
        preregistration.load_frozen(tmp_path)


def test_the_confirmatory_tests_are_inside_the_hash():
    document = _document()
    canonical = json.loads(document.canonical_json())

    assert canonical["confirmatory_tests"] == VALUES["confirmatory_tests"]
    assert canonical["ladder"]["rungs"][0]["saved"] == [PIN]
    assert canonical["ladder"]["rungs"][0]["seed_aggregate"] == "single"
    assert _document(confirmatory_tests__risk_margin=0.1).sha256() != document.sha256()
    assert _document(confirmatory_tests__h2_unit="event").sha256() != document.sha256()
    changed = _document(ladder__rungs__0__saved__0__sha256="3" * 64)
    assert changed.sha256() != document.sha256()


def test_a_document_without_confirmatory_tests_is_refused():
    values = {name: value for name, value in VALUES.items() if name != "confirmatory_tests"}
    with pytest.raises(ValidationError, match="confirmatory_tests"):
        preregistration.Preregistration.model_validate_json(json.dumps(values))


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({"confirmatory_tests__unknown": 1}, id="unknown-key"),
        pytest.param({"ladder__rungs__0__saved__0__unknown": 1}, id="unknown-pin-key"),
        pytest.param({"confirmatory_tests__familywise_alpha": 0.0}, id="alpha-zero"),
        pytest.param({"confirmatory_tests__familywise_alpha": 1.0}, id="alpha-one"),
        pytest.param({"confirmatory_tests__sided": "two-sided"}, id="two-sided"),
        pytest.param({"confirmatory_tests__holm_family": []}, id="empty-family"),
        pytest.param({"confirmatory_tests__holm_family": ["H5"]}, id="unknown-hypothesis"),
        pytest.param({"confirmatory_tests__coverage_margin": -0.01}, id="coverage-negative"),
        pytest.param({"confirmatory_tests__coverage_margin": 1.0}, id="coverage-one"),
        pytest.param({"confirmatory_tests__risk_margin": 1.0}, id="risk-one"),
        pytest.param({"confirmatory_tests__min_families": 0}, id="no-families"),
        pytest.param({"confirmatory_tests__min_families": 1.5}, id="families-not-int"),
        pytest.param({"confirmatory_tests__min_execution_share": 1.0}, id="share-one"),
        pytest.param({"confirmatory_tests__h1_min_effect": -0.1}, id="effect-negative"),
        pytest.param({"confirmatory_tests__h3_levels": "all"}, id="unknown-level-rule"),
        pytest.param({"confirmatory_tests__h2_unit": "config_id"}, id="unknown-h2-unit"),
        pytest.param({"ladder__rungs__0__saved__0__estate": ""}, id="pin-without-estate"),
        pytest.param({"ladder__rungs__0__saved__0__seed": -1}, id="pin-negative-seed"),
        pytest.param({"ladder__rungs__0__saved__0__sha256": "abc"}, id="pin-hash-not-hex"),
        pytest.param(
            {"ladder__rungs__0__saved__0__validation_predictions_sha256": "ABC"},
            id="pin-predictions-not-hex",
        ),
        pytest.param({"ladder__rungs__0__saved__0__file": "/models/a.bin"}, id="pin-absolute"),
        pytest.param({"ladder__rungs__0__saved__0__file": "../a.bin"}, id="pin-dotdot"),
        pytest.param({"ladder__rungs__0__saved__0__file": "a/../../b.bin"}, id="pin-inner-dotdot"),
        pytest.param({"ladder__rungs__0__seed_aggregate": "median"}, id="unknown-aggregate"),
    ],
)
def test_the_confirmatory_fields_and_pins_are_strict(changes):
    with pytest.raises(ValidationError):
        _document(**changes)


def test_the_boundary_values_of_the_confirmatory_fields_are_accepted():
    _document(
        confirmatory_tests__coverage_margin=0.0,
        confirmatory_tests__risk_margin=0.0,
        confirmatory_tests__min_execution_share=0.0,
        confirmatory_tests__h1_min_effect=0.0,
        confirmatory_tests__min_families=1,
    )


THREE_SEEDS = {
    "ladder__rungs__0__seeds": [0, 1, 2],
    "ladder__rungs__0__seed_aggregate": "mean",
    "ladder__rungs__0__saved": [
        {**PIN, "seed": seed, "file": f"models/seed{seed}.bin"} for seed in (0, 1, 2)
    ],
}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (
            {"confirmatory_tests__h1_rungs": {"mrms": "rung 3"}},
            "not in scores.per_estate",
        ),
        (
            {"confirmatory_tests__h1_rungs": {"tier-a": "rung 9"}},
            "not a rung of that estate",
        ),
        (
            {"ladder__rungs__0__saved": []},
            "exactly one saved model per seed",
        ),
        (
            {**THREE_SEEDS, "ladder__rungs__0__saved": THREE_SEEDS["ladder__rungs__0__saved"][:2]},
            "exactly one saved model per seed",
        ),
        (
            {"ladder__rungs__0__saved": [PIN, {**PIN, "seed": 1, "file": "other.bin"}]},
            "exactly one saved model per seed",
        ),
        (
            {"ladder__rungs__0__saved": [PIN, {**PIN, "file": "other.bin"}]},
            "exactly one saved model per seed",
        ),
        (
            {"ladder__rungs__0__saved": [{**PIN, "estate": "mrms"}]},
            "outside its estates",
        ),
        (
            {**THREE_SEEDS, "ladder__rungs__0__seed_aggregate": "single"},
            "seed_aggregate must be mean",
        ),
        (
            {"ladder__rungs__0__seed_aggregate": "mean"},
            "seed_aggregate must be single",
        ),
        (
            {"confirmatory_tests__holm_family": ["H2", "H1", "H3", "H4"]},
            "order, without repeats",
        ),
        (
            {"confirmatory_tests__holm_family": ["H1", "H1", "H2"]},
            "order, without repeats",
        ),
        (
            {"analysis__order": "fixed"},
            "analysis.order must be holm",
        ),
        (
            {"confirmatory_tests__h1_rungs": {}},
            "names no estate",
        ),
    ],
)
def test_a_confirmatory_document_that_disagrees_with_itself_is_refused(changes, message):
    with pytest.raises(ValidationError, match=message):
        _document(**changes)


def test_a_rung_of_another_estate_cannot_be_the_primary_h1_rung():
    rung = VALUES["ladder"]["rungs"][0]
    other = {**rung, "name": "rung 2", "estates": ["tier-b"], "saved": []}
    scored = VALUES["scores"]["per_estate"]
    with pytest.raises(ValidationError, match="not a rung of that estate"):
        _document(
            ladder__rungs=[rung, other],
            scores__per_estate=[*scored, {**scored[0], "estate": "tier-b"}],
            ladder__baselines={"tier-a": "fixed_bilinear", "tier-b": "fixed_bilinear"},
            tolerances=[*VALUES["tolerances"], {**VALUES["tolerances"][0], "estate": "tier-b"}],
            confirmatory_tests__h1_rungs={"tier-a": "rung 2"},
        )


def test_a_rung_name_is_given_once():
    rung = VALUES["ladder"]["rungs"][0]
    twin = {**rung, "saved": [{**PIN, "file": "models/twin.bin"}]}
    with pytest.raises(ValidationError, match="names in ladder.rungs must be unique"):
        _document(ladder__rungs=[rung, twin])


def test_a_saved_model_file_is_pinned_once_in_the_document():
    rung = VALUES["ladder"]["rungs"][0]
    other = {**rung, "name": "rung 4"}
    with pytest.raises(ValidationError, match="pinned twice"):
        _document(ladder__rungs=[rung, other])
    with pytest.raises(ValidationError, match="pinned twice"):
        _document(ladder__upper_quantile__saved=[PIN])


def test_a_holm_family_without_h1_needs_no_h1_rungs():
    _document(confirmatory_tests__holm_family=["H2", "H3", "H4"], confirmatory_tests__h1_rungs={})
    _document(
        confirmatory_tests__holm_family=["H2"],
        confirmatory_tests__h1_rungs={},
        analysis__order="fixed",
    )


def _cross_check_models(document, models_dir):
    preregistration.cross_check(
        document, estates_dir=ESTATES, holdout_dir=HOLDOUT, models_dir=models_dir
    )


def test_cross_check_with_the_saved_models_present_and_matching_passes(tmp_path):
    document = _pinned()
    _cross_check_models(document, _models(tmp_path, document))


def test_cross_check_without_models_dir_ignores_the_pins():
    _check(_document())  # the planted pins name files that exist nowhere


def test_cross_check_refuses_a_missing_saved_model_file(tmp_path):
    document = _pinned()
    folder = _models(tmp_path, document)
    (folder / document.ladder.rungs[0].saved[0].file).unlink()

    with pytest.raises(preregistration.PreregistrationError, match="is not under"):
        _cross_check_models(document, folder)


def test_cross_check_refuses_a_saved_model_file_with_another_hash(tmp_path):
    document = _pinned()
    folder = _models(tmp_path, document)
    (folder / document.ladder.rungs[0].saved[0].file).write_bytes(b"another")

    with pytest.raises(preregistration.PreregistrationError, match="pinned sha256"):
        _cross_check_models(document, folder)


def test_cross_check_names_every_bad_model_and_the_other_disagreements(tmp_path):
    document = _pinned(**THREE_SEEDS, split__salt="another-salt")
    folder = _models(tmp_path, document)
    for pin in document.ladder.rungs[0].saved[:2]:
        (folder / pin.file).write_bytes(b"x")

    with pytest.raises(preregistration.PreregistrationError) as refusal:
        _cross_check_models(document, folder)

    assert str(refusal.value).count("pinned sha256") == 2
    assert "split rule" in str(refusal.value)


def test_cross_check_refuses_a_missing_models_folder(tmp_path):
    with pytest.raises(preregistration.PreregistrationError, match="is not under"):
        _cross_check_models(_document(), tmp_path / "none")


def test_freeze_passes_models_dir_to_the_cross_check(tmp_path):
    document = _pinned()
    folder = _models(tmp_path, document)
    (folder / document.ladder.rungs[0].saved[0].file).write_bytes(b"another")
    frozen = tmp_path / "frozen"

    with pytest.raises(preregistration.PreregistrationError, match="pinned sha256"):
        preregistration.freeze(
            document, frozen, estates_dir=ESTATES, holdout_dir=HOLDOUT, models_dir=folder
        )
    assert not frozen.exists()
    (folder / document.ladder.rungs[0].saved[0].file).write_bytes(
        document.ladder.rungs[0].saved[0].file.encode()
    )
    preregistration.freeze(
        document, frozen, estates_dir=ESTATES, holdout_dir=HOLDOUT, models_dir=folder
    )
    assert preregistration.load_frozen(frozen) == document
