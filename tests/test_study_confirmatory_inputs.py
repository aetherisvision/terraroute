"""Tests of the fixed score models and the inputs of the statistics (seam c, issue #154).

The exports root holds one copy of the course sample as the only development export of a
planted estate, ``mrms``. The Phase 4 record is made by ``calibration.run --rehearsal`` on that
export, in a scratch folder, and installed beside the planted preregistration with the stamp a
test needs. No calibration, test or held-out row exists in these tests, and ``gcloud`` is never
called.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest
from test_study_confirmatory import (
    COMMIT,
    COURSE_MRMS,
    HELD_OUT,
    PLANTED,
    TRAINING,
    Study,
    _build_study,
    _tree,
)

from terraroute.study import confirmatory, confirmatory_inputs
from terraroute.study.baselines import expected_error, physics_rule, saved
from terraroute.study.calibration import run as phase4
from terraroute.study.confirmatory_inputs import InputsRefused
from terraroute.study.holdout import HoldoutGuard

ESTATE = PLANTED["scores_estate"]
TESTS = {"holm_family": ["H1", "H2", "H3"], "h2_unit": "event"}  # what the statistics read
REAL_STAMP = phase4.STAMP
REHEARSAL_STAMP = phase4.REHEARSAL_STAMP


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """Rung 3 fitted on the course sample with its pins, and the rehearsal Phase 4 record that
    ``calibration.run --rehearsal`` writes for the planted study that holds those pins."""
    root = tmp_path_factory.mktemp("made")
    models = root / "models"
    saved.fit(3, ESTATE, [COURSE_MRMS], models, [0], require_pairs=False)
    entry = json.loads((models / saved.PINS_NAME).read_text())["models"][0]
    with pytest.MonkeyPatch.context() as patch:
        study = _build_study(root / "study", patch, [entry], tests=TESTS)
        scratch = root / "scratch"
        path = phase4.run(
            study.prereg,
            study.exports,
            scratch,
            estates_dir=study.estates,
            holdout_dir=study.holdout,
            rehearsal=True,
            require_pairs=False,
        )
    return models, entry, json.loads(path.read_text()), study.document.sha256()


def _install(study: Study, record: dict) -> Path:
    """Write ``record`` as the Phase 4 record beside the study's preregistration."""
    folder = study.root / "data" / "calibration"
    folder.mkdir(parents=True, exist_ok=True)
    content = json.dumps(record, indent=2, sort_keys=True).encode() + b"\n"
    (folder / phase4.RECORD_NAME).write_bytes(content)
    sidecar = f"{hashlib.sha256(content).hexdigest()}  {phase4.RECORD_NAME}\n"
    (folder / (phase4.RECORD_NAME + ".sha256")).write_text(sidecar)
    return folder / phase4.RECORD_NAME


@pytest.fixture
def ready(tmp_path, monkeypatch, made) -> Study:
    """A planted study holding the saved H1 model and a Phase 4 record stamped as the real one."""
    models, entry, record, sha = made
    shutil.copytree(models, tmp_path / "data" / "models")
    study = _build_study(tmp_path, monkeypatch, [entry], tests=TESTS)
    assert study.document.sha256() == sha
    _install(study, {**record, "stamp": REAL_STAMP})
    return study


def _fix(study: Study, *, save=True, rehearse=False, models=None, **options):
    return confirmatory_inputs.fix_score_models(
        study.document,
        exports=options.pop("exports", study.exports),
        estates=study.estates,
        preregistration_dir=study.prereg,
        guard=HoldoutGuard(confirmatory.load_frozen_holdout(study.holdout)),
        models=study.root / "fixed-models" if models is None else models,
        save=save,
        rehearse=rehearse,
        require_pairs=False,
        **options,
    )


def _record(study: Study) -> dict:
    return json.loads((study.root / "data" / "calibration" / phase4.RECORD_NAME).read_text())


# --- the Phase 4 record ------------------------------------------------------------------


def _read(study: Study, rehearse=False):
    return confirmatory_inputs.read_phase4_record(study.prereg, study.document, rehearse=rehearse)


def test_the_record_is_read_and_its_hash_is_returned(ready):
    record, sha = _read(ready)

    path = ready.root / "data" / "calibration" / phase4.RECORD_NAME
    assert sha == hashlib.sha256(path.read_bytes()).hexdigest()
    assert record["stamp"] == REAL_STAMP


def _mutate(**changes):
    def edit(record):
        record.update(changes)

    return edit


def _other_chosen(record):
    record["estates"][ESTATE]["chosen_score"] = "constant_radius"


def _missing_estate(record):
    del record["estates"][ESTATE]


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (_mutate(schema_version="terraroute-phase4-record/2"), "schema"),
        (_mutate(stamp="a calibration of something else"), "stamp"),
        (_mutate(stamp=REHEARSAL_STAMP), "stamp"),  # a rehearsal record outside --rehearse
        (_mutate(preregistration_sha256="0" * 64), "another preregistration"),
        (_missing_estate, "does not hold the estate"),
        (_other_chosen, "chosen score"),
    ],
)
def test_a_record_that_does_not_fit_is_refused(ready, edit, match):
    record = _record(ready)
    edit(record)
    _install(ready, record)

    with pytest.raises(InputsRefused, match=match):
        _read(ready)


def test_a_rehearsal_record_is_accepted_only_in_a_rehearsal(ready):
    _install(ready, {**_record(ready), "stamp": REHEARSAL_STAMP})

    assert _read(ready, rehearse=True)[0]["stamp"] == REHEARSAL_STAMP
    with pytest.raises(InputsRefused, match="stamp"):
        _read(ready)


def test_a_record_whose_bytes_do_not_match_its_hash_is_refused(ready):
    path = ready.root / "data" / "calibration" / phase4.RECORD_NAME
    path.write_bytes(path.read_bytes().replace(b"{", b"{ ", 1))

    with pytest.raises(InputsRefused, match="hashes to"):
        _read(ready)


def test_a_sidecar_that_names_another_file_is_refused(ready):
    sidecar = ready.root / "data" / "calibration" / (phase4.RECORD_NAME + ".sha256")
    digest = sidecar.read_text().split()[0]
    sidecar.write_text(f"{digest}  rehearsal-{phase4.RECORD_NAME}\n")

    with pytest.raises(InputsRefused, match="hashes to"):
        _read(ready)


def test_a_missing_record_and_a_missing_hash_file_are_refused(ready):
    folder = ready.root / "data" / "calibration"
    (folder / (phase4.RECORD_NAME + ".sha256")).unlink()
    with pytest.raises(InputsRefused, match="hash file"):
        _read(ready)
    (folder / phase4.RECORD_NAME).unlink()
    with pytest.raises(InputsRefused, match="is missing"):
        _read(ready)


# --- the refit ---------------------------------------------------------------------------


def test_the_refit_is_refused_when_one_hash_one_file_or_the_train_rows_differ(ready):
    def one_hash(record):
        entry = record["estates"][ESTATE]["models_fixed"]
        entry["point"] = "0" * 64

    def one_file(record):
        files = record["estates"][ESTATE]["files"]
        files[next(iter(files))] = "0" * 64

    def train_rows(record):
        record["estates"][ESTATE]["train_rows"] += 1

    good = _record(ready)
    for edit, match in ((one_hash, "models_fixed"), (one_file, "files"), (train_rows, "train")):
        record = copy.deepcopy(good)
        edit(record)
        _install(ready, record)
        with pytest.raises(InputsRefused, match=match):
            _fix(ready, models=ready.root / f"models-{match}")
    assert not list(ready.root.glob("models-*"))  # nothing was written for a refused refit


def test_the_refit_reads_train_and_validation_rows_only(ready, monkeypatch):
    seen = []
    original = confirmatory_inputs.load_ladder_frame

    def spy(export, **options):
        seen.append(options["splits"])
        return original(export, **options)

    monkeypatch.setattr(confirmatory_inputs, "load_ladder_frame", spy)

    _fix(ready)

    assert seen and set(seen) <= {("train", "validation"), ("validation",)}
    assert ("train", "validation") in seen


def test_the_refit_refuses_a_held_out_window_before_any_row(ready, monkeypatch):
    export = ready.exports / "mrms" / HELD_OUT
    shutil.copytree(ready.exports / "mrms" / TRAINING, export)
    digest = hashlib.sha256((export / "manifest.json").read_bytes()).hexdigest()
    with (ready.estates / "SHA256SUMS").open("a") as sums:
        sums.write(f"{digest}  manifests/mrms-{HELD_OUT}.manifest.json\n")
    monkeypatch.setattr(
        confirmatory_inputs, "load_ladder_frame", lambda *a, **k: pytest.fail("a row was read")
    )

    with pytest.raises(confirmatory.HeldOutDataError, match="held-out"):
        _fix(ready)


def test_the_refit_needs_the_development_exports(ready):
    with pytest.raises(InputsRefused, match="--exports"):
        _fix(ready, exports=None)


# --- the saved files and the loader ------------------------------------------------------


def test_the_files_and_pins_are_written_once_and_loaded_back(ready):
    folder = ready.root / "fixed-models"

    fixed = _fix(ready)

    pins = json.loads((folder / confirmatory_inputs.PINS_NAME).read_text())
    [entry] = pins["models"]
    assert sorted(p.name for p in folder.iterdir()) == sorted([entry["file"], "pins.json"])
    assert entry["sha256"] == hashlib.sha256((folder / entry["file"]).read_bytes()).hexdigest()
    assert entry["validation_predictions"] == _record(ready)["estates"][ESTATE]["models_fixed"]
    assert pins["phase4_record_sha256"] == fixed.record_sha256
    assert set(fixed.estates) == {ESTATE}
    with pytest.raises(InputsRefused, match="written once"):
        _fix(ready)


def test_the_run_loads_the_files_and_never_refits(ready, monkeypatch):
    _fix(ready)

    def refit(*args, **kwargs):
        raise AssertionError("the run refitted a model")

    monkeypatch.setattr(phase4, "_Fitted", refit)
    monkeypatch.setattr(phase4, "fit_score_models", refit)
    fixed = _fix(ready, save=False)

    assert set(fixed.estates) == {ESTATE}


def test_a_changed_file_is_refused_by_its_hash_before_it_is_read(ready, monkeypatch):
    _fix(ready)
    folder = ready.root / "fixed-models"
    [model] = [p for p in folder.iterdir() if p.suffix == ".bin"]
    model.write_bytes(model.read_bytes() + b"x")
    monkeypatch.setattr(saved, "_deserialise", lambda data: pytest.fail("deserialised"))

    with pytest.raises(InputsRefused, match="nothing was loaded"):
        _fix(ready, save=False)


def test_a_changed_prediction_hash_is_refused(ready):
    _fix(ready)
    path = ready.root / "fixed-models" / confirmatory_inputs.PINS_NAME
    pins = json.loads(path.read_text())
    pins["models"][0]["validation_predictions"]["point"] = "0" * 64
    path.write_text(json.dumps(pins))

    with pytest.raises(InputsRefused, match="validation predictions differ"):
        _fix(ready, save=False)


def test_a_pin_that_agrees_with_the_file_but_not_with_the_record_is_refused(ready):
    _fix(ready)
    record = _record(ready)
    record["estates"][ESTATE]["models_fixed"]["spread"] = "0" * 64
    _install(ready, record)
    path = ready.root / "fixed-models" / confirmatory_inputs.PINS_NAME
    pins = json.loads(path.read_text())
    pins["phase4_record_sha256"] = hashlib.sha256(
        (ready.root / "data" / "calibration" / phase4.RECORD_NAME).read_bytes()
    ).hexdigest()
    path.write_text(json.dumps(pins))

    with pytest.raises(InputsRefused, match="models_fixed"):
        _fix(ready, save=False)


def test_pins_that_name_another_record_or_another_preregistration_are_refused(ready):
    _fix(ready)
    path = ready.root / "fixed-models" / confirmatory_inputs.PINS_NAME
    good = json.loads(path.read_text())
    for key, match in (
        ("phase4_record_sha256", "another Phase 4 record"),
        ("preregistration_sha256", "another preregistration"),
    ):
        path.write_text(json.dumps({**good, key: "0" * 64}))
        with pytest.raises(InputsRefused, match=match):
            _fix(ready, save=False)


def test_missing_pins_are_refused(ready):
    with pytest.raises(InputsRefused, match="pins"):
        _fix(ready, save=False)


# --- the preflight and the run, before any marker ----------------------------------------


def _preflight(study: Study, **options):
    return confirmatory.preflight(
        study.prereg,
        options.pop("out", study.out),
        confirmatory=study.document.sha256(),
        sums=study.sums,
        estates_dir=study.estates,
        holdout_dir=study.holdout,
        models_dir=study.root / "data" / "models",
        exports_root=study.exports,
        require_pairs=False,
        **options,
    )


def test_the_preflight_writes_the_fixed_models_and_nothing_else(ready):
    before = _tree(ready.root)

    _preflight(ready)

    after = _tree(ready.root)
    assert {k for k in after if k not in before} == {
        f"data/fixed-models/{name}"
        for name in sorted(p.name for p in (ready.root / "data" / "fixed-models").iterdir())
    }
    assert {k: v for k, v in after.items() if k in before} == before
    assert not ready.out.exists()


def test_the_preflight_writes_the_models_into_out_dir_fixed_models(ready, monkeypatch):
    scratch = ready.root / "scratch"
    monkeypatch.setenv("OUT_DIR", str(scratch))

    _preflight(ready, out=scratch / "confirmatory")

    assert (scratch / "fixed-models" / confirmatory_inputs.PINS_NAME).is_file()
    assert not (scratch / "confirmatory").exists()


def test_the_preflight_refuses_a_record_that_does_not_fit_and_writes_nothing(ready):
    _install(ready, {**_record(ready), "stamp": REHEARSAL_STAMP})
    before = _tree(ready.root)

    with pytest.raises(confirmatory.RunRefused, match="stamp"):
        _preflight(ready)

    assert _tree(ready.root) == before


def test_preflight_refuses_a_changed_models_hash_and_writes_nothing(ready):
    record = _record(ready)
    record["estates"][ESTATE]["models_fixed"]["point"] = "0" * 64
    _install(ready, record)

    with pytest.raises(confirmatory.RunRefused, match="models_fixed"):
        _preflight(ready)
    assert not ready.out.exists()


def _run(study: Study, **options):
    return study.run(
        exports_root=study.exports,
        require_pairs=False,
        models_dir=study.root / "data" / "models",
        **options,
    )


def test_the_run_loads_the_preflights_files_before_the_marker_and_never_refits(ready, monkeypatch):
    _preflight(ready)
    events = []

    def refit(*args, **kwargs):
        raise AssertionError("the run refitted a model")

    def gcloud(*args):
        events.append(("gcloud", (ready.out / confirmatory.MARKER_NAME).exists()))
        return subprocess.CompletedProcess(args, 1, "", "denied")

    monkeypatch.setattr(phase4, "_Fitted", refit)
    monkeypatch.setattr(confirmatory, "_gcloud", gcloud)

    with pytest.raises(confirmatory.RunRefused, match="failed after the marker"):
        _run(ready)

    assert events == [("gcloud", True)]  # the models were fixed, then the marker, then staging
    marker = json.loads((ready.out / confirmatory.MARKER_NAME).read_text())
    assert (
        marker["inputs"]["phase4_record_sha256"]
        == hashlib.sha256(
            (ready.root / "data" / "calibration" / phase4.RECORD_NAME).read_bytes()
        ).hexdigest()
    )


def _change_a_file(folder):
    [model] = [p for p in folder.iterdir() if p.suffix == ".bin"]
    model.write_bytes(model.read_bytes() + b"x")


def _change_a_prediction_hash(folder):
    path = folder / confirmatory_inputs.PINS_NAME
    pins = json.loads(path.read_text())
    pins["models"][0]["validation_predictions"]["spread"] = "0" * 64
    path.write_text(json.dumps(pins))


@pytest.mark.parametrize("damage", [_change_a_file, _change_a_prediction_hash])
def test_a_changed_file_or_prediction_hash_refuses_the_run_before_the_marker(
    ready, monkeypatch, damage
):
    _preflight(ready)
    damage(ready.out.parent / "fixed-models")
    monkeypatch.setattr(confirmatory, "_gcloud", lambda *a: pytest.fail("gcloud before marker"))

    with pytest.raises(confirmatory.RunRefused, match="no marker was written"):
        _run(ready)

    assert not ready.out.exists()


def test_the_run_refuses_before_the_marker_when_the_preflight_saved_nothing(ready):
    with pytest.raises(confirmatory.RunRefused, match="no marker was written"):
        _run(ready)

    assert not ready.out.exists()


# --- the inputs of the statistics ---------------------------------------------------------


@pytest.fixture
def rows(ready):
    """The planted estate's validation rows as the rehearsal loads them, and the fixed models."""
    fixed = _fix(ready)
    guard = HoldoutGuard(confirmatory.load_frozen_holdout(ready.holdout))
    window = confirmatory.proposed_windows()[TRAINING]
    pooled = confirmatory.load_validation_estates(
        guard, window, ready.document, ready.estates, ready.exports, require_pairs=False
    )
    return pooled, fixed


def _prepare(study: Study, pooled, fixed, document=None):
    return confirmatory_inputs.prepare_confirmatory_inputs(
        document or study.document, pooled, fixed, models_dir=study.root / "data" / "models"
    )


class _Method:
    """A stand-in expected-error routing: every config goes to one method."""

    def __init__(self):
        self.calls = []

    def __call__(self, frame, fields):
        self.calls.append((frame, dict(fields)))
        return physics_rule.fixed_method(frame, "nearest")


def test_the_inputs_hold_what_the_statistics_read(ready, rows, monkeypatch):
    pooled, fixed = rows
    routing = _Method()
    monkeypatch.setattr(expected_error, "route", routing)

    [(estate, given)] = _prepare(ready, pooled, fixed).items()

    frame = pooled[ESTATE].rows
    assert estate == ESTATE and given.rows is frame
    assert given.stratum is pooled[ESTATE].stratum
    assert list(given.quantiles.columns) == ["rmse"]
    for part in (given.quantiles, given.prediction, given.spread):
        assert part.index.equals(frame.keys.index)
    assert given.record == _record(ready)["estates"][ESTATE]
    assert set(given.routings) == {"baseline", "expected_error", "rung:0"}
    [(called, fields)] = routing.calls
    assert called is frame and fields == dict(pooled[ESTATE].fields)


class _Guarded:
    """The refitted point model, which fails when it is asked to route."""

    def __init__(self, real):
        self.real = real

    def predict(self, frame):
        return self.real.predict(frame)

    def route(self, frame):
        raise AssertionError("the refitted point model was asked to route")


def test_the_rung_routing_comes_from_the_saved_model_and_not_the_point_model(
    ready, rows, monkeypatch
):
    pooled, fixed = rows
    estate = fixed.estates[ESTATE]
    models = estate.models._replace(point=_Guarded(estate.models.point))
    fixed = confirmatory_inputs.FixedModels(
        fixed.record,
        fixed.record_sha256,
        {ESTATE: type(estate)(ESTATE, models, estate.quantiles, "")},
    )
    monkeypatch.setattr(expected_error, "route", _Method())
    loads = []
    real = saved.load_model

    def spy(module, path, digest, fields=None):
        loads.append((module, Path(path), digest))
        return real(module, path, digest, fields)

    monkeypatch.setattr(saved, "load_model", spy)

    given = _prepare(ready, pooled, fixed)[ESTATE]

    [pin] = ready.document.ladder.rungs[0].saved
    assert loads == [
        (
            ready.document.ladder.rungs[0].module,
            ready.root / "data" / "models" / pin.file,
            pin.sha256,
        )
    ]
    direct = saved.load_boosted(ready.root / "data" / "models" / pin.file, pin.sha256)
    pd.testing.assert_series_equal(given.routings["rung:0"], direct.route(pooled[ESTATE].rows))


def test_the_baseline_is_bilinear_on_every_config_and_select_baseline_is_never_called(
    ready, rows, monkeypatch
):
    pooled, fixed = rows
    monkeypatch.setattr(expected_error, "route", _Method())
    monkeypatch.setattr(
        physics_rule, "select_baseline", lambda *a, **k: pytest.fail("select_baseline was called")
    )

    given = _prepare(ready, pooled, fixed)[ESTATE]

    baseline = given.routings["baseline"]
    assert set(baseline) == {"bilinear"}
    assert set(baseline.index) == set(pooled[ESTATE].rows.keys["config_id"])


def test_a_baseline_other_than_fixed_bilinear_is_refused(ready, rows, monkeypatch):
    pooled, fixed = rows
    monkeypatch.setattr(expected_error, "route", _Method())
    document = ready.document.model_copy(deep=True)
    document.ladder.baselines[ESTATE] = "fixed_nearest"

    with pytest.raises(InputsRefused, match="fixed_bilinear"):
        _prepare(ready, pooled, fixed, document)


def test_a_config_without_its_pair_file_is_refused_not_a_traceback(ready, rows):
    pooled, fixed = rows
    pooled = {ESTATE: dataclasses.replace(pooled[ESTATE], fields={})}

    with pytest.raises(InputsRefused, match=rf"{ESTATE}: expected-error routing: no pair file"):
        _prepare(ready, pooled, fixed)


def test_an_estate_without_h1_gets_no_routing_and_no_expected_error(ready, rows, monkeypatch):
    pooled, fixed = rows
    monkeypatch.setattr(
        expected_error, "route", lambda *a, **k: pytest.fail("expected-error routing was made")
    )
    monkeypatch.setattr(saved, "load_model", lambda *a, **k: pytest.fail("a model was loaded"))
    document = ready.document.model_copy(deep=True)
    document.confirmatory_tests.h1_rungs.clear()

    given = _prepare(ready, pooled, fixed, document)[ESTATE]

    assert dict(given.routings) == {}


def test_rows_that_do_not_match_the_estates_are_refused(ready, rows):
    pooled, fixed = rows

    with pytest.raises(InputsRefused, match="scores.per_estate"):
        _prepare(ready, {}, fixed)


# --- the rehearsal, end to end -------------------------------------------------------------


def test_a_rehearsal_runs_end_to_end_on_validation_rows_and_writes_statistics(ready, monkeypatch):
    """``calibration.run --rehearsal`` made the record; the rehearsal fits, saves, loads and
    computes H1 to H3. The course sample has no pair files, so expected-error routing is the
    stand-in; every other step is the real one."""
    _install(ready, {**_record(ready), "stamp": REHEARSAL_STAMP})
    monkeypatch.setattr(expected_error, "route", _Method())
    monkeypatch.setattr(confirmatory, "_commit", lambda: COMMIT)

    path = ready.rehearse(models_dir=ready.root / "data" / "models")

    record = json.loads(path.read_text())
    assert record["stamp"] == confirmatory.REHEARSAL_STAMP
    assert set(record["statistics"]) >= {"H1", "H2", "H3"}
    assert (
        record["inputs"]["phase4_record_sha256"]
        == hashlib.sha256(
            (ready.root / "data" / "calibration" / phase4.RECORD_NAME).read_bytes()
        ).hexdigest()
    )
    assert (ready.rehearsal_out / "fixed-models" / confirmatory_inputs.PINS_NAME).is_file()
    assert not ready.out.exists()  # no marker: the one run is not used up
    assert confirmatory.UNBUILT_SEAMS == ()
