"""Tests of the confirmatory run's frame: its refusals, its marker, its guard and its rehearsal.

Seam (a), the statistics, is built and tested in ``test_study_confirmatory_statistics``. Seam
(b), ``load_confirmatory_rows`` and the staging, and seam (c), ``fix_score_models`` and
``prepare_confirmatory_inputs`` (tested in ``test_study_confirmatory_inputs``), are built; these
tests use stand-ins for the seams to test the order of the run and the record writer.
No held-out row exists in these tests: the exports root holds one copy of the course sample as
the only development export of a planted estate, ``gcloud`` is always a stand-in, and the
``SHA256SUMS`` is planted under the scratch root. The exports that load as test rows are
stamped slices of the course sample, one per export of the draw, under a scratch root.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute  # noqa: F401 - makes pa.compute available
import pytest
from test_study_preregistration import HOLDOUT, VALUES

from terraroute.data.products.windows import held_out_window_names, training_window_names
from terraroute.study import confirmatory, preregistration
from terraroute.study.baselines import saved
from terraroute.study.holdout import ConfirmatoryGuard, HeldOutDataError, HoldoutGuard

HERE = Path(__file__).resolve().parent
COURSE_MRMS = HERE.parent / "data" / "course_sample" / "tier_b" / "mrms"
PLANTED = json.loads((HERE / "fixtures" / "confirmatory" / "planted_overrides.json").read_text())
HELD_OUT, TRAINING = held_out_window_names()[0], training_window_names()[0]
REPO = Path(__file__).resolve().parents[1]
NOTE = confirmatory.CLARIFICATIONS_NAME
AVAILABILITY = confirmatory.AVAILABILITY_NAME
UNAVAILABLE = "mrms/2024-01-01_2025-12-31/lower-michigan-thumb"
REPO_PREREG = REPO / "data" / "preregistration"
COMMIT = "0123456789abcdef0123456789abcdef01234567"
ROWS_FROM = "gs://planted-bucket/estates"


@dataclasses.dataclass
class Study:
    root: Path
    prereg: Path
    out: Path
    rehearsal_out: Path
    estates: Path
    holdout: Path
    exports: Path
    document: preregistration.Preregistration
    sums: Path
    rows: Path

    def run(self, window=None, **options):
        if window is not None:
            options["window"] = window
        if not options.get("rehearse"):
            options.setdefault("confirmatory", self.document.sha256())
            options.setdefault("rows", self.rows)
            options.setdefault("rows_from", ROWS_FROM)
            options.setdefault("sums", self.sums)
            options.setdefault("exports_root", self.exports)
        return confirmatory.run(
            self.prereg,
            options.pop("out", self.out),
            estates_dir=self.estates,
            holdout_dir=options.pop("holdout_dir", self.holdout),
            **options,
        )

    def rehearse(self, window=TRAINING, **options):
        return self.run(
            window,
            out=options.pop("out", self.rehearsal_out),
            rehearse=True,
            exports_root=self.exports,
            require_pairs=False,
            **options,
        )


def _build_study(
    tmp_path, monkeypatch, saved=None, scored=None, frozen_draw=False, tests=None
) -> Study:
    """A frozen planted preregistration under ``data/preregistration`` of a scratch root.

    ``saved`` replaces the planted pins of the saved models, which name a file that exists
    nowhere. ``scored`` names the estates of ``scores.per_estate``, in order, each with the
    planted tolerance and baseline; by default the planted document scores ``mrms`` only.
    ``tests`` updates the planted ``confirmatory_tests`` (the statistics read the frozen ones).
    ``frozen_draw`` plants the ``held_out_draw`` of the frozen preregistration, so that the
    planted draw requires the frozen draw's 46 exports, less the one the Nov 29 note leaves out.
    """
    export = tmp_path / "exports" / "mrms" / TRAINING
    shutil.copytree(COURSE_MRMS, export)
    estates = tmp_path / "estates"
    estates.mkdir()
    digest = hashlib.sha256((export / "manifest.json").read_bytes()).hexdigest()
    sums = f"{digest}  manifests/mrms-{TRAINING}.manifest.json\n"
    (estates / "SHA256SUMS").write_text(sums)

    values = copy.deepcopy(VALUES)
    values["development_estates_sha256"] = hashlib.sha256(sums.encode()).hexdigest()
    values["tolerances"] = PLANTED["tolerances"]
    values["scores"]["per_estate"][0]["estate"] = PLANTED["scores_estate"]
    values["ladder"]["baselines"] = PLANTED["baselines"]
    values["ladder"]["rungs"][0]["estates"] = PLANTED["rung_estates"]
    values["ladder"]["rungs"][0]["saved"][0]["estate"] = PLANTED["scores_estate"]
    if saved is not None:
        values["ladder"]["rungs"][0]["saved"] = saved
    values["confirmatory_tests"]["h1_rungs"] = PLANTED["h1_rungs"]
    values["confirmatory_tests"].update(tests or {})
    values["ladder"]["upper_quantile"]["estates"] = PLANTED["upper_quantile_estates"]
    values["decision"]["cost_order"] = PLANTED["cost_order"]
    values["decision"]["margin_grid"] = PLANTED["margin_grid"]
    if frozen_draw:
        frozen_values = json.loads((REPO_PREREG / preregistration.FILE_NAME).read_text())
        values["held_out_draw"] = frozen_values["held_out_draw"]
    if scored is not None:
        entry, tolerance = values["scores"]["per_estate"][0], PLANTED["tolerances"][0]
        values["scores"]["per_estate"] = [{**entry, "estate": name} for name in scored]
        values["tolerances"] = [{**tolerance, "estate": name} for name in scored]
        values["ladder"]["baselines"] = {name: PLANTED["baselines"]["mrms"] for name in scored}
    document =preregistration.Preregistration.model_validate_json(json.dumps(values))
    frozen = tmp_path / "data" / "preregistration"
    preregistration.freeze(document, frozen, estates_dir=estates, holdout_dir=HOLDOUT)
    for note in (NOTE, AVAILABILITY):
        for name in (note, note + ".sha256"):
            shutil.copyfile(REPO_PREREG / name, frozen / name)
    monkeypatch.setattr(confirmatory, "_commit", lambda: COMMIT)
    monkeypatch.delenv("OUT_DIR", raising=False)
    manifest = confirmatory.load_frozen_holdout(HOLDOUT)
    keys = sorted(
        k for e in confirmatory.available_exports(document, manifest, frozen) for k in e.keys()
    )
    planted_sums = tmp_path / "planted-sums" / "SHA256SUMS"
    planted_sums.parent.mkdir(parents=True)
    planted_sums.write_text("".join(f"{'0' * 64}  {key}\n" for key in keys))
    return Study(
        tmp_path,
        frozen,
        tmp_path / "data" / "confirmatory",
        tmp_path / "data" / "confirmatory-rehearsal",
        estates,
        HOLDOUT,
        tmp_path / "exports",
        document,
        planted_sums,
        tmp_path / "rows",
    )


@pytest.fixture
def study(tmp_path, monkeypatch) -> Study:
    return _build_study(tmp_path, monkeypatch)


class FakeGuard:
    """Stands in for ConfirmatoryGuard and records how it is built and bound."""

    calls: list = []

    def __init__(self, manifest, preregistration_sha256, *, window=None):
        self.calls.append(("init", preregistration_sha256, window))
        self.sha = preregistration_sha256

    def for_window(self, window):
        self.calls.append(("for_window", window.region))
        return self


@pytest.fixture
def seams(monkeypatch):
    """Answer every seam, recording what they are given and in what order."""
    monkeypatch.setattr(confirmatory, "UNBUILT_SEAMS", ())
    FakeGuard.calls = []
    seen = {
        "order": [],
        "fix": [],
        "stage": [],
        "rows": [],
        "pool": [],
        "prepare": [],
        "statistics": [],
    }

    def fix(document, *, exports, estates, **options):
        seen["order"].append("fix")
        seen["fix"].append((document, exports, estates))
        return "FIXED"

    def stage(source, rows, **options):
        seen["order"].append("stage")
        seen["stage"].append((source, rows))
        return {"bytes": 123, "seconds": 0.5}

    def rows(guard, window, **options):
        seen["order"].append("rows")
        seen["rows"].append((guard, window))
        return "ROWS"

    def pool(document, frames, **options):
        seen["order"].append("pool")
        seen["pool"].append(list(frames))
        return "POOLED"

    def prepare(document, given, fixed, **options):
        seen["order"].append("prepare")
        seen["prepare"].append((document, given, fixed))
        return "INPUTS"

    def statistics(document, given):
        seen["order"].append("statistics")
        seen["statistics"].append((document, given))
        return {"H1": "stand-in"}

    monkeypatch.setattr(confirmatory, "ConfirmatoryGuard", FakeGuard)
    monkeypatch.setattr(confirmatory, "fix_score_models", fix)
    monkeypatch.setattr(confirmatory, "stage_confirmatory_rows", stage)
    monkeypatch.setattr(confirmatory, "load_confirmatory_rows", rows)
    monkeypatch.setattr(confirmatory, "_pool_estates", pool)
    monkeypatch.setattr(confirmatory, "prepare_confirmatory_inputs", prepare)
    monkeypatch.setattr(confirmatory, "compute_confirmatory_statistics", statistics)
    return seen


@pytest.fixture
def seam_c(monkeypatch):
    """Answer seam (c) only, so that a test can stop the run at another seam."""
    monkeypatch.setattr(confirmatory, "fix_score_models", lambda document, **paths: "FIXED")
    monkeypatch.setattr(
        confirmatory, "prepare_confirmatory_inputs", lambda d, rows, fixed, **o: "IN"
    )
    monkeypatch.setattr(
        confirmatory, "stage_confirmatory_rows", lambda *a, **k: {"bytes": 0, "seconds": 0.0}
    )


ORDER = ["fix", "stage", "rows", "pool", "prepare", "statistics"]


def _collapsed(order):
    """The recorded order with the runs of one name (one ``rows`` per window) made one."""
    return [name for i, name in enumerate(order) if i == 0 or order[i - 1] != name]


def _admitted(study):
    """The registered windows the draw admits, in the run's order; Tier A comes after them."""
    manifest = confirmatory.load_frozen_holdout(HOLDOUT)
    exports = confirmatory.available_exports(study.document, manifest, study.prereg)
    return [n for n in confirmatory.proposed_windows() if any(e.window == n for e in exports)]


# --- refusals, all before the marker and before any data ---------------------------------


def _refused(study, match, **options):
    with pytest.raises(confirmatory.RunRefused, match=match):
        study.run(**options)
    assert not study.out.exists()


def test_an_unfrozen_preregistration_is_refused(study, seams):
    (study.prereg / preregistration.HASH_NAME).unlink()
    _refused(study, "do not verify")
    shutil.rmtree(study.prereg)
    _refused(study, "no frozen preregistration")
    assert seams["order"] == []


def test_a_preregistration_whose_bytes_do_not_match_its_hash_is_refused(study, seams):
    path = study.prereg / preregistration.FILE_NAME
    path.write_bytes(path.read_bytes().replace(b'"alpha":0.1', b'"alpha":0.2'))
    _refused(study, "does not match its recorded hash")
    assert seams["order"] == []


def test_a_preregistration_that_disagrees_with_the_estates_is_refused(study, seams):
    (study.estates / "SHA256SUMS").write_text("0" * 64 + "  manifests/mrms-x.manifest.json\n")
    _refused(study, "SHA256SUMS has another hash")


def test_a_broken_held_out_chain_is_refused(study, seams, tmp_path):
    broken = tmp_path / "broken-holdout"
    shutil.copytree(HOLDOUT, broken)
    (broken / "holdout-manifest.json.sha256").unlink()
    _refused(study, "do not verify", holdout_dir=broken)
    assert seams["order"] == []


def test_a_chain_other_than_the_preregistered_one_is_refused(study, seams, tmp_path):
    first_only = tmp_path / "first-only"
    first_only.mkdir()
    for name in ("holdout-manifest.json", "holdout-manifest.json.sha256"):
        shutil.copy(HOLDOUT / name, first_only / name)
    _refused(study, "other hashes", holdout_dir=first_only)


def test_an_unregistered_window_and_a_window_in_the_real_run_are_refused(study, seams):
    with pytest.raises(confirmatory.RunRefused, match="not one of the registered"):
        study.rehearse(window="atlantis")
    _refused(study, "takes no window", window=TRAINING)
    assert not study.rehearsal_out.exists()
    assert FakeGuard.calls == [] and seams["order"] == []


def test_an_unknown_or_dirty_commit_is_refused_before_the_marker(study, seams, monkeypatch):
    for commit in ("unknown", COMMIT + "-dirty"):
        monkeypatch.setattr(confirmatory, "_commit", lambda commit=commit: commit)
        _refused(study, "names the commit")


def test_the_run_writes_to_the_confirmatory_directory_beside_the_preregistration(study, seams):
    _refused(study, "confirmatory directory only", out=study.root / "elsewhere")
    assert not (study.root / "elsewhere").exists()


# --- the marker --------------------------------------------------------------------------


def test_the_marker_is_written_before_any_data_is_read(study, seams, monkeypatch):
    present = []
    stage, rows = confirmatory.stage_confirmatory_rows, confirmatory.load_confirmatory_rows

    def staged(*args, **options):
        present.append((study.out / confirmatory.MARKER_NAME).exists())
        return stage(*args, **options)

    def loaded(guard, window, **options):
        present.append((study.out / confirmatory.MARKER_NAME).exists())
        return rows(guard, window, **options)

    monkeypatch.setattr(confirmatory, "stage_confirmatory_rows", staged)
    monkeypatch.setattr(confirmatory, "load_confirmatory_rows", loaded)

    study.run()

    assert present == [True] * (1 + len(_admitted(study)) + 1)
    marker = json.loads((study.out / confirmatory.MARKER_NAME).read_text())
    assert marker["inputs"]["preregistration_sha256"] == study.document.sha256()
    assert marker["commit"] == COMMIT and marker["windows"] == [*_admitted(study), None]


def test_a_second_run_is_refused_when_a_marker_exists_and_reads_nothing(study, seams):
    study.out.mkdir(parents=True)
    (study.out / confirmatory.MARKER_NAME).write_text("{}\n")

    with pytest.raises(confirmatory.RunRefused, match="made once"):
        study.run()

    assert seams["order"] == [] and FakeGuard.calls == []
    assert [p.name for p in study.out.iterdir()] == [confirmatory.MARKER_NAME]


def test_a_second_run_is_refused_when_a_record_exists(study, seams):
    path = study.run()
    before = path.read_bytes()

    with pytest.raises(confirmatory.RunRefused, match="made once"):
        study.run()

    assert path.read_bytes() == before and _collapsed(seams["order"]) == ORDER


def test_the_score_models_are_fixed_before_the_marker_and_before_any_row(study, seams, monkeypatch):
    present = []
    original = confirmatory.fix_score_models

    def fix(document, **paths):
        present.append((study.out / confirmatory.MARKER_NAME).exists())
        return original(document, **paths)

    monkeypatch.setattr(confirmatory, "fix_score_models", fix)

    study.run()

    assert present == [False]
    assert _collapsed(seams["order"]) == ORDER
    assert seams["fix"][0][2] == study.estates


def test_the_marker_is_created_exclusively(study, seams):
    study.out.mkdir(parents=True)
    marker = study.out / confirmatory.MARKER_NAME
    marker.write_text("first\n")

    with pytest.raises(confirmatory.RunRefused, match="made once"):
        confirmatory._start_marker(study.out, {"second": True})

    assert marker.read_text() == "first\n"


def test_a_readme_in_the_confirmatory_directory_is_not_a_record(study, seams):
    study.out.mkdir(parents=True)
    (study.out / "README.md").write_text("held-out record\n")

    assert study.run().name == confirmatory.RECORD_NAME


def test_there_is_no_overwrite_flag(study, capsys):
    with pytest.raises(SystemExit):
        confirmatory.main([str(study.prereg), str(study.out), "--force"])
    assert "--force" in capsys.readouterr().err


# --- the seams are not built -------------------------------------------------------------


def _main(study, *extra, exports=True):
    given = ["--exports", str(study.exports)] if exports else []
    return confirmatory.main(
        [
            str(study.prereg),
            str(study.out),
            "--confirmatory",
            study.document.sha256(),
            "--rows",
            str(study.rows),
            "--rows-from",
            ROWS_FROM,
            "--sums",
            str(study.sums),
            *given,
            "--estates",
            str(study.estates),
            "--holdout",
            str(study.holdout),
            *extra,
        ]
    )


def test_the_run_refuses_at_fix_score_models_before_any_marker(study, monkeypatch, capsys):
    monkeypatch.setattr(confirmatory, "ConfirmatoryGuard", FakeGuard)
    monkeypatch.setattr(confirmatory, "_gcloud", lambda *a: pytest.fail("gcloud before marker"))
    FakeGuard.calls = []

    assert _main(study) == 1  # no Phase 4 record is planted

    assert "Phase 4 record" in capsys.readouterr().err
    assert not study.out.exists()
    assert FakeGuard.calls == []
    assert _main(study, exports=False) == 1  # nothing spent; no --exports refuses again
    assert "--exports" in capsys.readouterr().err


def test_the_run_refuses_at_the_loader_without_a_result_and_the_next_run_is_refused(
    study, seam_c, monkeypatch, capsys
):
    monkeypatch.setattr(confirmatory, "UNBUILT_SEAMS", ())
    assert _main(study) == 1  # the staged folder holds no export: the loader refuses

    assert "the rows folder" in capsys.readouterr().err
    assert [p.name for p in study.out.iterdir()] == [confirmatory.MARKER_NAME]
    assert _main(study) == 1
    assert "made once" in capsys.readouterr().err


def test_a_refusal_of_prepare_confirmatory_inputs_leaves_the_marker_and_no_result(
    study, monkeypatch, capsys
):
    monkeypatch.setattr(confirmatory, "ConfirmatoryGuard", FakeGuard)
    monkeypatch.setattr(confirmatory, "fix_score_models", lambda document, **paths: "FIXED")
    monkeypatch.setattr(confirmatory, "load_confirmatory_rows", lambda guard, window, **kw: "ROWS")
    monkeypatch.setattr(confirmatory, "_pool_estates", lambda document, frames, **kw: "POOLED")
    monkeypatch.setattr(
        confirmatory, "stage_confirmatory_rows", lambda *a, **k: {"bytes": 0, "seconds": 0.0}
    )

    def prepare(document, rows, fixed, **options):
        raise confirmatory.RunRefused("planted refusal")

    monkeypatch.setattr(confirmatory, "prepare_confirmatory_inputs", prepare)

    assert _main(study) == 1

    assert "planted refusal" in capsys.readouterr().err
    assert [p.name for p in study.out.iterdir()] == [confirmatory.MARKER_NAME]


SEAM_CALLS = {
    "load_confirmatory_rows": lambda seam: seam(
        None, None, root=None, sums=None, preregistration=None
    ),
    "compute_confirmatory_statistics": lambda seam: seam(None, None),
    "fix_score_models": lambda seam: seam(
        None,
        exports=None,
        estates=None,
        preregistration_dir=None,
        guard=None,
        models=None,
        save=False,
    ),
    "prepare_confirmatory_inputs": lambda seam: seam(None, None, None),
}


def test_every_seam_that_raises_not_implemented_is_named_in_the_unbuilt_seams():
    assert set(SEAM_CALLS) == {
        "load_confirmatory_rows",
        "compute_confirmatory_statistics",
        "fix_score_models",
        "prepare_confirmatory_inputs",
    }
    for name, call in SEAM_CALLS.items():
        try:
            call(getattr(confirmatory, name))
        except NotImplementedError:
            assert name in confirmatory.UNBUILT_SEAMS
        except Exception:  # noqa: BLE001 - any other failure means the seam is built
            assert name not in confirmatory.UNBUILT_SEAMS
        else:
            assert name not in confirmatory.UNBUILT_SEAMS


def test_no_seam_is_unbuilt():
    assert confirmatory.UNBUILT_SEAMS == ()


def test_the_real_run_refuses_while_a_seam_is_named_unbuilt_and_writes_no_marker(
    study, monkeypatch
):
    monkeypatch.setattr(confirmatory, "UNBUILT_SEAMS", ("a_planted_seam",))
    with pytest.raises(confirmatory.RunRefused) as refused:
        study.run()

    assert "a_planted_seam" in str(refused.value)
    assert "no marker was written" in str(refused.value)
    assert not study.out.exists()
    assert not list(study.root.rglob(confirmatory.MARKER_NAME))


def test_the_loader_refuses_anything_but_a_confirmatory_guard():
    with pytest.raises(HeldOutDataError, match="ConfirmatoryGuard"):
        confirmatory.load_confirmatory_rows(
            None, None, root=None, sums=None, preregistration=None, preregistration_dir=None
        )


def test_compute_confirmatory_statistics_calls_the_statistics_module(monkeypatch):
    seen = []

    def statistics(document, inputs):
        seen.append((document, inputs))
        return {"done": True}

    monkeypatch.setattr(confirmatory.confirmatory_statistics, "statistics", statistics)

    assert confirmatory.compute_confirmatory_statistics("DOC", "INPUTS") == {"done": True}
    assert seen == [("DOC", "INPUTS")]
    assert "clarifications-2026-11-23" in confirmatory.compute_confirmatory_statistics.__doc__


# --- the guard ---------------------------------------------------------------------------


def test_every_read_goes_through_a_guard_bound_to_the_preregistration_and_the_window(study, seams):
    study.run()

    names = _admitted(study)
    assert HELD_OUT in names
    sha = study.document.sha256()
    assert FakeGuard.calls == [
        *[call for name in names for call in (("init", sha, None), ("for_window", name))],
        ("init", sha, None),  # Tier A: a guard bound to no window
    ]
    assert [w.region for _, w in seams["rows"][:-1]] == names
    assert all(isinstance(g, FakeGuard) for g, _ in seams["rows"])
    assert seams["rows"][-1][1] is None


def test_the_real_guard_is_bound_to_the_preregistration_hash(study, seam_c, monkeypatch):
    monkeypatch.setattr(confirmatory, "UNBUILT_SEAMS", ())
    seen = []
    monkeypatch.setattr(
        confirmatory, "load_confirmatory_rows", lambda guard, window, **kw: seen.append(guard)
    )
    monkeypatch.setattr(confirmatory, "_pool_estates", lambda document, frames, **o: "POOLED")
    monkeypatch.setattr(confirmatory, "compute_confirmatory_statistics", lambda d, r: {})

    study.run()

    assert all(isinstance(g, ConfirmatoryGuard) for g in seen)
    assert {g.preregistration_sha256 for g in seen} == {study.document.sha256()}
    assert [g.window.region for g in seen[:-1]] == _admitted(study)
    assert seen[-1].window is None
    guard = seen[0]
    other = confirmatory.proposed_windows()[TRAINING]
    with pytest.raises(HeldOutDataError):
        guard.check_window(other)


# --- the record --------------------------------------------------------------------------


def test_the_record_holds_the_hashes_the_commit_and_both_times(study, seams):
    path = study.run()

    record = json.loads(path.read_text())
    assert path == study.out / confirmatory.RECORD_NAME
    assert record["commit"] == COMMIT and record["windows"] == [*_admitted(study), None]
    assert record["staging"] == {"bytes": 123, "seconds": 0.5}
    assert record["inputs"]["confirmatory_sums_sha256"] == (
        hashlib.sha256(study.sums.read_bytes()).hexdigest()
    )
    assert record["stamp"] == confirmatory.STAMP and record["statistics"] == {"H1": "stand-in"}
    inputs = record["inputs"]
    assert inputs["preregistration_sha256"] == study.document.sha256()
    assert (
        inputs["preregistration_sha256"]
        == hashlib.sha256((study.prereg / preregistration.FILE_NAME).read_bytes()).hexdigest()
    )
    assert inputs["clarifications_sha256"] == confirmatory.CLARIFICATIONS_SHA256
    assert inputs["availability_sha256"] == confirmatory.AVAILABILITY_SHA256
    assert inputs["unavailable_exports"] == [UNAVAILABLE]
    assert inputs["holdout_sha256s"] == list(study.document.holdout_sha256s)
    assert inputs["development_estates_sha256"] == study.document.development_estates_sha256
    assert (
        inputs["estates_sums_sha256"]
        == hashlib.sha256((study.estates / "SHA256SUMS").read_bytes()).hexdigest()
    )
    written = record["written"]
    utc, central = (datetime.fromisoformat(written[k]) for k in ("utc", "central"))
    assert utc == central and utc.utcoffset().total_seconds() == 0
    assert central.utcoffset().total_seconds() in (-6 * 3600, -5 * 3600)
    digest, name = path.with_name(path.name + ".sha256").read_text().split()
    assert (digest, name) == (hashlib.sha256(path.read_bytes()).hexdigest(), path.name)
    assert (study.out / confirmatory.MARKER_NAME).is_file()


def test_the_analysis_is_handed_the_preregistration_in_its_order(study, seams):
    path = study.run()

    document, inputs = seams["statistics"][0]
    assert document == study.document and inputs == "INPUTS"
    assert seams["stage"] == [(ROWS_FROM, study.rows)]
    assert seams["prepare"] == [(study.document, "POOLED", "FIXED")]
    assert len(seams["pool"]) == 1 and len(seams["pool"][0]) == len(_admitted(study)) + 1
    assert _collapsed(seams["order"]) == ORDER
    assert json.loads(path.read_text())["analysis_order"] == ["H1", "H2", "H3", "H4"]


# --- rehearsal ---------------------------------------------------------------------------


@pytest.fixture
def forbidden(monkeypatch):
    """A rehearsal may not build the confirmatory guard or call the held-out loader."""

    def refuse(*_, **__):
        raise AssertionError("the held-out path was called in a rehearsal")

    monkeypatch.setattr(confirmatory, "ConfirmatoryGuard", refuse)
    monkeypatch.setattr(confirmatory, "load_confirmatory_rows", refuse)


def test_a_rehearsal_fixes_the_score_models_before_it_reads_any_row(study, forbidden, monkeypatch):
    loaded = []
    original = confirmatory.load_ladder_frame

    def spy(export, **options):
        loaded.append(options["splits"])
        return original(export, **options)

    monkeypatch.setattr(confirmatory, "load_ladder_frame", spy)

    with pytest.raises(confirmatory.RunRefused, match="Phase 4 record"):  # none is planted
        study.rehearse()

    assert loaded == []
    assert not study.out.exists()
    assert not study.rehearsal_out.exists()


def test_a_rehearsal_reads_validation_rows_of_each_estate_only(
    study, forbidden, seam_c, monkeypatch
):
    loaded = []
    original = confirmatory.load_ladder_frame

    def spy(export, **options):
        loaded.append(options["splits"])
        return original(export, **options)

    monkeypatch.setattr(confirmatory, "load_ladder_frame", spy)
    monkeypatch.setattr(confirmatory, "compute_confirmatory_statistics", lambda d, rows: {})

    study.rehearse()

    assert loaded == [("validation",)]


def test_a_rehearsal_rows_are_all_validation_rows(study, forbidden):
    frame = confirmatory.load_validation_rows(
        HoldoutGuard(confirmatory.load_frozen_holdout(study.holdout)),
        confirmatory.proposed_windows()[TRAINING],
        study.estates,
        study.exports,
        require_pairs=False,
    )

    assert len(frame.keys) > 0 and set(frame.keys["split"]) == {"validation"}
    assert frame.splits == ("validation",)


def test_a_rehearsal_through_the_seam_writes_to_its_own_folder_and_never_the_run(
    study, forbidden, seam_c, monkeypatch
):
    monkeypatch.setattr(confirmatory, "compute_confirmatory_statistics", lambda d, rows: {"n": 1})

    path = study.rehearse()

    assert path == study.rehearsal_out / (confirmatory.REHEARSAL_PREFIX + confirmatory.RECORD_NAME)
    record = json.loads(path.read_text())
    assert record["stamp"] == confirmatory.REHEARSAL_STAMP
    assert not study.out.exists()  # no marker, no record: the one run is not used up
    with pytest.raises(confirmatory.RunRefused, match="does not overwrite"):
        study.rehearse()


def test_a_rehearsal_is_refused_a_held_out_window_by_its_guard(study, forbidden):
    with pytest.raises(HeldOutDataError, match="held-out"):
        study.rehearse(window=HELD_OUT)
    assert not study.rehearsal_out.exists()


def test_a_rehearsal_cannot_write_to_the_run_directory(study, forbidden):
    for out in (study.out, study.root / "elsewhere"):
        with pytest.raises(confirmatory.RunRefused, match="rehearsal"):
            study.rehearse(out=out)
    assert not study.out.exists()


def test_a_rehearsal_is_refused_inside_or_above_the_run_directory(study, forbidden):
    for out in (study.out / "rehearsal-x", study.root / "data", study.root):
        with pytest.raises(confirmatory.RunRefused, match="run's folder"):
            study.rehearse(out=out)
    assert not study.out.exists()


def test_a_rehearsal_leaves_the_run_directory_as_it_was(study, forbidden, seam_c, monkeypatch):
    study.out.mkdir(parents=True)
    (study.out / confirmatory.MARKER_NAME).write_text("{}\n")
    monkeypatch.setattr(confirmatory, "compute_confirmatory_statistics", lambda d, rows: {})

    assert study.rehearse().parent == study.rehearsal_out
    assert [p.name for p in study.out.iterdir()] == [confirmatory.MARKER_NAME]


def test_the_command_line_rehearsal_refuses_without_a_phase_4_record(study, forbidden, capsys):
    code = confirmatory.main(
        [
            str(study.prereg),
            str(study.rehearsal_out),
            "--window",
            TRAINING,
            "--estates",
            str(study.estates),
            "--holdout",
            str(study.holdout),
            "--rehearse",
            "--exports",
            str(study.exports),
            "--labels-only",
        ]
    )

    assert code == 1
    assert "Phase 4 record" in capsys.readouterr().err
    assert not study.rehearsal_out.exists()


def _no_git(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(confirmatory.subprocess, "run", missing)


def test_without_git_the_commit_is_the_one_baked_into_the_image(monkeypatch):
    _no_git(monkeypatch)
    monkeypatch.setenv("GIT_COMMIT", COMMIT)
    assert confirmatory._commit() == COMMIT


@pytest.mark.parametrize("value", [None, "", "unknown", "abc123"])
def test_without_git_and_without_a_baked_commit_the_commit_is_unknown(monkeypatch, value):
    _no_git(monkeypatch)
    if value is None:
        monkeypatch.delenv("GIT_COMMIT", raising=False)
    else:
        monkeypatch.setenv("GIT_COMMIT", value)
    assert confirmatory._commit() == "unknown"


def test_the_run_refuses_without_git_and_without_a_baked_commit(study, seams, monkeypatch):
    monkeypatch.undo()  # drops the fixture's stub of _commit
    monkeypatch.setattr(confirmatory, "UNBUILT_SEAMS", ())
    _no_git(monkeypatch)
    monkeypatch.delenv("GIT_COMMIT", raising=False)
    with pytest.raises(confirmatory.RunRefused, match="unknown"):
        study.run()
    assert not (study.out / confirmatory.MARKER_NAME).exists()


# --- the preflight: the saved H1 models and the refusals of the run, before the marker -----


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    """Rung 3 fitted on the course sample, as ``saved fit`` does, with its pins."""
    out = tmp_path_factory.mktemp("fit") / "out"
    saved.fit(3, PLANTED["scores_estate"], [COURSE_MRMS], out, [0], require_pairs=False)
    return out, json.loads((out / saved.PINS_NAME).read_text())["models"][0]


def _pinned_study(tmp_path, monkeypatch, fitted, **pin) -> Study:
    out, entry = fitted
    models = tmp_path / "data" / "models"
    shutil.copytree(out, models)
    monkeypatch.setattr(confirmatory, "UNBUILT_SEAMS", ())
    monkeypatch.setattr(confirmatory, "fix_score_models", lambda document, **paths: "FIXED")
    return _build_study(tmp_path, monkeypatch, [{**entry, **pin}])


@pytest.fixture
def pinned(tmp_path, monkeypatch, fitted) -> Study:
    return _pinned_study(tmp_path, monkeypatch, fitted)


def _preflight(study, **options):
    return confirmatory.preflight(
        study.prereg,
        options.pop("out", study.out),
        confirmatory=options.pop("confirmatory", study.document.sha256()),
        sums=options.pop("sums", study.sums),
        estates_dir=study.estates,
        holdout_dir=options.pop("holdout_dir", study.holdout),
        models_dir=options.pop("models_dir", study.root / "data" / "models"),
        exports_root=options.pop("exports_root", study.exports),
        require_pairs=False,
        **options,
    )


def _tree(root):
    return {
        str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
    }


def test_the_saved_model_checks_pass_on_matching_pins_and_write_nothing(pinned):
    before = _tree(pinned.root)

    _preflight(pinned)

    assert _tree(pinned.root) == before
    assert not pinned.out.exists()


def test_the_preflight_fixes_the_score_models_after_the_saved_model_checks(pinned, monkeypatch):
    calls = []
    monkeypatch.setattr(
        confirmatory, "fix_score_models", lambda document, **paths: calls.append((document, paths))
    )

    _preflight(pinned)

    [(document, paths)] = calls
    assert document == pinned.document
    assert paths["exports"] == pinned.exports and paths["estates"] == pinned.estates
    assert paths["preregistration_dir"] == pinned.prereg
    assert paths["save"] is True and paths["models"] == pinned.out.parent / "fixed-models"
    assert isinstance(paths["guard"], HoldoutGuard)


def test_the_preflight_refuses_a_missing_phase_4_record_and_writes_nothing(
    pinned, monkeypatch
):
    monkeypatch.undo()  # the real fix_score_models
    monkeypatch.setattr(confirmatory, "_commit", lambda: COMMIT)
    before = _tree(pinned.root)

    with pytest.raises(confirmatory.RunRefused, match="Phase 4 record"):
        _preflight(pinned)

    assert _tree(pinned.root) == before
    assert not pinned.out.exists()


def test_the_preflight_command_exits_0_and_1_and_its_saved_model_checks_write_nothing(
    tmp_path, monkeypatch, fitted, capsys
):
    good = _pinned_study(tmp_path / "good", monkeypatch, fitted)
    bad = _pinned_study(
        tmp_path / "bad", monkeypatch, fitted, validation_predictions_sha256="0" * 64
    )

    def command(study):
        return confirmatory.main(
            [
                str(study.prereg),
                str(study.out),
                "--confirmatory",
                study.document.sha256(),
                "--sums",
                str(study.sums),
                "--estates",
                str(study.estates),
                "--holdout",
                str(study.holdout),
                "--models",
                str(study.root / "data" / "models"),
                "--exports",
                str(study.exports),
                "--labels-only",
                "--preflight",
            ]
        )

    before = {study.root: _tree(study.root) for study in (good, bad)}
    assert command(good) == 0
    assert "preflight: ok" in capsys.readouterr().out
    assert command(bad) == 1
    assert "validation predictions hash to" in capsys.readouterr().err
    assert {study.root: _tree(study.root) for study in (good, bad)} == before


def test_the_preflight_refuses_a_wrong_prediction_pin(tmp_path, monkeypatch, fitted):
    study = _pinned_study(tmp_path, monkeypatch, fitted, validation_predictions_sha256="0" * 64)
    with pytest.raises(confirmatory.RunRefused, match="validation predictions hash to"):
        _preflight(study)


def test_the_preflight_refuses_a_wrong_file_pin_and_a_missing_file(tmp_path, monkeypatch, fitted):
    study = _pinned_study(tmp_path, monkeypatch, fitted, sha256="0" * 64)
    with pytest.raises(confirmatory.RunRefused, match="pinned sha256"):
        _preflight(study)
    (study.root / "data" / "models" / fitted[1]["file"]).unlink()
    with pytest.raises(confirmatory.RunRefused, match="is not under"):
        _preflight(study)


def test_the_preflight_refuses_a_changed_model_file_before_deserialising_it(pinned, monkeypatch):
    path = pinned.root / "data" / "models" / pinned.document.ladder.rungs[0].saved[0].file
    data = bytearray(path.read_bytes())
    data[5] ^= 1
    path.write_bytes(bytes(data))
    monkeypatch.setattr(saved, "_deserialise", lambda data: pytest.fail("deserialised"))

    with pytest.raises(confirmatory.RunRefused, match="pinned sha256"):
        _preflight(pinned)


def test_the_preflight_with_planted_pins_that_name_no_file_is_refused(study, monkeypatch):
    monkeypatch.setattr(confirmatory, "UNBUILT_SEAMS", ())
    with pytest.raises(confirmatory.RunRefused, match="is not under"):
        _preflight(study)


def test_the_preflight_needs_the_development_exports(pinned):
    with pytest.raises(confirmatory.RunRefused, match="development exports"):
        _preflight(pinned, exports_root=None)


def test_the_preflight_and_the_real_run_refuse_a_missing_exports_the_same_way_before_any_marker(
    pinned,
):
    with pytest.raises(confirmatory.RunRefused) as from_preflight:
        _preflight(pinned, exports_root=None)
    with pytest.raises(confirmatory.RunRefused) as from_run:
        pinned.run(exports_root=None)

    assert "the development exports (--exports)" in str(from_preflight.value)
    assert "the development exports (--exports)" in str(from_run.value)
    assert not (pinned.out / confirmatory.MARKER_NAME).exists()


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"confirmatory": "0" * 64}, "not the frozen preregistration"),
        ({"sums": "missing-sums"}, "does not read"),
        ({"out": "elsewhere"}, "confirmatory directory only"),
    ],
)
def test_the_preflight_makes_the_runs_refusals_before_the_marker(pinned, options, match):
    for name in ("out", "sums"):
        if name in options:
            options = {name: pinned.root / options[name]}
    with pytest.raises(confirmatory.RunRefused, match=match):
        _preflight(pinned, **options)


def test_the_preflight_refuses_a_marker_a_record_and_an_unknown_or_dirty_commit(
    pinned, monkeypatch
):
    pinned.out.mkdir(parents=True)
    (pinned.out / confirmatory.MARKER_NAME).write_text("{}")
    with pytest.raises(confirmatory.RunRefused, match="made once"):
        _preflight(pinned)
    (pinned.out / confirmatory.MARKER_NAME).unlink()
    (pinned.out / "README.md").write_text("kept")
    _preflight(pinned)  # a README is not a record
    for commit in ("unknown", COMMIT + "-dirty"):
        monkeypatch.setattr(confirmatory, "_commit", lambda commit=commit: commit)
        with pytest.raises(confirmatory.RunRefused, match="names the commit"):
            _preflight(pinned)


def test_the_preflight_refuses_unverified_inputs(pinned, tmp_path):
    broken = tmp_path / "broken-holdout"
    shutil.copytree(HOLDOUT, broken)
    (broken / "holdout-manifest.json.sha256").unlink()
    with pytest.raises(confirmatory.RunRefused, match="do not verify"):
        _preflight(pinned, holdout_dir=broken)
    (pinned.prereg / preregistration.HASH_NAME).unlink()
    with pytest.raises(confirmatory.RunRefused, match="do not verify"):
        _preflight(pinned)


def test_the_preflight_is_fenced_from_held_out_data(pinned, monkeypatch):
    splits = []
    real = saved.load_ladder_frame

    def spy(export, **options):
        splits.append(options.get("splits"))
        return real(export, **options)

    FakeGuard.calls = []
    monkeypatch.setattr(saved, "load_ladder_frame", spy)
    monkeypatch.setattr(confirmatory, "ConfirmatoryGuard", FakeGuard)
    monkeypatch.setattr(
        confirmatory,
        "load_confirmatory_rows",
        lambda *a, **k: pytest.fail("the preflight read held-out rows"),
    )
    monkeypatch.setattr(
        confirmatory,
        "load_ladder_frame",
        lambda *a, **k: pytest.fail("the preflight loaded a frame by another path"),
    )

    _preflight(pinned)

    assert FakeGuard.calls == []
    assert splits == [("validation",)]


def test_the_preflight_reads_development_exports_through_a_plain_holdout_guard(pinned, monkeypatch):
    asked = []

    class Refusing(HoldoutGuard):
        def check_window(self, window):
            asked.append(window.region)
            raise HeldOutDataError("held out")

    monkeypatch.setattr(confirmatory, "HoldoutGuard", Refusing)

    with pytest.raises(HeldOutDataError):
        _preflight(pinned)
    assert asked == [TRAINING]


def test_preflight_and_rehearse_are_different_modes(pinned):
    with pytest.raises(SystemExit):
        confirmatory.main([str(pinned.prereg), str(pinned.out), "--preflight", "--rehearse"])


def test_the_preflight_refuses_while_a_seam_is_named_unbuilt_and_writes_nothing(
    tmp_path, monkeypatch, fitted, capsys
):
    study = _pinned_study(tmp_path, monkeypatch, fitted)
    monkeypatch.setattr(confirmatory, "UNBUILT_SEAMS", ("a_planted_seam",))
    before = _tree(study.root)

    with pytest.raises(confirmatory.RunRefused, match="a_planted_seam"):
        _preflight(study)

    code = confirmatory.main(
        [
            str(study.prereg),
            str(study.out),
            "--confirmatory",
            study.document.sha256(),
            "--sums",
            str(study.sums),
            "--estates",
            str(study.estates),
            "--holdout",
            str(study.holdout),
            "--models",
            str(study.root / "data" / "models"),
            "--exports",
            str(study.exports),
            "--labels-only",
            "--preflight",
        ]
    )
    assert code == 1
    assert "no marker was written" in capsys.readouterr().err
    assert _tree(study.root) == before


# --- the dated clarification note, checked before any marker ------------------------------


def _delete_note(prereg, note=NOTE):
    (prereg / note).unlink()


def _delete_sidecar(prereg, note=NOTE):
    (prereg / (note + ".sha256")).unlink()


def _flip_a_byte(prereg, note=NOTE):
    data = bytearray((prereg / note).read_bytes())
    data[0] ^= 1
    (prereg / note).write_bytes(bytes(data))


def _name_another_hash(prereg, note=NOTE):
    (prereg / (note + ".sha256")).write_text(f"{'0' * 64}  {note}\n")


def _change_both(prereg, note=NOTE):
    text = b"another text\n"
    (prereg / note).write_bytes(text)
    (prereg / (note + ".sha256")).write_text(f"{hashlib.sha256(text).hexdigest()}  {note}\n")


TAMPERS = [
    _delete_note,
    _delete_sidecar,
    _flip_a_byte,
    _name_another_hash,
    _change_both,
]


NOTES = [NOTE, AVAILABILITY]


@pytest.mark.parametrize("note", NOTES)
@pytest.mark.parametrize("tamper", TAMPERS)
def test_the_run_refuses_a_missing_or_changed_clarification_note_before_the_marker(
    study, seams, tamper, note
):
    tamper(study.prereg, note)

    _refused(study, "no marker was written")

    assert seams["order"] == []


@pytest.mark.parametrize("note", NOTES)
@pytest.mark.parametrize("tamper", TAMPERS)
def test_the_preflight_refuses_a_missing_or_changed_clarification_note(
    tmp_path, monkeypatch, fitted, tamper, note
):
    study = _pinned_study(tmp_path, monkeypatch, fitted)
    tamper(study.prereg, note)
    before = _tree(study.root)

    with pytest.raises(confirmatory.RunRefused, match="no marker was written"):
        _preflight(study)

    assert _tree(study.root) == before
    assert not study.out.exists()


@pytest.mark.parametrize("tamper", TAMPERS)
def test_print_sums_refuses_a_missing_or_changed_availability_note(planted, tamper):
    tamper(planted.prereg, AVAILABILITY)
    before = _tree(planted.root)

    with pytest.raises(HeldOutDataError):
        confirmatory.print_sums(planted.prereg, planted.planted_root, estates_dir=planted.estates)
    code = confirmatory.main(
        [
            str(planted.prereg),
            "--print-sums",
            "--rows",
            str(planted.planted_root),
            "--estates",
            str(planted.estates),
            "--holdout",
            str(planted.holdout),
        ]
    )

    assert code == 1
    assert _tree(planted.root) == before
    assert planted.rows_read == []


def test_a_rehearsal_is_not_refused_when_the_clarification_note_is_missing(study, forbidden):
    _delete_note(study.prereg)
    _delete_sidecar(study.prereg)
    _delete_note(study.prereg, AVAILABILITY)
    _delete_sidecar(study.prereg, AVAILABILITY)

    with pytest.raises(confirmatory.RunRefused, match="Phase 4 record"):
        study.rehearse()  # the note is not checked, and the first check that fails is the record


def test_the_repository_copy_of_the_clarification_note_is_the_recorded_one():
    source = (REPO / "notes" / NOTE).read_bytes()
    copy_ = (REPO_PREREG / NOTE).read_bytes()
    assert copy_ == source
    assert hashlib.sha256(copy_).hexdigest() == confirmatory.CLARIFICATIONS_SHA256
    assert hashlib.sha256(source).hexdigest() == confirmatory.CLARIFICATIONS_SHA256
    line = (REPO_PREREG / (NOTE + ".sha256")).read_text()
    assert line == f"{confirmatory.CLARIFICATIONS_SHA256}  {NOTE}\n"


def test_the_repository_copy_of_the_availability_note_is_the_recorded_one():
    source = (REPO / "notes" / AVAILABILITY).read_bytes()
    copy_ = (REPO_PREREG / AVAILABILITY).read_bytes()
    assert copy_ == source
    assert hashlib.sha256(copy_).hexdigest() == confirmatory.AVAILABILITY_SHA256
    assert confirmatory.AVAILABILITY_SHA256 == (
        "a7dad37767025fcdd66d1619bf2f7fb06ad51aa883ecfb0fdb5249205dc1a692"
    )
    line = (REPO_PREREG / (AVAILABILITY + ".sha256")).read_text()
    assert line == f"{confirmatory.AVAILABILITY_SHA256}  {AVAILABILITY}\n"


def test_the_repository_note_leaves_out_one_export_and_expected_exports_keeps_46():
    manifest = confirmatory.load_frozen_holdout(HOLDOUT)
    document = preregistration.load_frozen(REPO_PREREG)
    assert confirmatory.unavailable_exports(REPO_PREREG) == frozenset({UNAVAILABLE})
    exports = confirmatory.available_exports(document, manifest, REPO_PREREG)
    assert len(confirmatory.expected_exports(document, manifest)) == 46
    assert len(exports) == 45
    assert UNAVAILABLE not in {e.rel for e in exports}
    keys = sorted(k for e in exports for k in e.keys())
    assert len(keys) == 180


def _plant_note(study, monkeypatch, *lines):
    """Replace the Nov 29 note by one with ``lines`` and pin the constant to its hash."""
    text = ("".join(f"{line}\n" for line in lines)).encode()
    digest = hashlib.sha256(text).hexdigest()
    (study.prereg / AVAILABILITY).write_bytes(text)
    (study.prereg / (AVAILABILITY + ".sha256")).write_text(f"{digest}  {AVAILABILITY}\n")
    monkeypatch.setattr(confirmatory, "AVAILABILITY_SHA256", digest)


@pytest.mark.parametrize(
    "lines",
    [
        ["Unavailable export: `mrms/2024-01-01_2025-12-31/not-a-window`"],
        [f"Unavailable export: `{UNAVAILABLE}`", "Unavailable export: `tier-a/design-0`"],
        [f"Unavailable export: `{UNAVAILABLE}`", f"Unavailable export: `{UNAVAILABLE}`"],
        ["no such line"],
    ],
    ids=["outside the 46", "two names", "the same name twice", "no name"],
)
def test_a_note_that_names_no_export_of_the_draw_or_not_exactly_one_is_refused(
    study, monkeypatch, lines
):
    _plant_note(study, monkeypatch, *lines)
    manifest = confirmatory.load_frozen_holdout(HOLDOUT)

    with pytest.raises(HeldOutDataError):
        confirmatory.available_exports(study.document, manifest, study.prereg)


def test_a_planted_folder_for_the_excluded_export_is_refused_as_extra(planted):
    (planted.planted_root / UNAVAILABLE / "pairs").mkdir(parents=True)
    for name in ("manifest.json", "event_index.json", "labels.arrow"):
        (planted.planted_root / UNAVAILABLE / name).write_text("{}")

    with pytest.raises(HeldOutDataError, match="extra"):
        confirmatory.print_sums(planted.prereg, planted.planted_root, estates_dir=planted.estates)
    with pytest.raises(HeldOutDataError, match="extra"):
        _load(planted)
    assert planted.rows_read == []


def test_the_frozen_preregistration_is_unchanged():
    frozen = REPO_PREREG / preregistration.FILE_NAME
    assert (
        hashlib.sha256(frozen.read_bytes()).hexdigest()
        == "d8d6e088b46587cbe1a4e0c6e71eb9dbbacf6ab6f66467cdb126ac2030b2a6d5"
    )


# --- the layout, the sums, the loader and the staging (seam b) ----------------------------


def _plant_rows(study, stamp=True) -> Path:
    """Every export of the draw under a scratch ROOT, stamped with the planted hash.

    The files hold bytes enough to hash and to parse a manifest; no row can be read from them.
    """
    manifest = confirmatory.load_frozen_holdout(HOLDOUT)
    course = json.loads((COURSE_MRMS / "manifest.json").read_text())
    if stamp:
        course["confirmatory"] = {"preregistration_sha256": study.document.sha256()}
    root = study.root / "planted-rows"
    for export in confirmatory.available_exports(study.document, manifest, study.prereg):
        folder = root / export.rel
        (folder / "pairs").mkdir(parents=True)
        (folder / "manifest.json").write_text(json.dumps(course))
        (folder / "event_index.json").write_text("{}")
        (folder / "labels.arrow").write_bytes(b"labels " + export.rel.encode())
        (folder / "pairs" / "a.nc").write_bytes(b"pairs " + export.rel.encode())
    return root


def _sums_of(study, root) -> Path:
    lines = confirmatory.print_sums(study.prereg, root, estates_dir=study.estates)
    study.sums.write_text("".join(f"{line}\n" for line in lines))
    return study.sums


def _no_row(*args, **options):
    pytest.fail("a row was read")


@pytest.fixture
def planted(study, monkeypatch):
    """A planted ROOT, its sums made by the writer, and a spy on every row read."""
    root = _plant_rows(study)
    _sums_of(study, root)
    rows = []
    monkeypatch.setattr(
        confirmatory, "load_ladder_frame", lambda *a, **k: rows.append(a) or _no_row()
    )
    study.planted_root = root
    study.rows_read = rows
    return study


def _load(study, window=HELD_OUT, guard=None):
    window = None if window is None else confirmatory.proposed_windows()[window]
    if guard is None:
        guard = ConfirmatoryGuard(
            confirmatory.load_frozen_holdout(HOLDOUT), study.document.sha256()
        )
        guard = guard if window is None else guard.for_window(window)
    return confirmatory.load_confirmatory_rows(
        guard,
        window,
        root=study.planted_root,
        sums=study.sums,
        preregistration=study.document,
        preregistration_dir=study.prereg,
    )


def test_the_planted_sums_have_180_sorted_lf_lines_and_the_writer_prints_them(planted, capsys):
    before = _tree(planted.root)
    code = confirmatory.main(
        [
            str(planted.prereg),
            "--print-sums",
            "--rows",
            str(planted.planted_root),
            "--estates",
            str(planted.estates),
            "--holdout",
            str(planted.holdout),
        ]
    )

    printed = capsys.readouterr().out
    assert code == 0
    assert printed == planted.sums.read_text()
    lines = printed.splitlines()
    manifest = confirmatory.load_frozen_holdout(HOLDOUT)
    exports = confirmatory.available_exports(planted.document, manifest, planted.prereg)
    # The planted draw has fewer exports than the frozen one (46, and 45 with the repository
    # note; that count is pinned in the test of the repository note); it too loses exactly one.
    drawn = confirmatory.expected_exports(planted.document, manifest)
    assert len(exports) == len(drawn) - 1
    assert len(lines) == 4 * len(exports)
    assert not any(UNAVAILABLE in line for line in lines)
    assert lines == sorted(lines, key=lambda line: line.split("  ", 1)[1])
    assert "\r" not in printed
    assert _tree(planted.root) == before  # no file, no marker
    assert planted.rows_read == []


def test_the_writer_calls_no_gcloud_and_refuses_a_missing_or_extra_export(planted, monkeypatch):
    monkeypatch.setattr(confirmatory, "_gcloud", lambda *a: pytest.fail("gcloud"))
    export = next(planted.planted_root.glob("imerg/*/*"))
    shutil.rmtree(export)
    with pytest.raises(HeldOutDataError, match="missing"):
        confirmatory.print_sums(planted.prereg, planted.planted_root, estates_dir=planted.estates)
    export.mkdir()
    (planted.planted_root / "mrms" / "extra").mkdir()
    with pytest.raises(HeldOutDataError, match="extra"):
        confirmatory.print_sums(planted.prereg, planted.planted_root, estates_dir=planted.estates)


def test_the_loader_goes_through_layout_sums_and_stamp_and_stops_before_any_row(planted):
    # The planted exports stamp correctly and hold no events: the loader passes steps 1 to 6
    # and refuses at step 7, the families, before any row is read.
    with pytest.raises(HeldOutDataError, match="family"):
        _load(planted)
    assert planted.rows_read == []


def _edit(planted, export_glob, name, edit):
    path = next(planted.planted_root.glob(export_glob)) / name
    path.write_bytes(edit(path.read_bytes()))


@pytest.mark.parametrize(
    ("name", "edit"),
    [
        ("manifest.json", lambda b: b + b" "),
        ("event_index.json", lambda b: b + b" "),
        ("labels.arrow", lambda b: b + b"x"),
        ("pairs/a.nc", lambda b: b + b"x"),
    ],
)
def test_a_mismatch_on_each_of_the_four_keys_is_refused_before_any_row(planted, name, edit):
    _edit(planted, f"mrms/*/{HELD_OUT}", name, edit)
    with pytest.raises(HeldOutDataError, match="does not match"):
        _load(planted)
    assert planted.rows_read == []


def test_a_non_nc_entry_in_pairs_is_refused_before_any_row(planted):
    (next(planted.planted_root.glob(f"mrms/*/{HELD_OUT}")) / "pairs" / "notes.txt").write_text("x")
    with pytest.raises(HeldOutDataError, match="not a .nc file"):
        _load(planted)
    with pytest.raises(HeldOutDataError, match="not a .nc file"):
        confirmatory.print_sums(planted.prereg, planted.planted_root, estates_dir=planted.estates)
    assert planted.rows_read == []


def test_a_missing_export_and_an_extra_folder_are_refused_before_any_row(planted):
    (planted.planted_root / "tier-a" / "extra").mkdir()
    with pytest.raises(HeldOutDataError, match="extra"):
        _load(planted)
    (planted.planted_root / "tier-a" / "extra").rmdir()
    shutil.rmtree(planted.planted_root / "tier-a" / "design-0")
    with pytest.raises(HeldOutDataError, match="missing"):
        _load(planted, window=None)
    assert planted.rows_read == []


def _damage_crlf(lines):
    return [line.replace("\n", "\r\n") for line in lines]


@pytest.mark.parametrize(
    "damage",
    [
        lambda lines: lines[:-1],
        lambda lines: [*lines, lines[-1][:-2] + "x\n"],
        lambda lines: [lines[1], lines[0], *lines[2:]],
        _damage_crlf,
    ],
    ids=["183 lines", "185 lines", "unsorted", "crlf"],
)
def test_a_bad_sums_file_is_refused_before_any_row(planted, damage):
    lines = planted.sums.read_text().splitlines(keepends=True)
    planted.sums.write_text("".join(damage(lines)))
    with pytest.raises(HeldOutDataError):
        _load(planted)
    with pytest.raises(confirmatory.RunRefused, match="no marker was written"):
        confirmatory._refuse_bad_sums(
            planted.document,
            confirmatory.load_frozen_holdout(HOLDOUT),
            planted.sums,
            planted.prereg,
        )
    assert planted.rows_read == []


def test_the_loader_refuses_a_plain_guard_another_hash_and_an_unbound_guard(planted):
    manifest = confirmatory.load_frozen_holdout(HOLDOUT)
    window = confirmatory.proposed_windows()[HELD_OUT]
    with pytest.raises(HeldOutDataError, match="ConfirmatoryGuard"):
        _load(planted, guard=HoldoutGuard(manifest))
    other = ConfirmatoryGuard(manifest, "1" * 64).for_window(window)
    with pytest.raises(HeldOutDataError, match="another preregistration"):
        _load(planted, guard=other)
    with pytest.raises(HeldOutDataError, match="not bound"):
        _load(planted, guard=ConfirmatoryGuard(manifest, planted.document.sha256()))
    assert planted.rows_read == []


def test_the_loader_refuses_an_unstamped_export_and_a_stamp_of_another_hash(study, monkeypatch):
    monkeypatch.setattr(confirmatory, "load_ladder_frame", _no_row)
    for stamp, match in ((False, "no confirmatory stamp"), (True, "another preregistration")):
        root = _plant_rows(study, stamp=stamp)
        if stamp:
            for path in root.glob("**/manifest.json"):
                path.write_text(path.read_text().replace(study.document.sha256(), "2" * 64))
        _sums_of(study, root)
        study.planted_root = root
        with pytest.raises(HeldOutDataError, match=match):
            _load(study)
        shutil.rmtree(root)


def test_the_loader_refuses_a_tier_a_export_with_the_wrong_parameters_or_seed(planted):
    folder = planted.planted_root / "tier-a" / "design-0"
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["confirmatory"]["tier_a_held_out_parameters"] = ["not-a-parameter"]
    (folder / "manifest.json").write_text(json.dumps(manifest))
    _sums_of(planted, planted.planted_root)
    with pytest.raises(HeldOutDataError, match="the stamp names"):
        _load(planted, window=None)
    design = sorted(planted.document.held_out_draw.tier_a_parameter_designs[0])
    manifest["confirmatory"]["tier_a_held_out_parameters"] = design
    (folder / "manifest.json").write_text(json.dumps(manifest))
    _sums_of(planted, planted.planted_root)
    with pytest.raises(HeldOutDataError, match="the seed is"):
        _load(planted, window=None)
    assert planted.rows_read == []


# --- the loader and the pooling on planted exports that load as test rows ------------------

# One value per held-out parameter inside its held-out range, and one inside its development
# range, of the frozen chain under data/holdout.
TIER_A_HELD = {
    "spectral_slope_beta": 5.5,
    "anisotropy": 3.0,
    "wet_fraction": 0.2,
    "latitude_center_deg": 55.0,
    "source_cell_deg": 0.5,
}
TIER_A_DEVELOPMENT = {
    "spectral_slope_beta": 2.0,
    "anisotropy": 1.0,
    "wet_fraction": 0.5,
    "latitude_center_deg": 30.0,
    "source_cell_deg": 0.1,
}
CONFIGS_PER_EXPORT = 12
THREE = ("tier-a", "mrms", "imerg")  # the estates of the frozen scores.per_estate, in order


def _course_labels():
    with pa.OSFile(str(COURSE_MRMS / "labels.arrow"), "rb") as source:
        table = pa.ipc.open_file(source).read_all()
    kept = sorted(set(table.column("config_id").to_pylist()))[:CONFIGS_PER_EXPORT]
    return table.filter(pa.compute.is_in(table.column("config_id"), pa.array(kept)))


def _plant_loadable_rows(study, root=None) -> Path:
    """Every export of the draw under a scratch ROOT, each a stamped copy of a slice of the
    course sample that loads as test rows.

    Each export's configs carry its own prefix, so no config repeats across exports; its events
    name families of its window (``<product>-<window>-...``) and, for Tier A, the five held-out
    parameters with the design's parameters in their held-out ranges; its pair stores are empty
    files, as the reader only asks that they exist.
    """
    manifest = confirmatory.load_frozen_holdout(HOLDOUT)
    course = json.loads((COURSE_MRMS / "manifest.json").read_text())
    events = json.loads((COURSE_MRMS / "event_index.json").read_text())
    table = _course_labels()
    draw = study.document.held_out_draw
    root = study.root / "loadable-rows" if root is None else root
    for export in confirmatory.available_exports(study.document, manifest, study.prereg):
        folder = root / export.rel
        (folder / "pairs").mkdir(parents=True)
        tag = export.rel.replace("/", "-")
        ids = table.column("config_id").to_pylist()
        labels = table.set_column(
            table.schema.get_field_index("config_id"),
            table.schema.field("config_id"),
            pa.array([f"{tag}-{config}" for config in ids]),
        )
        with pa.OSFile(str(folder / "labels.arrow"), "wb") as sink:
            with pa.ipc.new_file(sink, labels.schema) as writer:
                writer.write_table(labels)
        stamped = copy.deepcopy(course)
        stamped["n_configs"], stamped["n_label_rows"] = len(set(ids)), labels.num_rows
        stamped["confirmatory"] = {"preregistration_sha256": study.document.sha256()}
        index = {}
        for config in sorted(set(ids)):
            moment = events[config]["event_timestamp"][:13]
            if export.design is None:
                family = f"{export.estate}-{export.window}-{tag}-{moment}"
                index[f"{tag}-{config}"] = {"family": family}
            else:
                held = draw.tier_a_parameter_designs[export.design]
                values = {
                    name: TIER_A_HELD[name] if name in held else value
                    for name, value in TIER_A_DEVELOPMENT.items()
                }
                index[f"{tag}-{config}"] = {"family": f"{tag}-{moment}", **values}
            (folder / "pairs" / f"{tag}-{config}.nc").write_bytes(b"")
        if export.design is not None:
            design = sorted(draw.tier_a_parameter_designs[export.design])
            stamped["confirmatory"]["tier_a_held_out_parameters"] = design
            stamped["provenance"]["seed"] = draw.tier_a_seed + export.design
        (folder / "manifest.json").write_text(json.dumps(stamped))
        (folder / "event_index.json").write_text(json.dumps(index))
    return root


@pytest.fixture
def scored(tmp_path, monkeypatch) -> Study:
    """A planted study whose document scores the three estates and draws the frozen draw."""
    return _build_study(tmp_path, monkeypatch, scored=THREE, frozen_draw=True)


@pytest.fixture
def loadable(scored):
    """A planted ROOT whose every export loads as test rows, and its sums made by the writer."""
    study = scored
    study.planted_root = _plant_loadable_rows(study)
    _sums_of(study, study.planted_root)
    return study


def _strata(frame):
    return set(frame.keys["stratum"])


def test_the_loader_returns_pooled_test_rows_of_a_held_out_window(loadable):
    frame = _load(loadable, HELD_OUT)

    assert frame.splits == ("test",)
    assert (frame.keys["split"] == "test").all()
    assert _strata(frame) == {
        "mrms/2024-01-01_2025-12-31",
        "mrms/2026-01-01_2026-08-31",
        "imerg/2024-01-01_2025-09-30",
    }
    assert frame.keys["stratum"].notna().all() and len(frame.keys) == len(frame.inputs) > 0
    assert frame.keys["family"].str.match(rf"(mrms|imerg)-{HELD_OUT}-").all()
    assert len(frame.keys) == len(frame.outcomes)


def test_the_loader_returns_the_test_rows_of_a_window_admitted_only_by_the_2026_span(loadable):
    frame = _load(loadable, TRAINING)

    assert frame.splits == ("test",) and (frame.keys["split"] == "test").all()
    assert _strata(frame) == {"mrms/2026-01-01_2026-08-31"}
    assert frame.keys["family"].str.startswith(f"mrms-{TRAINING}-").all()


def test_the_loader_returns_the_test_rows_of_tier_a(loadable):
    frame = _load(loadable, window=None)

    designs = loadable.document.held_out_draw.tier_a_parameter_designs
    assert frame.splits == ("test",) and (frame.keys["split"] == "test").all()
    assert _strata(frame) == {f"tier-a/design-{d}" for d in range(len(designs))}


def test_the_loader_refuses_a_tier_a_event_outside_every_held_out_range(loadable, monkeypatch):
    monkeypatch.setattr(confirmatory, "load_ladder_frame", _no_row)
    path = loadable.planted_root / "tier-a" / "design-2" / "event_index.json"
    index = json.loads(path.read_text())
    index[next(iter(index))].update(TIER_A_DEVELOPMENT)
    path.write_text(json.dumps(index))
    _sums_of(loadable, loadable.planted_root)

    with pytest.raises(HeldOutDataError, match="no parameter of the draw lies in a held-out"):
        _load(loadable, window=None)


def test_the_loader_refuses_a_family_of_another_window(loadable, monkeypatch):
    monkeypatch.setattr(confirmatory, "load_ladder_frame", _no_row)
    path = next(loadable.planted_root.glob(f"mrms/2026-*/{HELD_OUT}")) / "event_index.json"
    index = json.loads(path.read_text())
    index[next(iter(index))]["family"] = f"mrms-{TRAINING}-planted"
    path.write_text(json.dumps(index))
    _sums_of(loadable, loadable.planted_root)

    with pytest.raises(HeldOutDataError, match=f"mrms-{HELD_OUT}-"):
        _load(loadable)


def test_the_loader_refuses_a_config_repeated_across_a_windows_exports(loadable):
    first, second = sorted(loadable.planted_root.glob(f"mrms/*/{HELD_OUT}"))
    for name in ("labels.arrow", "event_index.json"):
        shutil.copyfile(first / name, second / name)
    shutil.rmtree(second / "pairs")
    shutil.copytree(first / "pairs", second / "pairs")
    _sums_of(loadable, loadable.planted_root)

    with pytest.raises(HeldOutDataError, match="repeated"):
        _load(loadable)


def _draw_exports(study):
    return confirmatory.available_exports(
        study.document, confirmatory.load_frozen_holdout(HOLDOUT), study.prereg
    )


def test_the_layout_check_refuses_a_root_laid_out_like_the_development_estates(planted):
    # The development estates hold mrms/<window>, imerg/<window> and tier-a with the export's
    # entries directly there, and no design-<d>. That is not a held-out copy source.
    development = planted.root / "development-layout"
    for export in _draw_exports(planted):
        parts = export.rel.split("/")
        folder = development.joinpath(*(parts[:2] if export.design is None else parts[:1]))
        (folder / "pairs").mkdir(parents=True, exist_ok=True)
        for name in ("manifest.json", "event_index.json", "labels.arrow"):
            (folder / name).write_text("{}")

    with pytest.raises(HeldOutDataError, match="must hold exactly"):
        confirmatory._check_layout(development, _draw_exports(planted))


def test_the_layout_check_refuses_an_extra_top_level_entry_beside_the_three_folders(planted):
    exports = _draw_exports(planted)
    confirmatory._check_layout(planted.planted_root, exports)  # the planted root itself passes
    (planted.planted_root / "SHA256SUMS").write_text("")

    with pytest.raises(HeldOutDataError, match=r"extra \['SHA256SUMS'\]"):
        confirmatory._check_layout(planted.planted_root, exports)
    with pytest.raises(HeldOutDataError, match="extra"):
        _load(planted)
    assert planted.rows_read == []


@pytest.mark.parametrize(
    "index",
    [[], "text", 3, dict(event="not a dict"), dict(event=["family"]), dict(event=None)],
)
def test_the_loader_refuses_an_event_index_that_is_not_a_map_of_events(loadable, index):
    path = next(loadable.planted_root.glob(f"mrms/2026-*/{HELD_OUT}")) / "event_index.json"
    path.write_text(json.dumps(index))
    _sums_of(loadable, loadable.planted_root)

    with pytest.raises(HeldOutDataError, match="not a map of events"):
        _load(loadable)


def _frame(rows):
    """A planted loaded frame: one row per ``(config_id, method, stratum)``."""
    keys = pd.DataFrame(
        {
            "config_id": [r[0] for r in rows],
            "family": [f"family-{r[0]}" for r in rows],
            "split": "test",
            "stratum": [r[2] for r in rows],
        }
    )
    inputs = pd.DataFrame({"method": [r[1] for r in rows]})
    outcomes = pd.DataFrame({"rmse": [float(i) for i in range(len(rows))]})
    return confirmatory.LadderFrame(keys, inputs, outcomes, ("test",))


def test_pooling_follows_per_estate_order_with_one_stratum_per_row(scored):
    held_out = _frame(
        [
            ("m1", "bilinear", "mrms/2024-01-01_2025-12-31"),
            ("m1", "nearest", "mrms/2024-01-01_2025-12-31"),
            ("m2", "bilinear", "mrms/2026-01-01_2026-08-31"),
            ("i1", "bilinear", "imerg/2024-01-01_2025-09-30"),
        ]
    )
    other = _frame([("m3", "bilinear", "mrms/2026-01-01_2026-08-31")])
    tier_a = _frame([("t1", "bilinear", "tier-a/design-0"), ("t2", "bilinear", "tier-a/design-5")])

    pooled = confirmatory._pool_estates(scored.document, [held_out, other, tier_a])

    assert list(pooled) == list(THREE)
    mrms = pooled["mrms"]
    assert list(mrms.rows.keys["config_id"]) == ["m1", "m1", "m2", "m3"]
    assert list(mrms.rows.inputs["method"]) == ["bilinear", "nearest", "bilinear", "bilinear"]
    assert list(mrms.stratum) == [
        "mrms/2024-01-01_2025-12-31",
        "mrms/2024-01-01_2025-12-31",
        "mrms/2026-01-01_2026-08-31",
        "mrms/2026-01-01_2026-08-31",
    ]
    assert list(pooled["imerg"].stratum) == ["imerg/2024-01-01_2025-09-30"]
    assert list(pooled["tier-a"].stratum) == ["tier-a/design-0", "tier-a/design-5"]
    for estate in pooled.values():
        assert "stratum" not in estate.rows.keys.columns
        assert len(estate.stratum) == len(estate.rows.keys) == len(estate.rows.inputs)
        assert estate.rows.splits == ("test",)


def test_pooling_refuses_a_config_and_method_repeated_across_an_estates_exports(scored):
    frames = [
        _frame([("m1", "bilinear", "mrms/2024-01-01_2025-12-31"), ("i1", "nearest", "imerg/x")]),
        _frame([("m1", "bilinear", "mrms/2026-01-01_2026-08-31"), ("t1", "nearest", "tier-a/d")]),
    ]
    with pytest.raises(confirmatory.RunRefused, match=r"\(m1, bilinear\) is repeated"):
        confirmatory._pool_estates(scored.document, frames)


def test_pooling_refuses_an_estate_with_no_rows(scored):
    frames = [
        _frame([("m1", "bilinear", "mrms/2024-01-01_2025-12-31")]),
        _frame([("t1", "bilinear", "tier-a/design-0")]),
    ]
    with pytest.raises(confirmatory.RunRefused, match="'imerg' has no rows.*C:17"):
        confirmatory._pool_estates(scored.document, frames)


def test_the_run_loads_every_admitted_window_and_tier_a_and_pools_them_end_to_end(
    scored, monkeypatch, capsys
):
    """The whole run on planted rows; only gcloud and seam (c), and the statistics fed by its
    stand-in, are replaced."""
    source = _plant_loadable_rows(scored, scored.root / "bucket")
    _sums_of(scored, source)
    monkeypatch.setattr(confirmatory, "UNBUILT_SEAMS", ())
    seen = {"gcloud": [], "loaded": [], "prepare": []}

    def gcloud(*args):
        seen["gcloud"].append(((scored.out / confirmatory.MARKER_NAME).exists(), args))
        shutil.copytree(source, Path(args[-1]), dirs_exist_ok=True)
        return subprocess.CompletedProcess(["gcloud", *args], 0, "", "")

    load = confirmatory.load_confirmatory_rows

    def loaded(guard, window, **options):
        frame = load(guard, window, **options)
        seen["loaded"].append((None if window is None else window.region, len(frame.keys)))
        return frame

    def prepare(document, rows, fixed, **options):
        seen["prepare"].append((document, rows, fixed))
        return "INPUTS"

    monkeypatch.setattr(confirmatory, "_gcloud", gcloud)
    monkeypatch.setattr(confirmatory, "load_confirmatory_rows", loaded)
    monkeypatch.setattr(confirmatory, "fix_score_models", lambda document, **paths: "FIXED")
    monkeypatch.setattr(confirmatory, "prepare_confirmatory_inputs", prepare)
    monkeypatch.setattr(confirmatory, "compute_confirmatory_statistics", lambda d, i: {"H1": i})

    record = json.loads(scored.run().read_text())

    assert [(present, args[:3]) for present, args in seen["gcloud"]] == [
        (True, ("storage", "cp", "-r"))
    ]
    assert [name for name, _ in seen["loaded"]] == [*_admitted(scored), None]
    assert all(count > 0 for _, count in seen["loaded"])
    [(document, rows, fixed)] = seen["prepare"]
    assert document == scored.document and fixed == "FIXED"
    assert list(rows) == list(THREE)
    designs = len(scored.document.held_out_draw.tier_a_parameter_designs)
    assert set(rows["tier-a"].stratum) == {f"tier-a/design-{d}" for d in range(designs)}
    assert set(rows["mrms"].stratum) == {"mrms/2024-01-01_2025-12-31", "mrms/2026-01-01_2026-08-31"}
    assert set(rows["imerg"].stratum) == {"imerg/2024-01-01_2025-09-30"}
    for estate in rows.values():
        assert estate.rows.splits == ("test",) and (estate.rows.keys["split"] == "test").all()
        assert "stratum" not in estate.rows.keys.columns
        assert len(estate.stratum) == len(estate.rows.keys)
        pairs = pd.concat([estate.rows.keys["config_id"], estate.rows.inputs["method"]], axis=1)
        assert not pairs.duplicated().any()
    total = sum(count for _, count in seen["loaded"])
    assert sum(len(estate.rows.keys) for estate in rows.values()) == total
    assert record["statistics"] == {"H1": "INPUTS"}
    assert record["windows"] == [*_admitted(scored), None]
    assert record["staging"]["bytes"] > 0
    assert "staged" in capsys.readouterr().err


# --- the staging ----------------------------------------------------------------------------


def test_staging_copies_after_the_check_and_measures_bytes_and_seconds(tmp_path, monkeypatch):
    calls = []

    def gcloud(*args):
        calls.append(args)
        (Path(args[-1]) / "mrms").mkdir()
        (Path(args[-1]) / "mrms" / "f").write_bytes(b"12345")
        return confirmatory.subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.delenv("OUT_DIR", raising=False)
    monkeypatch.setattr(confirmatory, "_gcloud", gcloud)
    rows = tmp_path / "rows"

    staging = confirmatory.stage_confirmatory_rows(ROWS_FROM, rows, out=tmp_path / "out")

    assert calls == [("storage", "cp", "-r", ROWS_FROM + "/*", str(rows))]
    assert staging["bytes"] == 5 and staging["seconds"] >= 0


def test_a_failed_copy_is_a_refusal(tmp_path, monkeypatch):
    monkeypatch.delenv("OUT_DIR", raising=False)
    monkeypatch.setattr(
        confirmatory,
        "_gcloud",
        lambda *a: confirmatory.subprocess.CompletedProcess(a, 1, "", "denied"),
    )
    with pytest.raises(confirmatory.RunRefused, match="failed after the marker"):
        confirmatory.stage_confirmatory_rows(ROWS_FROM, tmp_path / "rows")


@pytest.mark.parametrize("case", ["in OUT_DIR", "in OUT", "outside /tmp", "not empty", "not gs"])
def test_staging_is_refused_before_any_copy(tmp_path, monkeypatch, case):
    monkeypatch.setattr(confirmatory, "_gcloud", lambda *a: pytest.fail("gcloud was called"))
    monkeypatch.delenv("OUT_DIR", raising=False)
    out, source, rows = tmp_path / "out", ROWS_FROM, tmp_path / "rows"
    if case == "in OUT_DIR":
        monkeypatch.setenv("OUT_DIR", str(tmp_path / "scratch"))
        rows = tmp_path / "scratch" / "rows"
    elif case == "in OUT":
        rows = out / "rows"
    elif case == "outside /tmp":
        monkeypatch.setenv("OUT_DIR", str(tmp_path / "scratch"))
        monkeypatch.setattr(confirmatory, "STAGING_ROOT", tmp_path / "job-tmp")
    elif case == "not empty":
        rows.mkdir()
        (rows / "f").write_text("x")
    else:
        source = "/local/estates"
    with pytest.raises(confirmatory.RunRefused):
        confirmatory.stage_confirmatory_rows(source, rows, out=out)


# --- OUT, --confirmatory and the preflight --------------------------------------------------


def test_out_must_be_the_scratch_confirmatory_folder_when_out_dir_is_set(study, seams, monkeypatch):
    monkeypatch.setenv("OUT_DIR", str(study.root / "scratch"))
    monkeypatch.setattr(confirmatory, "STAGING_ROOT", study.root)
    _refused(study, "confirmatory directory only", out=study.out)
    path = study.run(out=study.root / "scratch" / "confirmatory")
    assert path.parent == study.root / "scratch" / "confirmatory"


def test_a_stray_file_beside_the_preregistration_is_refused(study, seams):
    study.out.mkdir(parents=True)
    for name in confirmatory._KEPT:
        (study.out / name).write_text("kept")
    (study.out / "notes.txt").write_text("stray")
    with pytest.raises(confirmatory.RunRefused, match="holds more than"):
        study.run()
    assert seams["order"] == []


def test_a_confirmatory_hash_of_another_document_is_refused_before_the_marker(study, seams):
    _refused(study, "not the frozen preregistration", confirmatory="3" * 64)
    assert seams["order"] == []


def test_the_preflight_opens_neither_rows_nor_the_bucket(pinned, monkeypatch):
    monkeypatch.setattr(confirmatory, "_gcloud", lambda *a: pytest.fail("gcloud"))
    rows = pinned.root / "never-opened"
    before = _tree(pinned.root)
    _preflight(pinned, rows=rows, rows_from=ROWS_FROM)
    assert not rows.exists() and _tree(pinned.root) == before


def test_the_preflight_refuses_a_sums_file_without_the_180_keys(pinned):
    lines = pinned.sums.read_text().splitlines(keepends=True)
    pinned.sums.write_text("".join(lines[:-1]))
    with pytest.raises(confirmatory.RunRefused, match="no marker was written"):
        _preflight(pinned)
