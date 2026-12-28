"""Tests of the calibration run's order, its once-guard, its refusals and its rehearsal.

The exports root holds one copy of the course sample as the only export of a
planted estate. No calibration row is loaded in these tests. Where the run
asks the loader for calibration rows, a stand-in answers with validation rows.
"""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from test_study_preregistration import HOLDOUT, VALUES

from terraroute.study import preregistration
from terraroute.study.calibration import compare, cqr
from terraroute.study.calibration import run as calibration_run
from terraroute.study.features.frame import LadderFrame, load_ladder_frame

COURSE_MRMS = Path(__file__).resolve().parents[1] / "data" / "course_sample" / "tier_b" / "mrms"
REAL_GCLOUD = calibration_run._gcloud
METHODS = ["nearest", "bilinear", "conservative"]


@pytest.fixture
def study(tmp_path):
    """A frozen planted preregistration, an estates record and an exports root."""
    return _plant(tmp_path)


def _plant(tmp_path, **changes):
    export = tmp_path / "exports" / "mrms" / "kansas"
    shutil.copytree(COURSE_MRMS, export)
    estates = tmp_path / "estates"
    estates.mkdir()
    digest = hashlib.sha256((export / "manifest.json").read_bytes()).hexdigest()
    sums = f"{digest}  manifests/mrms-kansas.manifest.json\n"
    (estates / "SHA256SUMS").write_text(sums)
    values = copy.deepcopy(VALUES)
    values["development_estates_sha256"] = hashlib.sha256(sums.encode()).hexdigest()
    values["tolerances"] = [
        {"estate": "mrms", "outcome": "rmse", "levels": [0.5, 5.0]},
        {
            "estate": "mrms",
            "outcome": "conservation_defect_rel",
            "levels": [0.01, 0.1],
            "semantics": ["extensive"],
        },
    ]
    values["scores"]["per_estate"][0]["estate"] = "mrms"
    values["ladder"]["baselines"] = {"mrms": "fixed_bilinear"}
    values["ladder"]["rungs"][0]["estates"] = ["mrms"]
    values["ladder"]["rungs"][0]["saved"][0]["estate"] = "mrms"
    values["confirmatory_tests"]["h1_rungs"] = {"mrms": "rung 3"}
    values["ladder"]["upper_quantile"]["estates"] = ["mrms"]
    values["decision"]["cost_order"] = METHODS
    values["decision"]["margin_grid"] = [-1.0, 0.0, 1.0]
    for path, value in changes.items():
        *parents, last = path.split("__")
        target = values
        for key in parents:
            target = target[int(key) if key.isdigit() else key]
        target[last] = value
    document = preregistration.Preregistration.model_validate_json(json.dumps(values))
    preregistration.freeze(document, tmp_path / "frozen", estates_dir=estates, holdout_dir=HOLDOUT)
    arguments = (tmp_path / "frozen", tmp_path / "exports", tmp_path / "calibration")
    options = {"estates_dir": estates, "holdout_dir": HOLDOUT, "require_pairs": False}
    return arguments, options, document


class Bucket:
    """A fake ``_gcloud``: an in-memory ledger that keeps every call and every event in order."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.calls: list[tuple[str, ...]] = []
        self.events: list[tuple[str, str]] = []
        self.probe_error: str | None = None
        self.lose: set[str] = set()
        self.refuse_create: set[str] = set()

    def __call__(self, *args: str):
        self.calls.append(args)
        done = subprocess.CompletedProcess(args, 0, "", "")
        if args[:3] == ("storage", "objects", "describe"):
            if self.probe_error is not None:
                return subprocess.CompletedProcess(args, 1, "", self.probe_error)
            if args[3] not in self.objects:
                return subprocess.CompletedProcess(args, 1, "", "ERROR: not found: " + args[3])
        elif args[:3] == ("storage", "cp", "--if-generation-match=0"):
            name = args[4]
            if name in self.lose or name in self.refuse_create:
                return subprocess.CompletedProcess(args, 1, "", "412 precondition failed")
            if name in self.objects:
                return subprocess.CompletedProcess(args, 1, "", "412 precondition failed")
            self.objects[name] = Path(args[3]).read_bytes()
            self.events.append(("create", name.rsplit("/", 1)[1]))
        elif args[:2] == ("storage", "cat"):
            if args[2] not in self.objects:
                return subprocess.CompletedProcess(args, 1, "", "not found")
            return subprocess.CompletedProcess(args, 0, self.objects[args[2]].decode(), "")
        return done

    def put(self, name: str, body: bytes = b"{}\n") -> None:
        self.objects[calibration_run.LEDGER + name] = body

    def names(self) -> list[str]:
        return sorted(key.removeprefix(calibration_run.LEDGER) for key in self.objects)


@pytest.fixture
def bucket(monkeypatch):
    fake = Bucket()
    monkeypatch.setattr(calibration_run, "_gcloud", fake)
    monkeypatch.setenv("CLOUD_ML_JOB_ID", "job-1")
    return fake


@pytest.fixture
def loads(monkeypatch, study, bucket):
    """Record every load. Answer a calibration load with relabelled validation rows."""
    seen = []
    out = study[0][2]

    def stand_in(export, *, splits=("train", "validation"), require_pairs=True):
        log = out / calibration_run.LOG_NAME
        seen.append((splits, log.read_text() if log.exists() else ""))
        if splits != ("train", "validation"):
            bucket.events.append(("load", "calibration"))
        if splits == ("train", "validation"):
            return load_ladder_frame(export, require_pairs=require_pairs)
        validation = load_ladder_frame(export, require_pairs=require_pairs).rows("validation")
        keys = validation.keys.assign(split=splits[0])
        return LadderFrame(keys, validation.inputs, validation.outcomes, splits)

    monkeypatch.setattr(calibration_run, "load_ladder_frame", stand_in)
    return seen


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_calibration_rows_are_loaded_once_and_after_the_models_are_fixed(study, loads):
    arguments, options, document = study

    path = calibration_run.run(*arguments, **options)

    calibration = [(splits, log) for splits, log in loads if splits != ("train", "validation")]
    assert [splits for splits, _ in calibration] == [("calibration",)]
    assert loads[0][0] == ("train", "validation")
    assert json.loads(loads[0][1].splitlines()[0])["preregistration_sha256"] == document.sha256()
    logged = [json.loads(line) for line in calibration[0][1].splitlines()]
    assert logged[-1] == {"calibration_load": "mrms"}
    assert set(logged[2]["models_fixed"]) == {
        "point",
        "spread",
        "upper_quantile:rmse",
        "upper_quantile:conservation_defect_rel",
    }
    record = json.loads(path.read_text())
    assert record["estates"]["mrms"]["models_fixed"] == logged[2]["models_fixed"]


def test_the_record_carries_the_stamp_the_hash_and_every_calibrated_value(study, loads):
    arguments, options, document = study

    path = calibration_run.run(*arguments, **options)

    record = json.loads(path.read_text())
    estate = record["estates"]["mrms"]
    assert path.name == calibration_run.RECORD_NAME
    assert record["stamp"] == calibration_run.STAMP
    assert record["preregistration_sha256"] == document.sha256()
    assert set(estate["corrections"]["0.9"]) == set(compare.SCORES)
    assert set(estate["corrections"]["0.9"]["cqr"]) == {"event", "family", "families"}
    assert [m["tolerances"] for m in estate["margins"]] == [
        {"rmse": 0.5, "conservation_defect_rel": 0.01},
        {"rmse": 5.0, "conservation_defect_rel": 0.1},
    ]
    assert estate["calibration_events"] == estate["margins"][0]["events"] > 0
    digest, name = path.with_name(path.name + ".sha256").read_text().split()
    assert (digest, name) == (hashlib.sha256(path.read_bytes()).hexdigest(), path.name)
    assert _lines(arguments[2] / calibration_run.LOG_NAME)[-1] == {"record_sha256": digest}


def test_a_second_run_is_refused_and_leaves_the_record_as_it_was(study, loads):
    arguments, options, _ = study
    path = calibration_run.run(*arguments, **options)
    before = path.read_bytes()

    with pytest.raises(calibration_run.RunRefused, match="made once"):
        calibration_run.run(*arguments, **options, retry_reason="again")

    assert path.read_bytes() == before


def test_an_attempt_that_left_a_log_is_retried_only_with_a_reason(study, loads):
    arguments, options, _ = study
    log = arguments[2] / calibration_run.LOG_NAME
    log.parent.mkdir()
    log.write_text(json.dumps({"attempt": "earlier"}) + "\n")

    with pytest.raises(calibration_run.RunRefused, match="retry"):
        calibration_run.run(*arguments, **options)
    assert not any(splits == ("calibration",) for splits, _ in loads)

    calibration_run.run(*arguments, **options, retry_reason="the machine ran out of memory")
    entries = _lines(log)
    assert entries[0] == {"attempt": "earlier"}
    assert entries[1]["retry_reason"] == "the machine ran out of memory"


def test_the_rehearsal_never_asks_for_a_split_outside_the_default(study, loads):
    arguments, options, _ = study

    path = calibration_run.run(*arguments, **options, rehearsal=True)

    assert {splits for splits, _ in loads} == {("train", "validation")}
    record = json.loads(path.read_text())
    assert record["stamp"] == calibration_run.REHEARSAL_STAMP
    assert path.name == calibration_run.REHEARSAL_PREFIX + calibration_run.RECORD_NAME
    assert record["wall_time_s"] >= 0 and record["peak_memory_mb"] > 0


def test_the_rehearsal_calibrates_on_one_half_of_the_validation_families(study, loads):
    arguments, options, _ = study
    validation = load_ladder_frame(arguments[1] / "mrms" / "kansas", require_pairs=False).rows(
        "validation"
    )
    halves = validation.keys.drop_duplicates("family")["family"].map(calibration_run.family_half)

    path = calibration_run.run(*arguments, **options, rehearsal=True)

    estate = json.loads(path.read_text())["estates"]["mrms"]
    assert estate["calibration_families"] == (halves == calibration_run.REHEARSAL_HALF).sum()
    assert 0 < estate["calibration_families"] < len(halves)


def test_a_rehearsal_does_not_use_up_the_run(study, loads):
    arguments, options, _ = study
    calibration_run.run(*arguments, **options, rehearsal=True)

    path = calibration_run.run(*arguments, **options)

    assert json.loads(path.read_text())["stamp"] == calibration_run.STAMP


def test_an_edited_preregistration_is_refused_before_anything_is_written(study, loads):
    arguments, options, document = study
    frozen = arguments[0] / preregistration.FILE_NAME
    frozen.write_text(
        frozen.read_text().replace('"bootstrap_resamples":2000', '"bootstrap_resamples":9')
    )

    with pytest.raises(preregistration.PreregistrationError, match="recorded hash"):
        calibration_run.run(*arguments, **options)

    assert loads == [] and not arguments[2].exists()


def test_an_export_that_is_not_the_recorded_one_is_refused_before_anything_is_written(study, loads):
    arguments, options, _ = study
    manifest = arguments[1] / "mrms" / "kansas" / "manifest.json"
    manifest.write_text(manifest.read_text() + " ")

    with pytest.raises(calibration_run.RunRefused, match="SHA256SUMS"):
        calibration_run.run(*arguments, **options)

    assert loads == [] and not arguments[2].exists()


def test_a_missing_export_is_refused(study, loads):
    arguments, options, _ = study
    shutil.rmtree(arguments[1] / "mrms")

    with pytest.raises(calibration_run.RunRefused, match="missing"):
        calibration_run.run(*arguments, **options)


def test_the_command_prints_the_record_or_the_refusal(study, loads, capsys):
    arguments, options, _ = study
    argv = [*map(str, arguments), "--estates", str(options["estates_dir"])]
    argv += ["--holdout", str(HOLDOUT), "--labels-only", "--rehearsal"]

    assert calibration_run.main(argv) == 0
    assert "written:" in capsys.readouterr().out
    assert calibration_run.main(argv) == 1
    assert "made once" in capsys.readouterr().err


def test_the_run_is_made_where_git_is_absent_and_says_so(study, loads, monkeypatch):
    arguments, options, _ = study

    def absent(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(calibration_run.subprocess, "run", absent)
    monkeypatch.delenv("GIT_COMMIT", raising=False)

    record = json.loads(calibration_run.run(*arguments, **options).read_text())

    assert record["commit"] == "unknown"


@pytest.mark.parametrize("failure", ["absent", "fails"])
def test_the_commit_falls_back_to_git_commit_where_git_is_absent_or_fails(monkeypatch, failure):
    def run(*args, **kwargs):
        if failure == "absent":
            raise FileNotFoundError("git")
        return subprocess.CompletedProcess(args, 128, "", "not a git repository")

    monkeypatch.setattr(calibration_run.subprocess, "run", run)
    monkeypatch.setenv("GIT_COMMIT", "c" * 40)
    assert calibration_run._commit() == "c" * 40

    monkeypatch.delenv("GIT_COMMIT")
    assert calibration_run._commit() == "unknown"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"decision__cost_order": ["nearest", "bilinear"]}, "no place in the cost"),
        (
            {"tolerances__0__semantics": ["intensive"], "tolerances__1__semantics": ["intensive"]},
            "applicable",
        ),
        ({"ladder__upper_quantile__settings": {"no_such_setting": 1}}, "no_such_setting"),
    ],
    ids=["method-without-a-cost", "rows-without-a-tolerance", "unknown-setting"],
)
def test_values_the_run_cannot_use_are_refused_before_a_calibration_row_is_loaded(
    tmp_path, loads, changes, message
):
    arguments, options, _ = _plant(tmp_path / "other", **changes)

    with pytest.raises((calibration_run.RunRefused, ValueError, TypeError), match=message):
        calibration_run.run(*arguments, **options)

    assert loads and {splits for splits, _ in loads} == {("train", "validation")}
    assert calibration_run.main([*map(str, arguments), "--labels-only"]) == 1


def _fail_in_the_calibration(monkeypatch, after: int):
    """Make ``_calibrated`` raise from its ``after``-th call on; return the failure."""
    real, calls = calibration_run._calibrated, []

    def flaky(*args, **kwargs):
        calls.append(1)
        if len(calls) > after:
            raise calibration_run.RunRefused("planted failure")
        return real(*args, **kwargs)

    monkeypatch.setattr(calibration_run, "_calibrated", flaky)


def _calibration_loads(loads) -> int:
    return sum(splits == ("calibration",) for splits, _ in loads)


def test_the_run_may_write_to_any_directory(study, loads, bucket):
    arguments, options, _ = study
    elsewhere = arguments[2].with_name("elsewhere")

    path = calibration_run.run(arguments[0], arguments[1], elsewhere, **options)

    assert path.parent == elsewhere and not arguments[2].exists()
    assert bucket.names() == ["LOAD-0.json", calibration_run.RECORD_NAME]


def test_a_failure_before_the_claim_burns_nothing_and_a_rerun_passes(
    study, loads, bucket, monkeypatch
):
    arguments, options, _ = study
    _fail_in_the_calibration(monkeypatch, after=0)

    with pytest.raises(calibration_run.RunRefused, match="planted"):
        calibration_run.run(*arguments, **options)

    assert bucket.names() == [] and _calibration_loads(loads) == 0
    monkeypatch.undo()
    monkeypatch.setattr(calibration_run, "_gcloud", bucket)
    rerun = arguments[2].with_name("rerun")

    calibration_run.run(arguments[0], arguments[1], rerun, **options)

    assert bucket.names() == ["LOAD-0.json", calibration_run.RECORD_NAME]


def test_the_load_is_claimed_before_the_first_calibration_load(study, loads, bucket):
    arguments, options, document = study

    calibration_run.run(*arguments, **options)

    assert bucket.events.index(("create", "LOAD-0.json")) < bucket.events.index(
        ("load", "calibration")
    )
    assert bucket.events.index(("load", "calibration")) < bucket.events.index(
        ("create", calibration_run.RECORD_NAME)
    )
    body = json.loads(bucket.objects[calibration_run.LEDGER + "LOAD-0.json"])
    assert body["n"] == 0 and body["job"] == "job-1" and body["retry_reason"] is None
    assert body["preregistration_sha256"] == document.sha256()
    assert {"commit", "time"} <= set(body)


def test_the_ledger_record_has_the_bytes_of_the_local_record(study, loads, bucket):
    arguments, options, _ = study

    path = calibration_run.run(*arguments, **options)

    assert bucket.objects[calibration_run.LEDGER + calibration_run.RECORD_NAME] == path.read_bytes()


def test_a_second_run_on_an_empty_out_is_refused_with_no_calibration_load(study, loads, bucket):
    arguments, options, _ = study
    calibration_run.run(*arguments, **options)
    before = _calibration_loads(loads)
    fresh = arguments[2].with_name("fresh")

    with pytest.raises(calibration_run.RunRefused, match="made once"):
        calibration_run.run(arguments[0], arguments[1], fresh, **options)
    with pytest.raises(calibration_run.RunRefused, match="made once"):
        calibration_run.run(arguments[0], arguments[1], fresh, **options, retry_reason="again")

    assert _calibration_loads(loads) == before == 1 and not fresh.exists()


def test_a_claimed_load_without_a_record_is_retried_only_with_a_reason(
    study, loads, bucket, monkeypatch
):
    arguments, options, _ = study
    _fail_in_the_calibration(monkeypatch, after=1)
    with pytest.raises(calibration_run.RunRefused, match="planted"):
        calibration_run.run(*arguments, **options)
    assert bucket.names() == ["LOAD-0.json"] and _calibration_loads(loads) == 1
    monkeypatch.undo()
    monkeypatch.setattr(calibration_run, "_gcloud", bucket)
    fresh = arguments[2].with_name("fresh")

    with pytest.raises(calibration_run.RunRefused, match="--retry-reason"):
        calibration_run.run(arguments[0], arguments[1], fresh, **options)

    assert _calibration_loads(loads) == 1 and not fresh.exists()


def test_a_retry_takes_the_next_load_and_logs_the_earlier_one(study, loads, bucket):
    arguments, options, _ = study
    bucket.put("LOAD-0.json", b'{"n": 0, "job": "earlier"}\n')
    fresh = arguments[2].with_name("fresh")

    path = calibration_run.run(
        arguments[0], arguments[1], fresh, **options, retry_reason="out of memory"
    )

    assert bucket.names() == ["LOAD-0.json", "LOAD-1.json", calibration_run.RECORD_NAME]
    body = json.loads(bucket.objects[calibration_run.LEDGER + "LOAD-1.json"])
    assert body["n"] == 1 and body["retry_reason"] == "out of memory"
    entries = _lines(path.parent / calibration_run.LOG_NAME)
    assert {"earlier_load": 0, "body": '{"n": 0, "job": "earlier"}'} in entries
    assert entries.index({"load_claimed": 1}) > entries.index(entries[1])


def test_a_fourth_load_is_refused(study, loads, bucket):
    arguments, options, _ = study
    for n in range(3):
        bucket.put(f"LOAD-{n}.json")

    with pytest.raises(calibration_run.RunRefused, match="no load is left"):
        calibration_run.run(*arguments, **options, retry_reason="again")

    assert _calibration_loads(loads) == 0 and bucket.names() == [
        "LOAD-0.json",
        "LOAD-1.json",
        "LOAD-2.json",
    ]


def test_an_existing_ledger_record_refuses_a_retry(study, loads, bucket):
    arguments, options, _ = study
    bucket.put("LOAD-0.json")
    bucket.put(calibration_run.RECORD_NAME)

    with pytest.raises(calibration_run.RunRefused, match="made once"):
        calibration_run.run(*arguments, **options, retry_reason="again")

    assert loads == [] and not arguments[2].exists()


def test_a_record_beside_the_preregistration_refuses_any_out(study, loads, bucket):
    arguments, options, _ = study
    arguments[2].mkdir()
    (arguments[2] / calibration_run.RECORD_NAME).write_text("{}")
    elsewhere = arguments[2].with_name("elsewhere")

    with pytest.raises(calibration_run.RunRefused, match="made once"):
        calibration_run.run(arguments[0], arguments[1], elsewhere, **options)

    assert bucket.calls == [] and loads == []


def test_a_gcloud_error_refuses_before_a_calibration_load(study, loads, bucket):
    arguments, options, _ = study
    bucket.probe_error = "ERROR: permission denied"

    with pytest.raises(calibration_run.RunRefused, match="could not be probed"):
        calibration_run.run(*arguments, **options)

    assert loads == [] and bucket.names() == []


def test_a_missing_gcloud_refuses(study, loads, monkeypatch):
    arguments, options, _ = study

    def absent(*args, **kwargs):
        raise FileNotFoundError("gcloud")

    monkeypatch.setattr(calibration_run, "_gcloud", REAL_GCLOUD)
    monkeypatch.setattr(calibration_run.subprocess, "run", absent)

    with pytest.raises(calibration_run.RunRefused, match="gcloud could not be run"):
        calibration_run.run(*arguments, **options)

    assert loads == []


def test_a_lost_create_race_refuses_before_a_calibration_load(study, loads, bucket):
    arguments, options, _ = study
    bucket.lose = {calibration_run.LEDGER + "LOAD-0.json"}

    with pytest.raises(calibration_run.RunRefused, match="was not created"):
        calibration_run.run(*arguments, **options)

    assert _calibration_loads(loads) == 0 and bucket.names() == []


def test_a_ledger_record_that_cannot_be_created_leaves_no_local_record(study, loads, bucket):
    arguments, options, _ = study
    bucket.refuse_create = {calibration_run.LEDGER + calibration_run.RECORD_NAME}

    with pytest.raises(calibration_run.RunRefused, match="was not created"):
        calibration_run.run(*arguments, **options)

    assert not (arguments[2] / calibration_run.RECORD_NAME).exists()
    assert not (arguments[2] / (calibration_run.RECORD_NAME + ".sha256")).exists()


def test_a_rehearsal_makes_no_gcloud_call(study, loads, bucket):
    arguments, options, _ = study
    bucket.put("LOAD-0.json")

    calibration_run.run(*arguments, **options, rehearsal=True)

    assert bucket.calls == []


def test_a_hash_mismatch_is_refused_before_any_gcloud_call(study, loads, bucket):
    arguments, options, _ = study
    (arguments[0] / preregistration.HASH_NAME).write_text("0" * 64 + "  x\n")

    with pytest.raises(preregistration.PreregistrationError):
        calibration_run.run(*arguments, **options)

    assert bucket.calls == [] and loads == []


def test_the_calibrated_value_is_the_one_the_score_module_gives(study, loads):
    arguments, options, document = study
    frame = load_ladder_frame(arguments[1] / "mrms" / "kansas", require_pairs=False)
    models = compare.fit_score_models(frame.rows("train"), alpha=document.alpha, random_state=0)
    table = compare.table_of(models, frame.rows("validation"))
    expected = cqr.CqrUpperBound.calibrate(
        errors=table["error"],
        quantiles=table["quantile"],
        unit_ids=table["config"],
        coverage=0.9,
        epsilon=document.metrics["rmse"],
    )

    record = json.loads(calibration_run.run(*arguments, **options).read_text())

    estate = record["estates"]["mrms"]
    assert estate["corrections"]["0.9"]["cqr"]["event"] == pytest.approx(expected.correction)
    assert (
        estate["corrections"]["0.9"]["cqr"]["event"]
        != estate["corrections"]["0.9"]["cqr"]["family"]
    )


def test_the_record_and_the_log_carry_the_hashes_of_the_files_the_rows_come_from(study, loads):
    arguments, options, _ = study
    export = arguments[1] / "mrms" / "kansas"
    expected = {
        f"mrms/kansas/{name}": hashlib.sha256((export / name).read_bytes()).hexdigest()
        for name in ("event_index.json", "labels.arrow", "manifest.json")
    }

    record = json.loads(calibration_run.run(*arguments, **options).read_text())

    assert record["estates"]["mrms"]["files"] == expected
    assert _lines(arguments[2] / calibration_run.LOG_NAME)[1] == {
        "estate": "mrms",
        "files": expected,
    }


def test_a_record_that_cannot_get_its_hash_is_not_left_behind(study, loads):
    arguments, options, _ = study
    arguments[2].mkdir()
    name = calibration_run.RECORD_NAME + ".sha256"
    (arguments[2] / name).symlink_to(arguments[2] / "absent" / "target")

    with pytest.raises(OSError):
        calibration_run.run(*arguments, **options)

    assert not (arguments[2] / calibration_run.RECORD_NAME).exists()


def _wave1_frame(
    families: list[str],
    split: str,
    seed: int,
    *,
    semantics: str = "flux_extensive",
) -> LadderFrame:
    import numpy as np
    import pandas as pd

    from terraroute.study.features.frame import LADDER_NUMERIC_INPUTS

    rng = np.random.default_rng(seed)
    methods = ("nearest", "bilinear", "conservative")
    n_rows = len(families) * len(methods)
    fam_rep = np.repeat(families, len(methods))
    cfg_rep = np.repeat([f"{f}-c0" for f in families], len(methods))
    keys = pd.DataFrame({"config_id": cfg_rep, "family": fam_rep, "split": split})
    inputs = pd.DataFrame({col: 1.0 for col in LADDER_NUMERIC_INPUTS}, index=keys.index)
    inputs["gradient_p50"] = rng.uniform(0.1, 0.9, size=n_rows)
    inputs = inputs.assign(
        variable="rain",
        semantics=semantics,
        src_grid_kind="native",
        dst_grid_kind="native",
        method=np.tile(methods, len(families)),
    )
    method_arr = inputs["method"].to_numpy()
    base = np.where(
        method_arr == "conservative", 0.04, np.where(method_arr == "bilinear", 0.08, 0.25)
    )
    nrmse = base * np.exp(0.15 * rng.normal(size=n_rows))
    defect = np.where(method_arr == "conservative", 1e-6, 0.02)
    outcomes = pd.DataFrame(
        {"nrmse": nrmse, "rmse": nrmse * 3.0, "conservation_defect_rel": defect}
    )
    return LadderFrame(keys, inputs, outcomes, (split,))


def _wave1_doc() -> preregistration.Wave1Preregistration:
    from terraroute.study.features.frame import SPLIT_FRACTIONS, SPLIT_SALT

    sha = "a" * 64
    payload = {
        "schema_version": preregistration.WAVE1_SCHEMA,
        "prepared": "2026-12-28",
        "signed_by": ["Aetheris Vision"],
        "validation_gate": {
            "stage": "E4b",
            "validation_status": "completed",
            "validation_completed_on": "2026-12-28",
            "validation_summary_sha256": sha,
            "calibration_started": False,
        },
        "holdout_wave1_sha256": sha,
        "estates": [
            {
                "estate": "mrms",
                "sha256": sha,
                "validation_scale": 1.0,
                "validation_scale_name": "pre_exec_source_std",
                "n_calibration_families": 45,
            }
        ],
        "hypotheses": [
            {"id": "H1", "statistic": "regret", "comparison": "bilinear", "pass_rule": ">0"},
            {"id": "H2", "statistic": "cov", "comparison": "0.9", "pass_rule": ">=0.85"},
            {"id": "H3", "statistic": "sel_risk", "comparison": "0.1", "pass_rule": "<=0.15"},
            {
                "id": "H4",
                "statistic": "env",
                "comparison": "in",
                "pass_rule": ">0",
                "opportunity_check": "check",
            },
            {"id": "H6a", "statistic": "dir", "comparison": "coarse", "pass_rule": ">0"},
        ],
        "alpha": 0.1,
        "coverage_levels": [0.9],
        "metrics": {"nrmse": 1e-8, "conservation_defect_rel": 1e-12},
        "tolerances": [
            {
                "estate": "mrms",
                "outcome": "nrmse",
                "scale_normalized": True,
                "normalization_basis": "pre_exec_source_std",
                "levels": [0.15, 0.50],
            },
            {
                "estate": "mrms",
                "outcome": "conservation_defect_rel",
                "scale_normalized": False,
                "normalization_basis": "relative_domain_integral",
                "levels": [0.01, 0.05],
                "semantics": ["flux_extensive"],
            },
        ],
        "scores": {
            "primary": "cqr",
            "secondary": "locally_weighted",
            "comparison": "constant_radius",
            "family_statement": "hierarchical split CQR",
            "per_estate": [
                {
                    "estate": "mrms",
                    "chosen": "cqr",
                    "event_unit": "config_id",
                    "family_unit": "family",
                }
            ],
        },
        "decision": {
            "margin_grid": [0.0, 0.1, 0.25, 0.5],
            "loss": "selective_family_violation",
            "cost_order": METHODS,
        },
        "ladder": {
            "baselines": {"mrms": "fixed_bilinear"},
            "rungs": [
                {
                    "name": "rung 3",
                    "module": "terraroute.study.baselines.gradient_boosting",
                    "settings": {"max_iter": 20},
                    "seeds": [0],
                    "estates": ["mrms"],
                    "saved": [
                        {
                            "estate": "mrms",
                            "seed": 0,
                            "file": "mrms-r3.bin",
                            "sha256": sha,
                            "validation_predictions_sha256": sha,
                        }
                    ],
                }
            ],
            "upper_quantile": {
                "name": "upper_quantile",
                "module": "terraroute.study.calibration.upper_quantile",
                "settings": {"max_iter": 20},
                "seeds": [0],
                "estates": ["mrms"],
            },
        },
        "split": {"salt": SPLIT_SALT, "fractions": dict(SPLIT_FRACTIONS)},
        "analysis": {
            "order": "holm",
            "bootstrap_unit": "family",
            "bootstrap_resamples": 200,
            "bootstrap_seed": 7,
        },
        "envelope": {
            "in_analysis": True,
            "method": "ledoit_wolf_mahalanobis_plus_ensemble_spread",
            "deterministic_vetoes": ["crs_datum_mismatch"],
            "model_pin": {
                "estate": "mrms",
                "seed": 0,
                "file": "mrms-env.bin",
                "sha256": sha,
                "validation_predictions_sha256": sha,
            },
            "statement": "H4 applicability envelope",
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
            "h1_rungs": {"mrms": "rung 3"},
        },
    }
    return preregistration.build_wave1_preregistration(payload)


def test_calibrate_wave1_estate_runs_nrmse_grid_stratified_cqr_and_ltt_rcps():
    doc = _wave1_doc()
    train = _wave1_frame([f"tr-{i}" for i in range(60)], "train", seed=1)
    val = _wave1_frame([f"va-{i}" for i in range(20)], "validation", seed=2)
    cal_big = _wave1_frame([f"ca-{i}" for i in range(45)], "calibration", seed=3)
    cal_small = _wave1_frame(
        [f"cb-{i}" for i in range(8)], "calibration", seed=4, semantics="smooth_intensive"
    )
    import pandas as pd

    cal = LadderFrame(
        pd.concat([cal_big.keys, cal_small.keys], ignore_index=True),
        pd.concat([cal_big.inputs, cal_small.inputs], ignore_index=True),
        pd.concat([cal_big.outcomes, cal_small.outcomes], ignore_index=True),
        ("calibration",),
    )

    rec = calibration_run.calibrate_wave1_estate(
        doc,
        "mrms",
        train,
        cal,
        validation=val,
        stratum_col="semantics",
        on_undersized="fail_closed",
        bootstrap_resamples=100,
    )

    # Record must be strictly JSON serializable without NaN.
    encoded = json.dumps(rec, allow_nan=False)
    assert encoded
    assert rec["schema_version"] == calibration_run.WAVE1_SCHEMA
    assert rec["score_outcome"] == "nrmse"
    assert set(rec["models_fixed"]) == {
        "point",
        "spread",
        "upper_quantile:nrmse",
        "upper_quantile:conservation_defect_rel",
    }
    strata = rec["stratified_cqr"]["0.9"]["strata"]
    assert strata["flux_extensive"]["fail_closed"] is False
    assert strata["smooth_intensive"]["fail_closed"] is True
    assert strata["smooth_intensive"]["value"] == "inf"
    assert len(rec["margins"]) == 2
    for level_rec in rec["margins"]:
        assert level_rec["ltt_rcps_selective"]["controls_selective_risk"] is True
        assert level_rec["marginal_crc"]["controls_selective_risk"] is False
        assert "bootstrap_upper" in level_rec["marginal_crc_selective_audit"]
    # The relaxed tolerance level (0.50 nrmse, 0.05 defect) certifies a finite non-negative margin.
    relaxed = rec["margins"][1]["ltt_rcps_selective"]
    assert isinstance(relaxed["margin"], float) and relaxed["margin"] >= 0.0
    assert relaxed["clopper_pearson_upper"] <= doc.alpha


def test_calibrate_wave1_estate_refuses_family_overlap_and_bad_splits():
    doc = _wave1_doc()
    train = _wave1_frame([f"f-{i}" for i in range(35)], "train", seed=1)
    overlap_cal = _wave1_frame(["f-0", *[f"c-{i}" for i in range(34)]], "calibration", seed=2)

    with pytest.raises(calibration_run.RunRefused, match="disjoint"):
        calibration_run.calibrate_wave1_estate(doc, "mrms", train, overlap_cal)
    with pytest.raises(calibration_run.RunRefused, match="calibration rows only"):
        calibration_run.calibrate_wave1_estate(doc, "mrms", train, train)
