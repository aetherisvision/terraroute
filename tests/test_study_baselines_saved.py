"""Tests of the saved H1 rungs: save and load, the hash-before-deserialise order, the two pins.

The frames are the committed course sample (labels only) and in-memory frames. No bucket,
held-out row or test split is read.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from terraroute.study.baselines import saved
from terraroute.study.baselines.additive import AdditiveModel
from terraroute.study.baselines.gradient_boosting import BoostedModel
from terraroute.study.baselines.physics_rule import pool_frames
from terraroute.study.features.frame import LadderFrame, load_ladder_frame

COURSE_MRMS = Path(__file__).resolve().parents[1] / "data" / "course_sample" / "tier_b" / "mrms"


@pytest.fixture(scope="module")
def pooled() -> LadderFrame:
    return pool_frames([load_ladder_frame(COURSE_MRMS, require_pairs=False)])


@pytest.fixture(scope="module")
def models(pooled):
    train = pooled.rows("train")
    return {2: AdditiveModel.fit(train), 3: BoostedModel.fit(train)}


@pytest.fixture(scope="module")
def validation(pooled) -> LadderFrame:
    return pooled.rows("validation")


SAVERS = {
    2: (saved.save_additive, saved.load_additive),
    3: (saved.save_boosted, saved.load_boosted),
}


@pytest.mark.parametrize("rung", [2, 3])
def test_a_saved_model_loads_to_the_same_predictions_and_prediction_hash(
    rung, models, validation, tmp_path
):
    save, load = SAVERS[rung]
    digest = save(models[rung], tmp_path / "m.bin")
    loaded = load(tmp_path / "m.bin", digest)

    before, after = models[rung].predict(validation), loaded.predict(validation)
    assert digest == hashlib.sha256((tmp_path / "m.bin").read_bytes()).hexdigest()
    assert before.to_numpy().tobytes() == after.to_numpy().tobytes()
    assert saved.prediction_sha256(before, validation) == saved.prediction_sha256(after, validation)


@pytest.mark.parametrize("rung", [2, 3])
def test_a_file_with_one_byte_changed_is_refused_before_anything_is_deserialised(
    rung, models, tmp_path, monkeypatch
):
    save, load = SAVERS[rung]
    digest = save(models[rung], tmp_path / "m.bin")
    data = bytearray((tmp_path / "m.bin").read_bytes())
    data[len(data) // 2] ^= 1
    (tmp_path / "m.bin").write_bytes(bytes(data))
    called = []
    monkeypatch.setattr(saved, "_deserialise", lambda data: called.append(1))

    with pytest.raises(saved.SavedModelRefused, match="nothing was loaded"):
        load(tmp_path / "m.bin", digest)
    assert called == []


def test_a_matching_hash_reaches_the_deserialiser_with_the_hashed_bytes(
    models, tmp_path, monkeypatch
):
    digest = saved.save_boosted(models[3], tmp_path / "m.bin")
    seen = []
    monkeypatch.setattr(saved, "_deserialise", lambda data: seen.append(data) or models[3])

    saved.load_boosted(tmp_path / "m.bin", digest)
    assert [hashlib.sha256(data).hexdigest() for data in seen] == [digest]


def test_a_model_of_the_wrong_rung_is_refused_even_with_its_own_hash(models, tmp_path):
    digest = saved.save_additive(models[2], tmp_path / "m.bin")
    with pytest.raises(saved.SavedModelRefused, match="not a BoostedModel"):
        saved.load_boosted(tmp_path / "m.bin", digest)


def test_a_saved_model_is_never_overwritten(models, tmp_path):
    saved.save_boosted(models[3], tmp_path / "m.bin")
    with pytest.raises(FileExistsError):
        saved.save_boosted(models[3], tmp_path / "m.bin")


def test_a_pin_that_is_not_a_lower_case_sha256_is_refused(models, tmp_path):
    saved.save_boosted(models[3], tmp_path / "m.bin")
    with pytest.raises(saved.SavedModelRefused, match="lower-case sha256"):
        saved.load_boosted(tmp_path / "m.bin", "ABC")


# --- the prediction hash -----------------------------------------------------------------


def _frame(rows):
    keys = pd.DataFrame(
        {"config_id": [r[0] for r in rows], "split": "validation"}, index=range(len(rows))
    )
    inputs = pd.DataFrame({"method": [r[1] for r in rows]}, index=keys.index)
    return LadderFrame(keys, inputs, pd.DataFrame(index=keys.index), ("validation",))


def test_the_prediction_hash_is_little_endian_float64_sorted_by_config_then_method():
    frame = _frame([("b", "nearest"), ("a", "nearest"), ("a", "bilinear")])
    predictions = pd.Series([3.0, 2.0, 1.0], index=frame.keys.index)

    expected = np.array([1.0, 2.0, 3.0], dtype="<f8").tobytes()
    assert saved.prediction_sha256(predictions, frame) == hashlib.sha256(expected).hexdigest()


def test_the_prediction_hash_does_not_depend_on_row_order():
    rows = [("b", "nearest"), ("a", "nearest"), ("a", "bilinear")]
    values = {("b", "nearest"): 3.0, ("a", "nearest"): 2.0, ("a", "bilinear"): 1.0}
    hashes = set()
    for order in (rows, rows[::-1]):
        frame = _frame(order)
        hashes.add(saved.prediction_sha256(pd.Series([values[r] for r in order]), frame))
    assert len(hashes) == 1


@pytest.mark.parametrize(
    ("values", "match"),
    [
        ([1.0, np.nan, 3.0], "not finite"),
        ([1.0, np.inf, 3.0], "not finite"),
    ],
)
def test_the_prediction_hash_refuses_a_missing_or_infinite_prediction(values, match):
    frame = _frame([("a", "x"), ("a", "y"), ("b", "x")])
    with pytest.raises(ValueError, match=match):
        saved.prediction_sha256(pd.Series(values), frame)


def test_the_prediction_hash_refuses_a_repeated_pair_and_a_misaligned_prediction():
    frame = _frame([("a", "x"), ("a", "x")])
    with pytest.raises(ValueError, match="more than one row"):
        saved.prediction_sha256(pd.Series([1.0, 2.0]), frame)
    with pytest.raises(ValueError, match="not those of the frame"):
        saved.prediction_sha256(pd.Series([1.0]), _frame([("a", "x"), ("a", "y")]))


def test_the_prediction_hash_refuses_a_frame_with_no_rows():
    frame = _frame([])
    with pytest.raises(ValueError, match="the frame has no rows; there is nothing to pin"):
        saved.prediction_sha256(pd.Series([], dtype=float), frame)


def test_fit_on_exports_with_an_empty_validation_split_exits_non_zero_and_writes_nothing(
    tmp_path, monkeypatch, capsys
):
    real = saved.load_ladder_frame

    def without_validation(export, **kwargs):
        frame = real(export, **kwargs)
        keep = frame.keys["split"] != "validation"
        return LadderFrame(frame.keys[keep], frame.inputs[keep], frame.outcomes[keep], frame.splits)

    monkeypatch.setattr(saved, "load_ladder_frame", without_validation)
    out = tmp_path / "out"
    command = ["fit", "--rung", "2", "--estate", "mrms", "--out", str(out)]

    assert saved.main([*command, str(COURSE_MRMS), "--labels-only"]) == 1
    assert "nothing to pin" in capsys.readouterr().err
    assert not out.exists()


def test_a_changed_prediction_changes_the_hash():
    frame = _frame([("a", "x"), ("a", "y")])
    one = saved.prediction_sha256(pd.Series([1.0, 2.0]), frame)
    assert one != saved.prediction_sha256(pd.Series([1.0, np.nextafter(2.0, 3.0)]), frame)


# --- the commands ------------------------------------------------------------------------


@pytest.mark.parametrize("rung", [2, 3])
def test_fit_then_verify_round_trips_and_names_the_commit(rung, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GIT_COMMIT", "a" * 40)
    out = tmp_path / "out"
    fit = ["fit", "--rung", str(rung), "--estate", "mrms", "--out", str(out)]

    assert saved.main([*fit, str(COURSE_MRMS), "--labels-only"]) == 0
    record = json.loads((out / "pins.json").read_text())
    entry = record["models"][0]
    assert record["git_commit"] == "a" * 40
    assert (entry["estate"], entry["seed"], entry["file"]) == (
        "mrms",
        0,
        f"rung-{rung}-mrms-seed0.bin",
    )
    assert entry["sha256"] == hashlib.sha256((out / entry["file"]).read_bytes()).hexdigest()

    verify = ["verify", "--pins", str(out / "pins.json"), "--models", str(out)]
    assert saved.main([*verify, str(COURSE_MRMS), "--labels-only"]) == 0
    assert "ok mrms seed 0" in capsys.readouterr().out


def test_fit_without_a_commit_in_the_environment_names_none(tmp_path, monkeypatch):
    monkeypatch.delenv("GIT_COMMIT", raising=False)
    saved.main(
        [
            "fit",
            "--rung",
            "2",
            "--estate",
            "mrms",
            "--out",
            str(tmp_path / "o"),
            str(COURSE_MRMS),
            "--labels-only",
        ]
    )
    assert "git_commit" not in json.loads((tmp_path / "o" / "pins.json").read_text())


def test_a_second_fit_into_the_same_folder_exits_non_zero_and_changes_nothing(tmp_path, capsys):
    out = tmp_path / "out"
    command = ["fit", "--rung", "3", "--estate", "mrms", "--out", str(out), str(COURSE_MRMS)]
    assert saved.main([*command, "--labels-only"]) == 0
    before = {p.name: p.read_bytes() for p in out.iterdir()}

    assert saved.main([*command, "--labels-only"]) == 1
    assert "already holds" in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_a_failed_refusal_leaves_a_new_folder_unmade(tmp_path):
    out = tmp_path / "out"
    assert (
        saved.main(
            [
                "fit",
                "--rung",
                "2",
                "--estate",
                "mrms",
                "--seeds",
                "0",
                "1",
                "--out",
                str(out),
                str(COURSE_MRMS),
                "--labels-only",
            ]
        )
        == 1
    )
    assert not out.exists()


@pytest.mark.parametrize("field", ["sha256", "validation_predictions_sha256"])
def test_verify_exits_1_on_a_changed_pin(field, tmp_path, capsys):
    out = tmp_path / "out"
    saved.main(
        [
            "fit",
            "--rung",
            "3",
            "--estate",
            "mrms",
            "--out",
            str(out),
            str(COURSE_MRMS),
            "--labels-only",
        ]
    )
    pins = json.loads((out / "pins.json").read_text())
    pins["models"][0][field] = "0" * 64
    (out / "pins.json").write_text(json.dumps(pins))
    capsys.readouterr()

    code = saved.main(
        [
            "verify",
            "--pins",
            str(out / "pins.json"),
            "--models",
            str(out),
            str(COURSE_MRMS),
            "--labels-only",
        ]
    )
    assert code == 1
    assert "MISMATCH" in capsys.readouterr().err


def test_verify_exits_1_on_a_changed_file_and_on_a_missing_file(tmp_path):
    out = tmp_path / "out"
    saved.main(
        [
            "fit",
            "--rung",
            "3",
            "--estate",
            "mrms",
            "--out",
            str(out),
            str(COURSE_MRMS),
            "--labels-only",
        ]
    )
    verify = [
        "verify",
        "--pins",
        str(out / "pins.json"),
        "--models",
        str(out),
        str(COURSE_MRMS),
        "--labels-only",
    ]
    model = out / "rung-3-mrms-seed0.bin"
    data = bytearray(model.read_bytes())
    data[10] ^= 1
    model.write_bytes(bytes(data))
    assert saved.main(verify) == 1
    model.unlink()
    assert saved.main(verify) == 1


def test_the_commands_name_no_split_but_train_and_validation(tmp_path, monkeypatch):
    seen = []
    real = saved.load_ladder_frame

    def spy(export, **options):
        seen.append(options.get("splits"))
        return real(export, **options)

    monkeypatch.setattr(saved, "load_ladder_frame", spy)
    out = tmp_path / "out"
    saved.main(
        [
            "fit",
            "--rung",
            "2",
            "--estate",
            "mrms",
            "--out",
            str(out),
            str(COURSE_MRMS),
            "--labels-only",
        ]
    )
    saved.main(
        [
            "verify",
            "--pins",
            str(out / "pins.json"),
            "--models",
            str(out),
            str(COURSE_MRMS),
            "--labels-only",
        ]
    )

    assert seen == [None, ("validation",)]  # None is the loader's default: train, validation


def test_a_pins_file_that_pins_one_estate_and_seed_twice_is_refused(tmp_path):
    entry = {
        "estate": "e",
        "seed": 0,
        "file": "f",
        "sha256": "0" * 64,
        "validation_predictions_sha256": "0" * 64,
    }
    path = tmp_path / "pins.json"
    path.write_text(
        json.dumps({"schema_version": saved.PINS_SCHEMA, "rung": 3, "models": [entry, entry]})
    )
    with pytest.raises(ValueError, match="twice"):
        saved.read_pins(path)


def test_rung_4_is_loaded_through_cnn_load_only_after_the_file_hash_matches(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from terraroute.study.baselines import cnn

    class Stub:
        def save(self, path):
            Path(path).write_bytes(b"weights")

    digest = saved.save_cnn(Stub(), tmp_path / "m.pt")
    calls = []
    monkeypatch.setattr(cnn.CnnModel, "load", classmethod(lambda cls, p, f: calls.append(p) or "m"))

    assert saved.load_cnn(tmp_path / "m.pt", digest, {}) == "m"
    assert len(calls) == 1
    (tmp_path / "m.pt").write_bytes(b"weighTs")
    with pytest.raises(saved.SavedModelRefused):
        saved.load_cnn(tmp_path / "m.pt", digest, {})
    assert len(calls) == 1
    with pytest.raises(FileExistsError):
        saved.save_cnn(Stub(), tmp_path / "m.pt")


def test_copying_the_export_keeps_the_pins_valid(tmp_path):
    """The hash covers the model and its predictions, not where the export sits."""
    export = tmp_path / "copy"
    shutil.copytree(COURSE_MRMS, export)
    out = tmp_path / "out"
    saved.main(
        [
            "fit",
            "--rung",
            "2",
            "--estate",
            "mrms",
            "--out",
            str(out),
            str(COURSE_MRMS),
            "--labels-only",
        ]
    )
    assert (
        saved.main(
            [
                "verify",
                "--pins",
                str(out / "pins.json"),
                "--models",
                str(out),
                str(export),
                "--labels-only",
            ]
        )
        == 0
    )


def test_committed_frozen_rung3_model_loads_with_legacy_module_name():
    model_path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "models"
        / "rung-3-tier-a"
        / "rung-3-tier-a-seed0.bin"
    )
    pinned_sha256 = "ed4b8bb7f7cc52dda73f3136948d2d0c5069bff1cd4f3a8374de13ddbb1c055f"
    loaded = saved.load_model(
        "terra_downscale.study.baselines.gradient_boosting",
        model_path,
        pinned_sha256,
    )
    assert isinstance(loaded, BoostedModel)
