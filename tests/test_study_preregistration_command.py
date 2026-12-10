"""Tests of the ``terraroute-preregistration`` command on a planted values file."""

from __future__ import annotations

import copy
import hashlib
import json

import pytest
from test_study_preregistration import ESTATES, HOLDOUT, PIN, VALUES
from test_study_preregistration import _document as _planted

from terraroute.cli import terraroute_preregistration_main
from terraroute.study import preregistration

MODEL_BYTES = b"a saved model"
MODEL_SHA256 = hashlib.sha256(MODEL_BYTES).hexdigest()
PINNED = copy.deepcopy(VALUES)
PINNED["ladder"]["rungs"][0]["saved"][0]["sha256"] = MODEL_SHA256


def _document(**changes):
    """The planted document with the pin of the model file the ``models`` fixture writes."""
    return _planted(ladder__rungs__0__saved__0__sha256=MODEL_SHA256, **changes)


@pytest.fixture
def models(tmp_path):
    """A folder holding the one file the planted document pins, with the bytes it pins."""
    path = tmp_path / "saved" / PIN["file"]
    path.parent.mkdir(parents=True)
    path.write_bytes(MODEL_BYTES)
    return tmp_path / "saved"


@pytest.fixture
def repository(models):
    return ["--estates", str(ESTATES), "--holdout", str(HOLDOUT), "--models", str(models)]


@pytest.fixture
def values(tmp_path):
    path = tmp_path / "values.json"
    path.write_text(json.dumps(PINNED, indent=2))
    return path


def test_propose_prints_the_document_and_its_hash_and_writes_nothing(
    values, repository, tmp_path, capsys, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    assert terraroute_preregistration_main(["--propose", str(values), *repository]) == 0
    printed = capsys.readouterr().out

    document, _, last = printed.rpartition("sha256 ")
    assert last.strip() == _document().sha256()
    assert preregistration.Preregistration.model_validate_json(document) == _document()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["saved", "values.json"]  # nothing new


def test_freeze_writes_once_then_verify_prints_the_same_hash(values, repository, tmp_path, capsys):
    frozen = tmp_path / "frozen"

    assert terraroute_preregistration_main(["--freeze", str(values), str(frozen), *repository]) == 0
    assert terraroute_preregistration_main(["--verify", str(frozen)]) == 0
    lines = capsys.readouterr().out.splitlines()

    digest = _document().sha256()
    assert lines == [
        f"frozen: {frozen / preregistration.FILE_NAME} sha256 {digest}",
        f"verified: sha256 {digest}",
    ]
    assert terraroute_preregistration_main(["--freeze", str(values), str(frozen), *repository]) == 1
    assert "frozen once" in capsys.readouterr().err
    assert preregistration.load_frozen(frozen) == _document()


@pytest.mark.parametrize("mode", ["--propose", "--freeze"])
def test_a_document_that_disagrees_with_the_repository_is_not_printed_or_frozen(
    mode, repository, tmp_path, capsys
):
    path = tmp_path / "values.json"
    path.write_text(json.dumps({**PINNED, "development_estates_sha256": "0" * 64}))
    frozen = tmp_path / "frozen"
    target = [str(path)] if mode == "--propose" else [str(path), str(frozen)]

    assert terraroute_preregistration_main([mode, *target, *repository]) == 1
    streams = capsys.readouterr()

    assert "SHA256SUMS" in streams.err
    assert streams.out == ""
    assert not frozen.exists()


def test_a_values_file_with_an_unknown_field_is_refused(repository, tmp_path, capsys):
    path = tmp_path / "values.json"
    path.write_text(json.dumps({**PINNED, "note": "extra"}))

    assert terraroute_preregistration_main(["--propose", str(path), *repository]) == 1
    assert "note" in capsys.readouterr().err


def test_verify_refuses_an_edited_file_and_an_empty_directory(values, repository, tmp_path, capsys):
    frozen = tmp_path / "frozen"
    assert terraroute_preregistration_main(["--verify", str(tmp_path)]) == 1
    terraroute_preregistration_main(["--freeze", str(values), str(frozen), *repository])
    (frozen / preregistration.FILE_NAME).write_text(
        _document(analysis__bootstrap_resamples=1000).canonical_json()
    )
    capsys.readouterr()

    assert terraroute_preregistration_main(["--verify", str(frozen)]) == 1
    assert "recorded hash" in capsys.readouterr().err


def test_a_values_file_that_is_not_text_and_an_empty_path_are_refused(repository, tmp_path, capsys):
    path = tmp_path / "values.json"
    path.write_bytes(b"\xff\xfe")

    assert terraroute_preregistration_main(["--propose", str(path), *repository]) == 1
    assert terraroute_preregistration_main(["--verify", ""]) == 1
    assert capsys.readouterr().err.count("refused") == 2


def test_a_broken_held_out_chain_is_a_refusal(values, tmp_path, capsys):
    assert (
        terraroute_preregistration_main(["--propose", str(values), "--holdout", str(tmp_path)]) == 1
    )
    assert "refused" in capsys.readouterr().err


def test_one_of_the_three_modes_is_required():
    with pytest.raises(SystemExit):
        terraroute_preregistration_main([])


def test_freeze_without_models_is_refused_by_the_command_and_writes_nothing(
    values, tmp_path, capsys
):
    frozen = tmp_path / "frozen"
    argv = ["--freeze", str(values), str(frozen), "--estates", str(ESTATES), "--holdout"]

    with pytest.raises(SystemExit) as refusal:
        terraroute_preregistration_main([*argv, str(HOLDOUT)])

    assert refusal.value.code == 2
    assert "--freeze requires --models" in capsys.readouterr().err
    assert not frozen.exists()


@pytest.mark.parametrize("mode", ["--propose", "--freeze"])
def test_a_missing_or_changed_model_file_is_refused_with_models(
    mode, values, models, repository, tmp_path, capsys
):
    target = [str(values)] if mode == "--propose" else [str(values), str(tmp_path / "frozen")]
    (models / PIN["file"]).write_bytes(b"changed")

    assert terraroute_preregistration_main([mode, *target, *repository]) == 1
    assert "does not hash to its pinned sha256" in capsys.readouterr().err
    (models / PIN["file"]).unlink()
    assert terraroute_preregistration_main([mode, *target, *repository]) == 1
    assert "is not under" in capsys.readouterr().err
    assert not (tmp_path / "frozen").exists()


def test_propose_without_models_still_checks_the_repository_only(values, capsys):
    argv = ["--propose", str(values), "--estates", str(ESTATES), "--holdout", str(HOLDOUT)]

    assert terraroute_preregistration_main(argv) == 0
    assert capsys.readouterr().out.rstrip().endswith(_document().sha256())
