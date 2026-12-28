"""Tests of the rmse tolerance levels: the rule, its refusals and the record it writes.

Frames are synthetic. The command tests plant copies of the committed course sample as the
only export of each estate, and open it only through the loader's default splits.
"""

from __future__ import annotations

import ast
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from terraroute.study.calibration import tolerance_levels as tl
from terraroute.study.calibration.run import EXPORT_FILES, RunRefused
from terraroute.study.features.frame import LadderFrame, load_ladder_frame
from terraroute.study.preregistration import ToleranceLevels

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "course_sample" / "tier_b"
METHODS = ("nearest", "bilinear", "conservative")


def frame(rows: list[tuple[str, str, str, float]]) -> LadderFrame:
    """A frame of (config_id, method, split, rmse) rows; the family is the config's first part."""
    config, method, split, rmse = zip(*rows, strict=True)
    keys = pd.DataFrame(
        {"config_id": config, "family": [c.split("/")[0] for c in config], "split": split}
    )
    return LadderFrame(
        keys=keys,
        inputs=pd.DataFrame({"method": method}),
        outcomes=pd.DataFrame({"rmse": rmse}),
        splits=("train", "validation"),
    )


def bilinear_rows(values: list[float], split: str = "train") -> list[tuple[str, str, str, float]]:
    return [(f"f{i}/c", "bilinear", split, v) for i, v in enumerate(values)]


VALUES = [0.01234, 0.02, 0.05, 0.3, 1234.0, 7.0, 0.9, 12.0]


def test_levels_are_the_linear_percentiles_to_two_significant_figures():
    found = tl.levels(pd.Series(VALUES))

    expected = np.percentile(VALUES, [50, 75, 90], method="linear")
    assert found.raw == tuple(float(x) for x in expected)
    assert found.rounded == tuple(float(format(x, ".2g")) for x in expected)
    assert tl.levels(pd.Series([0.01234] * 3)).rounded == (0.012,) * 3
    assert tl.levels(pd.Series([1234.0] * 3)).rounded == (1200.0,) * 3


def test_a_rounding_tie_goes_to_the_even_digit():
    assert float(format(0.125, ".2g")) == 0.12
    assert tl.levels(pd.Series([0.125] * 3)).rounded == (0.12,) * 3


def test_other_methods_and_validation_rows_do_not_move_the_levels():
    base = bilinear_rows(VALUES)
    extra = [
        ("x/c", "nearest", "train", 1e9),
        ("y/c", "conservative", "train", -1e9),
        ("z/c", "bilinear", "validation", 1e12),
    ]
    plain = tl.levels(tl.bilinear_train_rmse(frame(base)))
    moved = tl.levels(tl.bilinear_train_rmse(frame(base + extra)))
    assert moved == plain


def test_a_config_without_a_bilinear_row_is_counted_not_refused():
    rows = bilinear_rows(VALUES) + [("lone/c", "nearest", "train", 5.0)]
    assert len(tl.bilinear_train_rmse(frame(rows))) == len(VALUES)


def test_a_duplicate_bilinear_row_is_refused():
    rows = bilinear_rows(VALUES) + [("f0/c", "bilinear", "train", 2.0)]
    with pytest.raises(ValueError, match="more than one bilinear train row"):
        tl.bilinear_train_rmse(frame(rows))


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_a_non_finite_rmse_is_refused_with_its_count(bad):
    rows = bilinear_rows(VALUES) + [
        ("g/c", "bilinear", "train", bad),
        ("h/c", "bilinear", "train", bad),
    ]
    with pytest.raises(ValueError, match="2 bilinear train row.*non-finite"):
        tl.bilinear_train_rmse(frame(rows))


def test_a_non_finite_rmse_of_another_method_is_not_refused():
    rows = bilinear_rows(VALUES) + [("g/c", "nearest", "train", float("nan"))]
    assert len(tl.bilinear_train_rmse(frame(rows))) == len(VALUES)


def test_an_empty_train_set_is_refused():
    rows = bilinear_rows(VALUES, split="validation") + [("a/c", "nearest", "train", 1.0)]
    with pytest.raises(ValueError, match="no bilinear train rows"):
        tl.bilinear_train_rmse(frame(rows))


# --- the command ---------------------------------------------------------------------------


def plant(tmp_path: Path, estates=("mrms", "imerg"), *, sums_of=None):
    root = tmp_path / "exports"
    lines = []
    for estate in estates:
        export = root / estate / "kansas"
        shutil.copytree(SAMPLE / estate, export)
        digest = hashlib.sha256((export / "manifest.json").read_bytes()).hexdigest()
        lines.append(f"{sums_of or digest}  manifests/{estate}-kansas.manifest.json\n")
    sums = tmp_path / "estates"
    sums.mkdir()
    (sums / "SHA256SUMS").write_text("".join(lines))
    return root, sums


@pytest.fixture
def loads(monkeypatch):
    calls = []

    def recorder(export, **options):
        calls.append(options)
        return load_ladder_frame(export, **options)

    monkeypatch.setattr(tl, "load_ladder_frame", recorder)
    return calls


def test_main_prints_the_levels_and_writes_the_record(tmp_path, monkeypatch, capsys, loads):
    root, estates = plant(tmp_path)
    out = tmp_path / "out" / "tolerances"
    monkeypatch.setenv("GIT_COMMIT", "c" * 40)

    code = tl.main([str(root), str(out), "--estates", str(estates), "--labels-only"])

    assert code == 0
    record = json.loads((out / tl.RECORD_NAME).read_text())
    lines = capsys.readouterr().out.splitlines()
    assert lines[-1] == f"written: {out / tl.RECORD_NAME}"
    assert record["commit"] == "c" * 40
    assert record["schema_version"] == tl.SCHEMA and record["rule"] == tl.RULE
    assert (
        record["sha256sums_sha256"]
        == hashlib.sha256((estates / "SHA256SUMS").read_bytes()).hexdigest()
    )
    assert record["require_pairs"] is False
    # Every load asked for the default splits.
    assert len(loads) == 2 and all(set(call) == {"require_pairs"} for call in loads)
    for line, estate in zip(lines[:-1], tl.ESTATES, strict=True):
        export = root / estate / "kansas"
        train = load_ladder_frame(export, require_pairs=False).rows("train")
        bilinear = train.inputs["method"] == "bilinear"
        expected = tl.levels(pd.Series(train.outcomes["rmse"][bilinear].to_numpy()))
        entry = record["estates"][estate]
        families = train.keys["family"][bilinear].nunique()
        assert tuple(entry["levels"]) == expected.rounded
        assert tuple(entry["raw_percentiles"]) == expected.raw
        shown = " ".join(str(x) for x in expected.rounded)
        count = int(bilinear.sum())
        assert line == f"{estate} rmse levels: {shown} ({count} train configs, {families} families)"
        assert entry["train_configs"] == train.keys["config_id"].nunique()
        assert entry["train_configs_with_bilinear"] == count
        assert entry["train_families"] == families
        # Complete configs have a row for every method; the sample's conservative rows are fewer.
        by_config = train.inputs["method"].groupby(train.keys["config_id"].to_numpy()).nunique()
        assert entry["train_configs_complete"] == int((by_config == len(METHODS)).sum())
        assert entry["train_configs_complete"] < count
        assert entry["exports"] == 1
        for name in EXPORT_FILES:
            assert (
                entry["files"][f"{estate}/kansas/{name}"]
                == hashlib.sha256((export / name).read_bytes()).hexdigest()
            )
        assert f"{estate}/kansas/split_assignments.csv" in entry["files"]
    assert [t["estate"] for t in record["tolerances"]] == list(tl.ESTATES)
    for tolerance in record["tolerances"]:
        assert ToleranceLevels.model_validate_json(json.dumps(tolerance)).outcome == "rmse"
        assert "semantics" not in tolerance


def test_a_second_run_into_the_same_directory_is_refused_and_keeps_the_record(tmp_path, capsys):
    root, estates = plant(tmp_path)
    out = tmp_path / "out"
    arguments = [str(root), str(out), "--estates", str(estates), "--labels-only"]
    assert tl.main(arguments) == 0
    first = (out / tl.RECORD_NAME).read_bytes()
    capsys.readouterr()

    assert tl.main(arguments) == 1

    assert "refused:" in capsys.readouterr().err
    assert (out / tl.RECORD_NAME).read_bytes() == first


def test_a_manifest_that_sums_do_not_record_is_refused_with_no_record(tmp_path, capsys):
    root, estates = plant(tmp_path, sums_of="0" * 64)
    out = tmp_path / "out"

    assert tl.main([str(root), str(out), "--estates", str(estates), "--labels-only"]) == 1

    assert "refused:" in capsys.readouterr().err
    assert not (out / tl.RECORD_NAME).exists()


def test_an_exports_root_without_imerg_is_refused_with_no_record(tmp_path, capsys):
    root, estates = plant(tmp_path, estates=("mrms",))
    out = tmp_path / "out"

    assert tl.main([str(root), str(out), "--estates", str(estates), "--labels-only"]) == 1

    assert "imerg" in capsys.readouterr().err
    assert not (out / tl.RECORD_NAME).exists()


def test_equal_levels_are_refused_through_the_schema_and_no_record_is_written(
    tmp_path, monkeypatch
):
    root, estates = plant(tmp_path)
    out = tmp_path / "out"
    flat = [("f/c", "bilinear", "train", 0.5)] * 1
    monkeypatch.setattr(
        tl, "load_ladder_frame", lambda export, **options: frame(flat + bilinear_rows([0.5] * 4))
    )

    with pytest.raises(ValueError) as refusal:
        tl.run(root, out, estates_dir=estates, require_pairs=False)

    message = str(refusal.value)
    assert "mrms" in message and "strictly increasing" in message
    assert "raw percentiles" in message and "rounded [0.5, 0.5, 0.5]" in message
    assert not (out / tl.RECORD_NAME).exists()


def test_the_module_imports_only_three_names_from_the_calibration_run():
    tree = ast.parse(Path(tl.__file__).read_text())
    imported = [
        {alias.name for alias in node.names}
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and node.module == "terraroute.study.calibration.run"
    ]
    assert imported == [{"EXPORT_FILES", "RunRefused", "estate_exports"}]
    assert RunRefused  # the refusal main turns into exit 1


def _wave1_frame(
    nrmse_values: list[float],
    *,
    semantics: str = "flux_extensive",
    include_vector: bool = False,
) -> LadderFrame:
    rows = []
    for idx, val in enumerate(nrmse_values):
        rows.append(
            (f"fam{idx}/c", f"fam{idx}", "train", "bilinear", semantics, val, 0.002, val * 2)
        )
        rows.append(
            (
                f"fam{idx}/c",
                f"fam{idx}",
                "train",
                "conservative",
                semantics,
                val * 1.1,
                0.0,
                val * 2,
            )
        )
    # Validation row with extreme value must never move train-anchored tolerances.
    rows.append(("val/c", "val", "validation", "bilinear", semantics, 1e6, 0.5, 1e6))
    if include_vector:
        for idx, val in enumerate(nrmse_values):
            rows.append(
                (f"vfam{idx}/c", f"vfam{idx}", "train", "bilinear", "vector", val, 0.0, val * 1.5)
            )
    table = pd.DataFrame(
        rows,
        columns=[
            "config_id",
            "family",
            "split",
            "method",
            "semantics",
            "nrmse",
            "conservation_defect_rel",
            "vector_rmse",
        ],
    )
    return LadderFrame(
        keys=table[["config_id", "family", "split"]],
        inputs=table[["method", "semantics"]],
        outcomes=table[["nrmse", "conservation_defect_rel", "vector_rmse"]],
        splits=("train", "validation"),
    )


def test_wave1_nrmse_and_conservation_tolerance_grids():
    vals = [0.05, 0.12, 0.25, 0.40, 0.85, 1.30]
    w1 = _wave1_frame(vals, semantics="flux_extensive")

    nrmse_tol, found = tl.wave1_nrmse_tolerance("mrms", w1)
    assert nrmse_tol.estate == "mrms"
    assert nrmse_tol.outcome == "nrmse"
    assert nrmse_tol.scale_normalized is True
    assert nrmse_tol.levels == found.rounded
    expected = tuple(float(format(x, ".2g")) for x in np.percentile(vals, [50, 75, 90]))
    assert nrmse_tol.levels == expected

    with pytest.raises(ValueError, match="reference"):
        tl.wave1_nrmse_tolerance("mrms", w1, normalization_basis="reference field std")

    grids = tl.wave1_physical_tolerances("mrms", w1)
    assert [g.outcome for g in grids] == ["nrmse", "conservation_defect_rel"]
    assert grids[1].semantics == ("flux_extensive",)
    assert len(grids[0].levels) == len(grids[1].levels) == 3

    record = tl.build_wave1_tolerance_record({"mrms": w1})
    assert record["schema_version"] == tl.WAVE1_SCHEMA
    assert record["estates"]["mrms"]["outcomes"] == ["nrmse", "conservation_defect_rel"]
    assert json.loads(json.dumps(record))["tolerances"][0]["scale_normalized"] is True


def test_wave1_physical_tolerances_supports_vector_metrics():
    vals = [0.10, 0.20, 0.35, 0.55, 0.90]
    w1 = _wave1_frame(vals, semantics="vector", include_vector=False)

    grids = tl.wave1_physical_tolerances(
        "hrrr", w1, include_conservation=False, include_vector_metrics=True
    )
    assert [g.outcome for g in grids] == ["nrmse", "vector_rmse"]
    assert grids[1].semantics == ("vector",)
    assert len(grids[0].levels) == len(grids[1].levels) == 3
