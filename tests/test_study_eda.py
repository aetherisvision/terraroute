"""Cleaning checks and exploratory tables on the redesigned estates (Phase 2).

The course-sample tests run everywhere. The hand-built frames plant every
count they assert. The last test reads the 33 recorded exports and skips
where ``TERRAROUTE_ESTATE_EXPORTS`` is unset.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import pandas as pd
import pytest

from terraroute.data.family_split import read_split_assignments
from terraroute.study import eda
from terraroute.study.features.frame import (
    DEFAULT_SPLITS,
    LADDER_CATEGORICAL_INPUTS,
    LADDER_NUMERIC_INPUTS,
    LADDER_OUTCOMES,
    LadderFrame,
    load_ladder_frame,
)

TERRAROUTE = Path(__file__).resolve().parents[1]
COURSE_SAMPLE = TERRAROUTE / "data" / "course_sample" / "tier_b"
SUMS = TERRAROUTE / "data" / "estates" / "SHA256SUMS"
DATED_TABLE = TERRAROUTE.parent / "report" / "tables" / "data-summary-estates-2026-11-17.md"
KEYS = (
    "rows",
    "geometry",
    "checks",
    "ranges",
    "inputs",
    "outcomes",
    "winners",
    "pairs",
    "feature_outcome",
    "knobs",
)
RECONSTRUCTION = {
    "src_grid_kind": "rectilinear-block-average",
    "dst_grid_kind": "rectilinear-product-native",
    "resolution_ratio": 2.0,
}
SHIFTED = {
    "src_grid_kind": "rectilinear-product-native",
    "dst_grid_kind": "rectilinear-shifted",
    "resolution_ratio": 1.0,
}


@pytest.fixture(scope="module")
def sample():
    return {product: eda.load_estate([COURSE_SAMPLE / product]) for product in ("mrms", "imerg")}


def _check(checks: pd.DataFrame, words: str) -> dict:
    row = checks[checks["check"].str.contains(words, regex=False)]
    assert len(row) == 1, f"{len(row)} checks mention {words!r}"
    return row.iloc[0].drop("check").to_dict()


def test_rows_are_the_train_and_validation_rows_of_the_course_sample(sample):
    rows = eda.table("rows", sample).set_index(["estate", "split"])

    assert rows["rows"].to_dict() == {
        ("mrms", "train"): 280,
        ("mrms", "validation"): 90,
        ("imerg", "train"): 270,
        ("imerg", "validation"): 75,
    }
    assert set(rows["exports"]) == {1}
    for frame in sample.values():
        assert list(frame.columns[-2:]) == ["export", "geometry"]
        assert set(frame["split"]) == set(DEFAULT_SPLITS)


def test_geometry_is_derived_from_the_grid_kinds_and_the_ratio(sample):
    geometry = eda.table("geometry", sample)
    found = {(r.estate, r.geometry): (r.methods_per_case, r.cases) for r in geometry.itertuples()}

    assert found == {
        ("mrms", "reconstruction-f2"): (3, 74),
        ("mrms", "shifted"): (2, 74),
        ("imerg", "reconstruction-f2"): (3, 69),
        ("imerg", "shifted"): (2, 69),
    }


def test_checks_count_what_notebook_01_found_on_the_course_sample(sample):
    checks = eda.table("checks", sample)

    assert list(checks.columns) == ["check", "mrms", "imerg"]
    assert _check(checks, "missing") == {"mrms": 0, "imerg": 0}
    assert _check(checks, "duplicate") == {"mrms": 0, "imerg": 0}
    assert _check(checks, "all-dry") == {"mrms": 2, "imerg": 0}
    assert _check(checks, "range rule") == {"mrms": 2, "imerg": 0}
    assert _check(checks, "upstream") == {"mrms": 74, "imerg": 69}
    constant = _check(checks, "constant")
    assert constant["mrms"] == constant["imerg"] == "dst_dy_km, extent_ns_km, mask_fraction"


def _frame(cases, splits=DEFAULT_SPLITS, **grid) -> LadderFrame:
    """Hand-written cases, each ``(config_id, split, [(method, rmse), ...], case values)``."""
    records = []
    for config_id, split, plans, values in cases:
        for method, rmse in plans:
            row = dict.fromkeys((*LADDER_NUMERIC_INPUTS, *LADDER_OUTCOMES), 1.0)
            row |= dict.fromkeys(LADDER_CATEGORICAL_INPUTS, "planted")
            row |= {"zero_fraction": 0.0, "mask_fraction": 0.0, "family": f"family-{config_id}"}
            row |= {"config_id": config_id, "split": split, "method": method, "rmse": rmse}
            records.append(row | grid | values)
    table = pd.DataFrame(records)
    return LadderFrame(
        keys=table[["config_id", "family", "split"]],
        inputs=table[[*LADDER_NUMERIC_INPUTS, *LADDER_CATEGORICAL_INPUTS]],
        outcomes=table[list(LADDER_OUTCOMES)],
        splits=tuple(splits),
    )


@pytest.fixture(scope="module")
def planted():
    """Two exports of one estate with one of each defect the tables count.

    Case a repeats its bilinear row. Case b ties nearest with bilinear. Case c
    has conservative equal to nearest. Case d has a negative distance. Case e
    is all dry, has no ``mae``, an infinite ``bias``, an extreme variance ratio and the one RMSE
    above its method's fence (bilinear values 1, 1, 2, 1, 2, 5 put it at 3.5).
    """
    repeated = [("nearest", 3.0), ("bilinear", 1.0), ("bilinear", 1.0), ("conservative", 2.0)]
    three = [
        ("a", "train", repeated, {}),
        ("b", "train", [("nearest", 2.0), ("bilinear", 2.0), ("conservative", 5.0)], {}),
        ("c", "validation", [("nearest", 4.0), ("bilinear", 1.0), ("conservative", 4.0)], {}),
    ]
    dry = {"zero_fraction": 1.0, "mae": float("nan"), "bias": float("inf"), "variance_ratio": 1e9}
    two = [
        ("d", "train", [("nearest", 1.0), ("bilinear", 2.0)], {"src_dx_km": -1.0}),
        ("e", "validation", [("nearest", 6.0), ("bilinear", 5.0)], dry),
    ]
    frames = {"one": _frame(three, **RECONSTRUCTION), "two": _frame(two, **SHIFTED)}
    return {"planted": eda.estate_rows(frames)}


def test_checks_count_each_planted_defect(planted):
    checks = eda.table("checks", planted)

    assert _check(checks, "missing") == {"planted": 4}
    assert _check(checks, "duplicate") == {"planted": 1}
    assert _check(checks, "range rule") == {"planted": 1}
    assert _check(checks, "all-dry") == {"planted": 1}
    assert _check(checks, "outliers") == {"planted": 1}
    assert _check(checks, "variance_ratio") == {"planted": 2}
    assert _check(checks, "upstream") == {"planted": 2}
    assert "src_dy_km" in _check(checks, "constant")["planted"]
    assert "src_dx_km" not in _check(checks, "constant")["planted"]


def test_ranges_name_the_broken_rule_and_give_every_rule_a_source(planted):
    ranges = eda.table("ranges", planted)

    assert len(ranges) == len(eda.RANGE_RULES) == len(LADDER_NUMERIC_INPUTS)
    assert [rule.column for rule, _ in eda.RANGE_RULES] == list(LADDER_NUMERIC_INPUTS)
    assert ranges["source"].str.len().gt(0).all()
    broken = ranges[ranges["planted"] > 0]
    assert broken["rule"].tolist() == ["src_dx_km in (0, inf]"]
    assert broken["planted"].tolist() == [1]


def test_rows_geometry_and_outcomes_count_the_planted_rows(planted):
    rows = eda.table("rows", planted).set_index("split")
    geometry = eda.table("geometry", planted).set_index("geometry")
    outcomes = eda.table("outcomes", planted).set_index(["geometry", "method"])

    assert rows.loc["train", ["rows", "cases", "families", "exports"]].tolist() == [9, 3, 3, 2]
    assert rows.loc["validation", ["rows", "cases", "families", "exports"]].tolist() == [5, 2, 2, 2]
    assert geometry.loc["reconstruction-f2", ["methods_per_case", "cases"]].tolist() == [3, 3]
    assert geometry.loc["shifted", ["methods_per_case", "cases"]].tolist() == [2, 2]
    assert outcomes.loc[("reconstruction-f2", "bilinear"), "rows"] == 4
    assert outcomes.loc[("reconstruction-f2", "bilinear"), "median"] == 1.0
    assert outcomes.loc[("shifted", "nearest"), "max"] == 6.0
    assert outcomes["high_outliers"].to_dict() == {
        ("reconstruction-f2", "bilinear"): 0,
        ("reconstruction-f2", "conservative"): 0,
        ("reconstruction-f2", "nearest"): 0,
        ("shifted", "bilinear"): 1,
        ("shifted", "nearest"): 0,
    }


def test_winners_leave_out_all_dry_cases_and_count_ties_within_each_geometry(planted):
    winners = eda.table("winners", planted).set_index("geometry").drop(columns="estate")

    assert winners.loc["reconstruction-f2"].to_dict() == {
        "cases": 3,
        "all_dry_cases": 0,
        "nearest_wins": 1,
        "bilinear_wins": 3,
        "conservative_wins": 0,
        "bilinear_alone": 2,
        "bilinear_alone_share": pytest.approx(2 / 3),
        "conservative_equals_nearest": 1,
    }
    assert winners.loc["shifted"].to_dict() == {
        "cases": 2,
        "all_dry_cases": 1,
        "nearest_wins": 1,
        "bilinear_wins": 0,
        "conservative_wins": 0,
        "bilinear_alone": 0,
        "bilinear_alone_share": 0.0,
        "conservative_equals_nearest": 0,
    }


@pytest.mark.parametrize(
    ("source", "target", "ratio", "geometry"),
    [
        ("rectilinear-block-average", "rectilinear-product-native", 4.0, "reconstruction-f4"),
        ("rectilinear-overlap-average", "rectilinear-product-native", 4 / 3, "unnested"),
        ("rectilinear-product-native", "rectilinear-shifted", 1.0, "shifted"),
        ("rectilinear-lonlat-analytic", "rectilinear-lonlat-analytic", 1.5, "downscale-r1.5"),
        ("rectilinear-lonlat-analytic", "rectilinear-lonlat-analytic", 2.0, "downscale-r2"),
    ],
)
def test_each_grid_kind_pair_has_its_geometry_name(source, target, ratio, geometry):
    grid = {"src_grid_kind": source, "dst_grid_kind": target, "resolution_ratio": ratio}
    frame = _frame([("a", "train", [("nearest", 1.0)], {})], **grid)

    assert list(eda.estate_rows({"one": frame})["geometry"]) == [geometry]


def test_inputs_give_five_quantiles_over_cases(planted):
    inputs = eda.table("inputs", planted).set_index("input")

    assert list(inputs.index) == list(LADDER_NUMERIC_INPUTS)
    # One value per case, so the planted -1 is one of five values and the repeated row adds none.
    assert inputs.loc["src_dx_km", ["min", "q25", "median", "q75", "max"]].tolist() == [
        -1.0,
        1.0,
        1.0,
        1.0,
        1.0,
    ]
    assert inputs.loc["resolution_ratio", ["min", "median", "max"]].tolist() == [1.0, 2.0, 2.0]


def test_estate_rows_refuses_a_frame_loaded_with_the_calibration_split():
    splits = ("train", "calibration")
    frame = load_ladder_frame(COURSE_SAMPLE / "mrms", require_pairs=False, splits=splits)

    with pytest.raises(ValueError, match="calibration"):
        eda.estate_rows({"mrms": frame})


def test_correlation_tables_list_inputs_and_never_an_outcome(sample):
    numeric = set(LADDER_NUMERIC_INPUTS)
    feature_outcome = eda.table("feature_outcome", sample)
    pairs = eda.table("pairs", sample)

    assert len(feature_outcome) and set(feature_outcome["input"]) <= numeric
    assert list(feature_outcome.columns) == [
        "estate",
        "input",
        "bilinear",
        "conservative",
        "nearest",
    ]
    assert feature_outcome[["bilinear", "nearest"]].abs().le(1.0).all().all()
    assert len(pairs) and set(pairs["input_a"]) | set(pairs["input_b"]) <= numeric
    assert pairs["rho"].abs().ge(0.8).all()
    # The target cell width and the window width are one cosine of latitude times a constant.
    widths = pairs[(pairs["input_a"] == "dst_dx_km") & (pairs["input_b"] == "extent_ew_km")]
    assert sorted(widths["estate"]) == ["imerg", "mrms"]
    assert widths["rho"].tolist() == pytest.approx([1.0, 1.0])


def test_knobs_count_only_the_loaded_cases_and_are_never_inputs(tmp_path, sample):
    export = tmp_path / "tier-a"
    shutil.copytree(COURSE_SAMPLE / "mrms", export)
    index = json.loads((export / "event_index.json").read_text())
    for position, config_id in enumerate(sorted(index)):
        index[config_id] |= {
            "semantics": "intensive",
            "refinement": 2.0 if position % 2 else 4.0,
            "spectral_slope_beta": 1.0 + 4.0 * position / (len(index) - 1),
            "anisotropy": 0.5 + position / len(index),
            "wet_fraction": 0.3 + 0.5 * position / len(index),
        }
    (export / "event_index.json").write_text(json.dumps(index))
    frozen = read_split_assignments(export / "split_assignments.csv")
    loaded = set(frozen.loc[frozen["split"].isin(DEFAULT_SPLITS), "config_id"])
    odd = sum(1 for position, c in enumerate(sorted(index)) if position % 2 and c in loaded)

    estates = {"tier-a": eda.load_estate([export])}
    knobs = eda.table("knobs", estates)
    cases = knobs.groupby("setting")["cases"].sum().to_dict()
    levels = knobs.set_index(["setting", "value"])["cases"].to_dict()

    assert 0 < len(loaded) < len(index)
    assert cases == dict.fromkeys(
        ("semantics", "refinement", "spectral_slope_beta", "anisotropy", "wet_fraction"),
        len(loaded),
    )
    assert levels[("semantics", "intensive")] == len(loaded)
    assert levels[("refinement", "2.0")] == odd
    assert levels[("refinement", "4.0")] == len(loaded) - odd
    assert (knobs["setting"] == "wet_fraction").sum() == 4
    assert list(eda.table("inputs", estates)["input"]) == list(LADDER_NUMERIC_INPUTS)
    assert not any(column.startswith("knob_") for column in sample["mrms"].columns)
    assert eda.table("knobs", sample).empty


def test_every_table_has_a_title_and_a_question_that_the_summary_prints(sample):
    text = eda.summary_markdown(sample, date="2026-11-17")

    assert tuple(entry.key for entry in eda.TABLES) == KEYS
    for entry in eda.TABLES:
        assert entry.title and "?" in entry.question
        assert f"## {entry.title}\n\n{entry.question}\n\n| " in text
        pd.testing.assert_frame_equal(eda.table(entry.key, sample), entry.build(sample))
    header = text.split("\n## ")[0]
    assert "python -m terraroute.study.eda" in header
    assert "2026-11-17" in header
    assert "train and validation" in header
    assert "715 rows from 2 exports" in header
    assert text == eda.summary_markdown(sample, date="2026-11-17")
    assert str(TERRAROUTE.parent) not in text
    with pytest.raises(KeyError):
        eda.table("budgets", sample)


def _recorded_root(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "exports"
    shutil.copytree(COURSE_SAMPLE / "mrms", root / "tier-a")
    digest = hashlib.sha256((root / "tier-a" / "manifest.json").read_bytes()).hexdigest()
    lines = [f"{digest}  manifests/tier-a.manifest.json\n"]
    for product in ("mrms", "imerg"):
        export = root / product / "kansas"
        shutil.copytree(COURSE_SAMPLE / product, export)
        digest = hashlib.sha256((export / "manifest.json").read_bytes()).hexdigest()
        lines.append(f"{digest}  manifests/{product}-kansas.manifest.json\n")
    shutil.copytree(COURSE_SAMPLE / "mrms", root / "mrms-probe-kansas")
    shutil.copytree(COURSE_SAMPLE / "mrms", root / "mrms" / "unrecorded")
    sums = tmp_path / "SHA256SUMS"
    sums.write_text("".join(lines))
    return root, sums


def test_recorded_exports_are_the_ones_the_sums_file_names(tmp_path):
    root, sums = _recorded_root(tmp_path)

    assert eda.recorded_exports(root, sums) == {
        "tier-a": [root / "tier-a"],
        "mrms": [root / "mrms" / "kansas"],
        "imerg": [root / "imerg" / "kansas"],
    }
    manifest = root / "imerg" / "kansas" / "manifest.json"
    manifest.write_text(manifest.read_text() + "\n")
    with pytest.raises(ValueError, match="imerg-kansas"):
        eda.recorded_exports(root, sums)


def test_command_writes_the_dated_table_and_prints_the_totals(tmp_path, capsys):
    root, sums = _recorded_root(tmp_path)
    arguments = ["--exports", str(root), "--sums", str(sums), "--out-dir", str(tmp_path)]

    assert eda.main([*arguments, "--date", "2026-01-02"]) == 0

    written = tmp_path / "data-summary-estates-2026-01-02.md"
    estates = eda.load_recorded_estates(root, sums)
    assert list(estates) == ["tier-a", "mrms", "imerg"]
    assert written.read_text(encoding="utf-8") == eda.summary_markdown(estates, date="2026-01-02")
    assert capsys.readouterr().out == f"wrote {written} (1085 rows from 3 exports)\n"


def test_dated_table_is_reproduced_from_the_recorded_exports():
    root = os.environ.get(eda.EXPORTS_ENV)
    if not root:
        pytest.skip(
            f"{eda.EXPORTS_ENV} is unset and the recorded exports are not in the repository"
        )
    estates = eda.load_recorded_estates(Path(root), SUMS)
    text = eda.summary_markdown(estates, date="2026-11-17")

    assert eda.table("rows", estates).set_index(["estate", "split"])["rows"].to_dict() == {
        ("tier-a", "train"): 35994,
        ("tier-a", "validation"): 11778,
        ("mrms", "train"): 92191,
        ("mrms", "validation"): 23320,
        ("imerg", "train"): 53296,
        ("imerg", "validation"): 15088,
    }
    assert "231,667 rows from 33 exports" in text
    assert text == DATED_TABLE.read_text(encoding="utf-8")
