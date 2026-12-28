"""The ladder's data contract: one loader over an export (Phase 3).

The course-sample tests run everywhere. The two-event tests write a schema 0.7
export with the estate writer, so they skip where xESMF and ESMF are not
installed.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from terraroute.data.contract import LABEL_COLUMNS, read_labels
from terraroute.data.family_split import read_split_assignments
from terraroute.study.features.frame import (
    LADDER_CATEGORICAL_INPUTS,
    LADDER_NUMERIC_INPUTS,
    LADDER_OUTCOMES,
    SCHEMA_08_CATEGORICAL_INPUTS,
    SCHEMA_08_NUMERIC_INPUTS,
    SCHEMA_08_OUTCOMES,
    SPLIT_FRACTIONS,
    assign_split,
    load_ladder_frame,
    normalize_frame_semantics,
)
from terraroute.study.holdout import HeldOutDataError

COURSE_SAMPLE = Path(__file__).resolve().parents[1] / "data" / "course_sample" / "tier_b"
ALL_SPLITS = ("train", "validation", "calibration", "test")
TRAIN_FAMILY = "mrms-kansas-MAM-2025"
VALIDATION_FAMILY = "mrms-kansas-DJF-2025"
CALIBRATION_FAMILY = "mrms-kansas-JJA-2025"
NEVER_INPUTS = {
    "config_id",
    "sweep_id",
    "family",
    "split",
    "units",
    "method_params",
    "device",
    "reference_provenance",
    "accuracy_discrimination",
    "lat_min",
    "lat_max",
    "lon_min",
    "lon_max",
    "src_res_deg",
    "dst_res_deg",
}


@pytest.mark.parametrize("product", ["mrms", "imerg"])
def test_course_sample_keeps_the_frozen_split_and_hides_calibration_and_test(product):
    export = COURSE_SAMPLE / product
    frozen = read_split_assignments(export / "split_assignments.csv")
    frame = load_ladder_frame(export, require_pairs=False)

    assert set(frame.keys["split"]) == {"train", "validation"}
    loaded = frame.keys.drop_duplicates("config_id").set_index("config_id")
    wanted = frozen[frozen["split"].isin(["train", "validation"])].set_index("config_id")
    assert loaded["split"].to_dict() == wanted["split"].to_dict()
    assert loaded["family"].to_dict() == wanted["family_key"].to_dict()

    everything = load_ladder_frame(export, require_pairs=False, splits=ALL_SPLITS)
    assert set(everything.keys["split"]) == set(ALL_SPLITS)
    assert everything.keys["config_id"].nunique() == len(frozen)
    assert (everything.keys.groupby("family")["split"].nunique() == 1).all()


def test_inputs_hold_the_declared_columns_and_nothing_measured_by_running_a_plan():
    frame = load_ladder_frame(COURSE_SAMPLE / "mrms", require_pairs=False)
    inputs = set(frame.inputs.columns)

    assert list(frame.inputs.columns) == [*LADDER_NUMERIC_INPUTS, *LADDER_CATEGORICAL_INPUTS]
    assert list(frame.outcomes.columns) == list(LADDER_OUTCOMES)
    assert len(inputs) == len(LADDER_NUMERIC_INPUTS) + len(LADDER_CATEGORICAL_INPUTS)
    assert {"rmse", "mae", "bias", "runtime_s"} <= set(LADDER_OUTCOMES)
    assert not inputs & (NEVER_INPUTS | set(LADDER_OUTCOMES))
    assert set(LABEL_COLUMNS) - inputs - set(LADDER_OUTCOMES) >= NEVER_INPUTS - {"family", "split"}
    assert np.isfinite(frame.inputs[list(LADDER_NUMERIC_INPUTS)].to_numpy()).all()


@pytest.mark.parametrize("product", ["mrms", "imerg"])
def test_row_i_of_each_table_is_the_same_label_row(product):
    export = COURSE_SAMPLE / product
    frame = load_ladder_frame(export, require_pairs=False, splits=ALL_SPLITS)
    raw = read_labels(export / "labels.arrow").set_index(["config_id", "method"])
    rows = raw.loc[list(zip(frame.keys["config_id"], frame.inputs["method"], strict=True))]

    assert len(frame.keys) == (raw["accuracy_discrimination"] == "discriminating").sum()
    np.testing.assert_array_equal(frame.outcomes["rmse"], rows["rmse"])
    np.testing.assert_array_equal(frame.inputs["gradient_p95"], rows["gradient_p95"])
    centre = np.radians((rows["lat_min"] + rows["lat_max"]).to_numpy() / 2.0)
    np.testing.assert_allclose(frame.inputs["src_dy_km"], rows["src_res_deg"] * 111.195)
    np.testing.assert_allclose(
        frame.inputs["dst_dx_km"], rows["dst_res_deg"] * 111.195 * np.cos(centre)
    )
    np.testing.assert_allclose(
        frame.inputs["extent_ew_km"],
        (rows["lon_max"] - rows["lon_min"]) * 111.195 * np.cos(centre),
    )


def test_rows_of_one_split_stay_aligned_across_the_three_tables():
    frame = load_ladder_frame(COURSE_SAMPLE / "mrms", require_pairs=False)
    validation = frame.rows("validation")

    assert set(validation.keys["split"]) == {"validation"}
    assert 0 < len(validation.keys) < len(frame.keys)
    assert len(validation.inputs) == len(validation.outcomes) == len(validation.keys)
    picked = frame.keys["split"] == "validation"
    assert validation.outcomes["rmse"].tolist() == frame.outcomes.loc[picked, "rmse"].tolist()
    with pytest.raises(ValueError, match="calibration"):
        frame.rows("calibration")


def test_unknown_split_name_is_refused():
    with pytest.raises(ValueError, match="holdout"):
        load_ladder_frame(COURSE_SAMPLE / "mrms", require_pairs=False, splits=("train", "holdout"))


def _course_copy(tmp_path: Path) -> Path:
    export = tmp_path / "mrms"
    shutil.copytree(COURSE_SAMPLE / "mrms", export)
    return export


def test_export_without_a_split_file_or_a_sidecar_family_is_refused(tmp_path):
    export = _course_copy(tmp_path)
    (export / "split_assignments.csv").unlink()

    with pytest.raises(ValueError, match="family"):
        load_ladder_frame(export, require_pairs=False)
    (export / "event_index.json").unlink()
    with pytest.raises(ValueError, match="family"):
        load_ladder_frame(export, require_pairs=False)


@pytest.mark.parametrize("damage", ["row removed", "split blank"])
def test_split_file_that_does_not_cover_every_config_is_refused(tmp_path, damage):
    export = _course_copy(tmp_path)
    frozen = read_split_assignments(export / "split_assignments.csv")
    if damage == "row removed":
        frozen = frozen.iloc[1:]
    else:
        frozen.loc[frozen["family_key"] == frozen["family_key"].iloc[0], "split"] = None
    frozen.to_csv(export / "split_assignments.csv", index=False)

    with pytest.raises(ValueError, match="split"):
        load_ladder_frame(export, require_pairs=False, splits=ALL_SPLITS)


def test_sidecar_families_split_an_export_that_has_no_split_file(tmp_path):
    export = _course_copy(tmp_path)
    frozen = read_split_assignments(export / "split_assignments.csv")
    (export / "split_assignments.csv").unlink()
    sidecar = json.loads((export / "event_index.json").read_text())
    families = [TRAIN_FAMILY, VALIDATION_FAMILY, CALIBRATION_FAMILY]
    for position, config_id in enumerate(sorted(sidecar)):
        sidecar[config_id]["family"] = families[position % 3]
    (export / "event_index.json").write_text(json.dumps(sidecar))

    keys = load_ladder_frame(export, require_pairs=False, splits=ALL_SPLITS).keys
    by_family = keys.drop_duplicates("family").set_index("family")["split"].to_dict()
    assert by_family == {
        TRAIN_FAMILY: "train",
        VALIDATION_FAMILY: "validation",
        CALIBRATION_FAMILY: "calibration",
    }
    assert keys["config_id"].nunique() == len(frozen)
    assert (keys.groupby("config_id")["family"].nunique() == 1).all()
    default = load_ladder_frame(export, require_pairs=False).keys
    assert set(default["family"]) == {TRAIN_FAMILY, VALIDATION_FAMILY}


def test_assign_split_is_a_pure_function_of_the_family_name():
    assert set(SPLIT_FRACTIONS) == {"train", "validation", "calibration"}
    assert sum(SPLIT_FRACTIONS.values()) == pytest.approx(1.0)
    # Pinned from sha256("terraroute-ladder-split-v1:<family>"), first eight bytes over 2**64.
    # The draws are 0.0010, 0.6711 and 0.9406, against the cut points 0.60 and 0.80.
    assert assign_split(TRAIN_FAMILY) == "train"
    assert assign_split(VALIDATION_FAMILY) == "validation"
    assert assign_split(CALIBRATION_FAMILY) == "calibration"

    names = [f"spectral-{index:06d}" for index in range(4000)]
    shares = pd.Series([assign_split(name) for name in names]).value_counts(normalize=True)
    for split, fraction in SPLIT_FRACTIONS.items():
        assert shares[split] == pytest.approx(fraction, abs=0.03)
    assert [assign_split(name) for name in names] == [assign_split(name) for name in names]


def _field(scale: float) -> xr.DataArray:
    lat = 58.5 + 0.25 * (np.arange(12) + 0.5)
    lon = -100.0 + 0.25 * (np.arange(12) + 0.5)
    values = 2.0 + scale * np.sin(np.deg2rad(lat))[:, None] * 10 + np.cos(np.deg2rad(lon))[None, :]
    return xr.DataArray(values, dims=("lat", "lon"), coords={"lat": lat, "lon": lon})


@pytest.fixture(scope="module")
def two_event_cases():
    pytest.importorskip("xesmf", reason="the estate writer runs the library operators")
    from terraroute.study.estates.cases import Geometry, product_cases

    events = [
        (datetime(2025, 5, 6, 16, tzinfo=UTC), TRAIN_FAMILY, 1.0),
        (datetime(2025, 1, 15, 3, tzinfo=UTC), VALIDATION_FAMILY, 0.4),
    ]
    cases = []
    for timestamp, family, scale in events:
        cases += product_cases(
            estate="mrms",
            product="mrms",
            region="kansas",
            timestamp=timestamp,
            field=_field(scale),
            units="mm",
            variable="precipitation",
            identity=f"https://example.invalid/mrms/{timestamp:%Y%m%d%H}",
            geometries=(Geometry("shifted"), Geometry("reconstruction", factor=2)),
            family=family,
        )
    return cases


def _write(path: Path, cases) -> Path:
    from terraroute.study.estates.writer import EstateWriter

    writer = EstateWriter(path, sweep_id="ladder-test", generator="test", seed=0, timing_repeats=1)
    return writer.write(cases)


def test_two_event_export_splits_by_family_from_the_sidecar(tmp_path, two_event_cases):
    frame = load_ladder_frame(_write(tmp_path / "export", two_event_cases))
    keys = frame.keys

    assert keys["config_id"].nunique() == 4
    assert len(keys) == 10, "twelve label rows less the two vacuous shifted conservative rows"
    assert (keys.groupby("config_id")["split"].nunique() == 1).all()
    by_family = keys.drop_duplicates("family").set_index("family")["split"].to_dict()
    assert by_family == {TRAIN_FAMILY: "train", VALIDATION_FAMILY: "validation"}
    assert keys.loc[keys["split"] == "train", "config_id"].str.contains("20250506").all()

    coarser = frame.inputs[keys["config_id"].str.endswith("reconstruction-f2")].iloc[0]
    assert coarser["src_dy_km"] == pytest.approx(0.5 * 111.195)
    assert coarser["src_dx_km"] == pytest.approx(0.5 * 111.195 * 0.5), "cos(60 degrees) is 0.5"
    assert coarser["dst_dx_km"] == pytest.approx(0.25 * 111.195 * 0.5)
    assert coarser["extent_ns_km"] == pytest.approx(3.0 * 111.195)
    assert coarser["extent_ew_km"] == pytest.approx(3.0 * 111.195 * 0.5)


def test_changing_only_the_reference_changes_outcomes_and_not_inputs(tmp_path, two_event_cases):
    # The writer checks a declared vacuous method against the reference, so both
    # copies declare none. The change is not affine and adds zeros, so every
    # field feature would move if the writer read it from the reference.
    free = [dataclasses.replace(case, vacuous_methods=()) for case in two_event_cases]
    noise = np.random.default_rng(0)
    moved = []
    for case in free:
        reference = case.reference**2 + noise.normal(size=case.reference.shape)
        reference[reference < np.median(reference)] = 0.0
        moved.append(dataclasses.replace(case, reference=reference))
    original = load_ladder_frame(_write(tmp_path / "original", free))
    changed = load_ladder_frame(_write(tmp_path / "changed", moved))

    pd.testing.assert_frame_equal(original.keys, changed.keys)
    pd.testing.assert_frame_equal(original.inputs, changed.inputs)
    assert len(original.keys) == 12
    assert not np.allclose(original.outcomes["rmse"], changed.outcomes["rmse"])
    assert not np.allclose(original.outcomes["bias"], changed.outcomes["bias"])


def _write_confirmatory(path: Path, cases) -> Path:
    from terraroute.study.estates.writer import EstateWriter

    writer = EstateWriter(
        path,
        sweep_id="ladder-test",
        generator="test",
        seed=0,
        timing_repeats=1,
        preregistration_sha256="5e" * 32,
    )
    return writer.write(cases)


def test_a_confirmatory_export_loads_only_as_the_test_split(tmp_path, two_event_cases):
    export = _write_confirmatory(tmp_path / "held-out", two_event_cases)

    with pytest.raises(HeldOutDataError, match="test"):
        load_ladder_frame(export)
    with pytest.raises(HeldOutDataError, match="test"):
        load_ladder_frame(export, splits=("train", "validation", "calibration"))

    frame = load_ladder_frame(export, splits=("test",))
    assert set(frame.keys["split"]) == {"test"}
    assert frame.keys["config_id"].nunique() == 4
    assert len(frame.keys) == 10, "twelve label rows less the two vacuous shifted conservative rows"
    assert set(frame.keys["family"]) == {TRAIN_FAMILY, VALIDATION_FAMILY}
    assert len(frame.rows("test").keys) == 10
    everything = load_ladder_frame(export, splits=ALL_SPLITS)
    assert set(everything.keys["split"]) == {"test"} and len(everything.keys) == 10

    development = load_ladder_frame(_write(tmp_path / "development", two_event_cases))
    assert set(development.keys["split"]) == {"train", "validation"}
    pd.testing.assert_frame_equal(frame.inputs, development.inputs)
    assert frame.keys["family"].tolist() == development.keys["family"].tolist()


def test_a_split_file_does_not_override_the_confirmatory_stamp(tmp_path, two_event_cases):
    export = _write_confirmatory(tmp_path / "held-out", two_event_cases)
    configs = sorted({case.config_id for case in two_event_cases})
    pd.DataFrame({"config_id": configs, "family_key": "one-family", "split": "train"}).to_csv(
        export / "split_assignments.csv", index=False
    )

    with pytest.raises(HeldOutDataError, match="test"):
        load_ladder_frame(export)
    keys = load_ladder_frame(export, splits=("test",)).keys
    assert set(keys["split"]) == {"test"} and set(keys["family"]) == {"one-family"}
    assert keys["config_id"].nunique() == 4


def test_schema_08_frame_loads_sharded_export_without_leaking_reference_or_temporal_markers(
    tmp_path, two_event_cases
):
    from terraroute.study.estates.writer import EstateWriter

    export = EstateWriter(
        tmp_path / "export-08",
        sweep_id="ladder-08-test",
        generator="test",
        seed=0,
        timing_repeats=1,
        schema_version="0.8",
    ).write(two_event_cases)

    frame = load_ladder_frame(export)
    assert list(frame.inputs.columns) == [*SCHEMA_08_NUMERIC_INPUTS, *SCHEMA_08_CATEGORICAL_INPUTS]
    assert list(frame.outcomes.columns) == list(SCHEMA_08_OUTCOMES)
    assert len(frame.keys) == 10, "vacuous shifted conservative rows are still dropped in 0.8"
    assert set(frame.inputs["semantics"]) == {"flux_extensive"}
    assert (frame.inputs["scale_src"] > 0.0).all()

    forbidden = NEVER_INPUTS | set(SCHEMA_08_OUTCOMES) | {"timestamp", "year", "month", "season"}
    assert not set(frame.inputs.columns) & forbidden

    # Mutating only the reference must leave every Schema 0.8 input (including scale_src) identical.
    free = [dataclasses.replace(case, vacuous_methods=()) for case in two_event_cases]
    rng = np.random.default_rng(7)
    moved = [
        dataclasses.replace(
            case, reference=case.reference * 3.0 + rng.normal(size=case.reference.shape)
        )
        for case in free
    ]
    orig_08 = load_ladder_frame(
        EstateWriter(
            tmp_path / "orig-08",
            sweep_id="ladder-08-leak",
            generator="test",
            seed=0,
            timing_repeats=1,
            schema_version="0.8",
        ).write(free)
    )
    moved_08 = load_ladder_frame(
        EstateWriter(
            tmp_path / "moved-08",
            sweep_id="ladder-08-leak",
            generator="test",
            seed=0,
            timing_repeats=1,
            schema_version="0.8",
        ).write(moved)
    )
    pd.testing.assert_frame_equal(orig_08.inputs, moved_08.inputs)
    assert not np.allclose(orig_08.outcomes["nrmse"], moved_08.outcomes["nrmse"])

    # Opt-in projection back to Study 1 columns works cleanly.
    projected = load_ladder_frame(export, include_schema_08_columns=False)
    assert list(projected.inputs.columns) == [*LADDER_NUMERIC_INPUTS, *LADDER_CATEGORICAL_INPUTS]
    assert list(projected.outcomes.columns) == list(LADDER_OUTCOMES)


def test_normalize_frame_semantics_maps_study1_semantics_to_quantity_classes():
    frame = load_ladder_frame(COURSE_SAMPLE / "mrms", require_pairs=False)
    assert set(frame.inputs["semantics"]) == {"extensive"}
    normalized = normalize_frame_semantics(frame)
    assert set(normalized.inputs["semantics"]) == {"flux_extensive"}
