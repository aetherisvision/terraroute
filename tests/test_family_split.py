"""Tests for family-grouped, leakage-safe sweep-export splitting."""

from __future__ import annotations

import pandas as pd
import pytest

from terraroute.data.family_split import (
    freeze_family_split,
    read_event_index,
    read_split_assignments,
    subdivide_train_split,
    tierb_family_key,
    validate_split_coverage,
    write_split_assignments,
)


def _event_index(n_families: int, configs_per_family: int = 2) -> dict[str, dict[str, str]]:
    """Build a synthetic event_index spanning ``n_families`` distinct families."""

    regions = ("southern-plains", "gulf-coast", "pacific-northwest")
    products = ("mrms", "imerg")
    months = ("01", "04", "07", "10")  # one per season
    index: dict[str, dict[str, str]] = {}
    family = 0
    for region in regions:
        for product in products:
            for month in months:
                if family >= n_families:
                    return index
                for k in range(configs_per_family):
                    config_id = f"tierb-{product}-{region}-2026{month}01t000000z-cfg{k}"
                    index[config_id] = {
                        "product": product,
                        "region": region,
                        "event_timestamp": f"2026-{month}-01T00:00:00+00:00",
                        "geometry": "shifted" if k == 0 else "reconstruction",
                    }
                family += 1
    return index


def test_tierb_family_key_groups_by_product_region_season():
    index = {
        "a": {
            "product": "mrms",
            "region": "southern-plains",
            "event_timestamp": "2026-01-15T00:00:00+00:00",
        },
        "b": {
            "product": "mrms",
            "region": "southern-plains",
            "event_timestamp": "2026-02-20T00:00:00+00:00",
        },
        "c": {
            "product": "mrms",
            "region": "southern-plains",
            "event_timestamp": "2026-04-01T00:00:00+00:00",
        },
        "d": {
            "product": "imerg",
            "region": "southern-plains",
            "event_timestamp": "2026-01-15T00:00:00+00:00",
        },
        "e": {
            "product": "mrms",
            "region": "gulf-coast",
            "event_timestamp": "2026-01-15T00:00:00+00:00",
        },
    }
    keys = tierb_family_key(index)
    assert keys["a"] == keys["b"] == "mrms|southern-plains|DJF"
    assert keys["c"] == "mrms|southern-plains|MAM"
    assert keys["d"] == "imerg|southern-plains|DJF"
    assert keys["e"] == "mrms|gulf-coast|DJF"


def test_freeze_family_split_keeps_every_config_of_one_family_together():
    index = _event_index(n_families=6, configs_per_family=3)
    keys = tierb_family_key(index)
    config_ids = list(index)

    assignments = freeze_family_split(config_ids, keys, seed=0)

    assert set(assignments["config_id"]) == set(config_ids)
    per_family = assignments.groupby("family_key")["split"].unique()
    assert (per_family.map(len) == 1).all(), "a family must not span more than one split"
    assert set(assignments["split"]) == {"train", "calibration", "test"}


def test_freeze_family_split_is_deterministic_for_a_fixed_seed():
    index = _event_index(n_families=8)
    keys = tierb_family_key(index)
    config_ids = list(index)

    first = freeze_family_split(config_ids, keys, seed=7)
    second = freeze_family_split(config_ids, keys, seed=7)

    merged = first.merge(second, on="config_id", suffixes=("_1", "_2"))
    assert (merged["split_1"] == merged["split_2"]).all()


def test_freeze_family_split_rejects_too_few_families():
    index = _event_index(n_families=4)
    keys = tierb_family_key(index)

    with pytest.raises(ValueError, match="at least five distinct families"):
        freeze_family_split(list(index), keys, seed=0)


def test_freeze_family_split_rejects_fractions_that_leave_calibration_empty():
    # Five families is the stated minimum, but at train_fraction=0.8 it
    # still leaves nothing for calibration -- the minimum alone does not
    # guarantee all three buckets are non-empty.
    index = _event_index(n_families=5)
    keys = tierb_family_key(index)

    with pytest.raises(ValueError, match="empty calibration bucket"):
        freeze_family_split(list(index), keys, seed=0, train_fraction=0.8, calibration_fraction=0.1)


def test_freeze_family_split_rejects_a_config_with_no_family_key():
    index = _event_index(n_families=5)
    keys = tierb_family_key(index)
    config_ids = [*index, "tierb-mrms-nowhere-20260101t000000z-shifted"]

    with pytest.raises(ValueError, match="missing entries"):
        freeze_family_split(config_ids, keys, seed=0)


@pytest.mark.parametrize(
    "train_fraction,calibration_fraction",
    [(0.0, 0.2), (1.0, 0.0), (0.6, 0.0), (0.6, 0.4), (0.7, 0.4)],
)
def test_freeze_family_split_rejects_invalid_fractions(train_fraction, calibration_fraction):
    index = _event_index(n_families=6)
    keys = tierb_family_key(index)

    with pytest.raises(ValueError):
        freeze_family_split(
            list(index),
            keys,
            train_fraction=train_fraction,
            calibration_fraction=calibration_fraction,
        )


def test_split_assignments_round_trip_through_csv(tmp_path):
    index = _event_index(n_families=6)
    keys = tierb_family_key(index)
    written = freeze_family_split(list(index), keys, seed=0)

    path = tmp_path / "split_assignments.csv"
    write_split_assignments(written, path)
    read_back = read_split_assignments(path)

    merged = written.merge(read_back, on="config_id", suffixes=("_written", "_read"))
    assert (merged["split_written"] == merged["split_read"]).all()
    assert (merged["family_key_written"] == merged["family_key_read"]).all()


def test_validate_split_coverage_accepts_a_complete_leak_free_split():
    index = _event_index(n_families=6)
    keys = tierb_family_key(index)
    assignments = freeze_family_split(list(index), keys, seed=0)

    validate_split_coverage(list(index), assignments)  # must not raise


def test_validate_split_coverage_rejects_a_missing_config():
    index = _event_index(n_families=6)
    keys = tierb_family_key(index)
    assignments = freeze_family_split(list(index), keys, seed=0)
    incomplete = assignments.iloc[1:]

    with pytest.raises(ValueError, match="no split assignment"):
        validate_split_coverage(list(index), incomplete)


def test_validate_split_coverage_rejects_an_orphaned_assignment():
    index = _event_index(n_families=6)
    keys = tierb_family_key(index)
    assignments = freeze_family_split(list(index), keys, seed=0)
    extra = pd.concat(
        [
            assignments,
            pd.DataFrame(
                [
                    {
                        "config_id": "tierb-mrms-ghost-20260101t000000z-shifted",
                        "family_key": "mrms|ghost|DJF",
                        "split": "train",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="unknown config_id"):
        validate_split_coverage(list(index), extra)


def test_validate_split_coverage_rejects_a_duplicated_assignment():
    index = _event_index(n_families=6)
    keys = tierb_family_key(index)
    assignments = freeze_family_split(list(index), keys, seed=0)
    duplicated = pd.concat([assignments, assignments.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="more than one split assignment"):
        validate_split_coverage(list(index), duplicated)


def test_validate_split_coverage_rejects_a_family_split_across_buckets():
    index = _event_index(n_families=6)
    keys = tierb_family_key(index)
    assignments = freeze_family_split(list(index), keys, seed=0)
    leaked = assignments.copy()
    # Force two rows of the same family into different splits.
    same_family = leaked[leaked["family_key"] == leaked["family_key"].iloc[0]]
    if len(same_family) < 2:
        pytest.skip("fixture did not produce a multi-config family to corrupt")
    other_split = next(
        s for s in ("train", "calibration", "test") if s != same_family["split"].iloc[0]
    )
    leaked.loc[same_family.index[1], "split"] = other_split

    with pytest.raises(ValueError, match="span more than one split"):
        validate_split_coverage(list(index), leaked)


def test_read_event_index_reports_a_clear_error_when_absent(tmp_path):
    with pytest.raises(FileNotFoundError, match="event_index.json"):
        read_event_index(tmp_path)


def test_subdivide_train_split_moves_whole_families_and_leaves_calibration_test_untouched():
    index = _event_index(n_families=20, configs_per_family=2)
    keys = tierb_family_key(index)
    config_ids = list(index)
    assignments = freeze_family_split(config_ids, keys, seed=0)

    n_train_families = assignments.loc[assignments["split"] == "train", "family_key"].nunique()

    subdivided = subdivide_train_split(assignments, index, seed=1, validation_fraction=0.25)

    # calibration/test rows are byte-identical to the pre-subdivision assignments.
    non_train = assignments.loc[assignments["split"] != "train"].set_index("config_id")["split"]
    subdivided_indexed = subdivided.set_index("config_id")["split"]
    assert (subdivided_indexed.loc[non_train.index] == non_train).all()

    # Every family that moved is entirely "validation", never split across buckets.
    validate_split_coverage(config_ids, subdivided)
    n_validation_families = subdivided.loc[
        subdivided["split"] == "validation", "family_key"
    ].nunique()
    assert n_validation_families == round(0.25 * n_train_families)

    n_remaining_train_families = subdivided.loc[
        subdivided["split"] == "train", "family_key"
    ].nunique()
    assert n_remaining_train_families == n_train_families - n_validation_families
    assert n_remaining_train_families >= 2


def test_subdivide_train_split_is_deterministic_for_a_fixed_seed():
    index = _event_index(n_families=20, configs_per_family=2)
    keys = tierb_family_key(index)
    assignments = freeze_family_split(list(index), keys, seed=0)

    first = subdivide_train_split(assignments, index, seed=3)
    second = subdivide_train_split(assignments, index, seed=3)

    merged = first.merge(second, on="config_id", suffixes=("_1", "_2"))
    assert (merged["split_1"] == merged["split_2"]).all()


def test_subdivide_train_split_rejects_invalid_validation_fraction():
    index = _event_index(n_families=8)
    keys = tierb_family_key(index)
    assignments = freeze_family_split(list(index), keys, seed=0)

    with pytest.raises(ValueError, match="validation_fraction must be between"):
        subdivide_train_split(assignments, index, validation_fraction=1.0)


def test_subdivide_train_split_raises_if_too_few_train_families_would_remain():
    # A hand-built assignments frame with only two train families: moving
    # even one of them to validation leaves fewer than two.
    index = {
        "a1": {
            "product": "mrms",
            "region": "fam-a",
            "event_timestamp": "2026-01-01T00:00:00+00:00",
        },
        "a2": {
            "product": "mrms",
            "region": "fam-a",
            "event_timestamp": "2026-01-02T00:00:00+00:00",
        },
        "b1": {
            "product": "mrms",
            "region": "fam-b",
            "event_timestamp": "2026-01-01T00:00:00+00:00",
        },
        "c1": {
            "product": "mrms",
            "region": "fam-c",
            "event_timestamp": "2026-01-01T00:00:00+00:00",
        },
        "d1": {
            "product": "mrms",
            "region": "fam-d",
            "event_timestamp": "2026-01-01T00:00:00+00:00",
        },
        "e1": {
            "product": "mrms",
            "region": "fam-e",
            "event_timestamp": "2026-01-01T00:00:00+00:00",
        },
    }
    keys = tierb_family_key(index)
    assert keys["a1"] == "mrms|fam-a|DJF" and keys["a2"] == "mrms|fam-a|DJF"
    assignments = pd.DataFrame(
        {
            "config_id": list(index),
            "family_key": [keys[c] for c in index],
            "split": ["train", "train", "train", "calibration", "calibration", "test"],
        }
    )

    with pytest.raises(ValueError, match="need at least 2"):
        subdivide_train_split(assignments, index, seed=0, validation_fraction=0.5)


def test_subdivide_train_split_rejects_event_index_disagreeing_with_recorded_family_key():
    index = _event_index(n_families=8)
    keys = tierb_family_key(index)
    assignments = freeze_family_split(list(index), keys, seed=0)
    tampered = assignments.copy()
    train_row = tampered.index[tampered["split"] == "train"][0]
    tampered.loc[train_row, "family_key"] = "not-the-real-family-key"

    with pytest.raises(ValueError, match="disagree"):
        subdivide_train_split(tampered, index, seed=0)


def test_validate_split_coverage_accepts_a_validation_bucket():
    index = _event_index(n_families=20, configs_per_family=2)
    keys = tierb_family_key(index)
    assignments = freeze_family_split(list(index), keys, seed=0)
    subdivided = subdivide_train_split(assignments, index, seed=0)

    assert "validation" in set(subdivided["split"])
    validate_split_coverage(list(index), subdivided)  # must not raise


def test_validate_split_coverage_rejects_an_unknown_split_bucket():
    index = _event_index(n_families=6)
    keys = tierb_family_key(index)
    assignments = freeze_family_split(list(index), keys, seed=0)
    corrupted = assignments.copy()
    corrupted.loc[corrupted.index[0], "split"] = "holdout"

    with pytest.raises(ValueError, match="unknown split bucket"):
        validate_split_coverage(list(index), corrupted)
