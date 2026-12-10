"""Tests for terraroute/split.py's Tier A event-block splitting."""

from __future__ import annotations

import pandas as pd
import pytest

from terraroute.split import split_by_event, subdivide_train_events


def _training_frame(n_events: int, rows_per_event: int = 3) -> pd.DataFrame:
    rows = []
    for event_number in range(n_events):
        for row_number in range(rows_per_event):
            rows.append(
                {
                    "event_id": f"event-{event_number:03d}",
                    "plan_id": f"event-{event_number:03d}:{row_number}",
                    "value": event_number * 10 + row_number,
                }
            )
    return pd.DataFrame(rows)


def test_subdivide_train_events_moves_whole_events_no_leakage():
    training = _training_frame(20)

    reduced_train, validation = subdivide_train_events(training, seed=0, validation_fraction=0.25)

    train_events = set(reduced_train["event_id"])
    validation_events = set(validation["event_id"])
    assert train_events.isdisjoint(validation_events)
    assert train_events | validation_events == set(training["event_id"])
    # Every candidate row of a moved event lands entirely on one side.
    for event_id, group in training.groupby("event_id"):
        if event_id in validation_events:
            assert set(group["plan_id"]) <= set(
                validation.loc[validation["event_id"] == event_id, "plan_id"]
            )
        else:
            assert set(group["plan_id"]) <= set(
                reduced_train.loc[reduced_train["event_id"] == event_id, "plan_id"]
            )


def test_subdivide_train_events_sizes_match_the_requested_fraction():
    training = _training_frame(20)

    reduced_train, validation = subdivide_train_events(training, seed=0, validation_fraction=0.25)

    n_validation_events = validation["event_id"].nunique()
    n_train_events = reduced_train["event_id"].nunique()
    assert n_validation_events == round(0.25 * 20)
    assert n_train_events == 20 - n_validation_events


def test_subdivide_train_events_is_deterministic_for_a_fixed_seed():
    training = _training_frame(16)

    first_train, first_validation = subdivide_train_events(training, seed=5)
    second_train, second_validation = subdivide_train_events(training, seed=5)

    assert set(first_validation["event_id"]) == set(second_validation["event_id"])
    assert set(first_train["event_id"]) == set(second_train["event_id"])


def test_subdivide_train_events_different_seeds_can_pick_different_events():
    training = _training_frame(16)

    _, validation_a = subdivide_train_events(training, seed=1)
    _, validation_b = subdivide_train_events(training, seed=2)

    assert set(validation_a["event_id"]) != set(validation_b["event_id"])


def test_subdivide_train_events_rejects_invalid_fraction():
    training = _training_frame(10)

    with pytest.raises(ValueError, match="validation_fraction must be between"):
        subdivide_train_events(training, validation_fraction=0.0)
    with pytest.raises(ValueError, match="validation_fraction must be between"):
        subdivide_train_events(training, validation_fraction=1.0)


def test_subdivide_train_events_rejects_too_few_events():
    training = _training_frame(1)

    with pytest.raises(ValueError, match="at least two train events"):
        subdivide_train_events(training)


def test_subdivide_train_events_composes_with_split_by_event():
    outcomes = _training_frame(40)
    outcomes["event_id"] = outcomes["event_id"]  # already event-blocked

    training, calibration, test = split_by_event(outcomes, seed=0)
    reduced_train, validation = subdivide_train_events(training, seed=0)

    # calibration/test are untouched by the subdivision.
    assert set(reduced_train["event_id"]) | set(validation["event_id"]) == set(training["event_id"])
    assert set(reduced_train["event_id"]).isdisjoint(calibration["event_id"])
    assert set(reduced_train["event_id"]).isdisjoint(test["event_id"])
    assert set(validation["event_id"]).isdisjoint(calibration["event_id"])
    assert set(validation["event_id"]).isdisjoint(test["event_id"])
