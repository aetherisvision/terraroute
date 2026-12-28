"""Tests of rung 1, the physics rule and the choice of the ladder's baseline.

The frames are built in memory and the expected values are hand numbers, so
no regridding engine is imported. Every rmse is a binary fraction, which keeps
the sums exact.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from terraroute.study.baselines import physics_rule as pr
from terraroute.study.features.frame import LadderFrame, load_ladder_frame

COURSE_MRMS = Path(__file__).resolve().parents[1] / "data" / "course_sample" / "tier_b" / "mrms"
CANDIDATES = {"physics_rule", "fixed_nearest", "fixed_bilinear", "fixed_conservative"}

# (config_id, semantics, method, rmse, conservation_defect_rel)
# rain-b ties bilinear with conservative. rain-shifted has no conservative row.
MIXED = [
    ("rain-a", "extensive", "nearest", 3.0, 0.2),
    ("rain-a", "extensive", "bilinear", 1.0, -0.1),
    ("rain-a", "extensive", "conservative", 1.5, 0.0),
    ("rain-b", "extensive", "nearest", 4.0, 0.3),
    ("rain-b", "extensive", "bilinear", 2.0, 0.4),
    ("rain-b", "extensive", "conservative", 2.0, None),
    ("temp", "intensive", "nearest", 1.0, -0.6),
    ("temp", "intensive", "bilinear", 0.5, 0.2),
    ("temp", "intensive", "conservative", 2.5, 0.0),
    ("land", "categorical", "nearest", 0.25, -0.4),
    ("land", "categorical", "bilinear", 1.25, 0.1),
    ("land", "categorical", "conservative", 0.75, 0.0),
    ("rain-shifted", "extensive", "nearest", 5.0, 0.1),
    ("rain-shifted", "extensive", "bilinear", 1.0, 0.1),
]
BILINEAR_WINS = [
    ("rain-a", "extensive", "nearest", 3.0, 0.0),
    ("rain-a", "extensive", "bilinear", 1.0, 0.0),
    ("rain-a", "extensive", "conservative", 2.0, 0.0),
    ("rain-b", "extensive", "nearest", 3.0, 0.0),
    ("rain-b", "extensive", "bilinear", 1.0, 0.0),
    ("rain-b", "extensive", "conservative", 1.5, 0.0),
]
RULE_TIES_BILINEAR = [
    ("rain-a", "extensive", "nearest", 3.0, 0.0),
    ("rain-a", "extensive", "bilinear", 1.0, 0.0),
    ("rain-a", "extensive", "conservative", 2.0, 0.0),
    ("rain-b", "extensive", "nearest", 3.0, 0.0),
    ("rain-b", "extensive", "bilinear", 2.0, 0.0),
    ("rain-b", "extensive", "conservative", 1.0, 0.0),
]
RULE_WINS = [
    ("rain-a", "extensive", "nearest", 3.0, 0.0),
    ("rain-a", "extensive", "bilinear", 2.0, 0.0),
    ("rain-a", "extensive", "conservative", 1.0, 0.0),
]


def _frame(rows, split="validation", splits=None) -> LadderFrame:
    table = pd.DataFrame(rows, columns=["config_id", "semantics", "method", "rmse", "defect"])
    keys = pd.DataFrame(
        {"config_id": table["config_id"], "family": "family-" + table["config_id"], "split": split}
    )
    outcomes = pd.DataFrame(
        {
            "rmse": table["rmse"],
            "mae": table["rmse"] / 2.0,
            "conservation_defect_rel": table["defect"].astype(float),
        }
    )
    return LadderFrame(keys, table[["semantics", "method"]], outcomes, splits or (split,))


def _triples(frame: LadderFrame) -> list[tuple[str, str, float]]:
    return list(
        zip(frame.keys["config_id"], frame.inputs["method"], frame.outcomes["rmse"], strict=True)
    )


def test_rule_names_the_table_method_for_each_config_from_semantics_alone():
    frame = _frame(MIXED)
    expected = {
        "rain-a": "conservative",
        "rain-b": "conservative",
        "temp": "bilinear",
        "land": "nearest",
        "rain-shifted": "conservative",
    }

    assert dict(pr.PHYSICS_RULE) == {
        "extensive": "conservative",
        "intensive": "bilinear",
        "categorical": "nearest",
    }
    assert pr.physics_rule(frame).to_dict() == expected

    reversed_outcomes = (-frame.outcomes.iloc[::-1]).set_axis(frame.outcomes.index)
    moved = LadderFrame(frame.keys, frame.inputs, reversed_outcomes, frame.splits)
    assert pr.physics_rule(moved).to_dict() == expected


def test_rule_refuses_a_semantics_outside_the_table():
    rows = [("wind", "vector", "nearest", 1.0, 0.0), ("wind", "vector", "bilinear", 2.0, 0.0)]

    with pytest.raises(ValueError, match="vector"):
        pr.physics_rule(_frame(rows))


def test_fixed_method_names_one_method_for_every_config():
    chosen = pr.fixed_method(_frame(MIXED), "bilinear")

    assert chosen.to_dict() == dict.fromkeys(
        ["rain-a", "rain-b", "temp", "land", "rain-shifted"], "bilinear"
    )


def test_complete_configs_drops_a_config_that_lacks_a_method_and_stays_aligned():
    complete = pr.complete_configs(_frame(MIXED, splits=("train", "validation")))

    assert _triples(complete) == [row[:1] + row[2:4] for row in MIXED[:12]]
    assert complete.inputs["semantics"].tolist() == [row[1] for row in MIXED[:12]]
    assert complete.keys.index.equals(complete.inputs.index)
    assert complete.keys.index.equals(complete.outcomes.index)
    assert complete.splits == ("train", "validation")


def test_score_matches_hand_numbers_and_counts_a_tied_winner_as_zero_regret():
    complete = pr.complete_configs(_frame(MIXED))

    # Regrets are 0.5, 0 (conservative ties bilinear on rain-b), 0 and 0.
    assert pr.score_choice(complete, pr.physics_rule(complete)) == {
        "n_configs": 4,
        "mean_regret": 0.125,
        "median_regret": 0.0,
        "max_regret": 0.5,
        "zero_regret_rate": 0.75,
        "mean_rmse": 1.0625,
        # The chosen defects are 0.0, null, 0.2 and -0.4, so the mean is over three rows.
        "mean_abs_conservation_defect": pytest.approx(0.2),
    }
    # Regrets are 0, 0, 0 and 1.0. The chosen defects are -0.1, 0.4, 0.2 and 0.1.
    assert pr.score_choice(complete, pr.fixed_method(complete, "bilinear")) == {
        "n_configs": 4,
        "mean_regret": 0.25,
        "median_regret": 0.0,
        "max_regret": 1.0,
        "zero_regret_rate": 0.75,
        "mean_rmse": 1.1875,
        "mean_abs_conservation_defect": pytest.approx(0.2),
    }


def test_score_uses_the_named_outcome():
    complete = pr.complete_configs(_frame(MIXED))

    score = pr.score_choice(complete, pr.physics_rule(complete), outcome="mae")

    assert score["mean_regret"] == 0.0625
    assert score["mean_mae"] == 0.53125
    assert "mean_rmse" not in score


def test_score_refuses_a_missing_config_and_a_method_with_no_row():
    frame = _frame(MIXED)
    complete = pr.complete_configs(frame)

    with pytest.raises(ValueError, match="temp"):
        pr.score_choice(complete, pr.physics_rule(complete).drop("temp"))
    with pytest.raises(ValueError, match="rain-shifted"):
        pr.score_choice(frame, pr.physics_rule(frame))


def test_baseline_is_the_rule_when_its_validation_mean_regret_is_lowest():
    choice = pr.select_baseline(_frame(MIXED))

    assert choice.name == "physics_rule"
    assert next(iter(choice.scores)) == "physics_rule"
    assert set(choice.scores) == CANDIDATES
    # rain-shifted lacks a conservative row, so no candidate is scored on it.
    assert {score["n_configs"] for score in choice.scores.values()} == {4}
    assert {name: score["mean_regret"] for name, score in choice.scores.items()} == {
        "physics_rule": 0.125,
        "fixed_nearest": 1.125,
        "fixed_bilinear": 0.25,
        "fixed_conservative": 0.75,
    }


def test_baseline_is_a_fixed_method_when_it_beats_the_rule():
    choice = pr.select_baseline(_frame(BILINEAR_WINS))

    assert choice.name == "fixed_bilinear"
    assert choice.scores["physics_rule"]["mean_regret"] == 0.75
    assert choice.scores["fixed_bilinear"]["mean_regret"] == 0.0
    assert choice.scores["fixed_nearest"]["mean_regret"] == 2.0


def test_baseline_tie_goes_to_the_physics_rule():
    choice = pr.select_baseline(_frame(RULE_TIES_BILINEAR))

    assert choice.scores["physics_rule"]["mean_regret"] == 0.5
    assert choice.scores["fixed_bilinear"]["mean_regret"] == 0.5
    assert choice.name == "physics_rule"


@pytest.mark.parametrize("split", ["train", "calibration"])
def test_baseline_selection_refuses_a_row_outside_validation(split):
    stray = [(f"stray-{config}", *rest) for config, *rest in BILINEAR_WINS[:3]]
    loaded = ("validation", split)
    frame = pr.pool_frames(
        [_frame(BILINEAR_WINS, splits=loaded), _frame(stray, split=split, splits=loaded)]
    )

    with pytest.raises(ValueError, match=split):
        pr.select_baseline(frame)


def test_baseline_selection_refuses_an_empty_frame():
    with pytest.raises(ValueError):
        pr.select_baseline(_frame([]))


def test_baseline_selection_refuses_a_frame_with_no_complete_config():
    rows = [row for row in MIXED if row[0] == "rain-shifted"]
    rows.append(("rain-c", "extensive", "conservative", 1.0, 0.0))

    with pytest.raises(ValueError, match="every method"):
        pr.select_baseline(_frame(rows))


def test_pooling_keeps_every_row_under_one_fresh_index():
    first = _frame(BILINEAR_WINS, splits=("train", "validation"))
    second_rows = [(f"other-{config}", *rest) for config, *rest in MIXED]
    second = _frame(second_rows, split="train", splits=("train", "validation"))

    pooled = pr.pool_frames([first, second])

    assert _triples(pooled) == _triples(first) + _triples(second)
    assert pooled.keys["split"].tolist() == ["validation"] * 6 + ["train"] * 14
    assert pooled.keys.index.tolist() == list(range(20))
    assert pooled.keys.index.equals(pooled.inputs.index)
    assert pooled.keys.index.equals(pooled.outcomes.index)
    assert pooled.splits == ("train", "validation")
    assert len(pooled.rows("train").keys) == 14


def test_pooling_refuses_a_config_id_in_two_frames():
    with pytest.raises(ValueError, match="rain-a"):
        pr.pool_frames([_frame(BILINEAR_WINS), _frame(MIXED)])


def test_pooling_refuses_frames_loaded_with_different_splits():
    other = [(f"other-{config}", *rest) for config, *rest in BILINEAR_WINS]

    with pytest.raises(ValueError, match="splits"):
        pr.pool_frames([_frame(BILINEAR_WINS), _frame(other, splits=("train", "validation"))])


def test_entry_point_names_a_baseline_on_the_course_sample(capsys):
    keys = load_ladder_frame(COURSE_MRMS, require_pairs=False).keys
    rows_per_config = keys[keys["split"] == "validation"].groupby("config_id").size()
    complete = int((rows_per_config == 3).sum())
    assert 0 < complete < len(rows_per_config)

    assert pr.main([str(COURSE_MRMS), "--labels-only"]) == 0
    lines = capsys.readouterr().out.splitlines()

    prefix = "baseline chosen on validation: "
    assert lines[-1] == prefix + "fixed_bilinear"
    scored = {
        split: [line.split() for line in lines if line.split()[:1] == [split]]
        for split in ("train", "validation")
    }
    for rows in scored.values():
        assert {tokens[1] for tokens in rows} == CANDIDATES
    assert {int(tokens[2]) for tokens in scored["validation"]} == {complete}
    assert any("order" in line for line in lines[:-1])


def test_entry_point_chooses_on_validation_when_train_disagrees(monkeypatch, capsys):
    train = [(f"train-{config}", *rest) for config, *rest in RULE_WINS]
    loaded = ("train", "validation")
    pooled = pr.pool_frames(
        [_frame(train, split="train", splits=loaded), _frame(BILINEAR_WINS, splits=loaded)]
    )
    monkeypatch.setattr(pr, "load_ladder_frame", lambda export, **kwargs: pooled)

    assert pr.main(["one-export"]) == 0
    lines = capsys.readouterr().out.splitlines()

    assert lines[-1] == "baseline chosen on validation: fixed_bilinear"
    assert "same order on train and validation: no" in lines


def test_rule_refuses_an_unknown_semantics_on_any_row_of_a_config():
    rows = [*BILINEAR_WINS[:2], ("rain-a", "vector", "conservative", 2.0, 0.0)]

    with pytest.raises(ValueError, match="vector"):
        pr.physics_rule(_frame(rows))


def test_rule_refuses_a_config_whose_rows_disagree_on_semantics():
    rows = [*BILINEAR_WINS[:2], ("rain-a", "intensive", "conservative", 2.0, 0.0)]

    with pytest.raises(ValueError, match="rain-a"):
        pr.physics_rule(_frame(rows))


def test_score_refuses_an_outcome_that_is_not_a_number():
    rows = [*BILINEAR_WINS[:2], ("rain-a", "extensive", "conservative", float("nan"), 0.0)]
    frame = _frame(rows)

    with pytest.raises(ValueError, match="rmse"):
        pr.score_choice(frame, pr.fixed_method(frame, "bilinear"))


def test_score_refuses_two_rows_for_the_chosen_method_of_a_config():
    frame = _frame([*BILINEAR_WINS, BILINEAR_WINS[1]])

    with pytest.raises(ValueError, match="rain-a"):
        pr.score_choice(frame, pr.fixed_method(frame, "bilinear"))


def test_constrained_h1_regret_does_not_reward_non_conservative_smoothing_on_flux_extensive():
    rows = [
        ("flux-a", "flux_extensive", "nearest", 3.0, 0.20),
        ("flux-a", "flux_extensive", "bilinear", 1.0, -0.15),
        ("flux-a", "flux_extensive", "conservative", 1.5, 0.0),
        ("flux-b", "flux_extensive", "nearest", 4.0, 0.25),
        ("flux-b", "flux_extensive", "bilinear", 1.25, 0.12),
        ("flux-b", "flux_extensive", "conservative", 2.0, 0.0),
    ]
    frame = _frame(rows)

    cons_score = pr.score_constrained_choice(frame, pr.fixed_method(frame, "conservative"))
    bilin_score = pr.score_constrained_choice(frame, pr.fixed_method(frame, "bilinear"))

    assert cons_score["mean_regret"] == 0.0
    assert cons_score["zero_regret_rate"] == 1.0
    assert cons_score["feasible_choice_rate"] == 1.0
    assert cons_score["infeasible_choice_rate"] == 0.0

    # Non-conservative bilinear smoothing has lower raw RMSE but is physically inadmissible.
    assert bilin_score["mean_regret"] > 0.0
    assert bilin_score["zero_regret_rate"] == 0.0
    assert bilin_score["feasible_choice_rate"] == 0.0
    assert bilin_score["infeasible_choice_rate"] == 1.0

    choice = pr.select_constrained_baseline(frame)
    assert choice.name == "physics_rule"
    assert choice.scores["physics_rule"]["mean_regret"] == 0.0
    assert choice.scores["fixed_bilinear"]["mean_regret"] > 0.0


def test_constrained_h1_regret_refuses_unrotated_vectors_categorical_and_bounds():
    keys = pd.DataFrame(
        {
            "config_id": [
                "wind-1",
                "wind-1",
                "wind-1",
                "lc-1",
                "lc-1",
                "ice-1",
                "ice-1",
            ],
            "family": ["f-wind"] * 3 + ["f-lc"] * 2 + ["f-ice"] * 2,
            "split": ["validation"] * 7,
        }
    )
    inputs = pd.DataFrame(
        {
            "semantics": [
                "vector",
                "vector",
                "vector",
                "categorical",
                "categorical",
                "bounded_fraction",
                "bounded_fraction",
            ],
            "method": [
                "bilinear",
                "unrotated_bilinear",
                "rotated_bilinear",
                "bilinear",
                "nearest",
                "bicubic",
                "conservative",
            ],
            "vector_frame": [
                "grid_relative",
                "grid_relative",
                "grid_relative",
                "earth_relative",
                "earth_relative",
                "earth_relative",
                "earth_relative",
            ],
        }
    )
    outcomes = pd.DataFrame(
        {
            "rmse": [0.5, 0.4, 1.0, 0.2, 0.6, 0.1, 0.3],
            "conservation_defect_rel": [0.0] * 7,
            "bound_overshoot": [0.0, 0.0, 0.0, 0.0, 0.0, 0.08, 0.0],
        }
    )
    frame = LadderFrame(keys, inputs, outcomes, ("validation",))

    mask = pr.admissible_row_mask(frame, include_outcome_budgets=True)
    assert mask.tolist() == [False, False, True, False, True, False, True]

    admissible_route = pr.wave1_physics_rule(frame)
    assert admissible_route.to_dict() == {
        "wind-1": "rotated_bilinear",
        "lc-1": "nearest",
        "ice-1": "conservative",
    }
    good = pr.score_constrained_choice(frame, admissible_route)
    assert good["mean_regret"] == 0.0
    assert good["infeasible_choice_rate"] == 0.0

    bad_route = pd.Series(
        {"wind-1": "bilinear", "lc-1": "bilinear", "ice-1": "bicubic"}, name="method"
    )
    bad = pr.score_constrained_choice(frame, bad_route, infeasible_penalty=2.5)
    assert bad["mean_regret"] == pytest.approx(2.5)
    assert bad["infeasible_choice_rate"] == 1.0


def test_constrained_h1_regret_enforces_numeric_conservation_defect_budget():
    rows = [
        ("flux-a", "flux_extensive", "bilinear", 1.0, 0.12),
        ("flux-a", "flux_extensive", "conservative", 1.5, 0.01),
    ]
    frame = _frame(rows)
    budget = pr.PhysicalConstraints(
        require_conservative_for_extensive=False, max_abs_conservation_defect=0.05
    )

    cons = pr.score_constrained_choice(
        frame, pr.fixed_method(frame, "conservative"), constraints=budget
    )
    bilin = pr.score_constrained_choice(
        frame, pr.fixed_method(frame, "bilinear"), constraints=budget, infeasible_penalty=3.0
    )

    assert cons["mean_regret"] == 0.0
    assert cons["feasible_choice_rate"] == 1.0
    assert bilin["mean_regret"] == pytest.approx(3.0)
    assert bilin["infeasible_choice_rate"] == 1.0


def test_wave1_physics_rule_covers_all_six_quantity_classes():
    rows = [
        ("c-smooth", "smooth_intensive", "bilinear", 0.5, 0.0),
        ("c-flux", "flux_extensive", "conservative", 0.5, 0.0),
        ("c-total", "cell_total", "conservative", 0.5, 0.0),
        ("c-bound", "bounded_fraction", "conservative", 0.5, 0.0),
        ("c-cat", "categorical", "nearest", 0.5, 0.0),
        ("c-vec", "vector", "bilinear", 0.5, 0.0),
    ]
    frame = _frame(rows)

    assert pr.wave1_physics_rule(frame).to_dict() == {
        "c-smooth": "bilinear",
        "c-flux": "conservative",
        "c-total": "conservative",
        "c-bound": "conservative",
        "c-cat": "nearest",
        "c-vec": "bilinear",
    }
