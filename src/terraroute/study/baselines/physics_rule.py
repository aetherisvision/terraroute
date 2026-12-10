"""Rung 1 of the model ladder, the physics rule and the ladder's baseline (Phase 3).

The physics rule names one method per config from the semantics of the
quantity alone (``PHYSICS_RULE``). It is fitted to nothing. Rungs 2 and 3
score their own routing with :func:`score_choice` and have to beat the
baseline that :func:`select_baseline` names on validation rows, which is the
physics rule unless one fixed method has a lower mean regret there.

A routing is a ``pd.Series`` of method names indexed by ``config_id``. Regret
is the chosen method's outcome minus the lowest outcome among the config's
rows, so every tied winner has zero regret.

The baseline is chosen on complete configs, the ones with a row for every
method in the frame. On shifted geometry the conservative row agrees with the
reference by construction and the loader drops it, so those configs have two
rows and a regret there would compare candidates against an incomplete set.
:func:`score_choice` scores every config of the frame it is given, so a rung
that compares itself with the baseline passes ``complete_configs(frame)``.

The default outcome, rmse, does not score conservation. The mean absolute
``conservation_defect_rel`` of the chosen rows is reported beside it.

Run it on the exports of one estate::

    python -m terraroute.study.baselines.physics_rule EXPORT [EXPORT ...]

Rubric element: Model Training.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple

import pandas as pd

from terraroute.study.features.frame import LadderFrame, load_ladder_frame

PHYSICS_RULE = MappingProxyType(
    {"extensive": "conservative", "intensive": "bilinear", "categorical": "nearest"}
)
RULE_NAME = "physics_rule"
_DEFECT = "conservation_defect_rel"


class BaselineChoice(NamedTuple):
    """The candidate the ladder has to beat and every candidate's score, the rule first."""

    name: str
    scores: dict[str, dict[str, float]]


def physics_rule(frame: LadderFrame) -> pd.Series:
    """The method ``PHYSICS_RULE`` names for each config, read from its semantics only."""
    semantics = frame.inputs["semantics"]
    unknown = semantics[~semantics.isin(list(PHYSICS_RULE))].unique().tolist()
    if unknown:
        raise ValueError(f"the physics rule has no method for semantics {unknown}")
    by_config = semantics.groupby(frame.keys["config_id"])
    mixed = sorted(by_config.nunique().loc[lambda count: count > 1].index)
    if mixed:
        raise ValueError(f"{len(mixed)} config(s) have rows of two semantics: {mixed[:3]}")
    return by_config.first().map(PHYSICS_RULE).rename("method")


def fixed_method(frame: LadderFrame, method: str) -> pd.Series:
    """The routing that sends every config of the frame to ``method``."""
    configs = pd.Index(frame.keys["config_id"].unique(), name="config_id")
    return pd.Series(method, index=configs, name="method")


def complete_configs(frame: LadderFrame) -> LadderFrame:
    """The rows of the configs that have a row for every method in the frame."""
    methods = frame.inputs["method"]
    keep = methods.groupby(frame.keys["config_id"]).transform("nunique") == methods.nunique()
    return LadderFrame(frame.keys[keep], frame.inputs[keep], frame.outcomes[keep], frame.splits)


def score_choice(
    frame: LadderFrame, chosen: pd.Series, *, outcome: str = "rmse"
) -> dict[str, float]:
    """Regret of a routing over every config of ``frame``, complete or not.

    The routing names, for every config, a method the config has one row for.
    """
    config = frame.keys["config_id"]
    if frame.outcomes[outcome].isna().any():
        raise ValueError(f"{outcome} is not a number on some rows, so regrets would not compare")
    missing = sorted(set(config) - set(chosen.index))
    if missing:
        raise ValueError(f"the routing names no method for {len(missing)} config(s): {missing[:3]}")
    picked = frame.inputs["method"] == config.map(chosen)
    has_row = picked.groupby(config).any()
    if not has_row.all():
        rowless = sorted(has_row.index[~has_row])
        raise ValueError(
            f"the routing names a method with no row for {len(rowless)} config(s): {rowless[:3]}"
        )
    twice = sorted(config[picked][config[picked].duplicated()].unique())
    if twice:
        raise ValueError(f"{len(twice)} config(s) have two rows for the method named: {twice[:3]}")
    chosen_rows = frame.outcomes[picked].set_axis(config[picked])
    regret = chosen_rows[outcome] - frame.outcomes[outcome].groupby(config).min()
    return {
        "n_configs": len(regret),
        "mean_regret": float(regret.mean()),
        "median_regret": float(regret.median()),
        "max_regret": float(regret.max()),
        # Counted on regret, so every tied winner counts.
        "zero_regret_rate": float((regret == 0.0).mean()),
        f"mean_{outcome}": float(chosen_rows[outcome].mean()),
        "mean_abs_conservation_defect": float(chosen_rows[_DEFECT].abs().mean()),
    }


def _score_candidates(frame: LadderFrame, outcome: str) -> dict[str, dict[str, float]]:
    """Every candidate's score on the complete configs of ``frame``, the rule first."""
    complete = complete_configs(frame)
    if complete.keys.empty:
        raise ValueError("no config has a row for every method in the frame")
    candidates = {RULE_NAME: physics_rule(complete)}
    for method in sorted(complete.inputs["method"].unique()):
        candidates[f"fixed_{method}"] = fixed_method(complete, method)
    return {
        name: score_choice(complete, chosen, outcome=outcome) for name, chosen in candidates.items()
    }


def select_baseline(validation: LadderFrame, *, outcome: str = "rmse") -> BaselineChoice:
    """The candidate with the lowest mean regret on a frame of validation rows only.

    Any other row is refused here, so no caller can choose on rows a rung is fitted on.
    """
    if validation.keys.empty:
        raise ValueError("the validation frame is empty")
    other = sorted(set(validation.keys["split"]) - {"validation"})
    if other:
        raise ValueError(f"the baseline is chosen on validation rows only, got rows of {other}")
    scores = _score_candidates(validation, outcome)
    # min keeps the first of equal candidates and the rule is first, so a tie goes to the rule.
    return BaselineChoice(min(scores, key=lambda name: scores[name]["mean_regret"]), scores)


def pool_frames(frames: Iterable[LadderFrame]) -> LadderFrame:
    """The frames of several exports as one, under a fresh shared index."""
    frames = list(frames)
    if len({frame.splits for frame in frames}) > 1:
        raise ValueError("the frames were loaded with different splits")
    seen: set[str] = set()
    for frame in frames:
        configs = set(frame.keys["config_id"])
        if seen & configs:
            raise ValueError(f"config id(s) in two frames: {sorted(seen & configs)[:3]}")
        seen |= configs
    keys, inputs, outcomes = (
        pd.concat([getattr(frame, table) for frame in frames], ignore_index=True)
        for table in ("keys", "inputs", "outcomes")
    )
    return LadderFrame(keys, inputs, outcomes, frames[0].splits)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Score the physics rule and each fixed method on the train and validation "
        "rows of one estate's exports, and name the baseline chosen on validation."
    )
    parser.add_argument("exports", nargs="+", type=Path, help="export directories of one estate")
    parser.add_argument(
        "--labels-only",
        action="store_true",
        help="open copies without pairs, such as the course sample",
    )
    args = parser.parse_args(argv)

    pooled = pool_frames(
        load_ladder_frame(export, require_pairs=not args.labels_only) for export in args.exports
    )
    choice = select_baseline(pooled.rows("validation"))
    # Train scores are a stability check. They do not enter the choice.
    by_split = {
        "train": _score_candidates(pooled.rows("train"), "rmse"),
        "validation": choice.scores,
    }

    columns = list(choice.scores[RULE_NAME])
    print(f"{'split':<12}{'candidate':<20}" + "".join(f"{column:>30}" for column in columns))
    for split, scores in by_split.items():
        for name, score in scores.items():
            values = "".join(f"{score[column]:>30.10g}" for column in columns)
            print(f"{split:<12}{name:<20}{values}")
    orders = {
        split: sorted(scores, key=lambda name: scores[name]["mean_regret"])
        for split, scores in by_split.items()
    }
    for split, order in orders.items():
        print(f"order by mean regret on {split}, lowest first: {', '.join(order)}")
    same = "yes" if orders["train"] == orders["validation"] else "no"
    print(f"same order on train and validation: {same}")
    print(f"baseline chosen on validation: {choice.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
