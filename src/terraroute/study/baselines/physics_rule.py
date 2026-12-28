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
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple

import numpy as np
import pandas as pd

from terraroute.data.contract import normalize_quantity_class
from terraroute.study.features.frame import LadderFrame, load_ladder_frame

PHYSICS_RULE = MappingProxyType(
    {"extensive": "conservative", "intensive": "bilinear", "categorical": "nearest"}
)
WAVE1_PHYSICS_RULE = MappingProxyType(
    {
        "flux_extensive": "conservative",
        "cell_total": "conservative",
        "smooth_intensive": "bilinear",
        "bounded_fraction": "conservative",
        "categorical": "nearest",
        "vector": "bilinear",
    }
)
CONSERVATIVE_METHODS = frozenset(
    {
        "conservative",
        "conservative_normed",
        "conservative2",
        "monotone_conservative",
        "curvilinear_conservative",
        "healpix_conservative",
        "rotated_conservative",
        "vector_conservative",
    }
)
DISCRETE_METHODS = frozenset(
    {
        "nearest",
        "nearest_s2d",
        "mode",
        "largest_area_fraction",
        "kdtree_nearest",
    }
)
MONOTONE_BOUNDED_METHODS = frozenset(
    {
        "nearest",
        "nearest_s2d",
        "bilinear",
        "conservative",
        "conservative_normed",
        "monotone_conservative",
        "bucket_average",
    }
)
_UNROTATED_VECTOR_PREFIXES = ("unrotated_", "scalar_")
_ROTATED_VECTOR_PREFIXES = ("rotated_", "vector_")

RULE_NAME = "physics_rule"
_DEFECT = "conservation_defect_rel"
_BOUND_OVERSHOOT_COLS = ("bound_overshoot", "max_bound_exceedance")


@dataclass(frozen=True)
class PhysicalConstraints:
    """Declared physical, conservation, bound, and vector-rotation admissibility rules.

    Used both as pre-execution routing priors (``include_outcome_budgets=False``)
    and for constraint-aware (budget-feasible) H1 regret evaluation
    (``include_outcome_budgets=True``).
    """

    require_conservative_for_extensive: bool = True
    max_abs_conservation_defect: float | None = None
    enforce_categorical_discrete: bool = True
    enforce_bounds: bool = True
    max_bound_overshoot: float = 0.0
    enforce_vector_rotation: bool = True

    def __post_init__(self) -> None:
        if self.max_abs_conservation_defect is not None and (
            not np.isfinite(self.max_abs_conservation_defect)
            or self.max_abs_conservation_defect < 0.0
        ):
            raise ValueError("max_abs_conservation_defect must be finite and non-negative")
        if not np.isfinite(self.max_bound_overshoot) or self.max_bound_overshoot < 0.0:
            raise ValueError("max_bound_overshoot must be finite and non-negative")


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


def _parse_method_params(raw: object) -> dict[str, object]:
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _is_vector_row_admissible(
    method: str,
    *,
    vector_frame: object,
    uv_relative_to_grid: object,
    vector_rotated: object,
    method_params: dict[str, object],
) -> bool:
    """Return True iff a vector candidate row respects Earth-relative rotation admissibility."""
    method_lower = method.lower()
    if method_lower.startswith(_UNROTATED_VECTOR_PREFIXES):
        return False

    rotated_flag = vector_rotated
    if rotated_flag is None or (isinstance(rotated_flag, float) and np.isnan(rotated_flag)):
        rotated_flag = method_params.get("vector_rotated", method_params.get("rotated"))
    if rotated_flag is False:
        return False

    frame_val = vector_frame
    if frame_val is None or (isinstance(frame_val, float) and np.isnan(frame_val)):
        frame_val = method_params.get("vector_frame")
    uv_rel = uv_relative_to_grid
    if uv_rel is None or (isinstance(uv_rel, float) and np.isnan(uv_rel)):
        uv_rel = method_params.get("uv_relative_to_grid")

    needs_rotation = (isinstance(frame_val, str) and frame_val.lower() == "grid_relative") or bool(
        uv_rel is True or uv_rel == 1
    )
    if needs_rotation:
        if rotated_flag is True or method_lower.startswith(_ROTATED_VECTOR_PREFIXES):
            return True
        return False
    return True


def admissible_row_mask(
    frame: LadderFrame,
    *,
    constraints: PhysicalConstraints | None = None,
    include_outcome_budgets: bool = False,
) -> pd.Series:
    """Return a boolean mask of physically admissible candidate rows in ``frame``.

    When ``include_outcome_budgets=False`` (the default), only pre-execution
    metadata in ``frame.inputs`` is inspected so routers and models never leak
    outcome measurements. When ``include_outcome_budgets=True``, declared
    numeric outcome budgets (e.g. ``max_abs_conservation_defect`` and
    ``max_bound_overshoot``) are enforced in addition to physical class rules.
    """
    active = constraints if constraints is not None else PhysicalConstraints()
    if "semantics" not in frame.inputs.columns or "method" not in frame.inputs.columns:
        raise ValueError("admissibility checks require 'semantics' and 'method' in frame.inputs")

    index = frame.inputs.index
    if len(index) == 0:
        return pd.Series(dtype=bool, index=index, name="admissible")

    qclasses = frame.inputs["semantics"].astype(str).map(normalize_quantity_class)
    methods = frame.inputs["method"].astype(str)
    admissible = np.ones(len(index), dtype=bool)

    has_vector_frame = "vector_frame" in frame.inputs.columns
    has_uv_rel = "uv_relative_to_grid" in frame.inputs.columns
    has_vector_rot = "vector_rotated" in frame.inputs.columns
    has_params = "method_params" in frame.inputs.columns

    for pos in range(len(index)):
        qclass = qclasses.iloc[pos]
        method = methods.iloc[pos]
        method_lower = method.lower()

        if qclass in ("flux_extensive", "cell_total"):
            if (
                active.require_conservative_for_extensive
                and method_lower not in CONSERVATIVE_METHODS
            ):
                admissible[pos] = False
                continue
        elif qclass == "categorical":
            if active.enforce_categorical_discrete and method_lower not in DISCRETE_METHODS:
                admissible[pos] = False
                continue
        elif qclass == "bounded_fraction":
            if active.enforce_bounds and method_lower not in MONOTONE_BOUNDED_METHODS:
                admissible[pos] = False
                continue
        elif qclass == "vector" and active.enforce_vector_rotation:
            params = (
                _parse_method_params(frame.inputs["method_params"].iloc[pos]) if has_params else {}
            )
            if not _is_vector_row_admissible(
                method,
                vector_frame=frame.inputs["vector_frame"].iloc[pos] if has_vector_frame else None,
                uv_relative_to_grid=(
                    frame.inputs["uv_relative_to_grid"].iloc[pos] if has_uv_rel else None
                ),
                vector_rotated=frame.inputs["vector_rotated"].iloc[pos] if has_vector_rot else None,
                method_params=params,
            ):
                admissible[pos] = False
                continue

        if include_outcome_budgets:
            if (
                qclass in ("flux_extensive", "cell_total")
                and active.max_abs_conservation_defect is not None
                and _DEFECT in frame.outcomes.columns
            ):
                defect = float(frame.outcomes[_DEFECT].iloc[pos])
                if not np.isfinite(defect) or abs(defect) > active.max_abs_conservation_defect:
                    admissible[pos] = False
                    continue
            if qclass == "bounded_fraction" and active.enforce_bounds:
                for col in _BOUND_OVERSHOOT_COLS:
                    if col in frame.outcomes.columns:
                        overshoot = float(frame.outcomes[col].iloc[pos])
                        if not np.isfinite(overshoot) or overshoot > active.max_bound_overshoot:
                            admissible[pos] = False
                            break

    return pd.Series(admissible, index=index, name="admissible")


def wave1_physics_rule(
    frame: LadderFrame, *, constraints: PhysicalConstraints | None = None
) -> pd.Series:
    """Six-class Wave-1 physics rule honoring conservation, discrete, bound, and rotation priors.

    Accepts both Schema 0.8 quantity classes and legacy 0.2-0.7 semantics.
    When a config has an admissible canonical method from ``WAVE1_PHYSICS_RULE``
    it selects that method; for ``vector`` configs with ``grid_relative`` winds
    it selects an admissible rotated method (preferring ``rotated_bilinear`` or
    ``vector_bilinear`` if present).
    """
    if "semantics" not in frame.inputs.columns:
        raise ValueError("wave1_physics_rule requires 'semantics' in frame.inputs")
    qclasses = frame.inputs["semantics"].astype(str).map(normalize_quantity_class)
    by_config = qclasses.groupby(frame.keys["config_id"])
    mixed = sorted(by_config.nunique().loc[lambda count: count > 1].index)
    if mixed:
        raise ValueError(f"{len(mixed)} config(s) have rows of two semantics: {mixed[:3]}")

    admissible = admissible_row_mask(frame, constraints=constraints, include_outcome_budgets=False)
    chosen: dict[str, str] = {}
    for config_id, group_idx in frame.keys.groupby("config_id").groups.items():
        qclass = qclasses.loc[group_idx[0]]
        preferred = WAVE1_PHYSICS_RULE[qclass]
        adm_methods = (
            frame.inputs.loc[group_idx, "method"].loc[admissible.loc[group_idx]].astype(str)
        )
        if preferred in set(adm_methods):
            chosen[config_id] = preferred
        elif not adm_methods.empty:
            rotated_names = {f"rotated_{preferred}", f"vector_{preferred}"}
            rotated_pref = [m for m in adm_methods if m.lower() in rotated_names]
            chosen[config_id] = rotated_pref[0] if rotated_pref else str(adm_methods.iloc[0])
        else:
            chosen[config_id] = preferred
    return pd.Series(chosen, name="method").rename_axis("config_id")


def score_constrained_choice(
    frame: LadderFrame,
    chosen: pd.Series,
    *,
    outcome: str = "rmse",
    constraints: PhysicalConstraints | None = None,
    infeasible_penalty: float | None = None,
) -> dict[str, float]:
    """Constraint-aware (budget-feasible) H1 regret over every config of ``frame``.

    For each config, the oracle is the lowest ``outcome`` among physically and
    budget-admissible rows (never rewarding non-conservative smoothing on
    ``flux_extensive``/``cell_total`` fields, numeric averaging on ``categorical``
    fields, non-monotone overshoot on ``bounded_fraction`` fields, or unrotated
    scalar averaging on ``vector`` fields).

    An admissible choice scores ``chosen_outcome - feasible_oracle >= 0``. An
    inadmissible choice never receives negative or zero regret: it receives
    ``infeasible_penalty`` when provided, or ``max(worst - feasible_oracle,
    feasible_oracle, 1.0)`` by default, and increments ``infeasible_choice_rate``.
    """
    if infeasible_penalty is not None and (
        not np.isfinite(infeasible_penalty) or infeasible_penalty <= 0.0
    ):
        raise ValueError("infeasible_penalty must be finite and strictly positive")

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

    feasible_mask = admissible_row_mask(
        frame, constraints=constraints, include_outcome_budgets=True
    )
    feasible_by_config = feasible_mask.groupby(config).any()
    if not feasible_by_config.any():
        raise ValueError("no config has any physically and budget-admissible candidate row")

    feasible_configs = feasible_by_config.index[feasible_by_config]
    feasible_outcomes = frame.outcomes.loc[feasible_mask, outcome]
    feasible_oracle = feasible_outcomes.groupby(config.loc[feasible_mask]).min()
    worst_outcome = frame.outcomes[outcome].groupby(config).max()

    chosen_outcomes = frame.outcomes.loc[picked].set_axis(config[picked])
    chosen_feasible = feasible_mask.loc[picked].set_axis(config[picked])

    regrets = {}
    for cfg in feasible_configs:
        oracle = float(feasible_oracle.loc[cfg])
        is_feas = bool(chosen_feasible.loc[cfg])
        if is_feas:
            regrets[cfg] = float(chosen_outcomes.loc[cfg, outcome]) - oracle
        elif infeasible_penalty is not None:
            regrets[cfg] = float(infeasible_penalty)
        else:
            spread = float(worst_outcome.loc[cfg]) - oracle
            regrets[cfg] = max(spread, oracle, 1.0)

    regret = pd.Series(regrets, dtype=float)
    eval_chosen = chosen_outcomes.loc[feasible_configs]
    eval_feasible = chosen_feasible.loc[feasible_configs]
    defect_mean = (
        float(eval_chosen[_DEFECT].abs().mean()) if _DEFECT in eval_chosen.columns else float("nan")
    )
    return {
        "n_configs": int(len(regret)),
        "mean_regret": float(regret.mean()),
        "median_regret": float(regret.median()),
        "max_regret": float(regret.max()),
        "zero_regret_rate": float(((regret == 0.0) & eval_feasible).mean()),
        "feasible_choice_rate": float(eval_feasible.mean()),
        "infeasible_choice_rate": float((~eval_feasible).mean()),
        f"mean_{outcome}": float(eval_chosen[outcome].mean()),
        "mean_abs_conservation_defect": defect_mean,
    }


def select_constrained_baseline(
    validation: LadderFrame,
    *,
    outcome: str = "rmse",
    constraints: PhysicalConstraints | None = None,
    infeasible_penalty: float | None = None,
) -> BaselineChoice:
    """Choose the validation baseline by constraint-aware (budget-feasible) mean regret.

    Refuses any row outside ``validation`` and ties go to ``physics_rule``.
    """
    if validation.keys.empty:
        raise ValueError("the validation frame is empty")
    other = sorted(set(validation.keys["split"]) - {"validation"})
    if other:
        raise ValueError(f"the baseline is chosen on validation rows only, got rows of {other}")
    complete = complete_configs(validation)
    if complete.keys.empty:
        raise ValueError("no config has a row for every method in the frame")
    candidates = {RULE_NAME: wave1_physics_rule(complete, constraints=constraints)}
    for method in sorted(complete.inputs["method"].astype(str).unique()):
        candidates[f"fixed_{method}"] = fixed_method(complete, method)
    scores = {
        name: score_constrained_choice(
            complete,
            chosen,
            outcome=outcome,
            constraints=constraints,
            infeasible_penalty=infeasible_penalty,
        )
        for name, chosen in candidates.items()
    }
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
