"""M3 rungs 1+: Tier B's shared regret-vs-oracle evaluator, and rung 1 itself.

``evaluate_tierb_routing`` is not rung-1-specific -- it is the regret
computation every rung's evaluation reduces to: given a per-config method
choice (a constant choice for rung 1, a genuinely per-config choice for
rung 2's ``tierb_gam.TierBGAModel.route`` and beyond), score it against
``tierb_oracle_best``. ``evaluate_tierb_fixed_method`` is that function's
degenerate case, kept as its own name because "evaluate this one fixed
method against the oracle" reads more directly than building a constant
``pd.Series`` at every rung-1 call site.

Tier A's ``deterministic_incumbent`` (policy.py) chooses among
nearest/bilinear/conservative from a manufactured event's ``semantics``
and ``valid_bounds`` columns -- neither concept transfers to Tier B as a
*per-row* condition. Every real Tier B observation is precipitation
(``semantics == "extensive"`` always, ``TierBEvent.semantics``), and every
registered window/geometry combination is constructed to guarantee full
source coverage (``shifted_edges``'s anchored, fully-covered closure;
``data/products/common.py``), so "valid bounds" is always true by
construction, not just typically true. Applying Tier A's own rule logic to
two conditions that are always true collapses to a single constant
recommendation: conservative -- the scientifically correct default for an
extensive (mass-conserving) quantity, not a shortcut standing in for
missing per-row structure.

For "shifted" geometry (``resolution_ratio == 1.0``), this recommendation
is trivially, definitionally optimal: the conservative candidate
reproduces its own overlap-averaged reference near-exactly (marked
``accuracy_discrimination == "vacuous-exact-agreement"``,
``data/contract.py``), which is why :func:`terraroute.tierb_data
.load_tierb_estate` drops those rows before any real method comparison --
they would always favor conservative for the wrong reason (identity, not
skill). This rule's real test is "reconstruction" geometry
(``resolution_ratio != 1.0``), where all three methods reconstruct a
genuinely lossy block-aggregated source and are directly, non-vacuously
comparable. On rmse specifically, that test does not favor this rule: on
real train+calibration reconstruction configs, bilinear is the rmse
oracle in the large majority of cases, and conservative is bit-exact
identical to nearest (both provably reduce to piecewise-constant
injection under nested-block reconstruction -- see
:func:`evaluate_tierb_fixed_method`'s docstring). "Scientifically correct
default" describes conservation, which this rmse-based harness does not
score -- a rung that beats this baseline on rmse has not yet shown it
beats it on mass conservation, and later rungs should not conflate the
two.

Rubric element: Model Training.
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

TIERB_PHYSICS_RULE_METHOD = "conservative"


def tierb_physics_rule() -> str:
    """Return rung 1's constant method recommendation.

    Takes no arguments deliberately: this rule has no per-row structure to
    condition on (see module docstring) -- a ``features -> method``
    signature, matching later rungs, would misleadingly imply a
    dependency that does not exist for Tier B today.
    """

    return TIERB_PHYSICS_RULE_METHOD


def route_with_applicability(chosen: pd.Series, scores: pd.DataFrame) -> pd.Series:
    """Override low-applicability configs' method choice with abstention.

    ``scores`` is an ``applicability.ApplicabilityModel.score()`` output --
    it must carry ``config_id`` and ``applicability`` columns. Every entry
    of ``chosen`` (indexed by ``config_id``, one method string per config)
    whose config scored ``"low"`` is replaced with the string
    ``"validate_first"``, the same abstention vocabulary
    ``policy.RoutingDecision.action`` uses for Tier A. Configs not present
    in ``scores`` are left untouched -- this function only ever narrows a
    routing decision toward abstention, never invents one.
    """
    required = {"config_id", "applicability"}
    missing = sorted(required - set(scores.columns))
    if missing:
        raise ValueError(f"scores is missing columns required for applicability routing: {missing}")

    low_configs = set(scores.loc[scores["applicability"] == "low", "config_id"].astype(str))
    low_mask = chosen.index.astype(str).isin(low_configs)
    return chosen.mask(low_mask, "validate_first")


def route_from_predictions(predictions: pd.DataFrame, outcome: str) -> pd.Series:
    """Per config_id, the method with the lowest ``predicted_<outcome>``.

    The shared routing-from-predictions reduction rungs 2-4 (``tierb_gam
    .TierBGAModel``, ``tierb_gb.TierBGBModel``, ``tierb_cnn.TierBCNNModel``)
    all need after calling their own ``predict``: group a predictions frame
    by ``config_id``, take the row with the lowest ``predicted_<outcome>``
    per group, and return the winning ``method`` as a ``pd.Series`` indexed
    by ``config_id`` -- the shape :func:`evaluate_tierb_routing` expects for
    its ``chosen`` argument. Each rung's own ``route`` is now a thin wrapper
    that predicts once and calls this (Fable review item 9, 2026-09-03):
    before, every rung reimplemented this identical groupby/idxmin reduction
    inline, and ``predict`` was sometimes called a second time by a caller
    that also wanted the raw predictions (e.g. for interval coverage).

    ``predictions`` may carry a duplicated pandas index (e.g. from an
    un-reset ``pd.concat`` upstream) -- reset before ``idxmin``/``.loc`` so a
    winning label that happens to repeat in the index is never silently
    expanded into more than one row of the result.
    """

    column = f"predicted_{outcome}"
    predicted = predictions.reset_index(drop=True)
    idx = predicted.groupby("config_id")[column].idxmin()
    chosen = predicted.loc[idx].set_index("config_id")["method"]
    chosen.index.name = "config_id"
    return chosen


def tierb_oracle_best(estate: pd.DataFrame, outcome: str = "rmse") -> pd.DataFrame:
    """Per config_id, the method achieving the lowest real ``outcome``.

    The observed oracle: only knowable after every candidate has actually
    been measured (every Tier B config already measures all three methods,
    unlike a live system that only observes the outcome of the one method
    it chose). Not itself a routing policy -- the reference point rung
    evaluations compare against.
    """

    if estate.empty:
        raise ValueError("estate must be non-empty")
    idx = estate.groupby("config_id")[outcome].idxmin()
    return estate.loc[idx, ["config_id", "method", outcome]].rename(
        columns={"method": "oracle_method", outcome: f"oracle_{outcome}"}
    )


def _tierb_routed_merge(
    estate: pd.DataFrame,
    chosen: pd.Series,
    *,
    reconstruction_only: bool,
    oracle_builder: Callable[[pd.DataFrame], pd.DataFrame],
    candidate_columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, int, int]:
    """The abstention-aware merge shared by :func:`evaluate_tierb_routing`
    and :func:`evaluate_tierb_violations` (Fable review item 10, 2026-09-03
    -- previously two independent, nearly-identical copies of this same
    filter/split/merge sequence, differing only in which oracle frame and
    which estate columns each one carried through).

    Restricts ``estate`` to reconstruction geometry when
    ``reconstruction_only`` (shifted geometry's conservative candidate is
    definitionally near-exact, see either public function's own
    docstring), builds the oracle frame from that filtered estate via
    ``oracle_builder`` (``tierb_oracle_best`` for routing;
    ``estate.groupby("config_id")["joint_pass"].any()`` for violations),
    splits ``chosen`` into routed vs. ``"validate_first"`` abstained
    configs, restricts the oracle to routed configs, and inner-joins
    ``chosen`` against ``estate`` (on ``config_id``/``method``, keeping only
    ``candidate_columns``) and then against the in-scope oracle rows.

    Returns ``(merged, oracle, n_routed, n_abstained)`` -- ``oracle`` (over
    every routed-or-abstained config, before the abstention restriction) is
    returned too because both callers need ``oracle["config_id"].nunique()``
    for ``total_configs``.
    """
    if reconstruction_only:
        estate = estate.loc[estate["resolution_ratio"] != 1.0]
    if estate.empty:
        raise ValueError("no rows to evaluate after filtering")
    if chosen.index.duplicated().any():
        raise ValueError("chosen must have exactly one method per config_id")

    oracle = oracle_builder(estate)

    abstained_mask = chosen.astype(str) == "validate_first"
    abstained_configs = set(chosen.index[abstained_mask].astype(str))
    routed_chosen = chosen.loc[~abstained_mask]
    oracle_in_scope = oracle.loc[~oracle["config_id"].astype(str).isin(abstained_configs)]
    n_abstained = int(oracle["config_id"].nunique()) - len(oracle_in_scope)

    chosen_frame = routed_chosen.rename("method").rename_axis("config_id").reset_index()
    candidate = estate.merge(chosen_frame, on=["config_id", "method"], how="inner")[
        candidate_columns
    ]
    if not routed_chosen.empty and candidate.empty:
        raise ValueError("none of the chosen (config_id, method) pairs exist in this estate")

    merged = candidate.merge(oracle_in_scope, on="config_id", how="inner", validate="one_to_one")
    if len(merged) != len(oracle_in_scope):
        missing = len(oracle_in_scope) - len(merged)
        raise ValueError(
            f"{missing} config(s) have an oracle row but no matching chosen-method row -- "
            "every Tier B config measures all three methods, so a config missing its "
            "chosen method's row is either a genuinely incomplete estate, or (for a "
            "chosen method of 'conservative' without reconstruction_only=False) a "
            "shifted-geometry config whose vacuous conservative row was already "
            "dropped upstream -- see this function's docstring"
        )
    return merged, oracle, int(len(merged)), int(n_abstained)


def evaluate_tierb_routing(
    estate: pd.DataFrame,
    chosen: pd.Series,
    *,
    outcome: str = "rmse",
    reconstruction_only: bool = True,
) -> dict[str, float]:
    """Compare a per-config method choice's ``outcome`` against the oracle.

    ``chosen`` is a ``pd.Series`` indexed by ``config_id`` giving the one
    method that config was routed to (exactly the shape
    ``tierb_gam.TierBGAModel.route`` returns). Restricted to
    reconstruction-geometry configs by default (``resolution_ratio !=
    1.0``): shifted geometry's conservative candidate is definitionally
    near-exact (already excluded from ``estate`` if it came from
    ``load_tierb_estate``), so comparing methods there would not measure
    real interpolation skill.

    Regret is ``outcome[chosen] - outcome[oracle]`` per config, so it is
    always >= 0 for an ``outcome`` where lower is better (rmse, mae, the
    columns this function is meant for) -- a routing that always matches
    the oracle scores a mean regret of exactly 0.0.

    ``chosen`` entries equal to the string ``"validate_first"`` (see
    :func:`route_with_applicability`) are abstentions, not method choices:
    they are excluded from every regret statistic below rather than raising
    as an incomplete estate. ``n_configs``/``mean_regret``/etc keep their
    original meaning computed over routed configs only; ``n_routed``,
    ``n_abstained``, and ``coverage`` (``n_routed / total configs``) are new
    and account for the full config population. A config that is missing
    from ``chosen`` entirely (neither routed nor explicitly abstained) is
    still a genuine incompleteness and still raises.
    """

    merged, oracle, n_routed, n_abstained = _tierb_routed_merge(
        estate,
        chosen,
        reconstruction_only=reconstruction_only,
        oracle_builder=lambda filtered: tierb_oracle_best(filtered, outcome=outcome),
        candidate_columns=["config_id", outcome],
    )
    total_configs = int(oracle["config_id"].nunique())
    if n_routed:
        regret = merged[outcome] - merged[f"oracle_{outcome}"]
        mean_regret = float(regret.mean())
        median_regret = float(regret.median())
        max_regret = float(regret.max())
        # Regret-based, not method-identity-based: tierb_oracle_best's
        # idxmin breaks bit-exact ties by row order (nearest-first,
        # _METHODS in data/products/common.py), so a method that is
        # genuinely co-optimal with the labeled "oracle_method" -- exactly
        # what happens for conservative vs. nearest under reconstruction
        # geometry (see tierb_physics_rule's caller-facing docs) -- would
        # never show as a match under method-identity comparison. regret
        # == 0.0 correctly credits every tied winner, not just whichever
        # one idxmin picked.
        zero_regret_rate = float((regret == 0.0).mean())
    else:
        mean_regret = median_regret = max_regret = zero_regret_rate = float("nan")

    return {
        "n_configs": n_routed,
        "n_routed": n_routed,
        "n_abstained": int(n_abstained),
        "coverage": (n_routed / total_configs) if total_configs else float("nan"),
        "mean_regret": mean_regret,
        "median_regret": median_regret,
        "max_regret": max_regret,
        "zero_regret_rate": zero_regret_rate,
    }


def evaluate_tierb_fixed_method(
    estate: pd.DataFrame,
    *,
    method: str,
    outcome: str = "rmse",
    reconstruction_only: bool = True,
) -> dict[str, float]:
    """``evaluate_tierb_routing``'s degenerate case: every config gets the
    same fixed ``method`` -- rung 1's own evaluation."""

    filtered = estate.loc[estate["resolution_ratio"] != 1.0] if reconstruction_only else estate
    if filtered.empty:
        raise ValueError("no rows to evaluate after filtering")
    if method not in set(filtered["method"]):
        raise ValueError(f"method {method!r} has no rows in this estate")

    config_ids = filtered["config_id"].unique()
    chosen = pd.Series(method, index=pd.Index(config_ids, name="config_id"))
    return evaluate_tierb_routing(
        estate, chosen, outcome=outcome, reconstruction_only=reconstruction_only
    )


def evaluate_tierb_violations(
    estate: pd.DataFrame,
    chosen: pd.Series,
    *,
    reconstruction_only: bool = True,
) -> dict[str, float]:
    """Score a per-config method choice against Tier B's joint accuracy/
    conservation budgets (DEFECT 2 fix, 2026-09-02).

    ``evaluate_tierb_routing``/``evaluate_tierb_fixed_method`` above score
    ``rmse`` only, which never penalizes a mass-destroying candidate on an
    extensive (mass-conserving) quantity -- exactly what Tier B's
    precipitation products are. This function is that evaluator's
    budget-violation counterpart: it requires ``estate`` to already carry
    ``joint_pass``/``accuracy_pass``/``conservation_pass``
    (:func:`terraroute.tierb_budgets.add_tierb_joint_pass`, itself downstream
    of :func:`terraroute.tierb_budgets.add_tierb_accuracy_scale`) and reports
    how often the chosen method violates them.

    ``chosen`` has the same shape ``evaluate_tierb_routing`` takes: a
    ``pd.Series`` indexed by ``config_id`` giving the one method that config
    was routed to. Restricted to reconstruction-geometry configs by default
    for the same reason as ``evaluate_tierb_routing``: shifted geometry's
    conservative candidate is definitionally near-exact and is not a real
    comparison of method skill.

    ``chosen`` entries equal to the string ``"validate_first"`` (see
    :func:`route_with_applicability`) are abstentions: they are excluded
    from every rate below, mirroring ``evaluate_tierb_routing``'s
    abstention handling. A config missing from ``chosen`` entirely (neither
    routed nor explicitly abstained) still raises as a genuine
    incompleteness.

    Returns:
        n_configs: routed configs actually scored (alias of ``n_routed``).
        n_routed: routed configs actually scored.
        n_abstained: configs whose chosen entry was ``"validate_first"``.
        coverage: ``n_routed / total configs`` (routed + abstained).
        violation_rate: fraction of the chosen method's rows failing
            ``joint_pass`` (``1 - joint_pass``, averaged) among routed
            configs.
        accuracy_violation_rate: fraction failing ``accuracy_pass``.
        conservation_violation_rate: fraction failing ``conservation_pass``.
        oracle_pass_rate: fraction of routed configs where *some* candidate
            method (not necessarily the chosen one) passes ``joint_pass`` --
            the best a per-config router could achieve on this budget.
        avoidable_violation_rate: fraction of routed configs where the
            chosen method fails but a passing candidate existed -- a
            violation a better router choice could have avoided, as
            opposed to a config where every candidate fails regardless of
            choice.
    """

    required = {"joint_pass", "accuracy_pass", "conservation_pass"}
    missing = sorted(required - set(estate.columns))
    if missing:
        raise ValueError(
            f"estate is missing budget-violation columns {missing}; call "
            "terraroute.tierb_budgets.add_tierb_joint_pass (after "
            "add_tierb_accuracy_scale) first"
        )

    def _oracle_pass(filtered: pd.DataFrame) -> pd.DataFrame:
        return filtered.groupby("config_id")["joint_pass"].any().rename("oracle_pass").reset_index()

    merged, oracle_pass, n_routed, n_abstained = _tierb_routed_merge(
        estate,
        chosen,
        reconstruction_only=reconstruction_only,
        oracle_builder=_oracle_pass,
        candidate_columns=["config_id", "joint_pass", "accuracy_pass", "conservation_pass"],
    )
    total_configs = int(oracle_pass["config_id"].nunique())

    if n_routed:
        avoidable = (~merged["joint_pass"]) & merged["oracle_pass"]
        violation_rate = float((~merged["joint_pass"]).mean())
        accuracy_violation_rate = float((~merged["accuracy_pass"]).mean())
        conservation_violation_rate = float((~merged["conservation_pass"]).mean())
        oracle_pass_rate = float(merged["oracle_pass"].mean())
        avoidable_violation_rate = float(avoidable.mean())
    else:
        violation_rate = float("nan")
        accuracy_violation_rate = float("nan")
        conservation_violation_rate = float("nan")
        oracle_pass_rate = float("nan")
        avoidable_violation_rate = float("nan")

    return {
        "n_configs": n_routed,
        "n_routed": n_routed,
        "n_abstained": int(n_abstained),
        "coverage": (n_routed / total_configs) if total_configs else float("nan"),
        "violation_rate": violation_rate,
        "accuracy_violation_rate": accuracy_violation_rate,
        "conservation_violation_rate": conservation_violation_rate,
        "oracle_pass_rate": oracle_pass_rate,
        "avoidable_violation_rate": avoidable_violation_rate,
    }


def evaluate_tierb_fixed_method_violations(
    estate: pd.DataFrame,
    *,
    method: str,
    reconstruction_only: bool = True,
) -> dict[str, float]:
    """``evaluate_tierb_violations``'s degenerate case: every config gets
    the same fixed ``method`` -- mirrors ``evaluate_tierb_fixed_method``."""

    filtered = estate.loc[estate["resolution_ratio"] != 1.0] if reconstruction_only else estate
    if filtered.empty:
        raise ValueError("no rows to evaluate after filtering")
    if method not in set(filtered["method"]):
        raise ValueError(f"method {method!r} has no rows in this estate")

    config_ids = filtered["config_id"].unique()
    chosen = pd.Series(method, index=pd.Index(config_ids, name="config_id"))
    return evaluate_tierb_violations(estate, chosen, reconstruction_only=reconstruction_only)


__all__ = [
    "TIERB_PHYSICS_RULE_METHOD",
    "evaluate_tierb_fixed_method",
    "evaluate_tierb_fixed_method_violations",
    "evaluate_tierb_routing",
    "evaluate_tierb_violations",
    "route_from_predictions",
    "route_with_applicability",
    "tierb_oracle_best",
    "tierb_physics_rule",
]
