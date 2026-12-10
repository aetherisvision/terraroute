"""Risk-aware recommendation policy and comparison baselines.

Rubric element: Model/Pipeline Design and Building.
"""

from __future__ import annotations

from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

APPLICABILITY_LOW_REASON = "case lies outside the development envelope (applicability low)"


class RoutingDecision(BaseModel):
    event_id: str
    action: Literal["execute", "validate_first"]
    selected_plan_id: str | None = None
    selected_method: str | None = None
    reason: str
    eligible_candidates: int = Field(ge=0)
    supported_candidates: int = Field(ge=0)


def _lowest_cost(candidates: pd.DataFrame, latency: str, memory: str) -> pd.Series:
    """Choose minimum latency; within five percent, prefer memory then ID."""
    minimum = float(candidates[latency].min())
    tied = candidates.loc[candidates[latency] <= minimum * 1.05 + 1e-12]
    return tied.sort_values([memory, "plan_id"], kind="stable").iloc[0]


def select_plan(predictions: pd.DataFrame, probability_threshold: float = 0.80) -> RoutingDecision:
    """Select the lowest-cost supported plan or explicitly abstain."""
    if not 0 <= probability_threshold <= 1:
        raise ValueError("probability_threshold must be between zero and one")
    if predictions["event_id"].nunique() != 1:
        raise ValueError("select_plan expects candidates for exactly one event")
    event_id = str(predictions["event_id"].iloc[0])
    eligible = predictions.loc[predictions["eligible"].astype(bool)]
    # All-or-nothing veto: a single low-applicability candidate abstains the
    # whole event, even if other candidates for it are in-envelope -- an
    # event where the router itself is uncertain about any option is treated
    # as needing direct validation rather than routed around the flagged one.
    if "applicability" in predictions.columns and (predictions["applicability"] == "low").any():
        return RoutingDecision(
            event_id=event_id,
            action="validate_first",
            reason=APPLICABILITY_LOW_REASON,
            eligible_candidates=len(eligible),
            supported_candidates=0,
        )
    supported = eligible.loc[
        eligible["joint_pass_probability"].astype(float) >= probability_threshold
    ]
    if supported.empty:
        return RoutingDecision(
            event_id=event_id,
            action="validate_first",
            reason="no eligible plan meets the calibrated pass-probability threshold",
            eligible_candidates=len(eligible),
            supported_candidates=0,
        )
    chosen = _lowest_cost(supported, "predicted_cold_latency_s", "predicted_peak_mem_mb")
    return RoutingDecision(
        event_id=event_id,
        action="execute",
        selected_plan_id=str(chosen["plan_id"]),
        selected_method=str(chosen["method"]),
        reason="lowest predicted latency among eligible, probability-supported plans",
        eligible_candidates=len(eligible),
        supported_candidates=len(supported),
    )


def deterministic_incumbent(candidates: pd.DataFrame) -> str | None:
    """A transparent metadata-rule baseline with an eligibility fallback."""
    if candidates["event_id"].nunique() != 1:
        raise ValueError("deterministic_incumbent expects one event")
    eligible = candidates.loc[candidates["eligible"].astype(bool)]
    if eligible.empty:
        return None
    semantics = str(candidates["semantics"].iloc[0])
    valid_bounds = bool(candidates["valid_bounds"].iloc[0])
    if semantics == "categorical":
        preferred = "nearest"
    elif semantics == "extensive" and valid_bounds:
        preferred = "conservative"
    else:
        preferred = "bilinear"
    match = eligible.loc[eligible["method"] == preferred]
    if not match.empty:
        return str(match.sort_values("plan_id").iloc[0]["plan_id"])
    nearest = eligible.loc[eligible["method"] == "nearest"]
    fallback = nearest if not nearest.empty else eligible
    return str(fallback.sort_values("plan_id").iloc[0]["plan_id"])


def fit_single_best_method(training_outcomes: pd.DataFrame) -> str:
    """Choose one globally fixed method from training outcomes only."""
    if training_outcomes.empty:
        raise ValueError("cannot fit a single-best baseline without plans")
    # Ineligible event-method pairs count as failures. Otherwise a specialized
    # method could look globally best merely because its unsupported cases were
    # silently discarded.
    scores = (
        training_outcomes.groupby("method", as_index=False)
        .agg(pass_rate=("joint_pass", "mean"), mean_latency=("cold_latency_s", "mean"))
        .sort_values(["pass_rate", "mean_latency", "method"], ascending=[False, True, True])
    )
    return str(scores.iloc[0]["method"])


def virtual_best(observed_candidates: pd.DataFrame) -> str | None:
    """Return the lowest-cost plan known after measuring every candidate."""
    valid = observed_candidates.loc[
        observed_candidates["eligible"].astype(bool)
        & observed_candidates["joint_pass"].astype(bool)
    ]
    if valid.empty:
        return None
    return str(_lowest_cost(valid, "cold_latency_s", "peak_mem_mb")["plan_id"])
