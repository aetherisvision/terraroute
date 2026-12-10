"""Scientific-budget semantics for measured transformation-plan outcomes.

Rubric element: Model/Pipeline Design and Building.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

OUTCOME_TO_BUDGET = {
    "accuracy_error": "accuracy_budget",
    "abs_bias": "bias_budget",
    "conservation_defect_rel": "conservation_budget",
    "spectrum_deviation": "spectrum_budget",
    "cold_latency_s": "latency_budget",
}


def validate_plan_outcomes(frame: pd.DataFrame) -> None:
    """Reject malformed measured-plan tables before labels are derived."""
    required = {"event_id", "plan_id", "eligible", *OUTCOME_TO_BUDGET}
    required.update(OUTCOME_TO_BUDGET.values())
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"measured-plan table is missing columns: {missing}")
    if frame.duplicated(["event_id", "plan_id"]).any():
        raise ValueError("(event_id, plan_id) must be unique")

    numeric = [*OUTCOME_TO_BUDGET, *OUTCOME_TO_BUDGET.values()]
    for column in numeric:
        values = pd.to_numeric(frame[column], errors="coerce")
        if column == "conservation_budget":
            # NaN is allowed here specifically: it means conservation is not
            # applicable for that event (see add_joint_pass), not bad data.
            invalid = values.dropna() < 0
        else:
            invalid = values.isna() | (values < 0)
        if bool(invalid.any()):
            raise ValueError(f"{column} must contain non-negative values")


def add_joint_pass(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the direct all-applicable-budgets label.

    A missing conservation budget means conservation is not applicable for
    that event. Ineligible plans are never labeled as successful.
    """
    validate_plan_outcomes(frame)
    result = frame.copy()
    passed = np.ones(len(result), dtype=bool)
    for outcome, budget in OUTCOME_TO_BUDGET.items():
        applicable = result[budget].notna().to_numpy()
        within = result[outcome].to_numpy(dtype=float) <= result[budget].to_numpy(dtype=float)
        passed &= (~applicable) | within
    result["joint_pass"] = passed & result["eligible"].astype(bool).to_numpy()
    return result
