"""Frozen H1-H4 thresholds and screening budgets (owner-accepted 2026-09-02).

Source: ``business/capstone/notes/threshold-freeze-decisions-2026-09-02.md``
-- Marston accepted all seven items the same day this module was built.
This is the single, importable record of the numbers that decision
produced, so nothing downstream -- ``terraroute-test-open`` most of all --
has to re-derive or re-transcribe them from that note by hand.

``FROZEN`` is immutable (pydantic ``frozen=True``) with one deliberate
exception in spirit, not in mechanism: ``h4_probability_threshold`` starts
``None`` and only becomes non-``None`` once Marston edits *this file's own
default* after reviewing ``terraroute-select-threshold``'s printed table
(item 5) -- recorded at 0.50 as of 2026-09-02 (see
``h4_threshold_selection_record`` below); it does not "stay" ``None``
forever, only until that one hand-edit. No code path writes to this module
-- see that CLI's own docstring for why it deliberately never does, and
:meth:`FrozenThresholds.test_open_allowed` for the gate this leaves in
place.

Rubric element: Model/Pipeline Design and Building.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from terraroute.manufactured import ManufacturedBudgets
from terraroute.tierb_budgets import TIERB_REGISTERED_BUDGETS, TierBBudgets

_TEST_OPEN_NOTE = (
    "One recorded prior exposure (docs/ROADMAP.md M4): on 2026-08-28, aggregate "
    "regret metrics for the three fixed methods (not per-config rows, not any "
    "fitted rung's performance) were briefly computed against the test split "
    "during rung 1's build, caught immediately, and discarded before commit. "
    "Fable's 2026-08-29 ruling: rung 1 itself carries zero contamination (it has "
    "no fittable parameters and was already fully determined by domain physics "
    "before the touch), rungs 2-3 never touched test at all, and nothing should "
    "be rebuilt -- but the fixed-method baseline numbers on test are formally a "
    "second look for those three methods specifically, not a first one, and the "
    "eventual test-open report should say so rather than claim a clean "
    "single-open for every number in it."
)


class FrozenThresholds(BaseModel):
    """Every H1-H4 threshold and screening budget frozen 2026-09-02.

    Immutable: once constructed, no field can be reassigned in-process
    (pydantic ``ConfigDict(frozen=True)``) -- the one field that legitimately
    still needs a value recorded later, ``h4_probability_threshold``, is
    filled in by hand-editing this class's default and re-importing, not by
    any runtime mutation.
    """

    model_config = ConfigDict(frozen=True)

    h1_min_relative_mae_improvement: float = Field(
        default=0.10,
        description=(
            "Item 2, 2026-09-02: at least 10% lower relative MAE improvement "
            "of the scale-normalized accuracy error (accuracy_error is "
            "normalized by max(ptp, 0.05*|mean|, 1e-12) over the reference "
            "field's own finite masked cells -- manufactured.py / "
            "tierb_budgets.add_tierb_accuracy_scale; corrected 2026-09-03, "
            "Fable review items 7/8 -- this bar was previously mislabeled as "
            "using the interquartile range) than the strongest registered "
            "baseline, with an event-block bootstrap interval that must "
            "exclude zero -- the proposal's original bar, kept unchanged "
            "rather than relaxed for Tier B's small sample."
        ),
    )
    h2_overall_coverage: tuple[float, float] = Field(
        default=(0.85, 0.95),
        description=(
            "Item 3, 2026-09-02: the proposal's predeclared overall conformal-"
            "interval coverage band, unchanged. Applies to the calibrated "
            "unit -- one event (Tier A) or one config (Tier B), every rows-of-"
            "that-unit-covered -- not to a per-row average; see "
            "evaluation.event_interval_coverage (corrected 2026-09-03, Fable "
            "review item 1: earlier reports scored this band against a "
            "per-row figure instead)."
        ),
    )
    h2_group_coverage: tuple[float, float] = Field(
        default=(0.80, 0.975),
        description=(
            "Item 3, 2026-09-02: the proposal's by-group coverage band -- "
            "estimable at Tier A's four field-family groups and Tier B's two "
            "product groups, not at anything finer. Same event/config unit as "
            "h2_overall_coverage, not a per-row average -- see that field's "
            "own description."
        ),
    )
    h2_tier_a_groups: str = Field(
        default="source_family",
        description=("Item 3, 2026-09-02: Tier A's H2 grouping column is the four field families."),
    )
    h2_tier_b_groups: str = Field(
        default="product",
        description=(
            "Item 3, 2026-09-02: Tier B's H2 grouping is the two products, "
            "reconstruction geometry only -- shifted geometry carries no "
            "decision content and is excluded from every rung evaluation "
            "(docs/VERIFICATION_MAP.md §10.2)."
        ),
    )
    h2_ece_max: float = Field(
        default=0.05,
        description=(
            "Item 3, 2026-09-02: the expected-calibration-error bound applies "
            "to Tier A's joint-pass probability only -- Tier B has no "
            "pass-probability model, and building one for 42 development "
            "configs was rejected as not worthwhile."
        ),
    )
    applicability_coverage: float = Field(
        default=0.95,
        description=(
            "Item 4, 2026-09-02: applicability envelope coverage, frozen as "
            "already implemented in terraroute/applicability.py."
        ),
    )
    applicability_k: int = Field(
        default=5,
        description=(
            "Item 4, 2026-09-02: applicability envelope k-nearest-neighbors, "
            "frozen as already implemented in terraroute/applicability.py."
        ),
    )
    tier_a_applicability_fit_split: str = Field(
        default="calibration",
        description=(
            "Fable review items 7/8, 2026-09-03: Tier A's ApplicabilityModel "
            "is fit on the calibration split (model.py::TerraRouteModel.fit), "
            "disjoint from training -- documented here (and echoed in each "
            "test-open report) so a reader does not have to infer it from "
            "the fit code. Tier B fits on train configs instead -- see "
            "tier_b_applicability_fit_split; both are deliberate, kept as-is."
        ),
    )
    tier_b_applicability_fit_split: str = Field(
        default="train",
        description=(
            "Fable review items 7/8, 2026-09-03: Tier B's ApplicabilityModel "
            "is fit on train configs (test_open.py::_run_tier_b_product), not "
            "calibration -- unlike Tier A (tier_a_applicability_fit_split). "
            "The asymmetry is deliberate (Tier B's small per-product sample "
            "makes a further calibration-only split costlier) and is kept; "
            "this field only makes it explicit in every report and in "
            "frozen_summary() rather than requiring a reader to diff the two "
            "fit call sites."
        ),
    )
    h4_tested_on: str = Field(
        default="tier_a_only",
        description=(
            "Item 5, 2026-09-02: H4 is tested on Tier A only. Under the "
            "registered Tier B budgets, conservative wins essentially every "
            "Tier B reconstruction config, so the opportunity gate (two plans "
            "each winning at least 10%, material fixed-plan regret) fails by "
            "construction there -- and that failure is itself the Tier B "
            "finding, not a reason to relax the gate."
        ),
    )
    h4_min_common_coverage: float = Field(
        default=0.80,
        description=(
            "Item 5, 2026-09-02: the probability threshold is the value giving "
            "at least 80% automatic coverage on the validation split -- the "
            "prior 0.80 probability threshold gave only 56% coverage there and "
            "was replaced (see h4_probability_threshold)."
        ),
    )
    h4_probability_threshold: float | None = Field(
        default=0.50,
        description=(
            "Item 5, 2026-09-02: set from validation by "
            "terraroute-select-threshold and must be written here by hand "
            "before the test split may open -- terraroute-select-threshold "
            "deliberately never writes this file itself; Marston records the "
            "chosen value after reviewing its printed coverage/violation "
            "table."
        ),
    )
    h4_threshold_selection_record: str = Field(
        default=(
            "Recorded 2026-09-02 from terraroute-select-threshold on Tier A "
            "validation (1,125 train / 375 validation / 500 calibration, seed 0): "
            "no threshold reached the 80% automatic-coverage floor; maximum "
            "coverage 0.635 at 0.50 (automatic violation rate 0.139), 0.467 at "
            "0.80 (0.011). Frozen at 0.50 per the pre-fixed rule (max-coverage "
            "fallback, flagged). H4's coverage condition is therefore expected "
            "to fail on Tier A and will be reported as the full coverage-risk "
            "curve. Validation decision-value gate: proceed (rank-reversal "
            "0.488, oracle pass-rate gap 0.040)."
        ),
        description="Item 5, 2026-09-02: how h4_probability_threshold was set.",
    )
    tier_a_budgets: ManufacturedBudgets = Field(
        default_factory=ManufacturedBudgets,
        description=(
            "Item 6, 2026-09-02: Tier A keeps the manufactured defaults "
            "(accuracy 0.02, bias 0.05, conservation 0.01, spectrum 0.30, "
            "latency 0.10s) -- fixed before any Tier A model existed, and the "
            "leak fix did not touch them."
        ),
    )
    tier_b_budgets: dict[str, TierBBudgets] = Field(
        default_factory=lambda: dict(TIERB_REGISTERED_BUDGETS),
        description=(
            "Preregistered per-product Tier B budgets (2026-09-02, earlier the "
            "same day as this freeze): MRMS accuracy 0.05, IMERG accuracy "
            "0.10, conservation 0.01 for both."
        ),
    )
    test_open_note: str = Field(
        default=_TEST_OPEN_NOTE,
        description=(
            "Item 7, 2026-09-02: the ROADMAP.md M4 prior-exposure note, "
            "written into every test-open output directory so the disclosure "
            "travels with the results, not just the docs."
        ),
    )

    def test_open_allowed(self) -> bool:
        """``False`` until ``h4_probability_threshold`` has been recorded by hand.

        ``terraroute-test-open`` refuses to run at all while this is
        ``False`` -- see that CLI's own refusal checks.
        """
        return self.h4_probability_threshold is not None


FROZEN = FrozenThresholds()


def frozen_summary() -> dict:
    """Plain-data, JSON-serializable snapshot of :data:`FROZEN`."""
    return FROZEN.model_dump()


__all__ = ["FROZEN", "FrozenThresholds", "frozen_summary"]
