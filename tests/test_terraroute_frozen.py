"""Tests for the frozen H1-H4 thresholds (terraroute/frozen.py)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from terraroute.frozen import FROZEN, FrozenThresholds, frozen_summary
from terraroute.manufactured import ManufacturedBudgets
from terraroute.tierb_budgets import TIERB_REGISTERED_BUDGETS


def test_frozen_defaults_match_the_owner_accepted_values():
    assert FROZEN.h1_min_relative_mae_improvement == pytest.approx(0.10)
    assert FROZEN.h2_overall_coverage == (0.85, 0.95)
    assert FROZEN.h2_group_coverage == (0.80, 0.975)
    assert FROZEN.h2_tier_a_groups == "source_family"
    assert FROZEN.h2_tier_b_groups == "product"
    assert FROZEN.h2_ece_max == pytest.approx(0.05)
    assert FROZEN.applicability_coverage == pytest.approx(0.95)
    assert FROZEN.applicability_k == 5
    assert FROZEN.h4_tested_on == "tier_a_only"
    assert FROZEN.h4_min_common_coverage == pytest.approx(0.80)
    # Recorded 2026-09-02 from terraroute-select-threshold: max-coverage
    # fallback (0.635 coverage at 0.50, below the 0.80 floor), flagged.
    assert FROZEN.h4_probability_threshold == pytest.approx(0.50)
    assert (
        "below" in FROZEN.h4_threshold_selection_record.lower()
        or "flagged" in FROZEN.h4_threshold_selection_record
    )
    assert FROZEN.tier_a_budgets == ManufacturedBudgets()
    assert FROZEN.tier_b_budgets == TIERB_REGISTERED_BUDGETS
    assert "2026-08-28" in FROZEN.test_open_note
    assert "rung 1" in FROZEN.test_open_note
    # Fable review items 7/8, 2026-09-03: the applicability-fit-split
    # asymmetry between tiers is now recorded explicitly.
    assert FROZEN.tier_a_applicability_fit_split == "calibration"
    assert FROZEN.tier_b_applicability_fit_split == "train"


def test_frozen_h1_description_says_scale_normalized_not_iqr():
    # Fable review items 7/8, 2026-09-03: the description previously
    # (incorrectly) called accuracy_error "IQR-normalized" -- it is
    # normalized by max(ptp, 0.05*|mean|, 1e-12), not the IQR.
    description = FrozenThresholds.model_fields["h1_min_relative_mae_improvement"].description
    assert "scale-normalized" in description
    assert "IQR-normalized" not in description


def test_frozen_h2_coverage_descriptions_name_the_event_config_unit():
    overall = FrozenThresholds.model_fields["h2_overall_coverage"].description
    group = FrozenThresholds.model_fields["h2_group_coverage"].description
    assert "event" in overall and "config" in overall
    assert "per-row" in group or "row" in group


def test_frozen_module_docstring_no_longer_claims_the_threshold_stays_none():
    # Fable review items 7/8, 2026-09-03: the module docstring used to say
    # the threshold "starts None and stays None" -- stale, since it was
    # recorded at 0.50 on 2026-09-02 (see h4_threshold_selection_record).
    import terraroute.frozen as frozen_module

    doc = frozen_module.__doc__ or ""
    assert "and stays ``None``" not in doc
    assert "2026-09-02" in doc


def test_test_open_allowed_is_false_while_threshold_is_unset():
    assert FrozenThresholds(h4_probability_threshold=None).test_open_allowed() is False


def test_test_open_allowed_is_true_for_the_recorded_frozen_threshold():
    assert FROZEN.test_open_allowed() is True


def test_test_open_allowed_is_true_once_a_threshold_is_recorded():
    frozen_with_threshold = FrozenThresholds(h4_probability_threshold=0.55)
    assert frozen_with_threshold.test_open_allowed() is True


def test_frozen_thresholds_is_immutable():
    with pytest.raises(ValidationError):
        FROZEN.h4_probability_threshold = 0.55  # type: ignore[misc]


def test_frozen_summary_is_json_serializable_and_matches_frozen():
    import json

    summary = frozen_summary()
    json.dumps(summary)  # must not raise
    assert summary["h4_probability_threshold"] == pytest.approx(0.50)
    assert summary["h1_min_relative_mae_improvement"] == pytest.approx(0.10)
    assert summary["tier_b_budgets"]["mrms"]["accuracy"] == pytest.approx(0.05)
    assert summary["tier_b_budgets"]["imerg"]["accuracy"] == pytest.approx(0.10)
