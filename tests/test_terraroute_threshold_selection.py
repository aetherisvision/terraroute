"""Tests for the H4 threshold-selection rule (Fable review item 10, 2026-09-03).

The selection logic (``_choose_threshold``) is exercised against hand-built
sensitivity tables. ``select_h4_threshold`` itself runs only against small
fresh manufactured benchmarks here, never a frozen or real split.
"""

from __future__ import annotations

import pytest

from terraroute import threshold_selection as threshold_selection_module
from terraroute.frozen import FrozenThresholds
from terraroute.threshold_selection import _choose_threshold, select_h4_threshold


def _table(*coverages: float, start: float = 0.50, step: float = 0.05) -> list[dict]:
    return [
        {"probability_threshold": round(start + step * i, 2), "coverage": coverage}
        for i, coverage in enumerate(coverages)
    ]


def test_choose_threshold_picks_the_largest_threshold_meeting_the_floor():
    table = _table(0.90, 0.80, 0.70, 0.60)  # thresholds 0.50, 0.55, 0.60, 0.65
    chosen, below_minimum = _choose_threshold(table, min_common_coverage=0.80)

    assert chosen["probability_threshold"] == pytest.approx(0.55)
    assert below_minimum is False


def test_choose_threshold_falls_back_to_the_smallest_candidate_when_none_meets_the_floor():
    # No row reaches the 0.80 floor -- the fallback must be the SMALLEST
    # candidate threshold (0.50), which is also the one with the highest
    # coverage under monotonicity, not derived by scanning for max coverage.
    table = _table(0.70, 0.60, 0.50, 0.40)
    chosen, below_minimum = _choose_threshold(table, min_common_coverage=0.80)

    assert chosen["probability_threshold"] == pytest.approx(0.50)
    assert chosen["coverage"] == pytest.approx(0.70)
    assert below_minimum is True


def test_choose_threshold_fallback_matches_the_real_2026_09_02_sensitivity_table():
    # docs/VERIFICATION_MAP.md section 11.2's actual recorded table: no
    # threshold reaches 0.80, frozen at 0.50 (flagged).
    table = [
        {"probability_threshold": 0.50, "coverage": 0.635},
        {"probability_threshold": 0.60, "coverage": 0.600},
        {"probability_threshold": 0.70, "coverage": 0.533},
        {"probability_threshold": 0.80, "coverage": 0.467},
        {"probability_threshold": 0.90, "coverage": 0.448},
    ]
    chosen, below_minimum = _choose_threshold(table, min_common_coverage=0.80)

    assert chosen["probability_threshold"] == pytest.approx(0.50)
    assert below_minimum is True


def test_choose_threshold_rejects_non_monotone_coverage():
    # 0.55 has HIGHER coverage than 0.50 -- impossible under a correct
    # threshold sweep, must raise rather than silently pick a bogus winner.
    table = _table(0.50, 0.90, 0.40)

    with pytest.raises(ValueError, match="monotone non-increasing"):
        _choose_threshold(table, min_common_coverage=0.80)


def test_choose_threshold_allows_ties_and_tiny_floating_point_noise():
    # Exactly flat coverage (a legitimate edge case, e.g. every candidate
    # threshold clears every event) must not trip the monotonicity guard,
    # nor should a sub-tolerance floating point uptick.
    table = _table(0.90, 0.90, 0.90 + 1e-12, 0.90)
    chosen, below_minimum = _choose_threshold(table, min_common_coverage=0.80)
    assert below_minimum is False
    assert chosen["probability_threshold"] == pytest.approx(0.65)  # largest, all eligible


def test_choose_threshold_single_row_table():
    table = _table(0.95)
    chosen, below_minimum = _choose_threshold(table, min_common_coverage=0.80)
    assert chosen["probability_threshold"] == pytest.approx(0.50)
    assert below_minimum is False


def test_select_h4_threshold_refuses_a_frozen_record_it_has_no_held_out_frame_for(monkeypatch):
    monkeypatch.setattr(
        threshold_selection_module,
        "FROZEN",
        FrozenThresholds(tier_a_applicability_fit_split="validation"),
    )
    with pytest.raises(ValueError, match="needs a validation frame"):
        select_h4_threshold(n_events=60, seed=1)


def test_select_h4_threshold_reload_from_saved_benchmark_matches_the_original_run(tmp_path):
    path = tmp_path / "manufactured_benchmark.arrow"

    generated = select_h4_threshold(n_events=60, seed=1, save_benchmark_path=path)
    assert path.is_file()
    assert generated["applicability_fit_split"] == "calibration"

    reloaded = select_h4_threshold(n_events=60, seed=1, benchmark_path=path)

    assert reloaded == generated
