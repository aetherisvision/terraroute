"""Phase 2 amendment: the Tier A held-out ranges proposed for holdout-manifest.2.json."""

from __future__ import annotations

import pytest

from terraroute.cli import terraroute_holdout_main
from terraroute.study.holdout import (
    HeldOutDataError,
    HoldoutGuard,
    load_chain,
    load_frozen,
    merge,
    proposed_amendment,
    proposed_manifest,
)

PARAMETERS = [
    "spectral_slope_beta",
    "anisotropy",
    "wet_fraction",
    "latitude_center_deg",
    "source_cell_deg",
]

# A draw from the middle of every development range.
DEVELOPMENT_DRAW = {
    "spectral_slope_beta": 3.0,
    "anisotropy": 1.0,
    "wet_fraction": 0.6,
    "latitude_center_deg": 40.0,
    "source_cell_deg": 0.1,
}

# One step beyond each development range, as the two plans ask (training data
# plan 7.5, publication plan 4.1): the lower bound is the development range's
# end and is still allowed, the upper bound is the held-out range's end.
EXPECTED_RANGES = {
    "spectral_slope_beta": (5.0, 6.0),
    "anisotropy": (2.0, 4.0),
    "wet_fraction": (0.1, 0.3),
    "latitude_center_deg": (50.0, 65.0),
    "source_cell_deg": (0.25, 1.0),
}


def test_the_amendment_links_to_the_proposal_and_only_adds() -> None:
    first = proposed_manifest()
    second = proposed_amendment(first)
    assert second.sequence == 2 and second.previous_sha256 == first.sha256()
    assert second.prepared == "2026-11-10"
    assert second.regions == () and second.years == () and second.external_tests == ()
    assert [r.parameter for r in second.tier_a_ranges] == PARAMETERS
    for held in second.tier_a_ranges:
        assert (held.low_exclusive, held.high_inclusive) == EXPECTED_RANGES[held.parameter]
        assert "development" in held.note
    merged = merge([first, second])
    assert merged.regions == first.regions and merged.years == first.years
    assert merged.tier_a_ranges == second.tier_a_ranges


def test_the_amendment_discloses_the_separations_and_the_development_data() -> None:
    notes = " ".join(proposed_amendment(proposed_manifest()).notes)
    assert "105 km" in notes and "lower-michigan-thumb" in notes
    # After the owner's review of 2026-11-09, new-mexico's nearest window is the training
    # window west-texas, high-plains is nobody's nearest window, the September windows
    # carry their label, and three held-out windows, not two, lie within 200 km of a
    # window on the training side.
    assert "new-mexico 350 km from west-texas" in notes
    assert "high-plains" not in notes
    assert "northeast-coast (September)" in notes and "southeast (September)" in notes
    assert "Three held-out windows lie within 200 km" in notes
    assert "unseen ground" in notes
    assert "development data" in notes and "1 to 5" in notes


def test_the_proposal_docstring_names_the_amendment_function() -> None:
    assert "proposed_amendment" in proposed_manifest.__doc__
    assert ":func:`amend`" not in proposed_manifest.__doc__


def test_the_guard_accepts_development_draws_and_refuses_held_out_ones() -> None:
    first = proposed_manifest()
    guard = HoldoutGuard(merge([first, proposed_amendment(first)]))
    guard.check_tier_a(DEVELOPMENT_DRAW)
    for parameter, (low, high) in EXPECTED_RANGES.items():
        at_the_edge = dict(DEVELOPMENT_DRAW, **{parameter: low})
        guard.check_tier_a(at_the_edge)
        for value in (0.5 * (low + high), high):
            with pytest.raises(HeldOutDataError):
                guard.check_tier_a(dict(DEVELOPMENT_DRAW, **{parameter: value}))
    # A September-style draw states none of the five and is refused.
    with pytest.raises(HeldOutDataError):
        guard.check_tier_a(
            {"base": 4.0, "amplitude": 0.0, "p1": 1.2, "p2": -0.6, "p3": 0.0, "p4": 0.0}
        )


def test_the_amendment_needs_a_frozen_first_manifest_to_follow() -> None:
    first = proposed_manifest()
    second = proposed_amendment(first)
    # Linked to a first manifest with a different prepared date, it must re-link.
    other = proposed_manifest(prepared="2026-11-09")
    assert proposed_amendment(other).previous_sha256 == other.sha256() != second.previous_sha256


def test_cli_proposes_and_freezes_the_amendment_after_the_first(tmp_path, capsys) -> None:
    assert terraroute_holdout_main(["--propose-amendment"]) == 0
    out = capsys.readouterr().out
    assert proposed_amendment(proposed_manifest()).sha256() in out
    assert '"sequence": 2' in out
    # Before the first manifest is frozen there is nothing to amend.
    assert terraroute_holdout_main(["--freeze-amendment", str(tmp_path)]) == 1
    assert "first" in capsys.readouterr().err
    assert terraroute_holdout_main(["--freeze", str(tmp_path)]) == 0
    assert terraroute_holdout_main(["--propose-amendment", str(tmp_path)]) == 0
    assert '"sequence": 2' in capsys.readouterr().out
    assert terraroute_holdout_main(["--freeze-amendment", str(tmp_path)]) == 0
    chain = load_chain(tmp_path)
    assert [m.sequence for m in chain] == [1, 2]
    assert load_frozen(tmp_path).tier_a_ranges == proposed_amendment(chain[0]).tier_a_ranges
    # Frozen once: a second attempt is refused, and so is proposing a third.
    assert terraroute_holdout_main(["--freeze-amendment", str(tmp_path)]) == 1
    assert terraroute_holdout_main(["--propose-amendment", str(tmp_path)]) == 1
    assert "already" in capsys.readouterr().err
    assert terraroute_holdout_main(["--verify", str(tmp_path)]) == 0
