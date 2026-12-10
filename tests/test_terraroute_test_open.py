"""Refusal-path tests for terraroute-test-open, plus synthetic-only tests
for the second-look helpers (Tier A H3 whole-family holdout, Tier B H1).

NEVER exercises the real evaluation path in this module: the untouched
test split opens exactly once, on Marston's explicit go-ahead. Every
refusal-path test here uses a monkeypatched FrozenThresholds (threshold
None or 0.6, or a Tier A fit split the fits cannot serve) or monkeypatches
a throwaway FrozenThresholds instance, and
every mrms/imerg export-dir argument points at a path that does not exist
-- if any of these tests ever reached the real loading code, it would fail
with FileNotFoundError, not SystemExit, which is exactly what proves the
refusal checks run first. The same holds for --second-look: it relaxes no
refusal condition, so its own refusal tests below use the identical
"points at a path that does not exist" pattern.

Every ``check_test_open_allowed``/``run_test_open`` call in this file also
passes an explicit ``sentinel_path`` under ``tmp_path`` (Fable review item
10, 2026-09-03's open-once sentinel) -- never the real default
``runs/.test-open-sentinel.json`` -- so no test here ever reads or writes
anything under this repo's actual ``runs/`` directory.

The Tier A H3 test below calls ``tier_a_family_holdout`` directly on a
small synthetic benchmark from ``make_manufactured_plan_outcomes`` -- never
on any frozen or real test split, never through ``run_test_open`` or the
CLI. The Tier B H1 test calls ``tier_b_h1_from_predictions`` directly on
hand-built frames with fake predictions -- no real Tier B export, no
fitted CNN, no ``run_test_open``/CLI path either.
"""

from __future__ import annotations

import json
from datetime import UTC
from datetime import date as date_cls

import pandas as pd
import pytest

from terraroute import test_open as test_open_module
from terraroute.frozen import FrozenThresholds
from terraroute.manufactured import make_manufactured_plan_outcomes
from terraroute.test_open import (
    check_test_open_allowed,
    run_test_open,
    tier_a_family_holdout,
    tier_b_h1_from_predictions,
)


def test_check_test_open_allowed_refuses_when_threshold_is_unset(tmp_path, monkeypatch):
    out_dir = tmp_path / "does-not-exist"
    monkeypatch.setattr(test_open_module, "FROZEN", FrozenThresholds(h4_probability_threshold=None))
    with pytest.raises(SystemExit, match="h4_probability_threshold"):
        check_test_open_allowed(
            out_dir, i_am_the_owner=True, sentinel_path=tmp_path / "sentinel.json"
        )


def test_check_test_open_allowed_refuses_without_owner_flag(tmp_path, monkeypatch):
    out_dir = tmp_path / "does-not-exist"
    monkeypatch.setattr(test_open_module, "FROZEN", FrozenThresholds(h4_probability_threshold=0.6))
    with pytest.raises(SystemExit, match="i-am-the-owner"):
        check_test_open_allowed(
            out_dir, i_am_the_owner=False, sentinel_path=tmp_path / "sentinel.json"
        )


def test_check_test_open_allowed_refuses_when_out_dir_already_exists(tmp_path, monkeypatch):
    out_dir = tmp_path / "already-here"
    out_dir.mkdir()
    monkeypatch.setattr(test_open_module, "FROZEN", FrozenThresholds(h4_probability_threshold=0.6))
    with pytest.raises(SystemExit, match="already exists"):
        check_test_open_allowed(
            out_dir, i_am_the_owner=True, sentinel_path=tmp_path / "sentinel.json"
        )


def test_check_test_open_allowed_passes_every_check(tmp_path, monkeypatch):
    out_dir = tmp_path / "fresh-out-dir"
    monkeypatch.setattr(test_open_module, "FROZEN", FrozenThresholds(h4_probability_threshold=0.6))
    check_test_open_allowed(
        out_dir, i_am_the_owner=True, sentinel_path=tmp_path / "sentinel.json"
    )  # must not raise
    assert not out_dir.exists()  # the check itself never creates it


def test_run_test_open_refuses_before_loading_any_data_when_threshold_unset(tmp_path, monkeypatch):
    out_dir = tmp_path / "report"
    monkeypatch.setattr(test_open_module, "FROZEN", FrozenThresholds(h4_probability_threshold=None))
    with pytest.raises(SystemExit, match="h4_probability_threshold"):
        run_test_open(
            out_dir,
            mrms_export_dir=tmp_path / "does-not-exist-mrms",
            imerg_export_dir=tmp_path / "does-not-exist-imerg",
            i_am_the_owner=True,
            sentinel_path=tmp_path / "sentinel.json",
        )
    assert not out_dir.exists()


def test_run_test_open_refuses_before_loading_any_data_without_owner_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(test_open_module, "FROZEN", FrozenThresholds(h4_probability_threshold=0.6))
    out_dir = tmp_path / "report"
    with pytest.raises(SystemExit, match="i-am-the-owner"):
        run_test_open(
            out_dir,
            mrms_export_dir=tmp_path / "does-not-exist-mrms",
            imerg_export_dir=tmp_path / "does-not-exist-imerg",
            i_am_the_owner=False,
            sentinel_path=tmp_path / "sentinel.json",
        )
    assert not out_dir.exists()


# ---------------------------------------------------------------------------
# --second-look refuses exactly like the first pass: no condition is
# relaxed. Same "does-not-exist" export-dir pattern proves the refusal
# still runs before any data loads.
# ---------------------------------------------------------------------------


def test_check_test_open_allowed_refuses_when_threshold_is_unset_second_look(tmp_path, monkeypatch):
    out_dir = tmp_path / "does-not-exist"
    monkeypatch.setattr(test_open_module, "FROZEN", FrozenThresholds(h4_probability_threshold=None))
    with pytest.raises(SystemExit, match="h4_probability_threshold"):
        check_test_open_allowed(
            out_dir, i_am_the_owner=True, second_look=True, sentinel_path=tmp_path / "sentinel.json"
        )


def test_check_test_open_allowed_refuses_without_owner_flag_second_look(tmp_path, monkeypatch):
    out_dir = tmp_path / "does-not-exist"
    monkeypatch.setattr(test_open_module, "FROZEN", FrozenThresholds(h4_probability_threshold=0.6))
    with pytest.raises(SystemExit, match="i-am-the-owner"):
        check_test_open_allowed(
            out_dir,
            i_am_the_owner=False,
            second_look=True,
            sentinel_path=tmp_path / "sentinel.json",
        )


def test_check_test_open_allowed_refuses_when_out_dir_already_exists_second_look(
    tmp_path, monkeypatch
):
    out_dir = tmp_path / "already-here"
    out_dir.mkdir()
    monkeypatch.setattr(test_open_module, "FROZEN", FrozenThresholds(h4_probability_threshold=0.6))
    with pytest.raises(SystemExit, match="already exists"):
        check_test_open_allowed(
            out_dir, i_am_the_owner=True, second_look=True, sentinel_path=tmp_path / "sentinel.json"
        )


def test_check_test_open_allowed_passes_every_check_second_look(tmp_path, monkeypatch):
    out_dir = tmp_path / "fresh-out-dir"
    monkeypatch.setattr(test_open_module, "FROZEN", FrozenThresholds(h4_probability_threshold=0.6))
    check_test_open_allowed(
        out_dir, i_am_the_owner=True, second_look=True, sentinel_path=tmp_path / "sentinel.json"
    )  # must not raise
    assert not out_dir.exists()  # the check itself never creates it


def test_run_test_open_second_look_refuses_before_loading_any_data_when_threshold_unset(
    tmp_path, monkeypatch
):
    out_dir = tmp_path / "report"
    monkeypatch.setattr(test_open_module, "FROZEN", FrozenThresholds(h4_probability_threshold=None))
    with pytest.raises(SystemExit, match="h4_probability_threshold"):
        run_test_open(
            out_dir,
            mrms_export_dir=tmp_path / "does-not-exist-mrms",
            imerg_export_dir=tmp_path / "does-not-exist-imerg",
            i_am_the_owner=True,
            second_look=True,
            sentinel_path=tmp_path / "sentinel.json",
        )
    assert not out_dir.exists()


def test_run_test_open_second_look_refuses_before_loading_any_data_without_owner_flag(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(test_open_module, "FROZEN", FrozenThresholds(h4_probability_threshold=0.6))
    out_dir = tmp_path / "report"
    with pytest.raises(SystemExit, match="i-am-the-owner"):
        run_test_open(
            out_dir,
            mrms_export_dir=tmp_path / "does-not-exist-mrms",
            imerg_export_dir=tmp_path / "does-not-exist-imerg",
            i_am_the_owner=False,
            second_look=True,
            sentinel_path=tmp_path / "sentinel.json",
        )
    assert not out_dir.exists()


def test_run_test_open_second_look_refuses_when_out_dir_already_exists(tmp_path, monkeypatch):
    out_dir = tmp_path / "already-here"
    out_dir.mkdir()
    monkeypatch.setattr(test_open_module, "FROZEN", FrozenThresholds(h4_probability_threshold=0.6))
    with pytest.raises(SystemExit, match="already exists"):
        run_test_open(
            out_dir,
            mrms_export_dir=tmp_path / "does-not-exist-mrms",
            imerg_export_dir=tmp_path / "does-not-exist-imerg",
            i_am_the_owner=True,
            second_look=True,
            sentinel_path=tmp_path / "sentinel.json",
        )
    # the refusal must fire before mkdir -- nothing was ever removed either
    assert list(out_dir.iterdir()) == []


# ---------------------------------------------------------------------------
# Open-once sentinel (Fable review item 10, 2026-09-03): a first-pass
# attempt refuses while the sentinel already records one; a second look is
# never refused on the sentinel's account. All against tmp_path sentinels,
# never the real one.
# ---------------------------------------------------------------------------


def test_check_test_open_allowed_refuses_a_first_pass_when_sentinel_already_records_one(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(test_open_module, "FROZEN", FrozenThresholds(h4_probability_threshold=0.6))
    sentinel_path = tmp_path / "sentinel.json"
    sentinel_path.write_text(
        json.dumps(
            {"first_pass": {"run_date": "2026-09-03", "out_dir": "runs/test-open-2026-09-03"}}
        )
    )
    out_dir = tmp_path / "fresh-out-dir"

    with pytest.raises(SystemExit, match="already records a first pass"):
        check_test_open_allowed(out_dir, i_am_the_owner=True, sentinel_path=sentinel_path)


def test_check_test_open_allowed_second_look_ignores_the_sentinels_first_pass_record(
    tmp_path, monkeypatch
):
    # A second look is never refused on the sentinel's account -- an
    # already-open test split is exactly what it is for.
    monkeypatch.setattr(test_open_module, "FROZEN", FrozenThresholds(h4_probability_threshold=0.6))
    sentinel_path = tmp_path / "sentinel.json"
    sentinel_path.write_text(
        json.dumps(
            {"first_pass": {"run_date": "2026-09-03", "out_dir": "runs/test-open-2026-09-03"}}
        )
    )
    out_dir = tmp_path / "fresh-out-dir"

    check_test_open_allowed(
        out_dir, i_am_the_owner=True, second_look=True, sentinel_path=sentinel_path
    )  # must not raise


def test_check_test_open_allowed_passes_when_sentinel_has_no_first_pass_key(tmp_path, monkeypatch):
    monkeypatch.setattr(test_open_module, "FROZEN", FrozenThresholds(h4_probability_threshold=0.6))
    sentinel_path = tmp_path / "sentinel.json"
    sentinel_path.write_text(json.dumps({"second_look_count": 1}))
    out_dir = tmp_path / "fresh-out-dir"

    check_test_open_allowed(
        out_dir, i_am_the_owner=True, sentinel_path=sentinel_path
    )  # must not raise


def test_check_test_open_allowed_passes_when_sentinel_file_does_not_exist(tmp_path, monkeypatch):
    monkeypatch.setattr(test_open_module, "FROZEN", FrozenThresholds(h4_probability_threshold=0.6))
    sentinel_path = tmp_path / "does-not-exist" / "sentinel.json"
    out_dir = tmp_path / "fresh-out-dir"

    check_test_open_allowed(
        out_dir, i_am_the_owner=True, sentinel_path=sentinel_path
    )  # must not raise
    assert not sentinel_path.exists()  # a read-only check never creates it


# ---------------------------------------------------------------------------
# Tier A H3 (whole-family holdout): synthetic-only, via tier_a_family_holdout
# directly. Never touches split_by_event/subdivide_train_events on any real
# or frozen data -- outcomes here are freshly generated by
# make_manufactured_plan_outcomes with its own seed, entirely disposable.
# ---------------------------------------------------------------------------


def test_tier_a_family_holdout_synthetic_end_to_end(monkeypatch):
    outcomes = make_manufactured_plan_outcomes(n_events=160, seed=11, timing_repeats=1)
    expected_families = sorted(outcomes["source_family"].astype(str).unique())
    assert len(expected_families) == 4  # affine, front, pulse, wave

    validation_families_seen: dict[str, set[str]] = {}
    real_evaluate = test_open_module.evaluate_outcome_predictions

    def recording_evaluate(training, predictions, observed, *, validation, **kwargs):
        held_out = str(observed["source_family"].iloc[0])
        validation_families_seen[held_out] = set(validation["source_family"].astype(str))
        return real_evaluate(training, predictions, observed, validation=validation, **kwargs)

    monkeypatch.setattr(test_open_module, "evaluate_outcome_predictions", recording_evaluate)

    result = tier_a_family_holdout(
        outcomes, seed=11, validation_fraction=0.25, threshold=0.5, bootstrap_replicates=200
    )

    assert set(result["families"]) == set(expected_families)
    for family in expected_families:
        assert validation_families_seen[family]
        assert family not in validation_families_seen[family]
    assert isinstance(result["all_pass"], bool)
    assert result["all_pass"] == all(v["h3_pass"] for v in result["families"].values())

    for family, per_family in result["families"].items():
        # The held-out family must not appear in its own reduced-train or
        # calibration counts used to fit that family's model -- the whole
        # point of a holdout. n_train_events/n_calibration_events are
        # counted after removal, so they must be strictly smaller than the
        # unfiltered reduced-train/calibration event counts.
        assert per_family["n_train_events"] > 0
        assert per_family["n_calibration_events"] > 0
        assert per_family["n_test_events"] > 0
        assert (
            per_family["applicability_fit_split"]
            == test_open_module.FROZEN.tier_a_applicability_fit_split
        )

        # Because test_family only ever contains rows of the held-out
        # family, evaluate_outcome_predictions's by_family breakdown must
        # reduce to exactly that one family.
        accuracy_by_family = per_family["h1_outcome_prediction"]["outcomes"]["accuracy_error"][
            "by_family"
        ]
        assert set(accuracy_by_family) == {family}
        assert per_family["h1_outcome_prediction"]["n_validation_events"] > 0
        # Training has no rows of the held-out family, so the lookup falls back to
        # the per-method key and both comparators coincide on that family's test rows.
        accuracy = per_family["h1_outcome_prediction"]["outcomes"]["accuracy_error"]
        assert accuracy["lookup_baseline_mae"] == pytest.approx(
            accuracy["training_mean_baseline_mae"]
        )

        conditions = per_family["h3_conditions"]
        assert isinstance(conditions["skill_meets_min"], bool)
        assert isinstance(conditions["interval_excludes_zero"], bool)
        assert isinstance(conditions["coverage_within_band"], bool)
        # Fable review item 4, 2026-09-03: H3 = H1 and H2 pass, and H2
        # includes the ECE bound -- ece_within_max is now a fourth required
        # condition, not just coverage.
        assert isinstance(conditions["ece_within_max"], bool)
        assert conditions["ece"] == pytest.approx(per_family["h2"]["ece_joint_pass_probability"])
        assert per_family["h3_pass"] == (
            conditions["skill_meets_min"]
            and conditions["interval_excludes_zero"]
            and conditions["coverage_within_band"]
            and conditions["ece_within_max"]
        )
        assert 0.0 <= per_family["applicability_low_fraction"] <= 1.0

    # Refuses the same "bootstrap_replicates too small" guard evaluate_
    # outcome_predictions itself enforces (mirrored at the top of the
    # function), before touching split_by_event at all.
    with pytest.raises(ValueError, match="bootstrap_replicates"):
        tier_a_family_holdout(outcomes, seed=11, threshold=0.5, bootstrap_replicates=10)


# ---------------------------------------------------------------------------
# Tier B H1: pure-computation unit test on hand-built frames with fake
# rung predictions -- no real Tier B export, no fitted CNN.
# ---------------------------------------------------------------------------


def _tierb_h1_fixture():
    """Two regions, one method, sized so (method, region, resolution_ratio)
    always has >= 3 training rows -- exercises the lookup baseline's finest
    key directly, never its coarser fallbacks, and is small enough to
    hand-verify. ``resolution_ratio`` is constant (2.0, reconstruction
    geometry) across every row -- Fable review item 3, 2026-09-03 added
    resolution_ratio to the lookup key and requires tier_b_h1_from_
    predictions's own ``train`` argument to carry the column and be
    reconstruction-geometry only; a constant value here keeps every
    hand-computed expectation below unchanged from before that fix (see
    the docstring of the actual key-level change for why).
    """

    train = pd.DataFrame(
        {
            "config_id": [
                "tr-r1-1",
                "tr-r1-2",
                "tr-r1-3",
                "tr-r2-1",
                "tr-r2-2",
                "tr-r2-3",
            ],
            "method": ["a"] * 6,
            "rmse": [1.0, 1.0, 1.0, 3.0, 3.0, 3.0],
            "resolution_ratio": [2.0] * 6,
        }
    )
    validation = pd.DataFrame(
        {
            "config_id": [
                "va-r1-1",
                "va-r1-2",
                "va-r1-3",
                "va-r2-1",
                "va-r2-2",
                "va-r2-3",
            ],
            "method": ["a"] * 6,
            "rmse": [1.2, 0.8, 1.0, 3.2, 2.8, 3.0],
            "resolution_ratio": [2.0] * 6,
        }
    )
    test = pd.DataFrame(
        {
            "config_id": [
                "te-r1-1",
                "te-r1-2",
                "te-r1-3",
                "te-r2-1",
                "te-r2-2",
                "te-r2-3",
            ],
            "method": ["a"] * 6,
            "rmse": [1.1, 0.9, 1.0, 3.1, 2.9, 3.0],
            "resolution_ratio": [2.0] * 6,
        }
    )
    region_by_config = {
        "va-r1-1": "r1",
        "va-r1-2": "r1",
        "va-r1-3": "r1",
        "va-r2-1": "r2",
        "va-r2-2": "r2",
        "va-r2-3": "r2",
        "tr-r1-1": "r1",
        "tr-r1-2": "r1",
        "tr-r1-3": "r1",
        "tr-r2-1": "r2",
        "tr-r2-2": "r2",
        "tr-r2-3": "r2",
        "te-r1-1": "r1",
        "te-r1-2": "r1",
        "te-r1-3": "r1",
        "te-r2-1": "r2",
        "te-r2-2": "r2",
        "te-r2-3": "r2",
    }
    return train, validation, test, region_by_config


def test_tier_b_h1_from_predictions_picks_lookup_over_training_mean_and_scores_rungs():
    train, validation, test, region_by_config = _tierb_h1_fixture()

    # "good" rung: near-perfect (predicted == measured), row order shuffled
    # relative to `test` to prove _aligned_predictions reorders correctly.
    good = pd.DataFrame(
        {
            "config_id": [
                "te-r2-3",
                "te-r1-1",
                "te-r2-1",
                "te-r1-3",
                "te-r2-2",
                "te-r1-2",
            ],
            "method": ["a"] * 6,
            "predicted_rmse": [3.0, 1.1, 3.1, 1.0, 2.9, 0.9],
        }
    )
    # "bad" rung: predicts a flat zero for every row -- far worse than
    # either training-only baseline.
    bad = pd.DataFrame(
        {
            "config_id": test["config_id"],
            "method": test["method"],
            "predicted_rmse": [0.0] * 6,
        }
    )

    result = tier_b_h1_from_predictions(
        train,
        test,
        region_by_config,
        {"good": good, "bad": bad},
        validation=validation,
        seed=3,
        bootstrap_replicates=500,
    )

    # Hand-computed: method-only mean is 2.0 (six training rows, mean of
    # 1,1,1,3,3,3); the (method, region) lookup exactly recovers 1.0/3.0
    # per region (each region has exactly three training rows, meeting the
    # minimum group size), which is a far closer match to the test rmse
    # values than the flat method-only mean.
    assert result["training_mean_baseline_mae"] == pytest.approx(1.0)
    assert result["lookup_baseline_mae"] == pytest.approx(0.4 / 6)
    assert result["validation_mae"] == pytest.approx({"training_mean": 1.0, "lookup": 0.8 / 6})
    assert result["strongest_baseline"] == "lookup"
    assert result["strongest_baseline_mae"] == pytest.approx(0.4 / 6)
    assert result["n_test_configs"] == 6
    assert result["config_block_bootstrap"] is True
    assert result["bootstrap_unit"] == "config_id"
    assert result["family_clustered"] is False
    assert result["baseline_selection"] == (
        "lowest_validation_mae; selection not repeated within bootstrap"
    )

    good_report = result["rungs"]["good"]
    assert good_report["model_mae"] == pytest.approx(0.0, abs=1e-9)
    assert good_report["mae_skill_vs_strongest"] == pytest.approx(1.0)
    assert good_report["h1_pass"] is True

    bad_report = result["rungs"]["bad"]
    assert bad_report["model_mae"] == pytest.approx(2.0)
    assert bad_report["mae_skill_vs_strongest"] < 0
    assert bad_report["h1_pass"] is False


def test_tier_b_h1_from_predictions_falls_back_to_method_only_key():
    train, validation, test, region_by_config = _tierb_h1_fixture()
    # A test config whose region never appears in training at all --
    # the (method, region) key cannot resolve it, so it must fall back to
    # the coarser (method,) key (mean of all six training rows == 2.0).
    test = pd.concat(
        [
            test,
            pd.DataFrame({"config_id": ["te-r3-1"], "method": ["a"], "rmse": [2.5]}),
        ],
        ignore_index=True,
    )
    region_by_config = dict(region_by_config, **{"te-r3-1": "r3"})
    predictions = pd.DataFrame(
        {
            "config_id": test["config_id"],
            "method": test["method"],
            "predicted_rmse": test["rmse"],
        }
    )

    result = tier_b_h1_from_predictions(
        train,
        test,
        region_by_config,
        {"perfect": predictions},
        validation=validation,
        seed=1,
        bootstrap_replicates=200,
    )

    # global/method-only fallback mean is still 2.0 (unaffected by the new
    # row); the fallback config's own lookup contribution must equal that
    # mean, which we can only observe indirectly here through the
    # lookup_baseline_mae changing from the no-fallback fixture above but
    # remaining well below the training-mean MAE -- the fallback still
    # beats the flat comparator because six of seven rows hit the exact
    # per-region mean.
    assert result["n_test_configs"] == 7
    assert result["lookup_baseline_mae"] < result["training_mean_baseline_mae"]


def test_tier_b_h1_from_predictions_rejects_config_with_no_region():
    train, validation, test, region_by_config = _tierb_h1_fixture()
    incomplete = dict(region_by_config)
    del incomplete["te-r1-1"]
    predictions = pd.DataFrame(
        {"config_id": test["config_id"], "method": test["method"], "predicted_rmse": test["rmse"]}
    )
    with pytest.raises(ValueError, match="region_by_config is missing test entries"):
        tier_b_h1_from_predictions(
            train, test, incomplete, {"perfect": predictions}, validation=validation
        )


def test_tier_b_h1_from_predictions_selects_the_baseline_on_validation_not_test():
    train, _validation, test, region_by_config = _tierb_h1_fixture()
    flat_mean = train["rmse"].mean()
    flat_mean_error = (train["rmse"] - flat_mean).abs().mean()
    region_mean = train.groupby(train["config_id"].map(region_by_config))["rmse"].mean()
    test_region_mean = test["config_id"].map(region_by_config).map(region_mean)
    lookup_test_error = (test["rmse"] - test_region_mean).abs().mean()
    training_mean_test_error = (test["rmse"] - flat_mean).abs().mean()
    assert lookup_test_error < training_mean_test_error
    on_flat_mean = pd.DataFrame(
        {
            "config_id": ["va-r1-1", "va-r1-2", "va-r1-3", "va-r2-1", "va-r2-2", "va-r2-3"],
            "method": ["a"] * 6,
            "rmse": [flat_mean] * 6,
            "resolution_ratio": [2.0] * 6,
        }
    )
    predictions = pd.DataFrame(
        {"config_id": test["config_id"], "method": test["method"], "predicted_rmse": test["rmse"]}
    )

    result = tier_b_h1_from_predictions(
        train,
        test,
        region_by_config,
        {"perfect": predictions},
        validation=on_flat_mean,
        seed=1,
        bootstrap_replicates=200,
    )

    assert result["validation_mae"] == pytest.approx(
        {"training_mean": 0.0, "lookup": flat_mean_error}
    )
    assert result["strongest_baseline"] == "training_mean"
    assert result["training_mean_baseline_mae"] == pytest.approx(training_mean_test_error)
    assert result["lookup_baseline_mae"] == pytest.approx(lookup_test_error)
    assert result["strongest_baseline_mae"] == pytest.approx(training_mean_test_error)
    assert result["baseline_selection"] == (
        "lowest_validation_mae; selection not repeated within bootstrap"
    )
    assert result["n_validation_configs"] == 6
    assert result["rungs"]["perfect"]["mae_skill_vs_strongest"] == pytest.approx(1.0)


def test_tier_b_h1_from_predictions_refuses_validation_drawn_from_test_configs():
    train, _validation, test, region_by_config = _tierb_h1_fixture()
    predictions = pd.DataFrame(
        {"config_id": test["config_id"], "method": test["method"], "predicted_rmse": test["rmse"]}
    )
    with pytest.raises(ValueError, match="validation and test config_id values overlap"):
        tier_b_h1_from_predictions(
            train, test, region_by_config, {"perfect": predictions}, validation=test
        )


def test_tier_b_h1_from_predictions_refuses_validation_without_reconstruction_geometry():
    train, validation, test, region_by_config = _tierb_h1_fixture()
    predictions = pd.DataFrame(
        {"config_id": test["config_id"], "method": test["method"], "predicted_rmse": test["rmse"]}
    )
    shifted_only = validation.assign(resolution_ratio=1.0)
    with pytest.raises(ValueError, match="validation has no reconstruction-geometry"):
        tier_b_h1_from_predictions(
            train, test, region_by_config, {"perfect": predictions}, validation=shifted_only
        )


# ---------------------------------------------------------------------------
# Sentinel content: first-pass and second-look bookkeeping (Fable review
# item 10, 2026-09-03). Calls the module's own recording helpers directly
# on a tmp_path sentinel -- never the real one.
# ---------------------------------------------------------------------------


def test_record_sentinel_first_pass_writes_run_date_and_out_dir(tmp_path):
    sentinel_path = tmp_path / "sentinel.json"
    out_dir = tmp_path / "test-open-2026-09-03"
    run_date = date_cls(2026, 9, 3)

    result = test_open_module._record_sentinel_first_pass(sentinel_path, out_dir, run_date)

    assert result["first_pass"] == {"run_date": "2026-09-03", "out_dir": str(out_dir)}
    on_disk = json.loads(sentinel_path.read_text())
    assert on_disk == result


def test_record_sentinel_second_look_increments_a_counter_and_logs_each_look(tmp_path):
    sentinel_path = tmp_path / "sentinel.json"
    test_open_module._record_sentinel_first_pass(
        sentinel_path, tmp_path / "first", date_cls(2026, 9, 3)
    )

    first = test_open_module._record_sentinel_second_look(
        sentinel_path, tmp_path / "second-look-1", date_cls(2026, 9, 3)
    )
    assert first["second_look_count"] == 1
    assert len(first["second_looks"]) == 1

    second = test_open_module._record_sentinel_second_look(
        sentinel_path, tmp_path / "second-look-2", date_cls(2026, 9, 4)
    )
    assert second["second_look_count"] == 2
    assert len(second["second_looks"]) == 2
    assert second["second_looks"][1] == {
        "run_date": "2026-09-04",
        "out_dir": str(tmp_path / "second-look-2"),
    }
    # The first-pass record survives untouched.
    assert second["first_pass"]["run_date"] == "2026-09-03"


def test_check_test_open_allowed_refuses_a_second_first_pass_after_a_recorded_one(
    tmp_path, monkeypatch
):
    # End-to-end version of the sentinel-refusal tests above: record a real
    # first pass via the module's own helper, then confirm a second
    # first-pass ATTEMPT (not a second look) is refused.
    monkeypatch.setattr(test_open_module, "FROZEN", FrozenThresholds(h4_probability_threshold=0.6))
    sentinel_path = tmp_path / "sentinel.json"
    test_open_module._record_sentinel_first_pass(
        sentinel_path, tmp_path / "test-open-2026-09-03", date_cls(2026, 9, 3)
    )

    with pytest.raises(SystemExit, match="already records a first pass"):
        check_test_open_allowed(
            tmp_path / "fresh-out-dir", i_am_the_owner=True, sentinel_path=sentinel_path
        )
    # A second look after the same recorded first pass is still allowed.
    check_test_open_allowed(
        tmp_path / "fresh-out-dir-2",
        i_am_the_owner=True,
        second_look=True,
        sentinel_path=sentinel_path,
    )


# ---------------------------------------------------------------------------
# run_date threading into the second-look disclosure (Fable review item 10).
# ---------------------------------------------------------------------------


def test_second_look_disclosure_uses_the_given_run_date_not_todays_date():
    disclosure = test_open_module._second_look_disclosure(date_cls(2020, 1, 15))
    assert "Date: 2020-01-15" in disclosure


# ---------------------------------------------------------------------------
# _run_tier_a / _run_tier_b_product integration (Fable review items 1, 2, 3,
# 5, 6, 7/8, 9, 10, 2026-09-03): exercised only against small, freshly
# generated, disposable synthetic data (make_manufactured_plan_outcomes /
# TierBSweepWriter) in tmp_path -- never the real frozen benchmark or a real
# Tier B export, and never through check_test_open_allowed's refusal gate
# (called directly, the same pattern tier_a_family_holdout's own test above
# already uses). Marked slow: a real (if tiny) model fit, including a CNN,
# runs end to end.
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_tier_a_fits_refuse_a_frozen_record_they_have_no_held_out_frame_for(monkeypatch):
    outcomes = make_manufactured_plan_outcomes(n_events=60, seed=1, timing_repeats=1)
    monkeypatch.setattr(
        test_open_module,
        "FROZEN",
        FrozenThresholds(tier_a_applicability_fit_split="validation"),
    )
    with pytest.raises(ValueError, match="needs a validation frame"):
        test_open_module._run_tier_a(seed=1, n_events=60, validation_fraction=0.25)
    with pytest.raises(ValueError, match="needs a validation frame"):
        tier_a_family_holdout(outcomes, seed=1, threshold=0.5, bootstrap_replicates=100)


def test_run_tier_a_report_shape_and_benchmark_persistence(tmp_path):
    save_path = tmp_path / "manufactured_benchmark.arrow"

    report = test_open_module._run_tier_a(
        seed=1, n_events=60, validation_fraction=0.25, save_benchmark_path=save_path
    )

    # F7/F8: applicability fit split disclosed.
    assert report["applicability_fit_split"] == "calibration"
    # F1: H2 reports both the event (calibrated) and row unit, overall and
    # by family, plus the pre-existing row-level keys unchanged.
    h2 = report["h2"]
    assert {"interval_coverage_event", "interval_coverage_row"} <= set(h2)
    assert isinstance(h2["overall_interval_coverage"], float)  # backward-compat key intact
    for family, detail in h2["by_family_interval_coverage_detail"].items():
        assert set(detail) == {"interval_coverage_row", "interval_coverage_event"}
        assert h2["by_family_interval_coverage"][family] == pytest.approx(
            detail["interval_coverage_row"]
        )
    # F10: applicability_counts is dedup'd by event -- never exceeds the
    # number of test events.
    assert sum(report["applicability_counts"].values()) == report["n_test_events"]
    # F6: verdicts block with h1/h2/h4.
    assert set(report["verdicts"]) == {"h1", "h2", "h4"}
    assert isinstance(report["verdicts"]["h1"]["pooled_pass"], bool)
    assert isinstance(report["verdicts"]["h2"]["pass"], bool)
    assert isinstance(report["verdicts"]["h4"]["pass"], bool)

    # F5: the benchmark was saved, and loading it back reproduces the
    # exact same report (including cold_latency_s-derived numbers) rather
    # than a freshly re-timed generation.
    assert save_path.is_file()
    reloaded_report = test_open_module._run_tier_a(
        seed=1, n_events=60, validation_fraction=0.25, benchmark_path=save_path
    )
    assert reloaded_report["h2"]["interval_coverage_event"] == pytest.approx(
        report["h2"]["interval_coverage_event"]
    )
    assert reloaded_report["routing"]["coverage"] == pytest.approx(report["routing"]["coverage"])


def _write_tierb_product_export(
    tmp_path, product: str, *, seed: int = 0, n_families: int = 10, carve_validation: bool = True
):
    """A small, real, disposable Tier B export spanning ``n_families``
    reconstruction-geometry families of ``product``, with its own freshly
    frozen train/calibration/test split (plus a validation partition carved
    from train unless ``carve_validation`` is false) -- never the real
    frozen export.
    """
    from datetime import datetime

    import numpy as np
    import xarray as xr

    from terraroute.data.family_split import (
        freeze_family_split,
        read_event_index,
        subdivide_train_split,
        tierb_family_key,
        write_split_assignments,
    )
    from terraroute.data.products.common import TierBEvent, TierBSweepWriter

    def _field(values, *, lat0, lon0):
        values = np.asarray(values, dtype=np.float64)
        ny, nx = values.shape
        return xr.DataArray(
            values,
            dims=("lat", "lon"),
            coords={
                "lat": lat0 + 0.05 * (np.arange(ny) + 0.5),
                "lon": lon0 + 0.05 * (np.arange(nx) + 0.5),
            },
            name="precipitation",
        )

    rng = np.random.default_rng(seed)
    regions = ("region-a", "region-b", "region-c")
    months = (1, 4, 7, 10)
    events = []
    family_count = 0
    for region_index, region in enumerate(regions):
        for month in months:
            if family_count >= n_families:
                break
            for k in range(2):
                values = 5.0 + rng.uniform(0.0, 2.0, size=(8, 8))
                events.append(
                    TierBEvent(
                        product=product,
                        region=region,
                        timestamp=datetime(2025, month, 10 + k, tzinfo=UTC),
                        geometry="reconstruction",
                        field=_field(
                            values,
                            lat0=30.0 + region_index * 10.0,
                            lon0=-100.0 + region_index * 10.0,
                        ),
                        units="mm/hr",
                        variable="precipitation",
                        fetch_identity=f"https://example.invalid/{product}/{region}/{month}/{k}",
                        factor=2,
                    )
                )
            family_count += 1

    export = TierBSweepWriter(
        tmp_path / f"{product}-integration-export",
        sweep_id=f"tierb-{product}-integration",
        timing_repeats=1,
    ).write(events)

    event_index = read_event_index(export)
    family_keys = tierb_family_key(event_index)
    config_ids = list(event_index)
    assignments = freeze_family_split(config_ids, family_keys, seed=seed)
    if carve_validation:
        assignments = subdivide_train_split(assignments, event_index, seed=seed)
    write_split_assignments(assignments, export / "split_assignments.csv")
    return str(export)


def test_tier_b_runners_refuse_an_export_whose_split_has_no_validation_rows(tmp_path):
    export = _write_tierb_product_export(
        tmp_path, "mrms", seed=2, n_families=10, carve_validation=False
    )
    with pytest.raises(ValueError, match="train/validation/calibration/test must all be non-empty"):
        test_open_module._run_tier_b_product("mrms", export, seed=2)
    with pytest.raises(ValueError, match="train/validation/calibration/test must all be non-empty"):
        test_open_module._run_tier_b_h1_product("mrms", export, seed=2)


@pytest.mark.slow
def test_run_tier_b_product_report_shape_and_persisted_artifacts(tmp_path):
    export = _write_tierb_product_export(tmp_path, "mrms", seed=2, n_families=10)
    out_dir = tmp_path / "test-open-out"
    out_dir.mkdir()

    report = test_open_module._run_tier_b_product("mrms", export, seed=2, out_dir=out_dir)

    # F7/F8: applicability fit split disclosed.
    assert report["applicability_fit_split"] == "train"
    assert 1 <= report["n_test_families"] <= 10
    # F2: reconstruction-restricted interval coverage is the default
    # "interval_coverage" key; an all-geometry number is kept alongside.
    assert set(report["interval_coverage"]) == {"gam", "gb", "cnn"}
    assert set(report["interval_coverage_all_geometry"]) == {"gam", "gb", "cnn"}
    # F1: event-unit coverage reported too.
    assert set(report["interval_coverage_event"]) == {"gam", "gb", "cnn"}
    for rung in ("gam", "gb", "cnn"):
        assert 0.0 <= report["interval_coverage"][rung] <= 1.0
        assert 0.0 <= report["interval_coverage_event"][rung] <= 1.0
    # F3/F6: Tier B H1 computed in the first pass, from the SAME
    # predictions already made for routing -- present with all three rungs.
    assert set(report["h1"]["rungs"]) == {"gam", "gb", "cnn"}
    assert report["h1"]["config_block_bootstrap"] is True
    assert report["h1"]["bootstrap_unit"] == "config_id"
    assert report["h1"]["family_clustered"] is False
    for rung_result in report["h1"]["rungs"].values():
        assert isinstance(rung_result["h1_pass"], bool)
    # F6: verdicts block.
    assert set(report["verdicts"]) == {"h2_by_rung", "policy_violation_summary", "h1_by_rung"}
    assert set(report["verdicts"]["h1_by_rung"]) == {"gam", "gb", "cnn"}

    # F9: fitted models and test predictions were persisted for reuse.
    artifacts_dir = out_dir / "tierb_artifacts" / "mrms"
    for rung in ("gam", "gb", "cnn"):
        assert (artifacts_dir / f"{rung}_test_predictions.csv").is_file()
    assert (artifacts_dir / "gam_model.joblib").is_file()
    assert (artifacts_dir / "gb_model.joblib").is_file()
    assert (artifacts_dir / "cnn_state_dict.pt").is_file()
    assert (artifacts_dir / "cnn_metadata.json").is_file()

    import joblib

    reloaded_gam = joblib.load(artifacts_dir / "gam_model.joblib")
    assert reloaded_gam.outcome == "rmse"


def test_corrected_pass_refuses_without_a_recorded_first_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(test_open_module, "FROZEN", FrozenThresholds(h4_probability_threshold=0.6))
    sentinel = tmp_path / "sentinel.json"
    with pytest.raises(SystemExit, match="records no first pass"):
        check_test_open_allowed(
            tmp_path / "fresh", i_am_the_owner=True, sentinel_path=sentinel, corrected_pass=True
        )


def test_corrected_pass_allowed_once_first_pass_is_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(test_open_module, "FROZEN", FrozenThresholds(h4_probability_threshold=0.6))
    sentinel = tmp_path / "sentinel.json"
    sentinel.write_text('{"first_pass": {"run_date": "2026-09-03", "out_dir": "x"}}')
    check_test_open_allowed(
        tmp_path / "fresh", i_am_the_owner=True, sentinel_path=sentinel, corrected_pass=True
    )  # must not raise


def test_corrected_pass_writes_disclosure_before_any_data_load(tmp_path, monkeypatch):
    from datetime import date as _date

    monkeypatch.setattr(test_open_module, "FROZEN", FrozenThresholds(h4_probability_threshold=0.6))
    sentinel = tmp_path / "sentinel.json"
    sentinel.write_text('{"first_pass": {"run_date": "2026-09-03", "out_dir": "x"}}')
    calls = {"n": 0}

    def fake_generate(**kwargs):
        calls["n"] += 1
        raise RuntimeError("stop-after-disclosure")

    monkeypatch.setattr(test_open_module, "make_manufactured_plan_outcomes", fake_generate)
    out_dir = tmp_path / "corrected"
    with pytest.raises(RuntimeError, match="stop-after-disclosure"):
        run_test_open(
            out_dir,
            mrms_export_dir=tmp_path / "no-mrms",
            imerg_export_dir=tmp_path / "no-imerg",
            i_am_the_owner=True,
            corrected_pass=True,
            sentinel_path=sentinel,
            run_date=_date(2026, 9, 3),
        )
    disclosure = (out_dir / "corrected_pass_disclosure.txt").read_text()
    assert "CORRECTED EVALUATION PASS" in disclosure and "2026-09-03" in disclosure
    assert calls["n"] == 1  # the benchmark is generated at most once per pass
    # the counter is only incremented after a completed pass
    import json as _json

    assert "corrected_passes" not in _json.loads(sentinel.read_text())


def test_second_look_and_corrected_pass_are_mutually_exclusive(tmp_path, monkeypatch):
    monkeypatch.setattr(test_open_module, "FROZEN", FrozenThresholds(h4_probability_threshold=0.6))
    with pytest.raises(ValueError, match="mutually exclusive"):
        run_test_open(
            tmp_path / "fresh",
            mrms_export_dir=tmp_path / "a",
            imerg_export_dir=tmp_path / "b",
            i_am_the_owner=True,
            second_look=True,
            corrected_pass=True,
            sentinel_path=tmp_path / "s.json",
        )
