"""Tests for Tier B's accuracy/conservation joint-pass screening budgets.

DEFECT 2 (2026-09-02): Tier B's rung-1 evaluation scores ``rmse`` only, even
though both real products are precipitation accumulations (an extensive,
mass-conserving quantity) and every label row already carries
``conservation_defect_rel``. These tests cover the missing conservation-aware
screen: ``TierBBudgets`` defaults, ``add_tierb_accuracy_scale``'s per-config
scale (against a real export written by ``TierBSweepWriter``, with caching),
``add_tierb_joint_pass``'s applicability gating, and
``evaluate_tierb_violations``'s violation-rate accounting.
"""

from __future__ import annotations

from datetime import UTC, datetime
from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pydantic import ValidationError

from terraroute.data.contract import SweepExportReader
from terraroute.data.products.common import TierBEvent, TierBSweepWriter
from terraroute.manufactured import ManufacturedBudgets
from terraroute.tierb_budgets import (
    TIERB_REGISTERED_BUDGETS,
    TierBBudgets,
    add_tierb_accuracy_scale,
    add_tierb_joint_pass,
    load_tierb_pair_arrays,
    product_by_config_from_event_index,
    product_from_config_id,
    registered_budgets_for,
)
from terraroute.tierb_policy import (
    evaluate_tierb_fixed_method_violations,
    evaluate_tierb_violations,
    route_with_applicability,
)


def _field(values: np.ndarray, *, lat0: float = 30.0, lon0: float = -100.0) -> xr.DataArray:
    values = np.asarray(values, dtype=np.float64)
    ny, nx = values.shape
    return xr.DataArray(
        values,
        dims=("lat", "lon"),
        coords={
            "lat": lat0 + 0.25 * (np.arange(ny) + 0.5),
            "lon": lon0 + 0.25 * (np.arange(nx) + 0.5),
        },
        name="precipitation",
    )


def _write_tiny_export(tmp_path) -> str:
    field = _field(
        np.array(
            [
                [0.0, 0.0, 1.0, 2.0],
                [0.0, 1.0, 2.0, 4.0],
                [1.0, 2.0, 4.0, 8.0],
                [2.0, 4.0, 8.0, 16.0],
            ]
        )
    )
    event = TierBEvent(
        product="mrms",
        region="budgets-window",
        timestamp=datetime(2026, 8, 24, tzinfo=UTC),
        geometry="reconstruction",
        field=field,
        units="mm/hr",
        variable="precipitation",
        fetch_identity="https://example.invalid/mrms/budgets-window",
        factor=2,
    )
    export = TierBSweepWriter(
        tmp_path / "budgets-export",
        sweep_id="tierb-budgets-test",
        timing_repeats=1,
    ).write([event])
    return str(export)


def test_tierb_budgets_defaults_mirror_tier_a_manufactured_budgets():
    budgets = TierBBudgets()

    assert budgets.accuracy == pytest.approx(0.02)
    assert budgets.conservation == pytest.approx(0.01)


def test_tierb_budgets_rejects_non_positive_values():
    with pytest.raises(ValidationError):
        TierBBudgets(accuracy=0.0)
    with pytest.raises(ValidationError):
        TierBBudgets(conservation=-0.01)


def test_add_tierb_accuracy_scale_matches_manual_computation_from_fine_truth(tmp_path):
    export = _write_tiny_export(tmp_path)
    reader = SweepExportReader(export)
    estate = reader.labels

    result = add_tierb_accuracy_scale(estate, export)

    assert "reference_scale" in result.columns
    assert "accuracy_error" in result.columns
    assert len(result) == len(estate)

    config_id = estate["config_id"].iloc[0]
    with xr.open_dataset(f"{export}/pairs/{config_id}.nc", engine="h5netcdf") as handle:
        fine_truth = handle["fine_truth"].to_numpy()
        mask = handle["mask"].to_numpy()
    valid = fine_truth[mask & np.isfinite(fine_truth)]
    expected_scale = max(float(np.ptp(valid)), 0.05 * abs(float(valid.mean())), 1e-12)

    rows = result.loc[result["config_id"] == config_id]
    assert rows["reference_scale"].nunique() == 1
    assert float(rows["reference_scale"].iloc[0]) == pytest.approx(expected_scale)
    np.testing.assert_allclose(
        rows["accuracy_error"].to_numpy(),
        rows["rmse"].to_numpy() / expected_scale,
    )


def test_add_tierb_accuracy_scale_opens_each_pair_file_exactly_once(tmp_path, monkeypatch):
    export = _write_tiny_export(tmp_path)
    reader = SweepExportReader(export)
    estate = reader.labels
    # A single config_id exported with 3 method rows (n_methods == 3):
    # caching must collapse those three lookups into one file open.
    assert estate["config_id"].nunique() == 1
    assert len(estate) == 3

    calls: list[str] = []
    real_open_dataset = xr.open_dataset

    def counting_open_dataset(path, *args, **kwargs):
        calls.append(str(path))
        return real_open_dataset(path, *args, **kwargs)

    monkeypatch.setattr(
        "terraroute.tierb_budgets.xr.open_dataset", counting_open_dataset
    )

    add_tierb_accuracy_scale(estate, export)

    assert len(calls) == 1


def test_add_tierb_accuracy_scale_requires_config_id_and_rmse_columns():
    with pytest.raises(ValueError, match="config_id"):
        add_tierb_accuracy_scale(pd.DataFrame({"rmse": [0.1]}), "unused")


def test_add_tierb_joint_pass_flags_accuracy_and_conservation_independently():
    estate = pd.DataFrame(
        [
            # Passes both.
            {
                "config_id": "cfg-pass",
                "semantics": "extensive",
                "accuracy_error": 0.01,
                "conservation_defect_rel": 0.005,
            },
            # Fails accuracy only.
            {
                "config_id": "cfg-accuracy-fail",
                "semantics": "extensive",
                "accuracy_error": 0.05,
                "conservation_defect_rel": 0.005,
            },
            # Fails conservation only.
            {
                "config_id": "cfg-conservation-fail",
                "semantics": "extensive",
                "accuracy_error": 0.01,
                "conservation_defect_rel": 0.5,
            },
            # Fails both.
            {
                "config_id": "cfg-both-fail",
                "semantics": "extensive",
                "accuracy_error": 0.05,
                "conservation_defect_rel": 0.5,
            },
        ]
    )

    result = add_tierb_joint_pass(estate, TierBBudgets())
    by_config = result.set_index("config_id")

    assert bool(by_config.loc["cfg-pass", "joint_pass"]) is True
    assert bool(by_config.loc["cfg-accuracy-fail", "accuracy_pass"]) is False
    assert bool(by_config.loc["cfg-accuracy-fail", "conservation_pass"]) is True
    assert bool(by_config.loc["cfg-accuracy-fail", "joint_pass"]) is False
    assert bool(by_config.loc["cfg-conservation-fail", "accuracy_pass"]) is True
    assert bool(by_config.loc["cfg-conservation-fail", "conservation_pass"]) is False
    assert bool(by_config.loc["cfg-conservation-fail", "joint_pass"]) is False
    assert bool(by_config.loc["cfg-both-fail", "joint_pass"]) is False


def test_add_tierb_joint_pass_conservation_not_applicable_for_non_extensive():
    # A wildly out-of-budget conservation_defect_rel must not fail a
    # non-extensive row -- conservation is only applicable to extensive
    # (mass-conserving) quantities.
    estate = pd.DataFrame(
        [
            {
                "config_id": "cfg-intensive",
                "semantics": "intensive",
                "accuracy_error": 0.01,
                "conservation_defect_rel": 999.0,
            }
        ]
    )

    result = add_tierb_joint_pass(estate, TierBBudgets())

    assert bool(result.loc[0, "conservation_pass"]) is True
    assert bool(result.loc[0, "joint_pass"]) is True


def test_add_tierb_joint_pass_requires_prerequisite_columns():
    with pytest.raises(ValueError, match="joint_pass"):
        add_tierb_joint_pass(pd.DataFrame({"accuracy_error": [0.01]}))


def test_tierb_registered_budgets_values():
    # Registered 2026-09-02 by the owner, before any test split was opened.
    assert TIERB_REGISTERED_BUDGETS["mrms"].accuracy == pytest.approx(0.05)
    assert TIERB_REGISTERED_BUDGETS["mrms"].conservation == pytest.approx(0.01)
    assert TIERB_REGISTERED_BUDGETS["imerg"].accuracy == pytest.approx(0.10)
    assert TIERB_REGISTERED_BUDGETS["imerg"].conservation == pytest.approx(0.01)


def test_product_from_config_id_parses_the_second_token():
    assert (
        product_from_config_id("tierb-mrms-budgets-window-20260824T000000Z-reconstruction-f2")
        == "mrms"
    )
    assert product_from_config_id("tierb-imerg-somewhere-20260101T000000Z-shifted") == "imerg"


def test_product_from_config_id_rejects_non_tierb_ids():
    with pytest.raises(ValueError, match="tierb"):
        product_from_config_id("not-a-tierb-id")
    with pytest.raises(ValueError, match="tierb"):
        product_from_config_id("")


def test_registered_budgets_for_resolves_per_row_and_rejects_unregistered_products():
    estate = pd.DataFrame(
        {
            "config_id": [
                "tierb-mrms-a-1-reconstruction",
                "tierb-imerg-b-2-reconstruction",
            ]
        }
    )

    resolved = registered_budgets_for(estate)

    assert resolved.iloc[0].accuracy == pytest.approx(0.05)
    assert resolved.iloc[0].conservation == pytest.approx(0.01)
    assert resolved.iloc[1].accuracy == pytest.approx(0.10)
    assert resolved.iloc[1].conservation == pytest.approx(0.01)

    unregistered = pd.DataFrame({"config_id": ["tierb-goes-a-1-reconstruction"]})
    with pytest.raises(ValueError, match="goes"):
        registered_budgets_for(unregistered)


def test_add_tierb_joint_pass_none_budgets_applies_registered_product_budgets():
    estate = pd.DataFrame(
        [
            {
                "config_id": "tierb-mrms-a-1-reconstruction",
                "semantics": "extensive",
                # Fails Tier A's 0.02 budget but passes mrms's registered 0.05.
                "accuracy_error": 0.03,
                "conservation_defect_rel": 0.005,
            },
            {
                "config_id": "tierb-imerg-b-2-reconstruction",
                "semantics": "extensive",
                # Fails mrms's 0.05 budget but passes imerg's registered 0.10.
                "accuracy_error": 0.08,
                "conservation_defect_rel": 0.005,
            },
        ]
    )

    result = add_tierb_joint_pass(estate)
    by_config = result.set_index("config_id")

    assert by_config.loc["tierb-mrms-a-1-reconstruction", "accuracy_budget"] == pytest.approx(0.05)
    assert by_config.loc["tierb-mrms-a-1-reconstruction", "conservation_budget"] == pytest.approx(
        0.01
    )
    assert bool(by_config.loc["tierb-mrms-a-1-reconstruction", "accuracy_pass"]) is True
    assert bool(by_config.loc["tierb-mrms-a-1-reconstruction", "joint_pass"]) is True

    assert by_config.loc["tierb-imerg-b-2-reconstruction", "accuracy_budget"] == pytest.approx(0.10)
    assert by_config.loc["tierb-imerg-b-2-reconstruction", "conservation_budget"] == pytest.approx(
        0.01
    )
    assert bool(by_config.loc["tierb-imerg-b-2-reconstruction", "accuracy_pass"]) is True
    assert bool(by_config.loc["tierb-imerg-b-2-reconstruction", "joint_pass"]) is True


def test_add_tierb_joint_pass_none_budgets_rejects_unregistered_product():
    estate = pd.DataFrame(
        [
            {
                "config_id": "tierb-goes-a-1-reconstruction",
                "semantics": "extensive",
                "accuracy_error": 0.01,
                "conservation_defect_rel": 0.005,
            }
        ]
    )
    with pytest.raises(ValueError, match="goes"):
        add_tierb_joint_pass(estate)


def test_add_tierb_joint_pass_explicit_budgets_still_records_applied_budget_columns():
    # The explicit-budgets path (calibration sensitivity sweeps) must keep
    # working and must also record the applied budget for auditability.
    estate = pd.DataFrame(
        [
            {
                "config_id": "tierb-mrms-a-1-reconstruction",
                "semantics": "extensive",
                "accuracy_error": 0.015,
                "conservation_defect_rel": 0.005,
            }
        ]
    )

    result = add_tierb_joint_pass(estate, TierBBudgets(accuracy=0.02, conservation=0.01))

    assert result.loc[0, "accuracy_budget"] == pytest.approx(0.02)
    assert result.loc[0, "conservation_budget"] == pytest.approx(0.01)
    assert bool(result.loc[0, "joint_pass"]) is True


def _violation_row(config_id, method, resolution_ratio, *, accuracy_pass, conservation_pass):
    return {
        "config_id": config_id,
        "method": method,
        "resolution_ratio": resolution_ratio,
        "accuracy_pass": accuracy_pass,
        "conservation_pass": conservation_pass,
        "joint_pass": accuracy_pass and conservation_pass,
    }


def _three_config_violation_estate() -> pd.DataFrame:
    # cfg-1: chosen (bilinear) fails, but nearest passes -> avoidable.
    # cfg-2: chosen (conservative) passes -> no violation.
    # cfg-3: chosen (nearest) fails and every candidate fails -> unavoidable.
    rows = [
        _violation_row("cfg-1", "nearest", 2.0, accuracy_pass=True, conservation_pass=True),
        _violation_row("cfg-1", "bilinear", 2.0, accuracy_pass=False, conservation_pass=True),
        _violation_row("cfg-1", "conservative", 2.0, accuracy_pass=True, conservation_pass=False),
        _violation_row("cfg-2", "nearest", 2.0, accuracy_pass=False, conservation_pass=True),
        _violation_row("cfg-2", "bilinear", 2.0, accuracy_pass=False, conservation_pass=False),
        _violation_row("cfg-2", "conservative", 2.0, accuracy_pass=True, conservation_pass=True),
        _violation_row("cfg-3", "nearest", 2.0, accuracy_pass=False, conservation_pass=True),
        _violation_row("cfg-3", "bilinear", 2.0, accuracy_pass=True, conservation_pass=False),
        _violation_row("cfg-3", "conservative", 2.0, accuracy_pass=False, conservation_pass=False),
    ]
    return pd.DataFrame(rows)


def test_evaluate_tierb_violations_scores_a_known_hand_built_estate():
    estate = _three_config_violation_estate()
    chosen = pd.Series({"cfg-1": "bilinear", "cfg-2": "conservative", "cfg-3": "nearest"})

    result = evaluate_tierb_violations(estate, chosen)

    assert result["n_configs"] == 3
    # Chosen rows: cfg-1/bilinear fails, cfg-2/conservative passes,
    # cfg-3/nearest fails -> 2/3 violate.
    assert result["violation_rate"] == pytest.approx(2 / 3)
    # Accuracy failures among chosen rows: cfg-1/bilinear (False),
    # cfg-2/conservative (True), cfg-3/nearest (False) -> 2/3.
    assert result["accuracy_violation_rate"] == pytest.approx(2 / 3)
    # Conservation failures among chosen rows: cfg-1/bilinear (True i.e.
    # passes), cfg-2/conservative (True), cfg-3/nearest (True) -> 0/3.
    assert result["conservation_violation_rate"] == pytest.approx(0.0)
    # Oracle: cfg-1 has a passing candidate (nearest), cfg-2 has a passing
    # candidate (conservative), cfg-3 has none -> 2/3.
    assert result["oracle_pass_rate"] == pytest.approx(2 / 3)
    # Avoidable: chosen fails but oracle passes -> only cfg-1.
    assert result["avoidable_violation_rate"] == pytest.approx(1 / 3)


def test_evaluate_tierb_violations_rejects_missing_budget_columns():
    estate = pd.DataFrame([{"config_id": "cfg-1", "method": "nearest", "resolution_ratio": 2.0}])
    chosen = pd.Series({"cfg-1": "nearest"})

    with pytest.raises(ValueError, match="joint_pass"):
        evaluate_tierb_violations(estate, chosen)


def test_evaluate_tierb_violations_excludes_shifted_geometry_by_default():
    estate = pd.DataFrame(
        [
            _violation_row(
                "shifted-cfg", "conservative", 1.0, accuracy_pass=True, conservation_pass=True
            ),
            _violation_row(
                "recon-cfg", "nearest", 2.0, accuracy_pass=False, conservation_pass=True
            ),
        ]
    )
    chosen = pd.Series({"shifted-cfg": "conservative", "recon-cfg": "nearest"})

    result = evaluate_tierb_violations(estate, chosen)

    assert result["n_configs"] == 1
    assert result["violation_rate"] == pytest.approx(1.0)


def test_evaluate_tierb_fixed_method_violations_matches_manual_routing():
    estate = _three_config_violation_estate()

    fixed = evaluate_tierb_fixed_method_violations(estate, method="conservative")

    config_ids = estate["config_id"].unique()
    chosen = pd.Series("conservative", index=pd.Index(config_ids, name="config_id"))
    routed = evaluate_tierb_violations(estate, chosen)

    assert fixed == routed
    # conservative rows: cfg-1 fails conservation, cfg-2 passes both,
    # cfg-3 fails both -> 2/3 violate.
    assert fixed["violation_rate"] == pytest.approx(2 / 3)


def test_evaluate_tierb_fixed_method_violations_rejects_an_unmeasured_method():
    estate = _three_config_violation_estate()

    with pytest.raises(ValueError, match="unmeasured-method"):
        evaluate_tierb_fixed_method_violations(estate, method="unmeasured-method")


def test_evaluate_tierb_violations_excludes_abstained_configs_and_reports_coverage():
    estate = _three_config_violation_estate()
    # cfg-2 (which would have passed with "conservative") abstains instead.
    chosen = pd.Series({"cfg-1": "bilinear", "cfg-2": "validate_first", "cfg-3": "nearest"})

    result = evaluate_tierb_violations(estate, chosen)

    assert result["n_configs"] == 2
    assert result["n_routed"] == 2
    assert result["n_abstained"] == 1
    assert result["coverage"] == pytest.approx(2 / 3)
    # Only cfg-1/bilinear (fails) and cfg-3/nearest (fails) remain -> both violate.
    assert result["violation_rate"] == pytest.approx(1.0)


def test_evaluate_tierb_violations_all_method_input_unchanged_with_full_coverage():
    estate = _three_config_violation_estate()
    chosen = pd.Series({"cfg-1": "bilinear", "cfg-2": "conservative", "cfg-3": "nearest"})

    result = evaluate_tierb_violations(estate, chosen)

    assert result["n_configs"] == 3
    assert result["n_routed"] == 3
    assert result["n_abstained"] == 0
    assert result["coverage"] == pytest.approx(1.0)
    # Identical to the pre-abstention values already asserted above.
    assert result["violation_rate"] == pytest.approx(2 / 3)
    assert result["accuracy_violation_rate"] == pytest.approx(2 / 3)
    assert result["conservation_violation_rate"] == pytest.approx(0.0)
    assert result["oracle_pass_rate"] == pytest.approx(2 / 3)
    assert result["avoidable_violation_rate"] == pytest.approx(1 / 3)


def test_route_with_applicability_abstention_flows_into_evaluate_tierb_violations():
    estate = _three_config_violation_estate()
    chosen = pd.Series({"cfg-1": "bilinear", "cfg-2": "conservative", "cfg-3": "nearest"})
    scores = pd.DataFrame({"config_id": ["cfg-2"], "applicability": ["low"]})

    routed = route_with_applicability(chosen, scores)
    result = evaluate_tierb_violations(estate, routed)

    assert routed["cfg-2"] == "validate_first"
    assert routed["cfg-1"] == "bilinear"
    assert routed["cfg-3"] == "nearest"
    assert result["n_abstained"] == 1
    assert result["coverage"] == pytest.approx(2 / 3)


# ---------------------------------------------------------------------------
# Fable review item 10, 2026-09-03: immutability of the frozen budget types,
# and TIERB_REGISTERED_BUDGETS as a MappingProxyType.
# ---------------------------------------------------------------------------


def test_tierb_budgets_is_immutable():
    budgets = TierBBudgets()
    with pytest.raises(ValidationError):
        budgets.accuracy = 0.5  # type: ignore[misc]


def test_manufactured_budgets_is_immutable():
    budgets = ManufacturedBudgets()
    with pytest.raises(ValidationError):
        budgets.accuracy = 0.5  # type: ignore[misc]


def test_tierb_registered_budgets_is_a_mapping_proxy():
    assert isinstance(TIERB_REGISTERED_BUDGETS, MappingProxyType)
    with pytest.raises(TypeError):
        TIERB_REGISTERED_BUDGETS["mrms"] = TierBBudgets()  # type: ignore[index]


# ---------------------------------------------------------------------------
# Fable review item 3, 2026-09-03: product resolved from event_index.json's
# structured field, not parsed out of config_id text.
# ---------------------------------------------------------------------------


def test_product_by_config_from_event_index_matches_the_writer(tmp_path):
    export = _write_tiny_export(tmp_path)
    labels = SweepExportReader(export).labels

    product_map = product_by_config_from_event_index(export)

    assert set(product_map) == set(labels["config_id"])
    assert all(product == "mrms" for product in product_map.values())


def test_registered_budgets_for_with_export_dir_matches_the_config_id_parser(tmp_path):
    export = _write_tiny_export(tmp_path)
    labels = SweepExportReader(export).labels
    estate = labels.assign(**{"config_id": labels["config_id"]})

    from_ids = registered_budgets_for(estate)
    from_index = registered_budgets_for(estate, export)

    assert (from_ids.reset_index(drop=True) == from_index.reset_index(drop=True)).all()


def test_registered_budgets_for_with_export_dir_rejects_a_missing_config(tmp_path):
    export = _write_tiny_export(tmp_path)
    labels = SweepExportReader(export).labels
    estate = pd.concat(
        [labels, pd.DataFrame({"config_id": ["tierb-mrms-ghost-20260101t000000z-shifted"]})],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="missing product entries"):
        registered_budgets_for(estate, export)


def test_add_tierb_joint_pass_with_export_dir_matches_the_config_id_parser(tmp_path):
    export = _write_tiny_export(tmp_path)
    labels = SweepExportReader(export).labels
    scaled = add_tierb_accuracy_scale(labels, export)

    from_ids = add_tierb_joint_pass(scaled)
    from_index = add_tierb_joint_pass(scaled, export_dir=export)

    pd.testing.assert_series_equal(
        from_ids["joint_pass"].reset_index(drop=True),
        from_index["joint_pass"].reset_index(drop=True),
    )


# ---------------------------------------------------------------------------
# Fable review item 9, 2026-09-03: load_tierb_pair_arrays opens each pair
# file once and hands back fine_truth/mask/coarse together.
# ---------------------------------------------------------------------------


def test_load_tierb_pair_arrays_returns_fine_truth_mask_and_coarse(tmp_path):
    export = _write_tiny_export(tmp_path)
    labels = SweepExportReader(export).labels

    arrays = load_tierb_pair_arrays(export, labels["config_id"])

    assert set(arrays) == set(labels["config_id"].astype(str))
    for entry in arrays.values():
        assert set(entry) == {"fine_truth", "mask", "coarse"}
        assert entry["fine_truth"].dtype == np.float64
        assert entry["mask"].dtype == bool
        assert entry["coarse"].dtype == np.float64


def test_add_tierb_accuracy_scale_with_pair_arrays_matches_the_default_file_read(tmp_path):
    export = _write_tiny_export(tmp_path)
    labels = SweepExportReader(export).labels
    pair_arrays = load_tierb_pair_arrays(export, labels["config_id"])

    from_disk = add_tierb_accuracy_scale(labels, export)
    from_cache = add_tierb_accuracy_scale(labels, export, pair_arrays=pair_arrays)

    pd.testing.assert_series_equal(
        from_disk["accuracy_error"].reset_index(drop=True),
        from_cache["accuracy_error"].reset_index(drop=True),
    )


def test_add_tierb_accuracy_scale_with_pair_arrays_rejects_a_missing_config(tmp_path):
    export = _write_tiny_export(tmp_path)
    labels = SweepExportReader(export).labels

    with pytest.raises(ValueError, match="pair_arrays is missing"):
        add_tierb_accuracy_scale(labels, export, pair_arrays={})
