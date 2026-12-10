"""Tests for loading a real Tier B export as a modeling-ready frame (M3)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from terraroute.data.family_split import (
    freeze_family_split,
    read_event_index,
    tierb_family_key,
    write_split_assignments,
)
from terraroute.data.products.common import TierBEvent, TierBSweepWriter
from terraroute.tierb_data import (
    TIERB_CATEGORICAL_FEATURES,
    TIERB_NUMERIC_FEATURES,
    TIERB_OUTCOMES,
    load_tierb_estate,
)


def _field(values: np.ndarray, *, lat0: float, lon0: float) -> xr.DataArray:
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


def _write_real_shaped_export(tmp_path, *, n_families: int = 6) -> str:
    """Build a small real (not vacuous-only) export spanning several
    families, with a real event_index.json and a real frozen split --
    everything load_tierb_estate actually depends on, not a hand-built
    DataFrame standing in for it.
    """

    regions = ("southern-plains", "gulf-coast", "pacific-northwest")
    months = (1, 4, 7, 10)  # one per season
    events = []
    family_count = 0
    for region_index, region in enumerate(regions):
        for month in months:
            if family_count >= n_families:
                break
            field = _field(
                np.array(
                    [
                        [0.0, 0.0, 1.0, 2.0],
                        [0.0, 1.0, 2.0, 4.0],
                        [1.0, 2.0, 4.0, 8.0],
                        [2.0, 4.0, 8.0, 16.0],
                    ]
                ),
                lat0=30.0 + region_index * 10.0,
                lon0=-100.0 + region_index * 10.0,
            )
            events.append(
                TierBEvent(
                    product="mrms",
                    region=region,
                    timestamp=datetime(2025, month, 10, tzinfo=UTC),
                    geometry="shifted",
                    field=field,
                    units="mm",
                    variable="precipitation",
                    fetch_identity=f"https://example.invalid/mrms/{region}/{month}",
                )
            )
            family_count += 1

    export = TierBSweepWriter(
        tmp_path / "tierb-export",
        sweep_id="tierb-model-data-test",
        timing_repeats=1,
    ).write(events)

    event_index = read_event_index(export)
    family_keys = tierb_family_key(event_index)
    config_ids = list(event_index)
    assignments = freeze_family_split(config_ids, family_keys, seed=0)
    write_split_assignments(assignments, export / "split_assignments.csv")

    return str(export)


def test_load_tierb_estate_returns_a_frame_with_a_split_column(tmp_path):
    export = _write_real_shaped_export(tmp_path)

    frame = load_tierb_estate(export)

    assert "split" in frame.columns
    assert set(frame["split"].dropna()) <= {"train", "calibration", "test"}
    assert frame["split"].notna().all()


def test_load_tierb_estate_drops_vacuous_exact_agreement_rows(tmp_path):
    export = _write_real_shaped_export(tmp_path)

    frame = load_tierb_estate(export)

    assert "vacuous-exact-agreement" not in set(frame["accuracy_discrimination"])
    # Shifted geometry marks exactly the conservative method vacuous
    # (data/products/common.py) -- confirm rows were actually removed,
    # not that the column merely never had that value to begin with.
    from terraroute.data.contract import SweepExportReader

    raw = SweepExportReader(export).labels
    assert (raw["accuracy_discrimination"] == "vacuous-exact-agreement").any()
    assert len(frame) < len(raw)


def test_load_tierb_estate_every_feature_and_outcome_column_is_present(tmp_path):
    export = _write_real_shaped_export(tmp_path)

    frame = load_tierb_estate(export)

    for column in (*TIERB_NUMERIC_FEATURES, *TIERB_CATEGORICAL_FEATURES, *TIERB_OUTCOMES):
        assert column in frame.columns, column


def test_load_tierb_estate_numeric_features_have_no_nulls(tmp_path):
    # Every TIERB_NUMERIC_FEATURES column is finite by construction: the 7
    # geometry columns via data/contract.py's own _REQUIRED_FINITE
    # validation, and mask_fraction/gradient_p50/gradient_p95/
    # variogram_range_km/zero_fraction/value_discreteness because
    # compute_field_features (data/products/common.py) always returns
    # plain floats, never None -- unlike conservation_defect_rel
    # (a TIERB_OUTCOMES column), which the schema permits to be null.
    export = _write_real_shaped_export(tmp_path)

    frame = load_tierb_estate(export)

    assert not frame[TIERB_NUMERIC_FEATURES].isna().any().any()


def test_load_tierb_estate_excludes_test_rows_by_default(tmp_path):
    # Fable ruling (2026-08-29), following the rung 1 test-split incident:
    # the safe path must be the default, not something every caller has
    # to remember. Real fixture has real test-split rows (freeze_family_split
    # always produces all three buckets given enough families here), so
    # this actually exercises removal, not an estate that never had any.
    export = _write_real_shaped_export(tmp_path)

    from terraroute.data.contract import SweepExportReader

    raw = SweepExportReader(export).labels
    assignments = pd.read_csv(f"{export}/split_assignments.csv")
    assert (assignments["split"] == "test").any(), (
        "fixture must include a real test split to test exclusion"
    )

    frame = load_tierb_estate(export)

    assert "test" not in set(frame["split"])
    assert len(frame) < len(raw)


def test_load_tierb_estate_include_test_true_returns_test_rows(tmp_path):
    export = _write_real_shaped_export(tmp_path)

    frame = load_tierb_estate(export, include_test=True)

    assert "test" in set(frame["split"])


def test_load_tierb_estate_raises_on_a_missing_split_file(tmp_path):
    export = _write_real_shaped_export(tmp_path)
    (tmp_path / "tierb-export" / "split_assignments.csv").unlink()

    with pytest.raises(FileNotFoundError):
        load_tierb_estate(export)


def test_load_tierb_estate_raises_on_a_stale_split_missing_a_config(tmp_path):
    export = _write_real_shaped_export(tmp_path)
    path = tmp_path / "tierb-export" / "split_assignments.csv"
    stale = pd.read_csv(path).iloc[1:]  # drop one config's assignment
    stale.to_csv(path, index=False)

    with pytest.raises(ValueError, match="no split assignment"):
        load_tierb_estate(export)


def test_load_tierb_estate_split_file_reads_a_differently_named_sidecar(tmp_path):
    export = _write_real_shaped_export(tmp_path)
    export_dir = tmp_path / "tierb-export"
    default_path = export_dir / "split_assignments.csv"
    alternate_path = export_dir / "split_assignments.frozen-2026-08-28.csv"
    alternate_path.write_text(default_path.read_text())
    default_path.unlink()

    with pytest.raises(FileNotFoundError):
        load_tierb_estate(export)  # default filename is now gone

    frame = load_tierb_estate(export, split_file="split_assignments.frozen-2026-08-28.csv")
    assert "split" in frame.columns
    assert frame["split"].notna().all()


def test_load_tierb_estate_passes_through_a_validation_split_bucket(tmp_path):
    export = _write_real_shaped_export(tmp_path)
    export_dir = tmp_path / "tierb-export"
    path = export_dir / "split_assignments.csv"
    assignments = pd.read_csv(path)
    train_index = assignments.index[assignments["split"] == "train"]
    assert len(train_index) > 0, "fixture must include a real train row to relabel"
    assignments.loc[train_index[0], "split"] = "validation"
    assignments.to_csv(path, index=False)

    frame = load_tierb_estate(export)

    assert "validation" in set(frame["split"])
    assert "test" not in set(frame["split"])


def test_load_tierb_estate_can_open_a_labels_only_copy_when_asked(tmp_path):
    """The course-safe sample omits pairs/; the reader stays fail-closed by
    default and opens the copy only with the explicit ``require_pairs=False``."""
    import shutil

    from terraroute.data.contract import ContractError, SweepExportReader

    export = Path(_write_real_shaped_export(tmp_path / "export"))
    labels_only = tmp_path / "labels_only"
    shutil.copytree(export, labels_only, ignore=shutil.ignore_patterns("pairs"))
    with pytest.raises(ContractError, match="missing pairs/ directory"):
        SweepExportReader(labels_only)
    estate = load_tierb_estate(labels_only, require_pairs=False)
    assert not estate.empty and "test" not in set(estate["split"])
