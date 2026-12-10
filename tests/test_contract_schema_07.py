"""Schema 0.7: the estates' exports on the library operators (notes/estates-spec-2026-11-08.md).

0.7 keeps the 35 label columns, the pair variables and the reader of 0.6. It
adds spherical-box areas in km2 on the block labels, an ``area_model`` pair
attribute, engine policies in ``method_params`` and analytic provenance on
Tier A rows. These tests pin that the contract accepts the new version with
those contents and still reads 0.6 as before.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from terraroute.data.contract import (
    BLOCK_DEFECT_PREFIX,
    BLOCK_VALID_AREA_PREFIX,
    LABEL_COLUMNS,
    SUPPORTED_SCHEMA_VERSIONS,
    ContractError,
    SweepExportReader,
    SweepManifest,
    labels_arrow_schema,
    read_labels,
    validate_pair_dataset,
    write_labels,
)


def _row(config_id: str, method: str, provenance: str) -> dict[str, object]:
    values: dict[str, object] = {}
    for name, kind in LABEL_COLUMNS.items():
        values[name] = {"str": "x", "float": 0.5, "int": 0}[kind]
    values.update(
        config_id=config_id,
        sweep_id="estates-test",
        semantics="extensive",
        method=method,
        method_params=json.dumps({"engine": "esmf", "method": "conservative_normed"}),
        reference_provenance=provenance,
        device="cpu",
        accuracy_discrimination="discriminating",
    )
    return values


def _labels(provenance: str) -> pd.DataFrame:
    rows = [
        _row("case-1", method, provenance) for method in ("nearest", "bilinear", "conservative")
    ]
    frame = pd.DataFrame(rows, columns=list(LABEL_COLUMNS))
    for name, kind in LABEL_COLUMNS.items():
        if kind == "float":
            frame[name] = frame[name].astype(np.float64)
        elif kind == "int":
            frame[name] = frame[name].astype(np.int64)
    return frame


def _bounds(edges: np.ndarray) -> np.ndarray:
    return np.column_stack((edges[:-1], edges[1:]))


def _unnested_pair(config_id: str, *, area_units: str) -> xr.Dataset:
    """A 3-cell source over a 4-cell target on each axis, with km2 block labels."""
    fine_edges = np.linspace(0.0, 1.0, 5)
    coarse_edges = np.linspace(0.0, 1.0, 4)
    fine = np.arange(16, dtype=float).reshape(4, 4)
    coarse = np.ones((3, 3))
    ds = xr.Dataset(
        data_vars={
            "coarse": (("y_src", "x_src"), coarse),
            "baseline": (("y", "x"), fine),
            "fine_truth": (("y", "x"), fine),
            "mask": (("y", "x"), np.ones((4, 4), dtype=bool)),
            "lat_bounds": (("y", "bounds"), _bounds(fine_edges)),
            "lon_bounds": (("x", "bounds"), _bounds(fine_edges)),
            "lat_src_bounds": (("y_src", "bounds"), _bounds(coarse_edges)),
            "lon_src_bounds": (("x_src", "bounds"), _bounds(coarse_edges)),
        },
        coords={
            "lat": ("y", 0.5 * (fine_edges[:-1] + fine_edges[1:])),
            "lon": ("x", 0.5 * (fine_edges[:-1] + fine_edges[1:])),
            "lat_src": ("y_src", 0.5 * (coarse_edges[:-1] + coarse_edges[1:])),
            "lon_src": ("x_src", 0.5 * (coarse_edges[:-1] + coarse_edges[1:])),
        },
        attrs={
            "units": "mm",
            "semantics": "extensive",
            "crs": "EPSG:4326",
            "config_id": config_id,
            "area_model": "spherical-box",
        },
    )
    for method in ("nearest", "bilinear", "conservative"):
        ds[f"{BLOCK_DEFECT_PREFIX}{method}"] = (("y_src", "x_src"), np.zeros((3, 3)))
        ds[f"{BLOCK_VALID_AREA_PREFIX}{method}"] = (
            ("y_src", "x_src"),
            np.full((3, 3), 1234.5),
            {"units": area_units},
        )
    return ds


def test_schema_07_is_supported_and_keeps_the_35_columns():
    assert "0.7" in SUPPORTED_SCHEMA_VERSIONS
    assert labels_arrow_schema("0.7").names == list(LABEL_COLUMNS)
    assert len(LABEL_COLUMNS) == 35


@pytest.mark.parametrize("provenance", ["analytic-cell-average", "product-self-reference"])
def test_schema_07_labels_round_trip_with_both_estate_provenances(tmp_path, provenance):
    path = tmp_path / "labels.arrow"
    write_labels(_labels(provenance), path, schema_version="0.7")
    frame = read_labels(path, schema_version="0.7")
    assert set(frame["reference_provenance"]) == {provenance}
    assert json.loads(frame["method_params"].iloc[0])["engine"] == "esmf"


def test_schema_07_accepts_km2_block_areas_and_the_area_model_attribute():
    pair = _unnested_pair("case-1", area_units="km2")
    validate_pair_dataset(pair, "case-1", schema_version="0.7")
    assert pair.attrs["area_model"] == "spherical-box"


def test_schema_07_export_reads_back_through_the_reader(tmp_path):
    export = tmp_path / "export"
    (export / "pairs").mkdir(parents=True)
    labels = _labels("analytic-cell-average")
    write_labels(labels, export / "labels.arrow", schema_version="0.7")
    _unnested_pair("case-1", area_units="km2").to_netcdf(
        export / "pairs" / "case-1.nc", engine="h5netcdf"
    )
    manifest = SweepManifest(
        sweep_id="estates-test",
        created_at=datetime.now(UTC),
        engine_version="xesmf 0.9.2; esmpy 8.9.1",
        schema_version="0.7",
        platform="test",
        provenance={"generator": "test", "seed": 0, "suite_digest": "0" * 64},
        n_configs=1,
        n_methods=3,
        n_label_rows=3,
    )
    (export / "manifest.json").write_text(json.dumps(manifest.model_dump(mode="json")))
    reader = SweepExportReader(export)
    assert reader.manifest.schema_version == "0.7"
    _, pair = next(iter(reader.iter_pairs()))
    assert pair[f"{BLOCK_VALID_AREA_PREFIX}conservative"].attrs["units"] == "km2"


def test_schema_06_still_reads_and_still_refuses_a_typo(tmp_path):
    path = tmp_path / "labels.arrow"
    write_labels(_labels("product-self-reference"), path, schema_version="0.6")
    assert len(read_labels(path, schema_version="0.6")) == 3
    with pytest.raises(ContractError, match="not supported"):
        read_labels(path, schema_version="0.07")
