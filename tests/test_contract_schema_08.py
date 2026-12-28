"""Schema 0.8 data contract tests: 6-class enum, coarsening, projected CRS, and sharded stores.

Pins Wave-1 Issue #9 requirements while asserting that Schema 0.6/0.7 Study 1
invariants remain strict and unbroken.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import xarray as xr
from pyproj import CRS

from terraroute.data.contract import (
    BLOCK_DEFECT_PREFIX,
    BLOCK_VALID_AREA_PREFIX,
    LABEL_COLUMNS,
    LABEL_COLUMNS_08,
    LEGACY_SEMANTICS_TO_QUANTITY_CLASS,
    MAX_ESTATE_OBJECTS,
    OPERATION_DIRECTIONS,
    QUANTITY_CLASSES,
    SCHEMA_08_EXTRA_COLUMNS,
    SEMANTICS_VALUES,
    SUPPORTED_SCHEMA_VERSIONS,
    ContractError,
    SweepExportReader,
    SweepManifest,
    label_columns_for_version,
    labels_arrow_schema,
    normalize_quantity_class,
    read_labels,
    read_labels_parquet,
    validate_crs,
    validate_labels_schema,
    validate_labels_values,
    validate_pair_dataset,
    write_labels,
    write_labels_parquet,
)

HRRR_LCC_PROJ = (
    "+proj=lcc +lat_1=38.5 +lat_2=38.5 +lat_0=38.5 +lon_0=-97.5 "
    "+x_0=0 +y_0=0 +R=6371229 +units=m +no_defs +nadgrids=@null"
)
ALBERS_WKT = CRS.from_epsg(5070).to_wkt()


def _row_08(
    config_id: str,
    method: str,
    *,
    semantics: str = "flux_extensive",
    operation_direction: str = "coarsening",
    src_crs: str = "EPSG:4326",
    dst_crs: str = "EPSG:4326",
    src_datum: str = "WGS84",
    dst_datum: str = "WGS84",
    scale_src: float = 2.5,
    nrmse: float = 0.04,
    wall_time_ms: float = 1.2,
    peak_rss_mb: float = 128.0,
    vector_rmse: float = float("nan"),
    vector_curl_rmse: float = float("nan"),
    vector_divergence_rmse: float = float("nan"),
) -> dict[str, object]:
    values: dict[str, object] = {}
    for name, kind in LABEL_COLUMNS_08.items():
        values[name] = {"str": "x", "float": 0.5, "int": 0}[kind]
    values.update(
        config_id=config_id,
        sweep_id="wave1-test",
        semantics=semantics,
        method=method,
        method_params=json.dumps({"engine": "esmf", "method": "conservative_normed"}),
        reference_provenance="product-self-reference",
        device="cpu",
        accuracy_discrimination="discriminating",
        scale_src=scale_src,
        nrmse=nrmse,
        wall_time_ms=wall_time_ms,
        peak_rss_mb=peak_rss_mb,
        src_crs=src_crs,
        dst_crs=dst_crs,
        src_datum=src_datum,
        dst_datum=dst_datum,
        operation_direction=operation_direction,
        vector_rmse=vector_rmse,
        vector_curl_rmse=vector_curl_rmse,
        vector_divergence_rmse=vector_divergence_rmse,
    )
    return values


def _labels_08(rows: list[dict[str, object]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=list(LABEL_COLUMNS_08))
    for name, kind in LABEL_COLUMNS_08.items():
        if kind == "float":
            frame[name] = frame[name].astype(np.float64)
        elif kind == "int":
            frame[name] = frame[name].astype(np.int64)
    return frame


def _bounds(edges: np.ndarray) -> np.ndarray:
    return np.column_stack((edges[:-1], edges[1:]))


def _coarsening_pair(
    config_id: str,
    factor: int = 2,
    *,
    semantics: str = "flux_extensive",
    crs: str = "EPSG:4326",
    src_crs: str | None = None,
    dst_crs: str | None = None,
) -> xr.Dataset:
    ny_dst, nx_dst = 4, 4
    ny_src, nx_src = ny_dst * factor, nx_dst * factor
    src_edges = np.linspace(0.0, 4.0, ny_src + 1)
    dst_edges = np.linspace(0.0, 4.0, ny_dst + 1)
    attrs: dict[str, object] = {
        "units": "mm",
        "semantics": semantics,
        "crs": crs,
        "config_id": config_id,
        "operation_direction": "coarsening",
    }
    if src_crs is not None:
        attrs["src_crs"] = src_crs
    if dst_crs is not None:
        attrs["dst_crs"] = dst_crs
    return xr.Dataset(
        data_vars={
            "coarse": (("y_src", "x_src"), np.ones((ny_src, nx_src))),
            "baseline": (("y", "x"), np.ones((ny_dst, nx_dst))),
            "fine_truth": (("y", "x"), np.ones((ny_dst, nx_dst))),
            "mask": (("y", "x"), np.ones((ny_dst, nx_dst), dtype=bool)),
            "lat_bounds": (("y", "bounds"), _bounds(dst_edges)),
            "lon_bounds": (("x", "bounds"), _bounds(dst_edges)),
            "lat_src_bounds": (("y_src", "bounds"), _bounds(src_edges)),
            "lon_src_bounds": (("x_src", "bounds"), _bounds(src_edges)),
        },
        coords={
            "lat": ("y", 0.5 * (dst_edges[:-1] + dst_edges[1:])),
            "lon": ("x", 0.5 * (dst_edges[:-1] + dst_edges[1:])),
            "lat_src": ("y_src", 0.5 * (src_edges[:-1] + src_edges[1:])),
            "lon_src": ("x_src", 0.5 * (src_edges[:-1] + src_edges[1:])),
        },
        attrs=attrs,
    )


def test_schema_08_constants_and_backward_compatible_column_sets():
    assert "0.8" in SUPPORTED_SCHEMA_VERSIONS
    assert len(LABEL_COLUMNS) == 35
    assert len(LABEL_COLUMNS_08) == 35 + len(SCHEMA_08_EXTRA_COLUMNS)
    assert labels_arrow_schema("0.7").names == list(LABEL_COLUMNS)
    assert labels_arrow_schema("0.8").names == list(LABEL_COLUMNS_08)
    assert list(label_columns_for_version("0.3")) == [
        c for c in LABEL_COLUMNS if c != "accuracy_discrimination"
    ]
    assert QUANTITY_CLASSES == (
        "smooth_intensive",
        "flux_extensive",
        "cell_total",
        "bounded_fraction",
        "categorical",
        "vector",
    )
    assert MAX_ESTATE_OBJECTS == 500


def test_quantity_class_normalization_maps_legacy_and_preserves_native():
    for q in QUANTITY_CLASSES:
        assert normalize_quantity_class(q) == q
    for legacy, canonical in LEGACY_SEMANTICS_TO_QUANTITY_CLASS.items():
        assert normalize_quantity_class(legacy) == canonical
    assert set(LEGACY_SEMANTICS_TO_QUANTITY_CLASS) == set(SEMANTICS_VALUES)
    with pytest.raises(ContractError, match="invalid quantity class"):
        normalize_quantity_class("nonexistent_class")


@pytest.mark.parametrize("qclass", QUANTITY_CLASSES)
def test_schema_08_accepts_every_quantity_class(qclass):
    df = _labels_08([_row_08("case-1", "conservative", semantics=qclass)])
    validate_labels_values(df, schema_version="0.8")


@pytest.mark.parametrize("legacy", ["intensive", "extensive"])
def test_schema_08_rejects_legacy_semantics_while_schema_07_rejects_new_classes(legacy):
    df_08 = _labels_08([_row_08("case-1", "conservative", semantics=legacy)])
    with pytest.raises(ContractError, match="semantics"):
        validate_labels_values(df_08, schema_version="0.8")

    # Study 1 0.7 still rejects the new 0.8 quantity names.
    row_07 = {k: v for k, v in _row_08("case-1", "conservative").items() if k in LABEL_COLUMNS}
    df_07 = pd.DataFrame([row_07], columns=list(LABEL_COLUMNS))
    with pytest.raises(ContractError, match="semantics"):
        validate_labels_values(df_07, schema_version="0.7")


@pytest.mark.parametrize(
    "crs_str", ["EPSG:4326", "EPSG:3411", "EPSG:5070", HRRR_LCC_PROJ, ALBERS_WKT]
)
def test_validate_crs_accepts_epsg_proj_and_wkt(crs_str):
    parsed = validate_crs(crs_str)
    assert isinstance(parsed, CRS)


@pytest.mark.parametrize("bad_crs", ["", "   ", "NOT_A_VALID_CRS:99999", None, 4326])
def test_validate_crs_rejects_malformed_inputs(bad_crs):
    with pytest.raises(ContractError, match="invalid CRS"):
        validate_crs(bad_crs)


def test_schema_08_labels_validate_telemetry_scale_crs_and_direction():
    base = _row_08(
        "case-1",
        "bilinear",
        src_crs=HRRR_LCC_PROJ,
        dst_crs=ALBERS_WKT,
        src_datum="NCEP_sphere_6371229",
        dst_datum="NAD83",
        operation_direction="coarsening",
    )
    validate_labels_values(_labels_08([base]), schema_version="0.8")

    for bad_field, bad_value, pattern in [
        ("scale_src", 0.0, "scale_src"),
        ("scale_src", -1.0, "scale_src"),
        ("scale_src", float("nan"), "scale_src"),
        ("nrmse", -0.01, "nrmse"),
        ("wall_time_ms", -0.5, "wall_time_ms"),
        ("peak_rss_mb", float("inf"), "peak_rss_mb"),
        ("vector_rmse", -0.1, "vector_rmse"),
        ("src_crs", "BAD_CRS", "src_crs"),
        ("dst_crs", "", "dst_crs"),
        ("src_datum", " ", "src_datum"),
        ("operation_direction", "upside_down", "operation_direction"),
    ]:
        mutated = dict(base)
        mutated[bad_field] = bad_value
        with pytest.raises(ContractError, match=pattern):
            validate_labels_values(_labels_08([mutated]), schema_version="0.8")


@pytest.mark.parametrize("factor", [2, 4, 8])
def test_schema_08_lifts_coarsening_ban_while_schema_07_still_rejects_it(factor):
    pair_08 = _coarsening_pair(f"coarsen-f{factor}", factor=factor, semantics="flux_extensive")
    validate_pair_dataset(pair_08, f"coarsen-f{factor}", schema_version="0.8")

    pair_07 = _coarsening_pair(f"coarsen-f{factor}", factor=factor, semantics="extensive")
    with pytest.raises(ContractError, match="not coarser"):
        validate_pair_dataset(pair_07, f"coarsen-f{factor}", schema_version="0.7")


def test_schema_08_accepts_projected_crs_and_2d_target_coords_while_07_rejects_non_4326():
    pair_08 = _coarsening_pair(
        "hrrr-lcc",
        factor=2,
        semantics="vector",
        crs=HRRR_LCC_PROJ,
        src_crs=HRRR_LCC_PROJ,
        dst_crs=ALBERS_WKT,
    )
    validate_pair_dataset(pair_08, "hrrr-lcc", schema_version="0.8")

    # 2-D projected target lat/lon coords are accepted in 0.8.
    lat2d = np.broadcast_to(pair_08["lat"].values[:, None], (4, 4)).copy()
    lon2d = np.broadcast_to(pair_08["lon"].values[None, :], (4, 4)).copy()
    projected_2d = pair_08.assign_coords(lat=(("y", "x"), lat2d), lon=(("y", "x"), lon2d))
    validate_pair_dataset(projected_2d, "hrrr-lcc-2d", schema_version="0.8")

    # Study 1 0.7 still rejects non-EPSG:4326.
    pair_07 = _coarsening_pair("bad-crs-07", factor=1, semantics="extensive", crs=HRRR_LCC_PROJ)
    with pytest.raises(ContractError, match="EPSG:4326"):
        validate_pair_dataset(pair_07, "bad-crs-07", schema_version="0.7")


def test_schema_08_labels_round_trip_arrow_and_sharded_parquet(tmp_path):
    rows = [
        _row_08("case-1", m, operation_direction=d)
        for m, d in zip(
            ("nearest", "bilinear", "conservative"),
            ("coarsening", "refinement", "same_scale_shift"),
            strict=True,
        )
    ]
    df = _labels_08(rows)

    arrow_path = tmp_path / "labels.arrow"
    write_labels(df, arrow_path, schema_version="0.8")
    back_arrow = read_labels(arrow_path)  # auto-detects 0.8
    assert list(back_arrow.columns) == list(LABEL_COLUMNS_08)
    assert len(back_arrow) == 3

    with pytest.raises(ContractError, match="unexpected extra column"):
        read_labels(arrow_path, schema_version="0.7")

    parquet_dir = tmp_path / "labels"
    parquet_dir.mkdir()
    write_labels_parquet(
        df.iloc[:2].reset_index(drop=True), parquet_dir / "part-00000.parquet", "0.8"
    )
    write_labels_parquet(
        df.iloc[2:].reset_index(drop=True), parquet_dir / "part-00001.parquet", "0.8"
    )
    back_pq = read_labels_parquet(parquet_dir)
    assert len(back_pq) == 3
    assert set(back_pq["operation_direction"]) <= set(OPERATION_DIRECTIONS)


def test_schema_08_sharded_export_reader_validates_and_loads_pairs(tmp_path):
    export = tmp_path / "sharded-export"
    (export / "labels").mkdir(parents=True)
    (export / "pairs").mkdir(parents=True)

    rows = [
        _row_08(
            "c-2x",
            m,
            operation_direction="coarsening",
            src_crs=HRRR_LCC_PROJ,
            dst_crs=HRRR_LCC_PROJ,
        )
        for m in ("nearest", "bilinear", "conservative")
    ] + [
        _row_08(
            "c-4x",
            m,
            operation_direction="coarsening",
            src_crs="EPSG:3411",
            dst_crs="EPSG:3411",
        )
        for m in ("nearest", "bilinear", "conservative")
    ]
    df = _labels_08(rows)
    write_labels_parquet(
        df.iloc[:3].reset_index(drop=True),
        export / "labels" / "part-00000.parquet",
        "0.8",
    )
    write_labels_parquet(
        df.iloc[3:].reset_index(drop=True),
        export / "labels" / "part-00001.parquet",
        "0.8",
    )

    shard = export / "pairs" / "shard-00000.nc"
    _coarsening_pair("c-2x", factor=2, crs=HRRR_LCC_PROJ).to_netcdf(
        shard, engine="h5netcdf", group="c-2x", mode="w"
    )
    _coarsening_pair("c-4x", factor=4, crs="EPSG:3411").to_netcdf(
        shard, engine="h5netcdf", group="c-4x", mode="a"
    )
    (export / "pairs" / "index.json").write_text(
        json.dumps(
            {
                "c-2x": {"shard": "shard-00000.nc", "group": "c-2x", "format": "h5netcdf"},
                "c-4x": {"shard": "shard-00000.nc", "group": "c-4x", "format": "h5netcdf"},
            }
        )
    )
    manifest = SweepManifest(
        sweep_id="wave1-test",
        created_at=datetime.now(UTC),
        engine_version="xesmf 0.9.2; esmpy 8.9.1",
        schema_version="0.8",
        platform="test",
        provenance={"generator": "test", "seed": 0, "suite_digest": "0" * 64},
        n_configs=2,
        n_methods=3,
        n_label_rows=6,
        storage_format="sharded-parquet-nc",
        n_label_shards=2,
        n_pair_shards=1,
    )
    (export / "manifest.json").write_text(json.dumps(manifest.model_dump(mode="json")))

    reader = SweepExportReader(export)
    assert reader.manifest.schema_version == "0.8"
    assert reader.manifest.storage_format == "sharded-parquet-nc"
    assert reader.config_ids() == ["c-2x", "c-4x"]
    p2 = reader.load_pair("c-2x")
    p4 = reader.load_pair("c-4x")
    assert p2["coarse"].shape == (8, 8) and p2["fine_truth"].shape == (4, 4)
    assert p4["coarse"].shape == (16, 16) and p4["fine_truth"].shape == (4, 4)

    # Mismatched shard count in manifest fails closed.
    bad_manifest = manifest.model_dump(mode="json")
    bad_manifest["n_label_shards"] = 9
    (export / "manifest.json").write_text(json.dumps(bad_manifest))
    with pytest.raises(ContractError, match="parquet shard"):
        SweepExportReader(export)


def test_schema_08_refuses_missing_block_labels_on_refinement():
    fine_edges = np.linspace(0.0, 4.0, 9)
    coarse_edges = np.linspace(0.0, 4.0, 5)
    ds = xr.Dataset(
        data_vars={
            "coarse": (("y_src", "x_src"), np.ones((4, 4))),
            "baseline": (("y", "x"), np.ones((8, 8))),
            "fine_truth": (("y", "x"), np.ones((8, 8))),
            "mask": (("y", "x"), np.ones((8, 8), dtype=bool)),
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
        attrs={"units": "mm", "semantics": "flux_extensive", "crs": "EPSG:4326"},
    )
    with pytest.raises(ContractError, match=BLOCK_DEFECT_PREFIX):
        validate_pair_dataset(ds, "refine-no-blocks", schema_version="0.8")

    ds[f"{BLOCK_DEFECT_PREFIX}conservative"] = (("y_src", "x_src"), np.zeros((4, 4)))
    ds[f"{BLOCK_VALID_AREA_PREFIX}conservative"] = (("y_src", "x_src"), np.ones((4, 4)))
    validate_pair_dataset(ds, "refine-with-blocks", schema_version="0.8")


def test_validate_labels_schema_rejects_wrong_type_on_schema_08_column():
    fields = [
        (name, pa.string() if name == "scale_src" else labels_arrow_schema("0.8").field(name).type)
        for name in LABEL_COLUMNS_08
    ]
    with pytest.raises(ContractError, match="scale_src"):
        validate_labels_schema(pa.schema(fields), schema_version="0.8")
