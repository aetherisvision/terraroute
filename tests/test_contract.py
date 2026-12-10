"""Contract round-trip and corrupted-export rejection."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import xarray as xr

from terraroute.data.contract import (
    LABEL_COLUMNS,
    SUPPORTED_SCHEMA_VERSIONS,
    ContractError,
    SweepExportReader,
    filter_discriminating_labels,
    is_curvilinear_source,
    read_labels,
    source_cell_latlon,
    validate_pair_dataset,
    write_labels,
)


def _copy_sweep(sweep_dir, tmp_path):
    dst = tmp_path / "sweep_copy"
    shutil.copytree(sweep_dir, dst)
    return dst


def _read_table(path):
    with pa.OSFile(str(path), "rb") as f:
        return pa.ipc.open_file(f).read_all()


def _write_table(table, path):
    with pa.OSFile(str(path), "wb") as sink:
        with pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)


def test_round_trip_validates(sweep_dir):
    reader = SweepExportReader(sweep_dir)
    assert reader.manifest.schema_version == "0.2"
    assert reader.manifest.n_configs == 12
    assert reader.manifest.platform
    assert reader.manifest.provenance.generator == "tests.sweep_fixtures"
    assert reader.manifest.provenance.seed == 0
    assert len(reader.manifest.provenance.suite_digest) == 64  # sha256 hex
    # 0.2 exports have 34 columns (no accuracy_discrimination)
    expected_cols = [c for c in LABEL_COLUMNS if c != "accuracy_discrimination"]
    assert list(reader.labels.columns) == expected_cols
    assert len(reader.labels) == 12 * 3
    assert set(reader.labels["reference_provenance"]) == {"numeric-highres"}

    # labels.arrow really is an Arrow IPC file readable by the raw reader
    table = _read_table(sweep_dir / "labels.arrow")
    assert table.num_rows == 36

    # every pair loads and validates
    for _config_id, ds in reader.iter_pairs():
        assert ds.attrs["crs"] == "EPSG:4326"
        assert ds["mask"].dtype == np.bool_
        ny, nx = ds["fine_truth"].shape
        assert ds["baseline"].shape == (ny, nx)
        assert ny % ds["coarse"].shape[0] == 0


def test_missing_column_rejected(sweep_dir, tmp_path):
    dst = _copy_sweep(sweep_dir, tmp_path)
    table = _read_table(dst / "labels.arrow")
    table = table.drop_columns(["rmse"])
    _write_table(table, dst / "labels.arrow")
    with pytest.raises(ContractError, match="missing column 'rmse'"):
        SweepExportReader(dst)


def test_extra_column_rejected(sweep_dir, tmp_path):
    dst = _copy_sweep(sweep_dir, tmp_path)
    table = _read_table(dst / "labels.arrow")
    table = table.append_column("sneaky", pa.array(np.zeros(table.num_rows)))
    _write_table(table, dst / "labels.arrow")
    with pytest.raises(ContractError, match="unexpected extra column 'sneaky'"):
        SweepExportReader(dst)


def test_wrong_dtype_rejected(sweep_dir, tmp_path):
    dst = _copy_sweep(sweep_dir, tmp_path)
    table = _read_table(dst / "labels.arrow")
    idx = table.schema.get_field_index("nan_bleed_count")
    as_float = table.column("nan_bleed_count").cast(pa.float64())
    table = table.set_column(idx, pa.field("nan_bleed_count", pa.float64()), as_float)
    _write_table(table, dst / "labels.arrow")
    with pytest.raises(ContractError, match="nan_bleed_count.*int-typed"):
        SweepExportReader(dst)


def test_bad_semantics_value_rejected(sweep_dir, tmp_path):
    dst = _copy_sweep(sweep_dir, tmp_path)
    df = read_labels(dst / "labels.arrow", schema_version="0.2")
    df.loc[df.index[0], "semantics"] = "bogus"
    write_labels(df, dst / "labels.arrow")
    with pytest.raises(ContractError, match="invalid semantics"):
        SweepExportReader(dst)


def test_bad_reference_provenance_rejected(sweep_dir, tmp_path):
    dst = _copy_sweep(sweep_dir, tmp_path)
    df = read_labels(dst / "labels.arrow", schema_version="0.2")
    df.loc[df.index[0], "reference_provenance"] = "vibes"
    write_labels(df, dst / "labels.arrow")
    with pytest.raises(ContractError, match="invalid reference_provenance"):
        SweepExportReader(dst)


def test_bad_method_params_json_rejected(sweep_dir, tmp_path):
    dst = _copy_sweep(sweep_dir, tmp_path)
    df = read_labels(dst / "labels.arrow", schema_version="0.2")
    df.loc[df.index[0], "method_params"] = "{not json"
    write_labels(df, dst / "labels.arrow")
    with pytest.raises(ContractError, match="method_params.*not valid JSON"):
        SweepExportReader(dst)


def test_missing_pair_store_rejected(sweep_dir, tmp_path):
    dst = _copy_sweep(sweep_dir, tmp_path)
    victims = sorted((dst / "pairs").glob("*.nc"))
    victims[0].unlink()
    with pytest.raises(ContractError, match="missing pair store"):
        SweepExportReader(dst)


def test_manifest_missing_provenance_rejected(sweep_dir, tmp_path):
    dst = _copy_sweep(sweep_dir, tmp_path)
    manifest = json.loads((dst / "manifest.json").read_text())
    del manifest["provenance"]
    (dst / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ContractError, match="manifest.json failed validation"):
        SweepExportReader(dst)


def test_manifest_wrong_schema_version_rejected(sweep_dir, tmp_path):
    dst = _copy_sweep(sweep_dir, tmp_path)
    manifest = json.loads((dst / "manifest.json").read_text())
    manifest["schema_version"] = "0.1"
    (dst / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ContractError, match="manifest.json failed validation"):
        SweepExportReader(dst)


def test_manifest_count_mismatch_rejected(sweep_dir, tmp_path):
    dst = _copy_sweep(sweep_dir, tmp_path)
    manifest = json.loads((dst / "manifest.json").read_text())
    manifest["n_label_rows"] = 999
    (dst / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ContractError, match="manifest says 999"):
        SweepExportReader(dst)


# --- Schema 0.3 (omni-gridder PR #511 / og#465): curvilinear-source pairs ---


def test_manifest_schema_version_0_3_accepted(sweep_dir, tmp_path):
    """0.2 is not the only accepted version: a 0.2 export re-labeled 0.3 (the
    two differ only in pair coverage / curvilinear source shape, no field
    moved) must still read, proving the union {0.2, 0.3} rather than an
    exact "0.3" pin."""
    dst = _copy_sweep(sweep_dir, tmp_path)
    manifest = json.loads((dst / "manifest.json").read_text())
    manifest["schema_version"] = "0.3"
    (dst / "manifest.json").write_text(json.dumps(manifest))
    reader = SweepExportReader(dst)
    assert reader.manifest.schema_version == "0.3"


# Non-separable: the cross term (j*i) means lat/lon at (j, i) cannot be
# recovered from any single row + single column, so an outer-product
# misread (broadcasting row 0 / column 0) disagrees with the true value at
# every cell where both j > 0 and i > 0.
def _curvilinear_latlon(ny: int, nx: int) -> tuple[np.ndarray, np.ndarray]:
    j = np.arange(ny, dtype=np.float64)[:, None]
    i = np.arange(nx, dtype=np.float64)[None, :]
    lat = 24.9 + 0.31 * j + 0.05 * i + 0.02 * j * i
    lon = -100.1 + 0.02 * j + 0.44 * i - 0.015 * j * i
    return np.broadcast_to(lat, (ny, nx)).copy(), np.broadcast_to(lon, (ny, nx)).copy()


def _label_row(config_id: str, sweep_id: str, src_grid_kind: str) -> dict:
    """One valid labels.arrow row (all 34 contract columns, method=nearest)."""
    return {
        "config_id": config_id,
        "sweep_id": sweep_id,
        "variable": "t2m",
        "semantics": "intensive",
        "units": "K",
        "src_grid_kind": src_grid_kind,
        "dst_grid_kind": "latlon",
        "src_res_deg": 0.5,
        "dst_res_deg": 0.25,
        "resolution_ratio": 2.0,
        "lat_min": 20.0,
        "lat_max": 25.0,
        "lon_min": -105.0,
        "lon_max": -100.0,
        "mask_fraction": 0.0,
        "gradient_p50": 0.1,
        "gradient_p95": 0.5,
        "variogram_range_km": 100.0,
        "zero_fraction": 0.0,
        "value_discreteness": 0.0,
        "method": "nearest",
        "method_params": "{}",
        "reference_provenance": "numeric-highres",
        "rmse": 0.5,
        "mae": 0.4,
        "bias": 0.01,
        "conservation_defect_rel": 1e-6,
        "variance_ratio": 1.0,
        "unmapped_target_frac": 0.0,
        "nan_bleed_count": 0,
        "runtime_s": 0.01,
        "peak_mem_mb": 10.0,
        "device": "cpu",
        "cost_usd_est": 1e-6,
    }


BLOCK_PREFIX = "conservation_defect_block_"
AREA_PREFIX = "conservation_block_valid_area_"


def _make_pair(
    *,
    ny_src: int,
    nx_src: int,
    ny: int,
    nx: int,
    curvilinear: bool,
    bounds: bool = False,
    blocks: tuple[str, ...] = (),
    areas: tuple[str, ...] | None = None,
) -> xr.Dataset:
    fine = np.random.default_rng(0).random((ny, nx))
    coarse = np.random.default_rng(1).random((ny_src, nx_src))

    def axis(n: int, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
        edges = np.linspace(lo, hi, n + 1)
        centres = 0.5 * (edges[:-1] + edges[1:]) if bounds else np.linspace(lo, hi, n)
        return centres, np.column_stack((edges[:-1], edges[1:]))

    lat, lat_bounds = axis(ny, 20.0, 25.0)
    lon, lon_bounds = axis(nx, -105.0, -100.0)
    lat_src, lat_src_bounds = axis(ny_src, 20.0, 25.0)
    lon_src, lon_src_bounds = axis(nx_src, -105.0, -100.0)
    coords = {
        "lat": ("y", lat, {"standard_name": "latitude"}),
        "lon": ("x", lon, {"standard_name": "longitude"}),
    }
    if curvilinear:
        lat2d, lon2d = _curvilinear_latlon(ny_src, nx_src)
        coords["lat_src"] = (("y_src", "x_src"), lat2d, {"standard_name": "latitude"})
        coords["lon_src"] = (("y_src", "x_src"), lon2d, {"standard_name": "longitude"})
    else:
        coords["lat_src"] = ("y_src", lat_src, {"standard_name": "latitude"})
        coords["lon_src"] = ("x_src", lon_src, {"standard_name": "longitude"})
    ds = xr.Dataset(
        data_vars={
            "coarse": (("y_src", "x_src"), coarse),
            "baseline": (("y", "x"), fine * 0.9),
            "fine_truth": (("y", "x"), fine),
            "mask": (("y", "x"), np.ones((ny, nx), dtype=bool)),
        },
        coords=coords,
        attrs={"units": "K", "semantics": "intensive", "crs": "EPSG:4326"},
    )
    if curvilinear:
        ds["coarse"].attrs["coordinates"] = "lat_src lon_src"
    if bounds:
        ds["lat_bounds"] = (("y", "bounds"), lat_bounds)
        ds["lon_bounds"] = (("x", "bounds"), lon_bounds)
        ds["lat_src_bounds"] = (("y_src", "bounds"), lat_src_bounds)
        ds["lon_src_bounds"] = (("x_src", "bounds"), lon_src_bounds)
    for i, name in enumerate(blocks):
        ds[name] = (("y_src", "x_src"), np.random.default_rng(10 + i).random((ny_src, nx_src)))
    if areas is None:
        areas = tuple(name.replace(BLOCK_PREFIX, AREA_PREFIX) for name in blocks)
    for i, name in enumerate(areas):
        weight = np.random.default_rng(20 + i).uniform(0.1, 1.0, (ny_src, nx_src))
        ds[name] = (("y_src", "x_src"), weight)
    return ds


def _write_pair(
    path,
    *,
    ny_src: int,
    nx_src: int,
    ny: int,
    nx: int,
    curvilinear: bool,
    bounds: bool = False,
    blocks: tuple[str, ...] = (),
    areas: tuple[str, ...] | None = None,
) -> None:
    _make_pair(
        ny_src=ny_src,
        nx_src=nx_src,
        ny=ny,
        nx=nx,
        curvilinear=curvilinear,
        bounds=bounds,
        blocks=blocks,
        areas=areas,
    ).to_netcdf(path, engine="h5netcdf")


def _build_v03_sweep(out_dir):
    """A schema-0.3 export with one curvilinear-source config and one
    rectilinear-source config side by side -- both coordinate shapes
    coexisting in a single export, matching og PR #511's own artifact
    walkthrough."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs_dir = out_dir / "pairs"
    pairs_dir.mkdir(parents=True, exist_ok=True)
    sweep_id = "v03-test"

    _write_pair(pairs_dir / "cfg-curvilinear.nc", ny_src=3, nx_src=4, ny=6, nx=8, curvilinear=True)
    _write_pair(pairs_dir / "cfg-rectilinear.nc", ny_src=3, nx_src=4, ny=6, nx=8, curvilinear=False)

    rows = [
        _label_row("cfg-curvilinear", sweep_id, "curvilinear"),
        _label_row("cfg-rectilinear", sweep_id, "latlon"),
    ]
    labels = pd.DataFrame(rows, columns=list(LABEL_COLUMNS))
    for name, kind in LABEL_COLUMNS.items():
        if kind == "float":
            labels[name] = labels[name].astype(np.float64)
        elif kind == "int":
            labels[name] = labels[name].astype(np.int64)
    # Schema 0.3 does not include accuracy_discrimination
    labels = labels.drop(columns=["accuracy_discrimination"])
    write_labels(labels, out_dir / "labels.arrow", schema_version="0.3")

    manifest = {
        "sweep_id": sweep_id,
        "created_at": datetime.now(UTC).isoformat(),
        "engine_version": "og-0.3-test",
        "schema_version": "0.3",
        "platform": "test",
        "provenance": {"generator": "test", "seed": 0, "suite_digest": "0" * 64},
        "n_configs": 2,
        "n_methods": 1,
        "n_label_rows": 2,
        "notes": "read the source geolocation from the data variable's "
        "`coordinates` attribute, never by assuming separable axes.",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest))
    return out_dir


def test_curvilinear_pair_parses_with_correct_cell_coordinates(tmp_path):
    root = _build_v03_sweep(tmp_path / "sweep")
    reader = SweepExportReader(root)
    assert reader.manifest.schema_version == "0.3"

    ds_curv = reader.load_pair("cfg-curvilinear")
    assert is_curvilinear_source(ds_curv) is True
    ds_rect = reader.load_pair("cfg-rectilinear")
    assert is_curvilinear_source(ds_rect) is False

    lat, lon = source_cell_latlon(ds_curv)
    assert lat.shape == (3, 4)
    nx_src = 4
    k = 5  # row-major -> (j, i) = (1, 1)
    j, i = divmod(k, nx_src)
    expected_lat = 24.9 + 0.31 * j + 0.05 * i + 0.02 * j * i
    expected_lon = -100.1 + 0.02 * j + 0.44 * i - 0.015 * j * i
    assert lat.ravel()[k] == pytest.approx(expected_lat)
    assert lon.ravel()[k] == pytest.approx(expected_lon)

    # An outer-product reconstruction (row 0 broadcast across columns, ...
    # column 0 broadcast across rows) must NOT match at this cell -- the
    # cross term makes the field non-separable. If it did match, this test
    # would not be able to distinguish a correct read from a broken one.
    outer_lat = np.broadcast_to(lat[:, 0:1], lat.shape)
    outer_lon = np.broadcast_to(lon[0:1, :], lon.shape)
    assert not (
        outer_lat.ravel()[k] == pytest.approx(expected_lat)
        and outer_lon.ravel()[k] == pytest.approx(expected_lon)
    )
    ny, nx = ds_curv["fine_truth"].shape
    assert (ny, nx) == (6, 8)


def test_curvilinear_declared_but_1d_rejected():
    """`coarse` declares a `coordinates` attribute (curvilinear source) but
    lat_src/lon_src are actually 1-D -- an internally inconsistent pair
    store -- must be REJECTED by name.

    Checked in memory, not through a full `SweepExportReader` round trip:
    xarray's own CF encoder strips a variable's `coordinates` attribute out
    of `.attrs` on decode (moving it to `.encoding`, where -- per
    `is_curvilinear_source`'s docstring -- it is present unconditionally
    for both curvilinear and rectilinear pairs in this repo's format and so
    is not a usable signal). This in-memory check exists for a writer (e.g.
    a future terraroute sweep writer, mirroring what og-io's own
    "represented-or-refused" writer does) validating its own output before
    it is ever written to disk.
    """
    ds = xr.Dataset(
        data_vars={
            "coarse": (("y_src", "x_src"), np.random.default_rng(1).random((3, 4))),
            "baseline": (("y", "x"), np.random.default_rng(0).random((6, 8))),
            "fine_truth": (("y", "x"), np.random.default_rng(0).random((6, 8))),
            "mask": (("y", "x"), np.ones((6, 8), dtype=bool)),
        },
        coords={
            "lat": ("y", np.linspace(20.0, 25.0, 6)),
            "lon": ("x", np.linspace(-105.0, -100.0, 8)),
            "lat_src": ("y_src", np.linspace(20.0, 25.0, 3)),
            "lon_src": ("x_src", np.linspace(-105.0, -100.0, 4)),
        },
        attrs={"units": "K", "semantics": "intensive", "crs": "EPSG:4326"},
    )
    ds["coarse"].attrs["coordinates"] = "lat_src lon_src"

    with pytest.raises(ContractError) as excinfo:
        validate_pair_dataset(ds, "cfg-curvilinear", schema_version="0.5")
    msg = str(excinfo.value)
    assert "cfg-curvilinear" in msg
    assert "declares an in-memory `coordinates` attribute naming 'lat_src'" in msg
    assert "must be 2-D" in msg


def test_source_cell_latlon_rejects_bad_ndim():
    ds = xr.Dataset(coords={"lat_src": (("y_src", "x_src", "extra"), np.zeros((2, 2, 2)))})
    ds = ds.assign_coords(lon_src=(("y_src", "x_src", "extra"), np.zeros((2, 2, 2))))
    with pytest.raises(ContractError, match="unsupported ndim"):
        source_cell_latlon(ds)


# --- Copilot round 1 (PR #1): source_cell_latlon() hardening ---


def test_source_cell_latlon_missing_lon_src_rejected():
    """`lon_src` absent must raise ContractError naming it, not KeyError --
    source_cell_latlon() is a public helper called directly by tests/other
    callers, not only reached after validate_pair_dataset has already run."""
    ds = xr.Dataset(coords={"lat_src": ("y_src", np.array([1.0, 2.0]))})
    with pytest.raises(ContractError, match="missing coordinate 'lon_src'"):
        source_cell_latlon(ds)


def test_source_cell_latlon_missing_lat_src_rejected():
    ds = xr.Dataset(coords={"lon_src": ("x_src", np.array([1.0, 2.0]))})
    with pytest.raises(ContractError, match="missing coordinate 'lat_src'"):
        source_cell_latlon(ds)


def test_source_cell_latlon_ndim_mismatch_rejected():
    """lat_src 2-D / lon_src 1-D (or vice versa) must raise ContractError
    naming both actual ndims, not silently return mismatched-shape arrays."""
    ds = xr.Dataset(
        coords={
            "lat_src": (("y_src", "x_src"), np.zeros((3, 4))),
            "lon_src": ("x_src", np.zeros(4)),
        }
    )
    with pytest.raises(ContractError) as excinfo:
        source_cell_latlon(ds)
    msg = str(excinfo.value)
    assert "'lat_src' is 2-D" in msg
    assert "'lon_src' is 1-D" in msg


# --- Schema 0.4 (omni-gridder PR #526 / og#509 item 5) ---
# New accuracy_discrimination column + new reference_provenance values


def _build_v04_sweep(out_dir):
    """A schema-0.4 export with accuracy_discrimination column and new
    reference_provenance values."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs_dir = out_dir / "pairs"
    pairs_dir.mkdir(parents=True, exist_ok=True)
    sweep_id = "v04-test"

    _write_pair(pairs_dir / "cfg-test.nc", ny_src=3, nx_src=4, ny=6, nx=8, curvilinear=False)

    # Build 8 rows: 2 provenance values × 4 accuracy entries (2 discriminating, 2 vacuous)
    rows = []
    for i, accuracy in enumerate(
        ["discriminating", "discriminating", "vacuous-exact-agreement", "vacuous-exact-agreement"]
    ):
        for provenance in ["analytic-exact", "analytic-cell-average"]:
            row = _label_row("cfg-test", sweep_id, "latlon")
            row["method"] = f"method_{i}"
            row["reference_provenance"] = provenance
            row["accuracy_discrimination"] = accuracy
            rows.append(row)

    labels = pd.DataFrame(rows, columns=list(LABEL_COLUMNS))
    for name, kind in LABEL_COLUMNS.items():
        if kind == "float":
            labels[name] = labels[name].astype(np.float64)
        elif kind == "int":
            labels[name] = labels[name].astype(np.int64)
    # Schema 0.4 includes accuracy_discrimination
    write_labels(labels, out_dir / "labels.arrow", schema_version="0.4")

    manifest = {
        "sweep_id": sweep_id,
        "created_at": datetime.now(UTC).isoformat(),
        "engine_version": "og-0.4-test",
        "schema_version": "0.4",
        "platform": "test",
        "provenance": {"generator": "test", "seed": 0, "suite_digest": "0" * 64},
        "n_configs": 1,
        "n_methods": 4,
        "n_label_rows": 8,
        "notes": "test 0.4 schema with accuracy_discrimination and cell-average provenance",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest))
    return out_dir


def test_manifest_schema_version_0_4_accepted(sweep_dir, tmp_path):
    """Schema version 0.4 is accepted."""
    dst = _copy_sweep(sweep_dir, tmp_path)
    manifest = json.loads((dst / "manifest.json").read_text())
    manifest["schema_version"] = "0.4"
    (dst / "manifest.json").write_text(json.dumps(manifest))
    # This will fail because the old 0.2 export doesn't have accuracy_discrimination
    # (we're just testing that 0.4 manifest version is accepted as valid, not that
    # it can read a 0.2 file labeled as 0.4)
    with pytest.raises(ContractError, match="missing column 'accuracy_discrimination'"):
        SweepExportReader(dst)


def test_schema_0_4_export_round_trips(tmp_path):
    """A genuine 0.4 export with accuracy_discrimination and new provenance
    values reads and validates correctly."""
    root = _build_v04_sweep(tmp_path / "sweep")
    reader = SweepExportReader(root)
    assert reader.manifest.schema_version == "0.4"
    assert reader.manifest.n_label_rows == 8
    assert len(reader.labels) == 8
    assert "accuracy_discrimination" in reader.labels.columns
    assert set(reader.labels["accuracy_discrimination"]) == {
        "discriminating",
        "vacuous-exact-agreement",
    }
    assert set(reader.labels["reference_provenance"]) == {
        "analytic-exact",
        "analytic-cell-average",
    }


def test_schema_0_4_missing_accuracy_discrimination_rejected(tmp_path):
    """A 0.4 export missing accuracy_discrimination is rejected, naming the
    column."""
    root = _build_v04_sweep(tmp_path / "sweep")
    table = _read_table(root / "labels.arrow")
    table = table.drop_columns(["accuracy_discrimination"])
    _write_table(table, root / "labels.arrow")
    with pytest.raises(ContractError, match="missing column 'accuracy_discrimination'"):
        SweepExportReader(root)


def test_schema_0_4_invalid_accuracy_discrimination_rejected(tmp_path):
    """A 0.4 export with invalid accuracy_discrimination value is rejected."""
    root = _build_v04_sweep(tmp_path / "sweep")
    df = read_labels(root / "labels.arrow", schema_version="0.4")
    df.loc[df.index[0], "accuracy_discrimination"] = "bogus"
    write_labels(df, root / "labels.arrow")
    with pytest.raises(ContractError, match="invalid accuracy_discrimination"):
        SweepExportReader(root)


def test_schema_0_2_rejects_new_provenance_values(sweep_dir, tmp_path):
    """A 0.2 export carrying a new provenance value (analytic-cell-average)
    is rejected as malformed -- the new values are 0.4-only."""
    dst = _copy_sweep(sweep_dir, tmp_path)
    df = read_labels(dst / "labels.arrow", schema_version="0.2")
    df.loc[df.index[0], "reference_provenance"] = "analytic-cell-average"
    write_labels(df, dst / "labels.arrow")
    with pytest.raises(ContractError, match="invalid reference_provenance"):
        SweepExportReader(dst)


def test_schema_0_3_rejects_new_provenance_values(sweep_dir, tmp_path):
    """A 0.3 export carrying a new provenance value is rejected."""
    dst = _copy_sweep(sweep_dir, tmp_path)
    manifest = json.loads((dst / "manifest.json").read_text())
    manifest["schema_version"] = "0.3"
    (dst / "manifest.json").write_text(json.dumps(manifest))
    df = read_labels(dst / "labels.arrow", schema_version="0.3")
    df.loc[df.index[0], "reference_provenance"] = (
        "analytic-exact-point-referee-vs-cell-average-method"
    )
    write_labels(df, dst / "labels.arrow")
    with pytest.raises(ContractError, match="invalid reference_provenance"):
        SweepExportReader(dst)


def test_filter_discriminating_labels_removes_vacuous(tmp_path):
    """filter_discriminating_labels removes vacuous-exact-agreement rows
    and keeps discriminating rows."""
    root = _build_v04_sweep(tmp_path / "sweep")
    reader = SweepExportReader(root)
    vacuous_count = (reader.labels["accuracy_discrimination"] == "vacuous-exact-agreement").sum()
    discriminating_count = (reader.labels["accuracy_discrimination"] == "discriminating").sum()

    filtered = filter_discriminating_labels(reader.labels)
    assert len(filtered) == discriminating_count
    assert (filtered["accuracy_discrimination"] != "vacuous-exact-agreement").all()
    assert vacuous_count > 0  # Sanity: we actually had some vacuous rows
    assert discriminating_count > 0  # And some discriminating rows


def test_filter_discriminating_labels_passes_through_0_2_3(sweep_dir):
    """filter_discriminating_labels passes through entire 0.2/0.3 exports
    that lack the accuracy_discrimination column."""
    reader = SweepExportReader(sweep_dir)
    assert "accuracy_discrimination" not in reader.labels.columns
    filtered = filter_discriminating_labels(reader.labels)
    pd.testing.assert_frame_equal(filtered, reader.labels)
    assert len(filtered) == len(reader.labels)


# --- Schema version validation ---


def test_read_labels_rejects_invalid_schema_version(sweep_dir):
    """read_labels with an unsupported schema_version (e.g., typo "0.04")
    is rejected immediately, naming the bad value and the supported tuple."""
    with pytest.raises(ContractError) as excinfo:
        read_labels(sweep_dir / "labels.arrow", schema_version="0.04")
    msg = str(excinfo.value)
    assert "0.04" in msg
    assert "0.2" in msg
    assert "0.3" in msg
    assert "0.4" in msg


def test_write_labels_rejects_invalid_schema_version(tmp_path):
    """write_labels with an unsupported schema_version is rejected immediately."""
    df = pd.DataFrame(
        {
            "accuracy_discrimination": ["discriminating"],
        }
    )
    with pytest.raises(ContractError) as excinfo:
        write_labels(df, tmp_path / "out.arrow", schema_version="9.99")
    msg = str(excinfo.value)
    assert "9.99" in msg
    assert "0.2" in msg


def test_labels_arrow_schema_rejects_invalid_version():
    """labels_arrow_schema with invalid schema_version raises ContractError."""
    with pytest.raises(ContractError, match="invalid-version"):
        from terraroute.data.contract import labels_arrow_schema

        labels_arrow_schema(schema_version="invalid-version")


def test_validate_labels_schema_rejects_invalid_version():
    """validate_labels_schema with invalid schema_version raises ContractError."""
    schema = pa.schema([("config_id", pa.string())])
    with pytest.raises(ContractError, match="unknown"):
        from terraroute.data.contract import validate_labels_schema

        validate_labels_schema(schema, schema_version="unknown")


def test_validate_labels_values_rejects_invalid_version():
    """validate_labels_values with invalid schema_version raises ContractError."""
    df = pd.DataFrame({"semantics": ["intensive"]})
    with pytest.raises(ContractError, match="99.0"):
        from terraroute.data.contract import validate_labels_values

        validate_labels_values(df, schema_version="99.0")


# --- Auto-detect schema_version and contradiction guards ---


def test_read_labels_auto_detects_pre_0_4_export(sweep_dir):
    """read_labels(path) with no schema_version auto-detects pre-0.4 (0.2 or 0.3)
    from absence of accuracy_discrimination column. Note: 0.2 and 0.3 have
    identical label schemas and allowed values, so auto-detect cannot distinguish
    them and validates both under the same pre-0.4 rules (internally labeled "0.3")."""
    # sweep_dir is a 0.2 export (fixture is always 0.2)
    df = read_labels(sweep_dir / "labels.arrow")  # No schema_version
    assert len(df) > 0
    assert "accuracy_discrimination" not in df.columns


def test_read_labels_auto_detects_0_4_export(tmp_path):
    """read_labels(path) with no schema_version auto-detects 0.4 from presence of
    accuracy_discrimination column."""
    root = _build_v04_sweep(tmp_path / "sweep")
    # Read without passing schema_version — should auto-detect 0.4
    df = read_labels(root / "labels.arrow")
    assert len(df) > 0
    assert "accuracy_discrimination" in df.columns


def test_read_labels_explicit_mismatch_rejected(tmp_path):
    """read_labels with explicit schema_version different from file version
    is rejected (e.g., reading a 0.4 file with explicit schema_version='0.2')."""
    root = _build_v04_sweep(tmp_path / "sweep")
    # Try to read 0.4 file with explicit 0.2 — should fail
    with pytest.raises(ContractError, match="accuracy_discrimination"):
        read_labels(root / "labels.arrow", schema_version="0.2")


def test_write_labels_rejects_0_3_with_accuracy_discrimination_present(tmp_path):
    """write_labels with explicit schema_version='0.3' and accuracy_discrimination
    column present raises ContractError naming the contradiction."""
    df = pd.DataFrame({"accuracy_discrimination": ["discriminating"]})
    with pytest.raises(ContractError) as excinfo:
        write_labels(df, tmp_path / "out.arrow", schema_version="0.3")
    msg = str(excinfo.value)
    assert "0.3" in msg
    assert "accuracy_discrimination" in msg
    assert "drop the column" in msg or "write schema 0.4" in msg


# --- Schema 0.5 (terraroute-originated, Tier B): product-self-reference ---


def _build_v05_sweep(out_dir):
    """A schema-0.5 export whose rows are scored against a product-derived
    self-reference (the Tier B real-product pattern), alongside one analytic
    row so tier separation via group-by is exercised in the same export."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs_dir = out_dir / "pairs"
    pairs_dir.mkdir(parents=True, exist_ok=True)
    sweep_id = "v05-test"

    _write_pair(pairs_dir / "cfg-tierb.nc", ny_src=3, nx_src=4, ny=6, nx=8, curvilinear=False)

    rows = []
    for i, provenance in enumerate(
        ["product-self-reference", "product-self-reference", "analytic-exact"]
    ):
        row = _label_row("cfg-tierb", sweep_id, "latlon")
        row["method"] = f"method_{i}"
        row["reference_provenance"] = provenance
        row["accuracy_discrimination"] = "discriminating"
        rows.append(row)

    labels = pd.DataFrame(rows, columns=list(LABEL_COLUMNS))
    for name, kind in LABEL_COLUMNS.items():
        if kind == "float":
            labels[name] = labels[name].astype(np.float64)
        elif kind == "int":
            labels[name] = labels[name].astype(np.int64)
    write_labels(labels, out_dir / "labels.arrow", schema_version="0.5")

    manifest = {
        "sweep_id": sweep_id,
        "created_at": datetime.now(UTC).isoformat(),
        "engine_version": "terraroute-0.5-test",
        "schema_version": "0.5",
        "platform": "test",
        "provenance": {"generator": "test", "seed": 0, "suite_digest": "0" * 64},
        "n_configs": 1,
        "n_methods": 3,
        "n_label_rows": 3,
        "notes": "Tier B self-reference rows; the product is not atmospheric truth.",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest))
    return out_dir


def test_schema_0_5_export_round_trips(tmp_path):
    """A genuine 0.5 export with product-self-reference rows reads and
    validates, and tier separation by reference_provenance is exercisable."""
    root = _build_v05_sweep(tmp_path / "sweep")
    reader = SweepExportReader(root)
    assert reader.manifest.schema_version == "0.5"
    assert len(reader.labels) == 3
    assert set(reader.labels["reference_provenance"]) == {
        "product-self-reference",
        "analytic-exact",
    }
    by_provenance = reader.labels.groupby("reference_provenance").size().to_dict()
    assert by_provenance == {"analytic-exact": 1, "product-self-reference": 2}


def test_schema_0_4_rejects_product_self_reference(tmp_path):
    """product-self-reference is 0.5-only: a 0.4 export carrying it is
    rejected as malformed, matching how 0.2/0.3 reject the 0.4 values."""
    root = _build_v04_sweep(tmp_path / "sweep")
    df = read_labels(root / "labels.arrow", schema_version="0.4")
    df.loc[df.index[0], "reference_provenance"] = "product-self-reference"
    write_labels(df, root / "labels.arrow", schema_version="0.4")
    with pytest.raises(ContractError, match="invalid reference_provenance"):
        SweepExportReader(root)


def test_schema_0_2_rejects_product_self_reference(sweep_dir, tmp_path):
    """A 0.2 export carrying product-self-reference is rejected."""
    dst = _copy_sweep(sweep_dir, tmp_path)
    df = read_labels(dst / "labels.arrow", schema_version="0.2")
    df.loc[df.index[0], "reference_provenance"] = "product-self-reference"
    write_labels(df, dst / "labels.arrow")
    with pytest.raises(ContractError, match="invalid reference_provenance"):
        SweepExportReader(dst)


def test_schema_0_5_still_validates_accuracy_discrimination(tmp_path):
    """Regression for the version gate: accuracy_discrimination values must
    still be validated under 0.5 (an == "0.4" equality gate would silently
    skip this check for every 0.5 export)."""
    root = _build_v05_sweep(tmp_path / "sweep")
    df = read_labels(root / "labels.arrow", schema_version="0.5")
    df.loc[df.index[0], "accuracy_discrimination"] = "bogus"
    write_labels(df, root / "labels.arrow", schema_version="0.5")
    with pytest.raises(ContractError, match="invalid accuracy_discrimination"):
        SweepExportReader(root)


def test_read_labels_auto_detect_accepts_0_5_values(tmp_path):
    """Standalone auto-detect labels a 35-column file "0.6" (newest
    structurally matching version), so a genuine 0.5 file carrying
    product-self-reference reads without an explicit version -- the
    manifest-driven SweepExportReader path stays strict per version."""
    root = _build_v05_sweep(tmp_path / "sweep")
    df = read_labels(root / "labels.arrow")  # no schema_version passed
    assert "product-self-reference" in set(df["reference_provenance"])


# --- Schema 0.6 (Tier B unnested geometry): pairs that do not nest ---


BLOCK = BLOCK_PREFIX + "nearest"
AREA = AREA_PREFIX + "nearest"


def _unnested_pair(**overrides):
    kwargs = dict(ny_src=6, nx_src=9, ny=8, nx=12, curvilinear=False, bounds=True, blocks=(BLOCK,))
    kwargs.update(overrides)
    return _make_pair(**kwargs)


def test_schema_0_6_accepts_an_unnested_pair_with_bounds_and_a_block_label():
    validate_pair_dataset(_unnested_pair(), "cfg-unnested", schema_version="0.6")


@pytest.mark.parametrize("schema_version", ["0.2", "0.3", "0.4", "0.5"])
def test_pre_0_6_schemas_still_reject_an_unnested_pair(schema_version):
    with pytest.raises(ContractError, match="integer refinement"):
        validate_pair_dataset(_unnested_pair(), "cfg-unnested", schema_version=schema_version)


def test_schema_0_6_rejects_an_empty_coarse_grid():
    with pytest.raises(ContractError, match="empty"):
        validate_pair_dataset(_unnested_pair(ny_src=0), "cfg-unnested", schema_version="0.6")


BOUNDS = ("lat_bounds", "lon_bounds", "lat_src_bounds", "lon_src_bounds")


@pytest.mark.parametrize(
    ("corruption", "reason"),
    [
        ("three bounds per cell", "two bounds"),
        ("a NaN bound", "non-finite"),
        ("a gap between cells", "contiguous"),
        ("bounds that miss their centres", "outside"),
        ("a narrower source extent", "outer edges"),
    ],
)
def test_schema_0_6_rejects_bounds_that_cannot_rebuild_the_grids(corruption, reason):
    pair = _unnested_pair()
    source = pair["lat_src_bounds"].values.copy()
    if corruption == "three bounds per cell":
        pair = pair.drop_vars(list(BOUNDS))
        for name, dim in zip(BOUNDS, ("y", "x", "y_src", "x_src"), strict=True):
            pair[name] = ((dim, "bounds"), np.zeros((pair.sizes[dim], 3)))
    elif corruption == "a NaN bound":
        source[2, 1] = np.nan
        pair["lat_src_bounds"] = (("y_src", "bounds"), source)
    elif corruption == "a gap between cells":
        source[2, 0] += 1e-3
        pair["lat_src_bounds"] = (("y_src", "bounds"), source)
    elif corruption == "bounds that miss their centres":
        pair["lat_src_bounds"] = (("y_src", "bounds"), source + 50.0)
    else:
        edges = np.linspace(20.0, 24.0, 7)
        pair["lat_src_bounds"] = (("y_src", "bounds"), np.column_stack((edges[:-1], edges[1:])))
        pair = pair.assign_coords(
            lat_src=("y_src", 0.5 * (edges[:-1] + edges[1:]), pair["lat_src"].attrs)
        )
    with pytest.raises(ContractError, match=reason):
        validate_pair_dataset(pair, "cfg-unnested", schema_version="0.6")


def test_schema_0_6_refuses_an_unnested_curvilinear_source():
    pair = _make_pair(
        ny_src=6, nx_src=9, ny=8, nx=12, curvilinear=True, bounds=True, blocks=(BLOCK,)
    )
    with pytest.raises(ContractError, match="curvilinear"):
        validate_pair_dataset(pair, "cfg-unnested", schema_version="0.6")


def test_schema_0_6_rejects_a_block_label_on_a_same_shape_pair_or_without_a_method():
    same_shape = _make_pair(ny_src=6, nx_src=8, ny=6, nx=8, curvilinear=False, blocks=(BLOCK,))
    with pytest.raises(ContractError, match="same shape"):
        validate_pair_dataset(same_shape, "cfg-shifted", schema_version="0.6")
    nameless = _unnested_pair(blocks=("conservation_defect_block_",))
    with pytest.raises(ContractError, match="names no method"):
        validate_pair_dataset(nameless, "cfg-unnested", schema_version="0.6")
    same_shape_area = _make_pair(ny_src=6, nx_src=8, ny=6, nx=8, curvilinear=False, areas=(AREA,))
    with pytest.raises(ContractError, match="same shape"):
        validate_pair_dataset(same_shape_area, "cfg-shifted", schema_version="0.6")
    nameless_area = _unnested_pair(areas=(AREA_PREFIX,))
    with pytest.raises(ContractError, match="names no method"):
        validate_pair_dataset(nameless_area, "cfg-unnested", schema_version="0.6")


def test_schema_0_6_reports_a_finer_source_without_asking_for_block_labels():
    with pytest.raises(ContractError) as excinfo:
        validate_pair_dataset(
            _unnested_pair(ny_src=9, nx_src=13, blocks=()), "cfg-unnested", schema_version="0.6"
        )
    assert "coarser" in str(excinfo.value)
    assert "conservation_defect_block" not in str(excinfo.value)


def test_schema_0_6_requires_cf_bounds_when_the_grids_do_not_nest():
    with pytest.raises(ContractError, match="missing CF bounds"):
        validate_pair_dataset(_unnested_pair(bounds=False), "cfg-unnested", schema_version="0.6")


def test_schema_0_6_requires_a_block_label_only_where_the_source_is_coarser():
    nested = _make_pair(ny_src=3, nx_src=4, ny=6, nx=8, curvilinear=False, bounds=True)
    with pytest.raises(ContractError, match="conservation_defect_block"):
        validate_pair_dataset(nested, "cfg-nested", schema_version="0.6")
    with pytest.raises(ContractError, match="conservation_defect_block"):
        validate_pair_dataset(_unnested_pair(blocks=()), "cfg-unnested", schema_version="0.6")
    same_shape = _make_pair(ny_src=6, nx_src=8, ny=6, nx=8, curvilinear=False)
    validate_pair_dataset(same_shape, "cfg-shifted", schema_version="0.6")


def test_schema_0_6_block_label_must_be_a_float_field_on_the_source_dims():
    wrong_dims = _unnested_pair()
    wrong_dims[BLOCK] = (("y", "x"), np.zeros((8, 12)))
    with pytest.raises(ContractError, match="dims"):
        validate_pair_dataset(wrong_dims, "cfg-unnested", schema_version="0.6")
    wrong_dtype = _unnested_pair()
    wrong_dtype[BLOCK] = (("y_src", "x_src"), np.zeros((6, 9), dtype=np.int64))
    with pytest.raises(ContractError, match="float"):
        validate_pair_dataset(wrong_dtype, "cfg-unnested", schema_version="0.6")


def test_schema_0_6_rejects_a_source_whose_axes_have_different_ratios():
    with pytest.raises(ContractError, match="ratio"):
        validate_pair_dataset(_unnested_pair(nx_src=6), "cfg-unnested", schema_version="0.6")


def test_schema_0_6_rejects_an_empty_fine_grid():
    pair = _make_pair(ny_src=1, nx_src=1, ny=0, nx=0, curvilinear=False, blocks=(BLOCK,))
    with pytest.raises(ContractError, match="fine grid .* is empty"):
        validate_pair_dataset(pair, "cfg-empty", schema_version="0.6")


def test_schema_0_6_requires_numeric_bounds_and_centres():
    pair = _unnested_pair()
    pair["lat_src_bounds"] = (("y_src", "bounds"), np.full((6, 2), "x"))
    with pytest.raises(ContractError, match="numeric"):
        validate_pair_dataset(pair, "cfg-unnested", schema_version="0.6")


def test_schema_0_6_accepts_bounds_decoded_as_coordinates():
    validate_pair_dataset(
        _unnested_pair().set_coords(list(BOUNDS)), "cfg-unnested", schema_version="0.6"
    )


def test_schema_0_6_rejects_an_infinite_block_label():
    pair = _unnested_pair()
    pair[BLOCK] = (("y_src", "x_src"), np.full((6, 9), np.inf))
    with pytest.raises(ContractError, match="infinities"):
        validate_pair_dataset(pair, "cfg-unnested", schema_version="0.6")


def test_schema_0_6_requires_a_valid_area_beside_every_block_label():
    without_area = _unnested_pair(areas=())
    with pytest.raises(ContractError, match=f"'{BLOCK}' has no '{AREA}'"):
        validate_pair_dataset(without_area, "cfg-unnested", schema_version="0.6")
    without_label = _unnested_pair(blocks=(), areas=(AREA,))
    with pytest.raises(ContractError, match=f"'{AREA}' has no '{BLOCK}'"):
        validate_pair_dataset(without_label, "cfg-unnested", schema_version="0.6")


@pytest.mark.parametrize(
    ("corruption", "reason"),
    [
        ("target dims", "dims"),
        ("an integer field", "float"),
        ("a NaN weight", "finite"),
        ("an infinite weight", "finite"),
        ("a negative weight", "negative"),
    ],
)
def test_schema_0_6_valid_area_must_be_a_finite_non_negative_float_on_the_source_dims(
    corruption, reason
):
    pair = _unnested_pair()
    if corruption == "target dims":
        pair[AREA] = (("y", "x"), np.ones((8, 12)))
    elif corruption == "an integer field":
        pair[AREA] = (("y_src", "x_src"), np.ones((6, 9), dtype=np.int64))
    else:
        weight = pair[AREA].values.copy()
        weight[2, 3] = {"a NaN weight": np.nan, "an infinite weight": np.inf}.get(corruption, -0.5)
        pair[AREA] = (("y_src", "x_src"), weight)
    with pytest.raises(ContractError, match=reason):
        validate_pair_dataset(pair, "cfg-unnested", schema_version="0.6")


def test_schema_0_6_ties_a_finite_block_label_to_a_positive_valid_area():
    zero_weight = _unnested_pair()
    zero_weight[AREA] = (("y_src", "x_src"), np.zeros((6, 9)))
    with pytest.raises(ContractError, match="finite where its valid area is zero"):
        validate_pair_dataset(zero_weight, "cfg-unnested", schema_version="0.6")
    unscored = _unnested_pair()
    block = unscored[BLOCK].values.copy()
    weight = unscored[AREA].values.copy()
    block[1, 1] = np.nan
    weight[1, 1] = 0.0
    unscored[BLOCK] = (("y_src", "x_src"), block)
    unscored[AREA] = (("y_src", "x_src"), weight)
    validate_pair_dataset(unscored, "cfg-unnested", schema_version="0.6")


def test_validate_pair_dataset_rejects_an_unsupported_schema_version():
    with pytest.raises(ContractError, match="not supported"):
        validate_pair_dataset(_unnested_pair(), "cfg-unnested", schema_version="9.9")


def _build_v06_sweep(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs_dir = out_dir / "pairs"
    pairs_dir.mkdir(parents=True, exist_ok=True)
    sweep_id = "v06-test"

    _write_pair(
        pairs_dir / "cfg-unnested.nc",
        ny_src=6,
        nx_src=9,
        ny=8,
        nx=12,
        curvilinear=False,
        bounds=True,
        blocks=(BLOCK, "conservation_defect_block_bilinear"),
    )

    rows = []
    for method in ("nearest", "bilinear"):
        row = _label_row("cfg-unnested", sweep_id, "latlon")
        row["method"] = method
        row["reference_provenance"] = "product-self-reference"
        row["accuracy_discrimination"] = "discriminating"
        rows.append(row)
    labels = pd.DataFrame(rows, columns=list(LABEL_COLUMNS))
    for name, kind in LABEL_COLUMNS.items():
        if kind == "float":
            labels[name] = labels[name].astype(np.float64)
        elif kind == "int":
            labels[name] = labels[name].astype(np.int64)
    write_labels(labels, out_dir / "labels.arrow", schema_version="0.6")

    manifest = {
        "sweep_id": sweep_id,
        "created_at": datetime.now(UTC).isoformat(),
        "engine_version": "terraroute-0.6-test",
        "schema_version": "0.6",
        "platform": "test",
        "provenance": {"generator": "test", "seed": 0, "suite_digest": "0" * 64},
        "n_configs": 1,
        "n_methods": 2,
        "n_label_rows": 2,
        "notes": "Tier B unnested rows; the product is not atmospheric truth.",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest))
    return out_dir


def test_schema_0_6_export_round_trips(tmp_path):
    reader = SweepExportReader(_build_v06_sweep(tmp_path / "sweep"))
    assert reader.manifest.schema_version == "0.6"
    pair = reader.load_pair("cfg-unnested")
    assert pair["coarse"].shape == (6, 9)
    assert pair["fine_truth"].shape == (8, 12)
    assert pair[BLOCK].dims == ("y_src", "x_src")
    assert pair[AREA].dims == ("y_src", "x_src")


def test_reader_validates_pairs_under_the_manifest_schema_version(tmp_path):
    root = _build_v06_sweep(tmp_path / "sweep")
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["schema_version"] = "0.5"
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ContractError, match="integer refinement"):
        SweepExportReader(root).load_pair("cfg-unnested")


def test_reader_requires_the_block_labels_to_match_the_labelled_methods(tmp_path):
    root = _build_v06_sweep(tmp_path / "sweep")
    path = root / "pairs" / "cfg-unnested.nc"
    with xr.open_dataset(path, engine="h5netcdf") as handle:
        pair = handle.load()
    # Rename the label and its weight together, so the pair is well formed on its own
    # and only the labels table disagrees with it.
    pair.rename(
        {
            BLOCK_PREFIX + "bilinear": BLOCK_PREFIX + "typo",
            AREA_PREFIX + "bilinear": AREA_PREFIX + "typo",
        }
    ).to_netcdf(path, engine="h5netcdf")
    with pytest.raises(ContractError) as excinfo:
        SweepExportReader(root).load_pair("cfg-unnested")
    assert "missing ['bilinear'], extra ['typo']" in str(excinfo.value)


def test_reader_refuses_a_pair_whose_valid_areas_do_not_match_its_block_labels(tmp_path):
    root = _build_v06_sweep(tmp_path / "sweep")
    path = root / "pairs" / "cfg-unnested.nc"
    with xr.open_dataset(path, engine="h5netcdf") as handle:
        pair = handle.load()
    pair.rename({AREA_PREFIX + "bilinear": AREA_PREFIX + "typo"}).to_netcdf(path, engine="h5netcdf")
    with pytest.raises(ContractError) as excinfo:
        SweepExportReader(root).load_pair("cfg-unnested")
    message = str(excinfo.value)
    assert f"'{BLOCK_PREFIX}bilinear' has no '{AREA_PREFIX}bilinear'" in message
    assert f"'{AREA_PREFIX}typo' has no '{BLOCK_PREFIX}typo'" in message


def test_schema_0_6_is_a_supported_version():
    assert "0.6" in SUPPORTED_SCHEMA_VERSIONS
