"""The schema 0.7 estate writer on the library operators (spec Section 5.2).

These tests run the engines, so they skip where xESMF and ESMF are not
installed (the Pixi environment of PR #41 has them).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import pytest
import xarray as xr

from terraroute.data.contract import (
    BLOCK_DEFECT_PREFIX,
    BLOCK_VALID_AREA_PREFIX,
    LABEL_COLUMNS,
    ContractError,
    SweepExportReader,
    SweepManifest,
)
from terraroute.study.estates import writer as estate_writer
from terraroute.study.estates.cases import EstateCase, Geometry, product_cases
from terraroute.study.estates.writer import EstateWriter
from terraroute.study.operators.geographic import EngineUnavailable, GeoGrid

pytest.importorskip("xesmf", reason="the estate writer runs the library operators")

STEP = 0.25
GEOMETRIES = (
    Geometry("shifted"),
    Geometry("reconstruction", factor=2),
    Geometry("unnested", factor=4, coarse_cells=3),
)


def _smooth_field(ny: int = 12, nx: int = 12) -> xr.DataArray:
    lat = 35.0 + STEP * (np.arange(ny) + 0.5)
    lon = -100.0 + STEP * (np.arange(nx) + 0.5)
    values = 2.0 + np.sin(np.deg2rad(lat))[:, None] * 10 + np.cos(np.deg2rad(lon))[None, :] * 3
    return xr.DataArray(
        values, dims=("lat", "lon"), coords={"lat": lat, "lon": lon}, name="precipitation"
    )


def _cases() -> list[EstateCase]:
    return product_cases(
        estate="mrms",
        product="mrms",
        region="kansas",
        timestamp=datetime(2025, 5, 6, 16, tzinfo=UTC),
        field=_smooth_field(),
        units="mm",
        variable="precipitation",
        identity="https://example.invalid/mrms/2025050616",
        geometries=GEOMETRIES,
        family="mrms-kansas-MAM-2025",
    )


def _writer(path, **kwargs) -> EstateWriter:
    return EstateWriter(
        path, sweep_id="estates-test", generator="test", seed=0, timing_repeats=1, **kwargs
    )


def test_writer_writes_a_validating_schema_07_export(tmp_path):
    export = _writer(tmp_path / "export").write(_cases())
    reader = SweepExportReader(export)
    assert reader.manifest.schema_version == "0.7"
    assert reader.manifest.n_configs == 3 and reader.manifest.n_label_rows == 9
    assert "xesmf" in reader.manifest.engine_version and "esmpy" in reader.manifest.engine_version
    labels = reader.labels
    assert list(labels.columns) == list(LABEL_COLUMNS)
    assert set(labels["reference_provenance"]) == {"product-self-reference"}
    assert all(json.loads(p)["engine"] == "esmf" for p in labels["method_params"])
    coarser = labels[~labels["config_id"].str.endswith("shifted")]
    conservative = coarser[coarser["method"] == "conservative"].set_index("config_id")
    defects = conservative["conservation_defect_rel"]
    # Nested: each block total is kept, up to the engine's polygon-versus-box areas.
    assert defects["mrms-kansas-20250506T16-reconstruction-f2"] < 1e-4
    # Unnested: a target cell straddles two source cells, so the first-order scheme no
    # longer keeps each coarse total (the 0.6 finding); the defect is real and small.
    assert 1e-5 < defects["mrms-kansas-20250506T16-unnested-4to3"] < 1e-2
    bilinear = coarser[coarser["method"] == "bilinear"]
    assert (bilinear["unmapped_target_frac"] > 0).all(), "ESMF leaves the outer half cell unmapped"
    shifted = labels[labels["config_id"].str.endswith("shifted")]
    flags = dict(zip(shifted["method"], shifted["accuracy_discrimination"], strict=True))
    assert flags == {
        "nearest": "discriminating",
        "bilinear": "discriminating",
        "conservative": "vacuous-exact-agreement",
    }
    assert np.isfinite(labels[["rmse", "mae", "bias", "runtime_s", "peak_mem_mb"]].to_numpy()).all()

    config_id, pair = next((c, p) for c, p in reader.iter_pairs() if c.endswith("unnested-4to3"))
    assert pair.attrs["area_model"] == "spherical-box"
    assert pair.attrs["estate"] == "mrms" and pair.attrs["family"] == "mrms-kansas-MAM-2025"
    assert pair[f"{BLOCK_VALID_AREA_PREFIX}conservative"].attrs["units"] == "km2"
    assert float(pair[f"{BLOCK_VALID_AREA_PREFIX}conservative"].max()) > 100.0
    assert float(pair.attrs["weights_build_s_conservative"]) >= 0.0
    nested = reader.load_pair("mrms-kansas-20250506T16-reconstruction-f2")
    assert np.nanmax(np.abs(nested[f"{BLOCK_DEFECT_PREFIX}conservative"].values)) < 1e-3

    sidecar = json.loads((export / "event_index.json").read_text())
    assert set(sidecar) == set(reader.config_ids())
    entry = sidecar[config_id]
    assert entry["family"] == "mrms-kansas-MAM-2025" and entry["geometry"] == "unnested-4to3"
    assert set(entry["weights_build_s"]) == {"nearest", "bilinear", "conservative"}
    assert 0.0 <= entry["nearest_tie_fraction"] <= 1.0


def test_writer_scores_an_analytic_downscaling_case(tmp_path):
    source = GeoGrid(np.linspace(-2.0, 2.0, 9), np.linspace(40.0, 44.0, 9))
    target = GeoGrid(np.linspace(-2.0, 2.0, 13), np.linspace(40.0, 44.0, 13))
    case = EstateCase(
        estate="tier-a",
        config_id="tiera-spectral-0-00000",
        family="spectral-0-00000",
        variable="spectral",
        units="field-units",
        semantics="intensive",
        source=source,
        target=target,
        coarse=np.full(source.shape, 3.0),
        reference=np.full(target.shape, 3.0),
        geometry="downscale-r1.5",
        src_grid_kind="rectilinear-lonlat-analytic",
        dst_grid_kind="rectilinear-lonlat-analytic",
        reference_provenance="analytic-cell-average",
        identity="terraroute-spectral/0000",
        attributes={"spectral_slope_beta": 2.0},
    )
    reader = SweepExportReader(_writer(tmp_path / "export").write([case]))
    labels = reader.labels
    assert set(labels["reference_provenance"]) == {"analytic-cell-average"}
    assert set(labels["semantics"]) == {"intensive"}
    assert (labels["rmse"] < 1e-9).all(), "every method reproduces a constant field"
    _, pair = next(iter(reader.iter_pairs()))
    assert pair.attrs["spectral_slope_beta"] == 2.0
    assert pair["coarse"].shape == (8, 8) and pair["fine_truth"].shape == (12, 12)


def test_writer_publishes_nothing_when_a_step_fails(tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("serialiser failed")

    monkeypatch.setattr(estate_writer, "write_labels", boom)
    with pytest.raises(RuntimeError, match="serialiser failed"):
        _writer(tmp_path / "export").write(_cases()[:1])
    assert not (tmp_path / "export").exists()
    assert [p.name for p in tmp_path.iterdir()] == []


def test_writer_refuses_an_existing_export_and_duplicate_ids(tmp_path):
    (tmp_path / "export").mkdir()
    with pytest.raises(FileExistsError):
        _writer(tmp_path / "export").write(_cases()[:1])
    first = _cases()[0]
    with pytest.raises(ValueError, match="unique"):
        _writer(tmp_path / "other").write([first, first])


def test_writer_names_the_engine_when_it_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(estate_writer, "engine_versions", lambda: {"xesmf": "absent"})
    with pytest.raises(EngineUnavailable):
        _writer(tmp_path / "export")


PREREGISTRATION_SHA = "5e" * 32
DEVELOPMENT_MANIFEST_KEYS = {
    "sweep_id",
    "created_at",
    "engine_version",
    "schema_version",
    "platform",
    "provenance",
    "n_configs",
    "n_methods",
    "n_label_rows",
    "notes",
}


def test_writer_stamps_a_confirmatory_export_with_the_preregistration_hash(tmp_path):
    export = _writer(tmp_path / "export", preregistration_sha256=PREREGISTRATION_SHA).write(
        _cases()[:1]
    )
    manifest = json.loads((export / "manifest.json").read_text())
    assert manifest["confirmatory"] == {
        "preregistration_sha256": PREREGISTRATION_SHA,
        "tier_a_held_out_parameters": [],
    }
    assert set(manifest) == DEVELOPMENT_MANIFEST_KEYS | {"confirmatory"}
    stamp = SweepExportReader(export).manifest.confirmatory
    assert stamp is not None and stamp.preregistration_sha256 == PREREGISTRATION_SHA


def test_a_development_manifest_keeps_its_shape_and_has_no_stamp(tmp_path):
    export = _writer(tmp_path / "export").write(_cases()[:1])
    manifest = json.loads((export / "manifest.json").read_text())
    assert set(manifest) == DEVELOPMENT_MANIFEST_KEYS
    assert manifest["notes"] == ""
    assert SweepExportReader(export).manifest.confirmatory is None


@pytest.mark.parametrize("sha", ["", "5E" * 32, "5e" * 31])
def test_writer_refuses_a_stamp_that_is_not_a_sha256_before_it_measures(tmp_path, sha):
    with pytest.raises(ValueError, match="preregistration_sha256"):
        _writer(tmp_path / "export", preregistration_sha256=sha)


@pytest.mark.parametrize("stamp", [{}, True, {"preregistration_sha256": "5e"}])
def test_reader_refuses_a_stamp_without_a_preregistration_hash(tmp_path, stamp):
    export = _writer(tmp_path / "export").write(_cases()[:1])
    manifest = json.loads((export / "manifest.json").read_text())
    (export / "manifest.json").write_text(json.dumps({**manifest, "confirmatory": stamp}))
    with pytest.raises(ContractError, match="confirmatory"):
        SweepExportReader(export)


def test_every_dump_of_an_unstamped_manifest_omits_the_stamp(tmp_path):
    export = _writer(tmp_path / "export").write(_cases()[:1])
    written = json.loads((export / "manifest.json").read_text())
    manifest = SweepManifest.model_validate(written)
    # The September writer and the fixtures dump without exclude_none.
    assert manifest.model_dump(mode="json") == written
    assert "confirmatory" not in json.loads(manifest.model_dump_json())
    stamp = {
        "preregistration_sha256": PREREGISTRATION_SHA,
        "tier_a_held_out_parameters": ["anisotropy"],
    }
    stamped = SweepManifest.model_validate({**written, "confirmatory": stamp})
    assert stamped.model_dump(mode="json") == {**written, "confirmatory": stamp}


def test_writer_records_the_held_out_tier_a_parameters_in_the_stamp(tmp_path):
    names = ["wet_fraction", "anisotropy"]
    export = _writer(
        tmp_path / "export",
        preregistration_sha256=PREREGISTRATION_SHA,
        tier_a_held_out_parameters=names,
    ).write(_cases()[:1])
    manifest = json.loads((export / "manifest.json").read_text())
    assert manifest["confirmatory"] == {
        "preregistration_sha256": PREREGISTRATION_SHA,
        "tier_a_held_out_parameters": names,
    }
    stamp = SweepExportReader(export).manifest.confirmatory
    assert stamp is not None and stamp.tier_a_held_out_parameters == tuple(names)


def test_writer_refuses_held_out_tier_a_parameters_without_a_preregistration_hash(tmp_path):
    with pytest.raises(ValueError, match="tier_a_held_out_parameters"):
        _writer(tmp_path / "export", tier_a_held_out_parameters=["anisotropy"])
