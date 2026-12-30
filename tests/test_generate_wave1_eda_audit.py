"""TDD unit, BDD, integration, and regression tests for Wave-1 EDA & transparency audit.

Covers:
1. Strict anti-leakage refusal of held-out ``test`` split rows and pair groups.
2. Grid orientation verification (monotonic latitude, longitude convention, north-up).
3. Natural Earth 1:50m GeoJSON coastline and border overlay rendering.
4. US Central time formatting (zero Zulu/UTC leakage in owner-facing HTML).
5. End-to-end offline BDD/integration pipeline producing ``eda_summary.json``,
   all 7 georeferenced/diagnostic PNGs, and ``wave1-transparency-dashboard.html``
   with zero local workstation paths or legacy GMD references.
6. Regression guard preferring active (non-flat) weather scenes over all-dry scenes.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import sys
from datetime import UTC, datetime
from pathlib import Path

import h5netcdf
import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import generate_wave1_eda_audit as eda_mod  # noqa: E402


def _write_synthetic_pair(
    shard_path: Path,
    group_name: str,
    *,
    lat_src: np.ndarray,
    lon_src: np.ndarray,
    lat_dst: np.ndarray,
    lon_dst: np.ndarray,
    coarse: np.ndarray,
    fine_truth: np.ndarray,
    attrs: dict[str, str],
) -> None:
    """Write a minimal Schema 0.8 HDF5 pair group for offline integration testing."""
    with h5netcdf.File(shard_path, "a") as h5f:
        grp = h5f.create_group(group_name)
        grp.dimensions = {
            "lat_src": len(lat_src),
            "lon_src": len(lon_src),
            "lat": len(lat_dst),
            "lon": len(lon_dst),
            "bnds": 2,
        }
        grp.create_variable("lat_src", ("lat_src",), data=lat_src.astype(np.float64))
        grp.create_variable("lon_src", ("lon_src",), data=lon_src.astype(np.float64))
        grp.create_variable("lat", ("lat",), data=lat_dst.astype(np.float64))
        grp.create_variable("lon", ("lon",), data=lon_dst.astype(np.float64))
        grp.create_variable("coarse", ("lat_src", "lon_src"), data=coarse.astype(np.float64))
        grp.create_variable("fine_truth", ("lat", "lon"), data=fine_truth.astype(np.float64))
        grp.create_variable(
            "mask",
            ("lat", "lon"),
            data=np.isfinite(fine_truth).astype(np.int8),
        )
        for key, val in attrs.items():
            grp.attrs[key] = val


def test_strict_anti_leakage_refuses_test_split_rows_and_groups(tmp_path: Path) -> None:
    """Unit test: split loader counts test rows ONLY and refuses any attempt to read them."""
    split_csv = tmp_path / "split_assignments.csv"
    split_csv.write_text(
        "config_id,family_key,split\n"
        "cfg-train-1,fam-1,train\n"
        "cfg-val-1,fam-2,validation\n"
        "cfg-cal-1,fam-3,calibration\n"
        "cfg-test-secret,fam-99,test\n",
        encoding="utf-8",
    )
    split_map, split_counts = eda_mod.load_split_assignments_strict(split_csv)
    assert split_counts["test"] == 1
    assert split_counts["train"] == 1
    assert split_counts["validation"] == 1
    assert split_map["cfg-test-secret"] == "test"

    labels = pd.DataFrame(
        {
            "config_id": ["cfg-train-1", "cfg-val-1", "cfg-cal-1", "cfg-test-secret"],
            "family": ["fam-1", "fam-2", "fam-3", "fam-99"],
            "nrmse": [0.05, 0.06, 0.07, 999.0],
        }
    )
    filtered = eda_mod.filter_dev_labels_no_test(labels, split_map)
    assert set(filtered["config_id"]) == {"cfg-train-1", "cfg-val-1"}
    assert "cfg-test-secret" not in set(filtered["config_id"])

    with pytest.raises(eda_mod.TestSplitLeakageError):
        eda_mod.assert_not_test_config("cfg-test-secret", split_map)


def test_orientation_check_detects_ascending_descending_and_non_monotonic_lat() -> None:
    """Unit test: orientation inspector flags flipped or non-monotonic latitudes."""
    asc = eda_mod.inspect_grid_orientation(
        np.linspace(38.5, 40.0, 16),
        np.linspace(-125.0, -123.5, 16),
    )
    assert asc["lat_monotonic"] == "ascending"
    assert asc["lon_convention"] == "[-180, 180]"
    assert asc["north_up_verified"] is True

    desc = eda_mod.inspect_grid_orientation(
        np.linspace(40.0, 38.5, 16),
        np.linspace(-125.0, -123.5, 16),
    )
    assert desc["lat_monotonic"] == "descending"
    assert desc["north_up_verified"] is False

    bad = eda_mod.inspect_grid_orientation(
        np.array([38.5, 39.2, 38.9, 40.0]),
        np.linspace(235.0, 236.5, 4),
    )
    assert bad["lat_monotonic"] == "non-monotonic"
    assert bad["lon_convention"] == "[0, 360]"
    assert bad["north_up_verified"] is False


def test_coastline_overlay_helper_clips_and_draws_on_axes() -> None:
    """Unit test: Natural Earth 50m coastline helper loads CC0 GeoJSON and draws on Axes."""
    ref_dir = REPO_ROOT / "data" / "reference"
    layers = eda_mod.load_natural_earth_layers(ref_dir)
    assert "coastline" in layers and len(layers["coastline"]) > 100
    assert "borders" in layers and len(layers["borders"]) > 10
    assert "states" in layers and len(layers["states"]) > 10

    fig, ax = plt.subplots(figsize=(4, 3))
    ax.set_xlim(-125.5, -123.0)
    ax.set_ylim(38.0, 40.5)
    drawn = eda_mod.draw_natural_earth_overlays(ax, layers, draw_states=True)
    assert drawn > 0
    assert len(ax.collections) >= 1
    plt.close(fig)


def test_format_central_timestamp_never_emits_zulu() -> None:
    """Unit test: owner-facing timestamp formatter outputs US Central time without UTC/Z."""
    sample_utc = datetime(2026, 12, 30, 4, 15, 0, tzinfo=UTC)
    formatted = eda_mod.format_central_timestamp(sample_utc)
    assert "CST" in formatted or "CDT" in formatted
    assert "UTC" not in formatted
    assert not formatted.endswith("Z")


def test_regression_active_sample_preferred_over_all_dry_flat_scene() -> None:
    """Regression test: selector skips all-dry flat fields when an active dev scene exists."""
    event_index = {
        "cfg-dry": {
            "family": "fam-1",
            "is_active": 0,
            "std_coarse": 0.0,
            "region": "wave1-dev-central-rockies",
        },
        "cfg-active": {
            "family": "fam-2",
            "is_active": 1,
            "std_coarse": 4.25,
            "region": "wave1-dev-central-rockies",
        },
        "cfg-test-active": {
            "family": "fam-99",
            "is_active": 1,
            "std_coarse": 99.0,
            "region": "wave1-dev-central-rockies",
        },
    }
    pairs_index = {
        k: {"shard": "shard-00000.nc", "group": k} for k in event_index
    }
    split_map = {
        "cfg-dry": "train",
        "cfg-active": "validation",
        "cfg-test-active": "test",
    }
    chosen = eda_mod.select_representative_dev_config(
        pairs_index,
        event_index,
        split_map,
    )
    assert chosen == "cfg-active"


def test_regression_family_counts_resolved_from_event_index_when_absent_in_parquet() -> None:
    """Regression test: Schema 0.8 parquet labels omit 'family'; resolve via event_index."""
    dev_labels = pd.DataFrame(
        {
            "config_id": ["c1", "c1", "c2", "c3"],
            "_eda_split": ["train", "train", "train", "validation"],
        }
    )
    event_index = {
        "c1": {"family": "fam-a"},
        "c2": {"family": "fam-b"},
        "c3": {"family": "fam-c"},
    }
    counts = eda_mod.count_split_families(dev_labels, event_index)
    assert counts == {"train": 2, "validation": 1}


def test_bdd_offline_eda_audit_pipeline_generates_summary_figures_and_html(
    tmp_path: Path,
) -> None:
    """BDD/integration test: Given a local Wave-1 mirror with test-split rows,
    When the audit pipeline runs,
    Then it excludes all test rows, writes eda_summary.json, all 7 PNGs, and HTML
    with active GCS/GitHub links and zero /Users/ or GMD strings.
    """
    mirror = tmp_path / "mirror"
    out_dir = tmp_path / "audit_out"

    # Minimal holdout manifest copy
    holdout_path = tmp_path / "holdout-wave1.json"
    holdout_path.write_text(json.dumps({"schema_version": "terraroute-holdout-wave1/1"}))

    regime_specs = [
        ("hrrr", "wind_10m", "m/s", "vector_component", (-106.0, -104.5), (39.0, 40.5)),
        ("stage4", "APCP_01H", "mm", "flux_extensive", (-98.0, -96.5), (35.0, 36.5)),
        ("mrms", "QPE_01H", "mm", "flux_extensive", (-92.5, -91.0), (40.5, 42.0)),
        ("mur-sst", "analysed_sst", "K", "smooth_intensive", (-125.0, -123.5), (38.5, 40.0)),
        ("satellite-swath", "abi_bt_ir", "K", "smooth_intensive", (-120.0, -110.0), (30.0, 40.0)),
        ("tier-a-v2", "spectral_flux", "mm/h", "flux_extensive", (-86.0, -84.0), (29.0, 31.0)),
    ]

    for regime, var_name, units, semantics, lon_rng, lat_rng in regime_specs:
        edir = mirror / "estates" / "wave1" / regime
        mdir = mirror / "models" / "wave1" / regime
        (edir / "labels").mkdir(parents=True)
        (edir / "pairs").mkdir(parents=True)
        mdir.mkdir(parents=True)

        (edir / "manifest.json").write_text(
            json.dumps({"sweep_id": f"wave1-{regime}", "schema_version": "0.8"})
        )

        # Build 30 train + 30 val families + 2 test rows to verify strict refusal
        rows: list[dict[str, object]] = []
        split_rows: list[dict[str, str]] = []
        event_index: dict[str, dict[str, object]] = {}
        pairs_index: dict[str, dict[str, str]] = {}
        shard_path = edir / "pairs" / "shard-00000.nc"

        def _add_pair(
            cid: str,
            fam: str,
            split: str,
            region: str,
            sensor: str = "",
            *,
            _regime: str = regime,
            _var: str = var_name,
            _units: str = units,
            _sem: str = semantics,
            _lon_rng: tuple[float, float] = lon_rng,
            _lat_rng: tuple[float, float] = lat_rng,
            _shard: Path = shard_path,
            _pidx: dict[str, dict[str, str]] = pairs_index,
            _eidx: dict[str, dict[str, object]] = event_index,
            _srows: list[dict[str, str]] = split_rows,
            _rows: list[dict[str, object]] = rows,
        ) -> None:
            lat_src = np.linspace(_lat_rng[0], _lat_rng[1], 12)
            lon_src = np.linspace(_lon_rng[0], _lon_rng[1], 12)
            lat_dst = np.linspace(_lat_rng[0], _lat_rng[1], 6)
            lon_dst = np.linspace(_lon_rng[0], _lon_rng[1], 6)
            yy_s, xx_s = np.meshgrid(lat_src, lon_src, indexing="ij")
            yy_d, xx_d = np.meshgrid(lat_dst, lon_dst, indexing="ij")
            base_val = 288.0 if _units == "K" else 5.0
            coarse = base_val + np.sin(xx_s) * np.cos(yy_s)
            fine = base_val + np.sin(xx_d) * np.cos(yy_d)
            if _regime == "mur-sst":
                coarse[:, -2:] = np.nan
                fine[:, -1:] = np.nan
            sat_val = "goes18" if sensor == "geos" else ("viirs" if sensor == "swath" else "")
            attrs = {
                "variable": _var,
                "units": _units,
                "semantics": _sem,
                "src_crs": "EPSG:4326",
                "dst_crs": "EPSG:4326",
                "identity": f"https://example.org/{_regime}/{cid}.nc",
                "region": region,
                "sensor_family": sensor,
                "satellite": sat_val,
            }
            _write_synthetic_pair(
                _shard,
                cid,
                lat_src=lat_src,
                lon_src=lon_src,
                lat_dst=lat_dst,
                lon_dst=lon_dst,
                coarse=coarse,
                fine_truth=fine,
                attrs=attrs,
            )
            _pidx[cid] = {"shard": "shard-00000.nc", "group": cid}
            _eidx[cid] = {
                "family": fam,
                "is_active": 1,
                "std_coarse": float(np.nanstd(coarse)),
                "region": region,
                "identity": attrs["identity"],
                "sensor_family": sensor,
            }
            _srows.append({"config_id": cid, "family_key": fam, "split": split})
            _rows.append(
                {
                    "config_id": cid,
                    "family": fam,
                    "variable": _var,
                    "units": _units,
                    "semantics": _sem,
                    "src_crs": "EPSG:4326",
                    "dst_crs": "EPSG:4326",
                    "nrmse": 0.05,
                }
            )

        if regime == "mur-sst":
            for w_idx, win in enumerate(
                [
                    "wave1-dev-sst-norcal-upwelling",
                    "wave1-dev-sst-mid-atlantic-bight",
                    "wave1-dev-sst-northern-gulf",
                ]
            ):
                _add_pair(f"{regime}-{win}-train", f"fam-t-{w_idx}", "train", win)
        elif regime == "satellite-swath":
            _add_pair("sat-goes18-train", "fam-goes-0", "train", "conus", sensor="geos")
            _add_pair("sat-viirs-val", "fam-viirs-0", "validation", "conus", sensor="swath")
        else:
            _add_pair(f"{regime}-train-0", "fam-t-0", "train", "wave1-dev-central-rockies")
            _add_pair(f"{regime}-val-0", "fam-v-0", "validation", "wave1-dev-central-rockies")

        # Add held-out test sentinel (must NEVER be read or leaked)
        split_rows.append(
            {"config_id": f"{regime}-test-sentinel", "family_key": "fam-test", "split": "test"}
        )
        rows.append(
            {
                "config_id": f"{regime}-test-sentinel",
                "family": "fam-test",
                "variable": var_name,
                "units": units,
                "semantics": semantics,
                "src_crs": "EPSG:4326",
                "dst_crs": "EPSG:4326",
                "nrmse": 9999.0,
            }
        )

        # Pad train/val families to >= 30 for realistic K_g check
        for idx in range(32):
            for sp in ("train", "validation"):
                cid = f"{regime}-{sp}-pad-{idx}"
                fam = f"fam-{sp}-{idx}"
                split_rows.append({"config_id": cid, "family_key": fam, "split": sp})
                rows.append(
                    {
                        "config_id": cid,
                        "family": fam,
                        "variable": var_name,
                        "units": units,
                        "semantics": semantics,
                        "src_crs": "EPSG:4326",
                        "dst_crs": "EPSG:4326",
                        "nrmse": 0.04,
                    }
                )

        pd.DataFrame(rows).to_parquet(edir / "labels" / "part-00000.parquet")
        pd.DataFrame(split_rows).to_csv(edir / "split_assignments.csv", index=False)
        (edir / "event_index.json").write_text(json.dumps(event_index))
        (edir / "pairs" / "index.json").write_text(json.dumps(pairs_index))

        (mdir / "gbdt_quantile_ensemble.pkl").write_bytes(pickle.dumps({"dummy": regime}))
        (mdir / "h4_envelope.json").write_text(json.dumps({"alpha": 0.1}))
        (mdir / "e2_validation_report.json").write_text(
            json.dumps(
                {
                    "gbdt": {
                        "constrained_h1_eval": {
                            "mean_nrmse": 0.05,
                            "mean_regret": 0.0002,
                            "zero_regret_rate": 0.92,
                            "feasible_choice_rate": 1.0,
                        },
                        "physics_rule_h1_eval": {
                            "mean_nrmse": 0.09,
                            "mean_regret": 0.04,
                            "zero_regret_rate": 0.75,
                            "feasible_choice_rate": 1.0,
                        },
                    }
                }
            )
        )

    summary = eda_mod.run_audit(
        local_mirror=mirror,
        output_dir=out_dir,
        reference_dir=REPO_ROOT / "data" / "reference",
        holdout_manifest=holdout_path,
    )

    summary_path = out_dir / "eda_summary.json"
    html_path = out_dir / "wave1-transparency-dashboard.html"
    assert summary_path.exists()
    assert html_path.exists()

    expected_holdout_sha = hashlib.sha256(holdout_path.read_bytes()).hexdigest()
    assert summary["holdout_manifest_sha256"] == expected_holdout_sha
    assert len(summary["regimes"]) == 6

    for rname, rdata in summary["regimes"].items():
        assert rdata["test_count_only"] == 1
        assert rdata["orientation"]["north_up_verified"] is True
        assert f"{rname}-test-sentinel" not in json.dumps(rdata)

    expected_figs = [
        "eda_map_mur_sst.png",
        "eda_map_hrrr.png",
        "eda_map_stage4.png",
        "eda_map_mrms.png",
        "eda_map_satellite_swath.png",
        "eda_map_tier_a_v2.png",
        "eda_validation_diagnostics.png",
    ]
    for fname in expected_figs:
        fpath = out_dir / "figures" / fname
        assert fpath.exists() and fpath.stat().st_size > 1000, f"Missing/empty figure: {fname}"

    html_text = html_path.read_text(encoding="utf-8")
    assert "/Users/" not in html_text
    assert "GMD" not in html_text
    assert "https://console.cloud.google.com/storage/browser/av-terraroute-wave1-data" in html_text
    assert "https://github.com/aetherisvision/terraroute/blob/main/" in html_text
    assert "<svg" in html_text


def test_regression_satellite_metadata_badge_formats_numeric_viirs_vza_and_stretch() -> None:
    """Regression: VIIRS metadata badge displays real numeric VZA and stretch, never n/a."""
    viirs_badge = eda_mod.format_satellite_metadata_badge(
        {
            "sensor_family": "swath",
            "satellite": "viirs",
            "vza_mean_deg": "32.456",
            "max_widening_ratio": "2.184",
        }
    )
    assert "n/a" not in viirs_badge.lower()
    assert "32.5°" in viirs_badge
    assert "2.18x" in viirs_badge

    goes_badge = eda_mod.format_satellite_metadata_badge(
        {
            "sensor_family": "geos",
            "satellite": "goes16",
            "vza_mean_deg": "44.12",
            "limb_area_stretch_max": "1.64",
        }
    )
    assert "n/a" not in goes_badge.lower()
    assert "44.1°" in goes_badge
    assert "1.64x" in goes_badge


def test_regression_coastal_preference_in_representative_selector() -> None:
    """Regression: satellite-swath selector prefers coastal dev regions over inland ones."""
    event_index = {
        "sat-inland": {
            "family": "fam-1",
            "is_active": 1,
            "std_coarse": 15.0,
            "region": "wave1-dev-central-rockies",
            "sensor_family": "swath",
        },
        "sat-coastal": {
            "family": "fam-2",
            "is_active": 1,
            "std_coarse": 10.0,
            "region": "wave1-dev-sst-northern-gulf",
            "sensor_family": "swath",
        },
    }
    pairs_index = {k: {"shard": "shard-00000.nc", "group": k} for k in event_index}
    split_map = {"sat-inland": "train", "sat-coastal": "train"}
    chosen = eda_mod.select_representative_dev_config(
        pairs_index,
        event_index,
        split_map,
        sensor_filter="swath",
        prefer_regions=("wave1-dev-sst-northern-gulf", "wave1-dev-sst-mid-atlantic-bight"),
    )
    assert chosen == "sat-coastal"


def test_select_colocated_satellite_pair_matches_region_and_hour() -> None:
    """GOES and VIIRS comparison panels must pair on the same coastal window and timestamp."""
    event_index = {
        "sat-goes16-sst-northern-gulf-20220815T18-coarsening-f2": {
            "region": "wave1-dev-sst-northern-gulf",
            "sensor_family": "geos",
            "std_coarse": 25.0,
        },
        "sat-goes16-sst-northern-gulf-20221015T18-coarsening-f2": {
            "region": "wave1-dev-sst-northern-gulf",
            "sensor_family": "geos",
            "std_coarse": 12.0,
        },
        "sat-viirs-sst-northern-gulf-20221015T18-coarsening-f2": {
            "region": "wave1-dev-sst-northern-gulf",
            "sensor_family": "swath",
            "std_coarse": 11.0,
        },
        "sat-viirs-sst-mid-atlantic-bight-20240515T18-coarsening-f2": {
            "region": "wave1-dev-sst-mid-atlantic-bight",
            "sensor_family": "swath",
            "std_coarse": 30.0,
        },
    }
    pairs_index = {k: {"shard": "shard-00000.nc", "group": k} for k in event_index}
    split_map = {k: "train" for k in event_index}
    goes_cid, viirs_cid = eda_mod.select_colocated_satellite_pair(
        pairs_index, event_index, split_map
    )
    assert goes_cid == "sat-goes16-sst-northern-gulf-20221015T18-coarsening-f2"
    assert viirs_cid == "sat-viirs-sst-northern-gulf-20221015T18-coarsening-f2"


