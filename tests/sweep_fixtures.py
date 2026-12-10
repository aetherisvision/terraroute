"""Minimal test-only sweep export writer.

Replaces the earlier ``SyntheticSweepWriter`` scaffolding (removed once
``terraroute.manufactured`` and the real Tier B products replaced it as live
code) for tests that only need *some* contract-valid export to round-trip,
not a scientific benchmark. Deliberately does not plant any
feature-to-error relationship: every field is unstructured random noise,
and every feature/metric column is either computed with the same recipe
production code uses (``compute_field_features`` / ``data.grid_ops``) or a
plain, honest measurement of the written arrays -- there is no fitted or
planted signal here for a model to (over)learn, and no claim that this
writer matches any production exporter's actual numerical behavior.
"""

from __future__ import annotations

import hashlib
import json
import platform as _platform
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from terraroute.data.contract import (
    LABEL_COLUMNS,
    Provenance,
    SweepManifest,
    write_labels,
)
from terraroute.data.grid_ops import block_average, block_upsample
from terraroute.data.products.common import compute_field_features

_METHODS = ("nearest", "bilinear", "conservative")
_FACTOR = 2
_SIZE = 8
_RES_DEG = 0.25


def write_minimal_sweep(
    out_dir: str | Path,
    *,
    schema_version: str = "0.2",
    n_configs: int = 12,
    curvilinear: bool = False,
    seed: int = 0,
) -> Path:
    """Write a minimal, contract-valid sweep export for tests.

    Each config gets one real ``factor=2``, 8x8 random field, box-averaged
    to a ``coarse`` source and piecewise-constant-refined to a ``baseline``
    (an honest conservative-regrid surrogate, structurally correct but not
    a claim about any real method's numerical behavior). ``curvilinear``
    switches ``lat_src``/``lon_src`` from 1-D dimension coordinates to a
    non-separable 2-D field, exercising the schema 0.3+ curvilinear-source
    path the same way a real omni-gridder export can.
    """
    if n_configs < 1:
        raise ValueError("n_configs must be >= 1")
    if schema_version not in ("0.2", "0.3", "0.4", "0.5"):
        raise ValueError(f"unsupported schema_version {schema_version!r}")

    out_dir = Path(out_dir)
    pairs_dir = out_dir / "pairs"
    pairs_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    sweep_id = f"sweep-fixtures-{seed:04d}"
    src_size = _SIZE // _FACTOR

    rows: list[dict] = []
    for i in range(n_configs):
        config_id = f"{sweep_id}-cfg{i:04d}"
        fine = rng.standard_normal((_SIZE, _SIZE)) * 3.0 + 10.0
        coarse = block_average(fine, _FACTOR)
        baseline = block_upsample(coarse, _FACTOR)
        mask = np.ones((_SIZE, _SIZE), dtype=bool)

        lat0 = -10.0 + 5.0 * i
        lon0 = -60.0 + 5.0 * i
        lat = lat0 + (np.arange(_SIZE) + 0.5) * _RES_DEG
        lon = lon0 + (np.arange(_SIZE) + 0.5) * _RES_DEG

        coords: dict = {
            "lat": ("y", lat, {"units": "degrees_north", "standard_name": "latitude"}),
            "lon": ("x", lon, {"units": "degrees_east", "standard_name": "longitude"}),
        }
        if curvilinear:
            # Non-separable (cross-term) field: cell (j, k) is not
            # recoverable from any single row/column, matching the shape a
            # real curvilinear source (e.g. a satellite swath) carries.
            j = np.arange(src_size, dtype=np.float64)[:, None]
            k = np.arange(src_size, dtype=np.float64)[None, :]
            lat_src = lat0 + _RES_DEG * _FACTOR * (j + 0.5) + 0.001 * j * k
            lon_src = lon0 + _RES_DEG * _FACTOR * (k + 0.5) - 0.001 * j * k
            coords["lat_src"] = (("y_src", "x_src"), lat_src, {"standard_name": "latitude"})
            coords["lon_src"] = (("y_src", "x_src"), lon_src, {"standard_name": "longitude"})
            src_grid_kind = "curvilinear"
        else:
            lat_src = lat0 + (np.arange(src_size) + 0.5) * _RES_DEG * _FACTOR
            lon_src = lon0 + (np.arange(src_size) + 0.5) * _RES_DEG * _FACTOR
            coords["lat_src"] = ("y_src", lat_src, {"standard_name": "latitude"})
            coords["lon_src"] = ("x_src", lon_src, {"standard_name": "longitude"})
            src_grid_kind = "latlon"

        ds = xr.Dataset(
            data_vars={
                "coarse": (("y_src", "x_src"), coarse),
                "baseline": (("y", "x"), baseline),
                "fine_truth": (("y", "x"), fine),
                "mask": (("y", "x"), mask),
            },
            coords=coords,
            attrs={
                "units": "K",
                "semantics": "intensive",
                "crs": "EPSG:4326",
                "config_id": config_id,
                "variable": "t2m",
                "factor": _FACTOR,
                "Conventions": "CF-1.8",
            },
        )
        if curvilinear:
            ds["coarse"].attrs["coordinates"] = "lat_src lon_src"
        ds.to_netcdf(pairs_dir / f"{config_id}.nc", engine="h5netcdf")

        features = compute_field_features(
            fine, mask, _RES_DEG, lat_deg=lat0 + 0.5 * _SIZE * _RES_DEG
        )

        for method in _METHODS:
            row = {
                "config_id": config_id,
                "sweep_id": sweep_id,
                "variable": "t2m",
                "semantics": "intensive",
                "units": "K",
                "src_grid_kind": src_grid_kind,
                "dst_grid_kind": "latlon",
                "src_res_deg": _RES_DEG * _FACTOR,
                "dst_res_deg": _RES_DEG,
                "resolution_ratio": float(_FACTOR),
                "lat_min": float(lat0),
                "lat_max": float(lat0 + _SIZE * _RES_DEG),
                "lon_min": float(lon0),
                "lon_max": float(lon0 + _SIZE * _RES_DEG),
                "mask_fraction": features["mask_fraction"],
                "gradient_p50": features["gradient_p50"],
                "gradient_p95": features["gradient_p95"],
                "variogram_range_km": features["variogram_range_km"],
                "zero_fraction": features["zero_fraction"],
                "value_discreteness": features["value_discreteness"],
                "method": method,
                "method_params": json.dumps({"method": method}),
                "reference_provenance": "numeric-highres",
                "rmse": float(np.sqrt(np.mean((baseline - fine) ** 2))),
                "mae": float(np.mean(np.abs(baseline - fine))),
                "bias": float(np.mean(baseline - fine)),
                "conservation_defect_rel": float(
                    np.mean(np.abs(coarse - block_average(baseline, _FACTOR)))
                ),
                "variance_ratio": float(baseline.var() / max(fine.var(), 1e-12)),
                "unmapped_target_frac": 0.0,
                "nan_bleed_count": 0,
                "runtime_s": 1e-4,
                "peak_mem_mb": float(_SIZE * _SIZE * 8 / 1e6),
                "device": "cpu",
                "cost_usd_est": 1e-9,
            }
            if schema_version in ("0.4", "0.5"):
                row["accuracy_discrimination"] = "discriminating"
            rows.append(row)

    columns = [name for name in LABEL_COLUMNS if name in rows[0]]
    labels = pd.DataFrame(rows, columns=columns)
    for name, kind in LABEL_COLUMNS.items():
        if name not in labels.columns:
            continue
        if kind == "float":
            labels[name] = labels[name].astype(np.float64)
        elif kind == "int":
            labels[name] = labels[name].astype(np.int64)

    write_labels(labels, out_dir / "labels.arrow", schema_version=schema_version)

    payload = {
        "n_configs": n_configs,
        "seed": seed,
        "schema_version": schema_version,
        "curvilinear": curvilinear,
    }
    suite_digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    manifest = SweepManifest(
        sweep_id=sweep_id,
        created_at=datetime.now(UTC),
        engine_version="tests.sweep_fixtures-0.0.1",
        schema_version=schema_version,
        platform=f"{sys.platform}/{_platform.machine()}",
        provenance=Provenance(
            generator="tests.sweep_fixtures",
            seed=seed,
            suite_digest=suite_digest,
        ),
        n_configs=n_configs,
        n_methods=len(_METHODS),
        n_label_rows=len(labels),
        notes="minimal test fixture sweep; random fields, no planted signal",
    )
    (out_dir / "manifest.json").write_text(json.dumps(manifest.model_dump(mode="json"), indent=2))
    return out_dir
