"""Schema 0.7 and Schema 0.8 exports of estate cases, measured on the library operators.

The writer takes :class:`~terraroute.study.estates.cases.EstateCase`
instances from any builder and writes either:

* A Study 1 **Schema 0.7** export (``manifest.json``, ``labels.arrow``,
  ``pairs/<config_id>.nc``, ``event_index.json``), keeping byte-for-byte
  compatibility with all December 2026 baseline readers and tests; or
* A Wave-1 **Schema 0.8** export (``schema_version="0.8"``) with unified
  6-class quantity semantics, coarsening (2x/4x/8x) + refinement + non-nested
  + shifted support, pre-execution ``scale_src`` dimensionless ``nrmse``,
  vector curl/divergence/vector-RMSE invariants, ``wall_time_ms`` and
  ``peak_rss_mb`` telemetry, CRS/datum metadata, and sharded Parquet labels +
  grouped HDF5/NetCDF-CF (or optional Zarr) pair shards bounded strictly below
  ``MAX_ESTATE_OBJECTS = 500`` objects per estate.

What is kept from the September writer, so 0.6, 0.7, and 0.8 rows mean the
same thing: the two-pass execution that lets a missing source cell invalidate
only the target cells it touches, the label formulas, the conservative
baseline, the vacuous flag instead of a dropped row, and the atomic publish.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import platform as _platform
import resource
import shutil
import sys
import tempfile
import tracemalloc
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr

from terraroute.data.contract import (
    BLOCK_DEFECT_PREFIX,
    BLOCK_VALID_AREA_PREFIX,
    LABEL_COLUMNS,
    LABEL_COLUMNS_08,
    MAX_ESTATE_OBJECTS,
    ConfirmatoryStamp,
    Provenance,
    StorageFormat,
    SweepManifest,
    label_columns_for_version,
    normalize_quantity_class,
    validate_crs,
    validate_pair_dataset,
    write_labels,
    write_labels_parquet,
)
from terraroute.data.products.common import compute_field_features, fetch_identity_digest
from terraroute.eval import metrics
from terraroute.study.estates.cases import EstateCase, axis_overlap_weights
from terraroute.study.operators.geographic import (
    EARTH_RADIUS_KM,
    METHODS,
    EngineUnavailable,
    GeoGrid,
    clear_regridder_cache,
    engine_versions,
    nearest_tie_fraction,
    regrid_timed,
)

SCHEMA_VERSION = "0.7"
SCHEMA_VERSION_08 = "0.8"
AREA_MODEL = "spherical-box"
MAX_PAIR_SHARDS = 256
MAX_LABEL_SHARDS = 64
VACUOUS_RTOL = 1e-3
"""A vacuous method must reproduce the reference to this relative tolerance. The
reference is the exact box-overlap average; ESMF's polygons have great-circle
edges, which differ from the boxes by an amount that grows with the cell size
and the field's gradient: 1.2e-6 relative at 0.25-degree cells on a smooth
field, 4.8e-4 at 1-degree cells on the 3 by 4 test fixture whose values
double from cell to cell. Product grids are 0.01 and 0.1 degrees, so the
check stays meaningful there and still accepts coarse fixtures."""

_TINY = np.finfo(np.float64).tiny
_SUPPORT_ATOL = 1e-9

METHOD_PARAMS: dict[str, dict[str, object]] = {
    "nearest": {"engine": "esmf", "method": "nearest_s2d", "unmapped": "nan"},
    "bilinear": {"engine": "esmf", "method": "bilinear", "extrap_method": None, "unmapped": "nan"},
    "conservative": {
        "engine": "esmf",
        "method": "conservative_normed",
        "normalise": "covered-fraction",
        "unmapped": "nan",
    },
}


@dataclass(frozen=True)
class _Measured:
    prediction: np.ndarray
    geometrically_mapped: np.ndarray
    runtime_s: float
    peak_mem_mb: float
    build_s: float
    wall_time_ms: float
    peak_rss_mb: float
    u_prediction: np.ndarray | None = None
    v_prediction: np.ndarray | None = None


@dataclass(frozen=True)
class _Block:
    defect: np.ndarray
    valid_area_km2: np.ndarray


def _peak_rss_mb() -> float:
    """Current process peak resident set size in megabytes."""
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def _target_metric_spacings_m(grid: GeoGrid) -> tuple[np.ndarray, np.ndarray]:
    """Local (dx_m, dy_m) cell spacings in metres on the IUGG sphere for ``grid``."""
    radius_m = EARTH_RADIUS_KM * 1000.0
    dy_1d = radius_m * np.deg2rad(np.diff(grid.lat_edges))
    dlon_rad = np.deg2rad(np.diff(grid.lon_edges))
    cos_lat = np.maximum(np.cos(np.deg2rad(grid.lat_centers)), 1e-6)
    dx_m = radius_m * np.outer(cos_lat, dlon_rad)
    dy_m = np.broadcast_to(dy_1d[:, None], grid.shape).copy()
    return dx_m, dy_m


class EstateWriter:
    """Measure every case on every method and publish a Schema 0.7 or Schema 0.8 export."""

    def __init__(
        self,
        out_dir: str | Path,
        *,
        sweep_id: str,
        generator: str,
        seed: int,
        methods: Sequence[str] = METHODS,
        timing_repeats: int = 3,
        notes: str = "",
        preregistration_sha256: str | None = None,
        tier_a_held_out_parameters: Sequence[str] = (),
        schema_version: Literal["0.7", "0.8"] = SCHEMA_VERSION,
        sharded: bool | None = None,
        cases_per_shard: int = 64,
        rows_per_label_shard: int = 50_000,
        pair_format: Literal["nc", "zarr"] = "nc",
    ) -> None:
        if not sweep_id or not generator:
            raise ValueError("sweep_id and generator must be non-empty")
        if isinstance(timing_repeats, bool) or not isinstance(timing_repeats, int):
            raise ValueError("timing_repeats must be an integer")
        if timing_repeats < 1:
            raise ValueError("timing_repeats must be positive")
        if schema_version not in (SCHEMA_VERSION, SCHEMA_VERSION_08):
            raise ValueError(
                f"schema_version must be {SCHEMA_VERSION!r} or {SCHEMA_VERSION_08!r}, "
                f"got {schema_version!r}"
            )
        if sharded is None:
            sharded = schema_version == SCHEMA_VERSION_08
        if sharded and schema_version != SCHEMA_VERSION_08:
            raise ValueError("sharded estate storage requires schema_version='0.8'")
        if isinstance(cases_per_shard, bool) or not isinstance(cases_per_shard, int) or (
            cases_per_shard < 1
        ):
            raise ValueError("cases_per_shard must be a positive integer")
        if isinstance(rows_per_label_shard, bool) or not isinstance(
            rows_per_label_shard, int
        ) or rows_per_label_shard < 1:
            raise ValueError("rows_per_label_shard must be a positive integer")
        if pair_format not in ("nc", "zarr"):
            raise ValueError(f"pair_format must be 'nc' or 'zarr', got {pair_format!r}")
        if pair_format == "zarr" and importlib.util.find_spec("zarr") is None:
            raise ImportError(
                "pair_format='zarr' requires the optional 'zarr' package; use pair_format='nc' "
                "for sharded HDF5/NetCDF-CF output"
            )
        selected = tuple(methods)
        if set(selected) != set(METHODS) or len(selected) != len(METHODS):
            raise ValueError(f"estate exports carry exactly the methods {METHODS}")
        versions = engine_versions()
        if (
            versions.get("xesmf", "absent") == "absent"
            or versions.get("esmpy", "absent") == "absent"
        ):
            raise EngineUnavailable(
                "the estate writer needs xesmf and esmpy; install the Pixi environment"
            )
        self.out_dir = Path(out_dir)
        self.sweep_id = sweep_id
        self.generator = generator
        self.seed = int(seed)
        self.methods = selected
        self.timing_repeats = timing_repeats
        self.notes = notes
        self.schema_version = schema_version
        self.sharded = bool(sharded)
        self.cases_per_shard = cases_per_shard
        self.rows_per_label_shard = rows_per_label_shard
        self.pair_format = pair_format
        self.confirmatory = None
        if preregistration_sha256 is not None:
            self.confirmatory = ConfirmatoryStamp(
                preregistration_sha256=preregistration_sha256,
                tier_a_held_out_parameters=tuple(tier_a_held_out_parameters),
            )
        elif tier_a_held_out_parameters:
            raise ValueError("tier_a_held_out_parameters needs a preregistration_sha256")
        self.engine_version = "; ".join(f"{name} {version}" for name, version in versions.items())
        self._build_s: dict[tuple[str, str, str], float] = {}

    def write(self, cases: Sequence[EstateCase]) -> Path:
        """Measure, score and publish ``cases`` atomically; refuse to overwrite."""
        case_list = list(cases)
        if not case_list:
            raise ValueError("an estate export needs at least one case")
        ids = [case.config_id for case in case_list]
        if len(set(ids)) != len(ids):
            raise ValueError("config ids must be unique across the export")
        estates = {case.estate for case in case_list}
        if len(estates) != 1:
            raise ValueError(f"one export holds one estate, got {sorted(estates)}")
        if self.schema_version == SCHEMA_VERSION_08:
            for case in case_list:
                validate_crs(case.src_crs)
                validate_crs(case.dst_crs)
        if self.out_dir.exists():
            raise FileExistsError(f"refusing to overwrite an existing export at {self.out_dir}")
        self.out_dir.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{self.out_dir.name}.", dir=self.out_dir.parent))
        try:
            self._write_all(case_list, staging)
            os.replace(staging, self.out_dir)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return self.out_dir

    def _write_all(self, cases: Sequence[EstateCase], export_dir: Path) -> None:
        # Every weight matrix is built inside this write, so its build time is measured here.
        clear_regridder_cache()
        self._build_s.clear()
        pairs_dir = export_dir / "pairs"
        pairs_dir.mkdir(parents=True)
        rows: list[dict[str, object]] = []
        sidecar: dict[str, dict[str, object]] = {}

        n_pair_shards: int | None = None
        if self.sharded:
            effective_cases_per_shard = max(
                self.cases_per_shard, math.ceil(len(cases) / MAX_PAIR_SHARDS)
            )
            pair_index: dict[str, dict[str, str]] = {}
            shard_count = 0
            for start in range(0, len(cases), effective_cases_per_shard):
                chunk = cases[start : start + effective_cases_per_shard]
                shard_idx = shard_count
                shard_count += 1
                shard_entries = self._write_pair_shard(chunk, pairs_dir, shard_idx)
                for case_rows, entry, cfg_id, idx_record in shard_entries:
                    rows.extend(case_rows)
                    sidecar[cfg_id] = entry
                    pair_index[cfg_id] = idx_record
            (pairs_dir / "index.json").write_text(
                json.dumps(pair_index, indent=2, sort_keys=True)
            )
            n_pair_shards = shard_count
        else:
            for case in cases:
                case_rows, entry = self._write_case(case, pairs_dir)
                rows.extend(case_rows)
                sidecar[case.config_id] = entry

        col_spec = label_columns_for_version(self.schema_version)
        labels = pd.DataFrame(rows, columns=list(col_spec))
        for name, kind in col_spec.items():
            if kind == "float":
                labels[name] = labels[name].astype(np.float64)
            elif kind == "int":
                labels[name] = labels[name].astype(np.int64)

        n_label_shards: int | None = None
        storage_format: StorageFormat | None = None
        if self.sharded:
            labels_dir = export_dir / "labels"
            labels_dir.mkdir(parents=True)
            effective_rows_per_shard = max(
                self.rows_per_label_shard, math.ceil(len(labels) / MAX_LABEL_SHARDS)
            )
            shard_num = 0
            for start in range(0, len(labels), effective_rows_per_shard):
                part = labels.iloc[start : start + effective_rows_per_shard].reset_index(drop=True)
                part_path = labels_dir / f"part-{shard_num:05d}.parquet"
                write_labels_parquet(part, part_path, schema_version=self.schema_version)
                shard_num += 1
            n_label_shards = shard_num
            storage_format = (
                "sharded-parquet-zarr" if self.pair_format == "zarr" else "sharded-parquet-nc"
            )
        else:
            write_labels(labels, export_dir / "labels.arrow", schema_version=self.schema_version)

        manifest = SweepManifest(
            sweep_id=self.sweep_id,
            created_at=datetime.now(UTC),
            engine_version=self.engine_version,
            schema_version=self.schema_version,
            platform=f"{sys.platform}/{_platform.machine()}",
            provenance=Provenance(
                generator=self.generator,
                seed=self.seed,
                suite_digest=fetch_identity_digest([case.identity for case in cases]),
            ),
            n_configs=len(cases),
            n_methods=len(self.methods),
            n_label_rows=len(labels),
            notes=self.notes,
            confirmatory=self.confirmatory,
            storage_format=storage_format,
            n_label_shards=n_label_shards,
            n_pair_shards=n_pair_shards,
        )
        (export_dir / "manifest.json").write_text(
            json.dumps(manifest.model_dump(mode="json"), indent=2)
        )
        (export_dir / "event_index.json").write_text(json.dumps(sidecar, indent=2, sort_keys=True))

        if self.sharded:
            total_objects = sum(1 for p in export_dir.rglob("*") if p.is_file())
            if total_objects >= MAX_ESTATE_OBJECTS:
                raise RuntimeError(
                    f"sharded estate produced {total_objects} objects, reaching or exceeding "
                    f"limit {MAX_ESTATE_OBJECTS}"
                )

    def _write_pair_shard(
        self, chunk: Sequence[EstateCase], pairs_dir: Path, shard_idx: int
    ) -> list[tuple[list[dict[str, object]], dict[str, object], str, dict[str, str]]]:
        results: list[tuple[list[dict[str, object]], dict[str, object], str, dict[str, str]]] = []
        if self.pair_format == "zarr":
            import zarr

            shard_name = f"shard-{shard_idx:05d}.zarr.zip"
            shard_path = pairs_dir / shard_name
            store = zarr.storage.ZipStore(str(shard_path), mode="w")
            try:
                for case in chunk:
                    pair, case_rows, entry = self._prepare_case(case)
                    group = case.config_id.replace("/", "__")
                    pair.to_zarr(store, group=group, mode="a")
                    results.append(
                        (
                            case_rows,
                            entry,
                            case.config_id,
                            {"shard": shard_name, "group": group, "format": "zarr"},
                        )
                    )
            finally:
                store.close()
            for _, _, cfg_id, rec in results:
                with xr.open_dataset(
                    shard_path, engine="zarr", group=rec["group"]
                ) as handle:
                    validate_pair_dataset(handle, cfg_id, schema_version=self.schema_version)
            return results

        shard_name = f"shard-{shard_idx:05d}.nc"
        shard_path = pairs_dir / shard_name
        for idx, case in enumerate(chunk):
            pair, case_rows, entry = self._prepare_case(case)
            group = case.config_id.replace("/", "__")
            mode = "w" if idx == 0 else "a"
            pair.to_netcdf(shard_path, engine="h5netcdf", group=group, mode=mode)
            with xr.open_dataset(shard_path, engine="h5netcdf", group=group) as handle:
                validate_pair_dataset(handle, case.config_id, schema_version=self.schema_version)
            results.append(
                (
                    case_rows,
                    entry,
                    case.config_id,
                    {"shard": shard_name, "group": group, "format": "h5netcdf"},
                )
            )
        return results

    def _write_case(
        self, case: EstateCase, pairs_dir: Path
    ) -> tuple[list[dict[str, object]], dict[str, object]]:
        """Measure, validate, and write one flat per-case NetCDF pair (legacy layout)."""
        pair, rows, entry = self._prepare_case(case)
        path = pairs_dir / f"{case.config_id}.nc"
        if path.exists():
            raise FileExistsError(f"refusing to overwrite pair {path}")
        pair.to_netcdf(path, engine="h5netcdf")
        with xr.open_dataset(path, engine="h5netcdf") as handle:
            validate_pair_dataset(handle, case.config_id, schema_version=self.schema_version)
        return rows, entry

    def _effective_semantics(self, case: EstateCase) -> str:
        if self.schema_version == SCHEMA_VERSION_08:
            return normalize_quantity_class(case.semantics)
        return case.semantics

    def _prepare_case(
        self, case: EstateCase
    ) -> tuple[xr.Dataset, list[dict[str, object]], dict[str, object]]:
        measured = {method: self._measure(method, case) for method in self.methods}
        for method in case.vacuous_methods:
            prediction = measured[method].prediction
            scale = max(float(np.nanmax(np.abs(case.reference))), _TINY)
            if not np.allclose(
                prediction,
                case.reference,
                rtol=VACUOUS_RTOL,
                atol=VACUOUS_RTOL * scale,
                equal_nan=True,
            ):
                raise AssertionError(
                    f"{method} is declared vacuous for {case.config_id} but differs from the "
                    f"reference beyond {VACUOUS_RTOL:g} relative"
                )

        if self.schema_version == SCHEMA_VERSION_08:
            need_blocks = case.operation_direction == "refinement"
        else:
            need_blocks = case.source.shape != case.target.shape

        blocks = (
            {
                method: _block_conservation(result.prediction, case)
                for method, result in measured.items()
            }
            if need_blocks
            else {}
        )
        effective_semantics = self._effective_semantics(case)
        pair = _pair_dataset(
            case,
            measured["conservative"],
            blocks,
            measured,
            schema_version=self.schema_version,
            semantics=effective_semantics,
        )
        validate_pair_dataset(pair, case.config_id, schema_version=self.schema_version)

        features = compute_field_features(
            case.coarse,
            np.isfinite(case.coarse),
            case.source_resolution_deg,
            lat_deg=float(case.source.lat_centers.mean()),
        )
        scale_src_val: float | None = None
        if self.schema_version == SCHEMA_VERSION_08:
            src_weights = case.source.cell_areas_km2
            if case.is_vector:
                assert case.u_coarse is not None and case.v_coarse is not None
                scale_src_val = metrics.vector_source_scale(
                    case.u_coarse,
                    case.v_coarse,
                    mask=np.isfinite(case.u_coarse) & np.isfinite(case.v_coarse),
                    weights=src_weights,
                )
            else:
                scale_src_val = metrics.source_scale(
                    case.coarse,
                    mask=np.isfinite(case.coarse),
                    weights=src_weights,
                )

        rows = [
            self._label_row(
                case,
                method,
                measured[method],
                features,
                blocks.get(method),
                semantics=effective_semantics,
                scale_src=scale_src_val,
            )
            for method in self.methods
        ]
        entry: dict[str, object] = {
            "estate": case.estate,
            "family": case.family,
            "geometry": case.geometry,
            "identity": case.identity,
            **case.attributes,
            "weights_build_s": {method: measured[method].build_s for method in self.methods},
            "nearest_tie_fraction": nearest_tie_fraction(case.source, case.target),
        }
        return pair, rows, entry

    def _measure_single_array(
        self, method: str, values: np.ndarray, case: EstateCase
    ) -> tuple[np.ndarray, np.ndarray, float, float, float]:
        finite = np.isfinite(values)
        filled = np.where(finite, values, 0.0)
        indicator = finite.astype(np.float64)
        key = (method, case.source.key, case.target.key)
        timings: list[float] = []
        raw = support = None
        for _ in range(self.timing_repeats):
            first = regrid_timed(method, filled, case.source, case.target)
            second = regrid_timed(method, indicator, case.source, case.target)
            if key not in self._build_s:
                self._build_s[key] = first.build_s
            raw, support = first.values, second.values
            timings.append(first.apply_s + second.apply_s)
        assert raw is not None and support is not None

        if tracemalloc.is_tracing():
            raise RuntimeError("the estate writer's peak-memory pass needs tracemalloc inactive")
        tracemalloc.start()
        try:
            regrid_timed(method, filled, case.source, case.target)
            regrid_timed(method, indicator, case.source, case.target)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        geometric = regrid_timed(method, np.ones_like(filled), case.source, case.target).values
        mapped = np.isfinite(geometric) & np.isclose(geometric, 1.0, atol=_SUPPORT_ATOL, rtol=0.0)
        complete = mapped & np.isclose(support, geometric, atol=_SUPPORT_ATOL, rtol=0.0)
        return (
            np.where(complete, raw, np.nan),
            mapped,
            float(np.median(timings)),
            float(peak / 1_000_000.0),
            self._build_s[key],
        )

    def _measure(self, method: str, case: EstateCase) -> _Measured:
        if case.is_vector:
            assert case.u_coarse is not None and case.v_coarse is not None
            u_pred, u_mapped, u_time, u_mem, build_s = self._measure_single_array(
                method, case.u_coarse, case
            )
            v_pred, v_mapped, v_time, v_mem, _ = self._measure_single_array(
                method, case.v_coarse, case
            )
            mapped = u_mapped & v_mapped
            valid_uv = np.isfinite(u_pred) & np.isfinite(v_pred)
            speed = np.where(valid_uv, np.hypot(u_pred, v_pred), np.nan)
            total_s = u_time + v_time
            return _Measured(
                prediction=speed,
                geometrically_mapped=mapped,
                runtime_s=total_s,
                peak_mem_mb=max(u_mem, v_mem),
                build_s=build_s,
                wall_time_ms=total_s * 1000.0,
                peak_rss_mb=_peak_rss_mb(),
                u_prediction=np.where(valid_uv, u_pred, np.nan),
                v_prediction=np.where(valid_uv, v_pred, np.nan),
            )

        pred, mapped, runtime_s, peak_mem_mb, build_s = self._measure_single_array(
            method, case.coarse, case
        )
        return _Measured(
            prediction=pred,
            geometrically_mapped=mapped,
            runtime_s=runtime_s,
            peak_mem_mb=peak_mem_mb,
            build_s=build_s,
            wall_time_ms=runtime_s * 1000.0,
            peak_rss_mb=_peak_rss_mb(),
        )

    def _label_row(
        self,
        case: EstateCase,
        method: str,
        result: _Measured,
        features: dict[str, float],
        block: _Block | None,
        *,
        semantics: str,
        scale_src: float | None,
    ) -> dict[str, object]:
        prediction = result.prediction
        mask = case.mask
        score_mask = mask & np.isfinite(prediction)
        if not score_mask.any():
            raise ValueError(f"method {method!r} mapped no valid cells for {case.config_id}")
        weights = case.target.cell_areas_km2
        unmapped = mask & ~result.geometrically_mapped
        nan_bleed = mask & result.geometrically_mapped & ~np.isfinite(prediction)

        if block is not None:
            defined = np.isfinite(block.defect)
            if defined.any():
                area = block.valid_area_km2[defined]
                numerator = float((area * np.abs(block.defect[defined])).sum())
                denominator = float((area * np.abs(case.coarse[defined])).sum())
                conservation = numerator / max(denominator, _TINY)
            else:
                conservation = float("nan")
        else:
            difference = np.where(score_mask, prediction - case.reference, 0.0)
            numerator = abs(float((weights * difference).sum()))
            denominator = float((weights * np.where(score_mask, np.abs(case.reference), 0.0)).sum())
            conservation = numerator / max(denominator, _TINY)

        reference_variance = float(case.reference[score_mask].var())
        prediction_variance = float(prediction[score_mask].var())
        eps = np.finfo(np.float64).eps
        if reference_variance <= eps and prediction_variance <= eps:
            variance_ratio = 1.0
        else:
            variance_ratio = prediction_variance / max(reference_variance, _TINY)

        rmse_val = metrics.rmse(prediction, case.reference, score_mask, weights)
        row: dict[str, object] = {
            "config_id": case.config_id,
            "sweep_id": self.sweep_id,
            "variable": case.variable,
            "semantics": semantics,
            "units": case.units,
            "src_grid_kind": case.src_grid_kind,
            "dst_grid_kind": case.dst_grid_kind,
            "src_res_deg": case.source_resolution_deg,
            "dst_res_deg": case.target_resolution_deg,
            "resolution_ratio": case.source_resolution_deg / case.target_resolution_deg,
            "lat_min": float(case.target.lat_edges[0]),
            "lat_max": float(case.target.lat_edges[-1]),
            "lon_min": float(case.target.lon_edges[0]),
            "lon_max": float(case.target.lon_edges[-1]),
            **features,
            "method": method,
            "method_params": json.dumps(METHOD_PARAMS[method], sort_keys=True),
            "reference_provenance": case.reference_provenance,
            "rmse": rmse_val,
            "mae": metrics.mae(prediction, case.reference, score_mask, weights),
            "bias": metrics.bias(prediction, case.reference, score_mask, weights),
            "conservation_defect_rel": conservation,
            "variance_ratio": variance_ratio,
            "unmapped_target_frac": float(unmapped.sum() / mask.sum()),
            "nan_bleed_count": int(nan_bleed.sum()),
            "runtime_s": result.runtime_s,
            "peak_mem_mb": result.peak_mem_mb,
            "device": "cpu",
            "cost_usd_est": 0.0,
            "accuracy_discrimination": "vacuous-exact-agreement"
            if method in case.vacuous_methods
            else "discriminating",
        }
        if self.schema_version == SCHEMA_VERSION_08:
            assert scale_src is not None
            vec_rmse = float("nan")
            vec_curl_rmse = float("nan")
            vec_div_rmse = float("nan")
            if case.is_vector:
                assert (
                    result.u_prediction is not None
                    and result.v_prediction is not None
                    and case.u_reference is not None
                    and case.v_reference is not None
                )
                vec_mask = (
                    score_mask
                    & np.isfinite(result.u_prediction)
                    & np.isfinite(result.v_prediction)
                    & np.isfinite(case.u_reference)
                    & np.isfinite(case.v_reference)
                )
                vec_rmse = metrics.vector_rmse(
                    result.u_prediction,
                    result.v_prediction,
                    case.u_reference,
                    case.v_reference,
                    mask=vec_mask,
                    weights=weights,
                )
                if case.target.shape[0] >= 2 and case.target.shape[1] >= 2:
                    dx_m, dy_m = _target_metric_spacings_m(case.target)
                    vec_curl_rmse = metrics.vector_curl_rmse(
                        result.u_prediction,
                        result.v_prediction,
                        case.u_reference,
                        case.v_reference,
                        dx_m,
                        dy_m,
                        mask=vec_mask,
                        weights=weights,
                    )
                    vec_div_rmse = metrics.vector_divergence_rmse(
                        result.u_prediction,
                        result.v_prediction,
                        case.u_reference,
                        case.v_reference,
                        dx_m,
                        dy_m,
                        mask=vec_mask,
                        weights=weights,
                    )
                nrmse_val = float(vec_rmse / scale_src)
            else:
                nrmse_val = metrics.nrmse(
                    prediction, case.reference, scale_src, score_mask, weights
                )

            row.update(
                {
                    "scale_src": scale_src,
                    "nrmse": nrmse_val,
                    "wall_time_ms": result.wall_time_ms,
                    "peak_rss_mb": result.peak_rss_mb,
                    "src_crs": case.src_crs,
                    "dst_crs": case.dst_crs,
                    "src_datum": case.src_datum,
                    "dst_datum": case.dst_datum,
                    "operation_direction": case.operation_direction,
                    "vector_rmse": vec_rmse,
                    "vector_curl_rmse": vec_curl_rmse,
                    "vector_divergence_rmse": vec_div_rmse,
                }
            )
        return row


def _block_conservation(prediction: np.ndarray, case: EstateCase) -> _Block:
    """Per-source-cell defect of a coarser source: the scored target cells' area-weighted
    mean under each source cell minus the source value, with the spherical area it covers."""
    scored = case.mask & np.isfinite(prediction)
    wy = axis_overlap_weights(case.target.lat_edges, case.source.lat_edges, sine=True)
    wx = axis_overlap_weights(case.target.lon_edges, case.source.lon_edges, sine=False)
    fraction = wy @ scored.astype(np.float64) @ wx.T
    total = wy @ np.where(scored, prediction, 0.0) @ wx.T
    defined = (fraction > 0.0) & np.isfinite(case.coarse)
    defect = np.full(case.coarse.shape, np.nan)
    defect[defined] = total[defined] / fraction[defined] - case.coarse[defined]
    return _Block(defect, fraction * case.source.cell_areas_km2)


def _bounds(edges: np.ndarray) -> np.ndarray:
    return np.column_stack((edges[:-1], edges[1:]))


def _coord(name: str, dim: str, grid_axis: np.ndarray, bounds: str) -> tuple:
    standard = "latitude" if name.startswith("lat") else "longitude"
    units = "degrees_north" if standard == "latitude" else "degrees_east"
    return (dim, grid_axis, {"units": units, "standard_name": standard, "bounds": bounds})


def _pair_dataset(
    case: EstateCase,
    baseline_result: _Measured,
    blocks: dict[str, _Block],
    measured: dict[str, _Measured],
    *,
    schema_version: str = SCHEMA_VERSION,
    semantics: str | None = None,
) -> xr.Dataset:
    source: GeoGrid = case.source
    target: GeoGrid = case.target
    pair_semantics = semantics if semantics is not None else case.semantics
    pair_crs = case.dst_crs if schema_version == SCHEMA_VERSION_08 else "EPSG:4326"
    attrs: dict[str, object] = {
        "units": case.units,
        "semantics": pair_semantics,
        "crs": pair_crs,
        "config_id": case.config_id,
        "variable": case.variable,
        "estate": case.estate,
        "family": case.family,
        "geometry": case.geometry,
        "identity": case.identity,
        "reference_provenance": case.reference_provenance,
        "area_model": AREA_MODEL,
        "peak_mem_note": "Python-visible allocations of the apply; the engine's native build "
        "memory is not seen",
        "Conventions": "CF-1.8",
    }
    if schema_version == SCHEMA_VERSION_08:
        attrs["src_crs"] = case.src_crs
        attrs["dst_crs"] = case.dst_crs
        attrs["src_datum"] = case.src_datum
        attrs["dst_datum"] = case.dst_datum
        attrs["operation_direction"] = case.operation_direction
    for method, result in measured.items():
        attrs[f"weights_build_s_{method}"] = result.build_s
    for name, value in case.attributes.items():
        attrs.setdefault(name, value)
    data_vars: dict[str, object] = {
        "coarse": (("y_src", "x_src"), case.coarse),
        "baseline": (("y", "x"), baseline_result.prediction),
        "fine_truth": (("y", "x"), case.reference),
        "mask": (("y", "x"), case.mask.astype(bool)),
        "lat_bounds": (("y", "bounds"), _bounds(target.lat_edges)),
        "lon_bounds": (("x", "bounds"), _bounds(target.lon_edges)),
        "lat_src_bounds": (("y_src", "bounds"), _bounds(source.lat_edges)),
        "lon_src_bounds": (("x_src", "bounds"), _bounds(source.lon_edges)),
    }
    if schema_version == SCHEMA_VERSION_08 and case.is_vector:
        assert (
            case.u_coarse is not None
            and case.v_coarse is not None
            and case.u_reference is not None
            and case.v_reference is not None
            and baseline_result.u_prediction is not None
            and baseline_result.v_prediction is not None
        )
        data_vars["u_coarse"] = (("y_src", "x_src"), case.u_coarse)
        data_vars["v_coarse"] = (("y_src", "x_src"), case.v_coarse)
        data_vars["u_baseline"] = (("y", "x"), baseline_result.u_prediction)
        data_vars["v_baseline"] = (("y", "x"), baseline_result.v_prediction)
        data_vars["u_fine_truth"] = (("y", "x"), case.u_reference)
        data_vars["v_fine_truth"] = (("y", "x"), case.v_reference)

    ds = xr.Dataset(
        data_vars=data_vars,
        coords={
            "lat": _coord("lat", "y", target.lat_centers, "lat_bounds"),
            "lon": _coord("lon", "x", target.lon_centers, "lon_bounds"),
            "lat_src": _coord("lat_src", "y_src", source.lat_centers, "lat_src_bounds"),
            "lon_src": _coord("lon_src", "x_src", source.lon_centers, "lon_src_bounds"),
        },
        attrs=attrs,
    )
    for method, block in blocks.items():
        ds[f"{BLOCK_DEFECT_PREFIX}{method}"] = (
            ("y_src", "x_src"),
            block.defect,
            {
                "units": case.units,
                "long_name": f"{method} prediction aggregated over the source cell minus the "
                "coarse value",
            },
        )
        ds[f"{BLOCK_VALID_AREA_PREFIX}{method}"] = (
            ("y_src", "x_src"),
            block.valid_area_km2,
            {
                "units": "km2",
                "long_name": f"spherical-box area of the source cell under the target cells "
                f"{method} scored; where the block defect is finite, its weight in "
                "conservation_defect_rel",
            },
        )
    return ds


__all__ = [
    "AREA_MODEL",
    "LABEL_COLUMNS",
    "LABEL_COLUMNS_08",
    "MAX_ESTATE_OBJECTS",
    "MAX_LABEL_SHARDS",
    "MAX_PAIR_SHARDS",
    "METHOD_PARAMS",
    "SCHEMA_VERSION",
    "SCHEMA_VERSION_08",
    "VACUOUS_RTOL",
    "EstateWriter",
]
