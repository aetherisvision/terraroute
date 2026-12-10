"""Schema 0.7 exports of estate cases, measured on the library operators.

The writer takes :class:`~terraroute.study.estates.cases.EstateCase`
instances from any builder and writes the three-part export of the data
contract (``manifest.json``, ``labels.arrow``, ``pairs/<config_id>.nc``)
plus the ``event_index.json`` sidecar, at schema 0.7
(``notes/estates-spec-2026-11-08.md``, Sections 4 and 5.2). Every method is
one of the ESMF policies declared in
:mod:`terraroute.study.operators.geographic`; the policy is written to
``method_params`` and the installed engine versions to the manifest.

What is kept from the September writer, so 0.6 and 0.7 rows mean the same
thing: the two-pass execution that lets a missing source cell invalidate
only the target cells it touches, the label formulas, the conservative
baseline, the vacuous flag instead of a dropped row, and the atomic
publish. What changes is stated in the contract's 0.7 paragraph: areas are
spherical-box areas in km2, the weight build is timed apart from the apply,
and bilinear's unmapped outer half cell is policy.
"""

from __future__ import annotations

import json
import os
import platform as _platform
import shutil
import sys
import tempfile
import tracemalloc
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from terraroute.data.contract import (
    BLOCK_DEFECT_PREFIX,
    BLOCK_VALID_AREA_PREFIX,
    LABEL_COLUMNS,
    ConfirmatoryStamp,
    Provenance,
    SweepManifest,
    validate_pair_dataset,
    write_labels,
)
from terraroute.data.products.common import compute_field_features, fetch_identity_digest
from terraroute.eval import metrics
from terraroute.study.estates.cases import EstateCase, axis_overlap_weights
from terraroute.study.operators.geographic import (
    METHODS,
    EngineUnavailable,
    GeoGrid,
    clear_regridder_cache,
    engine_versions,
    nearest_tie_fraction,
    regrid_timed,
)

SCHEMA_VERSION = "0.7"
AREA_MODEL = "spherical-box"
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


@dataclass(frozen=True)
class _Block:
    defect: np.ndarray
    valid_area_km2: np.ndarray


class EstateWriter:
    """Measure every case on every method and publish one schema 0.7 export."""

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
    ) -> None:
        if not sweep_id or not generator:
            raise ValueError("sweep_id and generator must be non-empty")
        if isinstance(timing_repeats, bool) or not isinstance(timing_repeats, int):
            raise ValueError("timing_repeats must be an integer")
        if timing_repeats < 1:
            raise ValueError("timing_repeats must be positive")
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
        for case in cases:
            case_rows, entry = self._write_case(case, pairs_dir)
            rows.extend(case_rows)
            sidecar[case.config_id] = entry

        labels = pd.DataFrame(rows, columns=list(LABEL_COLUMNS))
        for name, kind in LABEL_COLUMNS.items():
            if kind == "float":
                labels[name] = labels[name].astype(np.float64)
            elif kind == "int":
                labels[name] = labels[name].astype(np.int64)
        write_labels(labels, export_dir / "labels.arrow", schema_version=SCHEMA_VERSION)

        manifest = SweepManifest(
            sweep_id=self.sweep_id,
            created_at=datetime.now(UTC),
            engine_version=self.engine_version,
            schema_version=SCHEMA_VERSION,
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
        )
        (export_dir / "manifest.json").write_text(
            json.dumps(manifest.model_dump(mode="json"), indent=2)
        )
        (export_dir / "event_index.json").write_text(json.dumps(sidecar, indent=2, sort_keys=True))

    def _write_case(
        self, case: EstateCase, pairs_dir: Path
    ) -> tuple[list[dict[str, object]], dict[str, object]]:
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
        coarser = case.source.shape != case.target.shape
        blocks = (
            {
                method: _block_conservation(result.prediction, case)
                for method, result in measured.items()
            }
            if coarser
            else {}
        )
        pair = _pair_dataset(case, measured["conservative"].prediction, blocks, measured)
        validate_pair_dataset(pair, case.config_id, schema_version=SCHEMA_VERSION)
        path = pairs_dir / f"{case.config_id}.nc"
        if path.exists():
            raise FileExistsError(f"refusing to overwrite pair {path}")
        pair.to_netcdf(path, engine="h5netcdf")
        with xr.open_dataset(path, engine="h5netcdf") as handle:
            validate_pair_dataset(handle, case.config_id, schema_version=SCHEMA_VERSION)

        features = compute_field_features(
            case.coarse,
            np.isfinite(case.coarse),
            case.source_resolution_deg,
            lat_deg=float(case.source.lat_centers.mean()),
        )
        rows = [
            self._label_row(case, method, measured[method], features, blocks.get(method))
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
        return rows, entry

    def _measure(self, method: str, case: EstateCase) -> _Measured:
        values = case.coarse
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
        return _Measured(
            prediction=np.where(complete, raw, np.nan),
            geometrically_mapped=mapped,
            runtime_s=float(np.median(timings)),
            peak_mem_mb=float(peak / 1_000_000.0),
            build_s=self._build_s[key],
        )

    def _label_row(
        self,
        case: EstateCase,
        method: str,
        result: _Measured,
        features: dict[str, float],
        block: _Block | None,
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

        return {
            "config_id": case.config_id,
            "sweep_id": self.sweep_id,
            "variable": case.variable,
            "semantics": case.semantics,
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
            "rmse": metrics.rmse(prediction, case.reference, score_mask, weights),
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
    baseline: np.ndarray,
    blocks: dict[str, _Block],
    measured: dict[str, _Measured],
) -> xr.Dataset:
    source: GeoGrid = case.source
    target: GeoGrid = case.target
    attrs: dict[str, object] = {
        "units": case.units,
        "semantics": case.semantics,
        "crs": "EPSG:4326",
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
    for method, result in measured.items():
        attrs[f"weights_build_s_{method}"] = result.build_s
    for name, value in case.attributes.items():
        attrs.setdefault(name, value)
    ds = xr.Dataset(
        data_vars={
            "coarse": (("y_src", "x_src"), case.coarse),
            "baseline": (("y", "x"), baseline),
            "fine_truth": (("y", "x"), case.reference),
            "mask": (("y", "x"), case.mask.astype(bool)),
            "lat_bounds": (("y", "bounds"), _bounds(target.lat_edges)),
            "lon_bounds": (("x", "bounds"), _bounds(target.lon_edges)),
            "lat_src_bounds": (("y_src", "bounds"), _bounds(source.lat_edges)),
            "lon_src_bounds": (("x_src", "bounds"), _bounds(source.lon_edges)),
        },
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
