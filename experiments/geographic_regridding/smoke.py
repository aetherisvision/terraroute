"""Run named geographic library smoke tests, not a scientific accuracy benchmark.

Examples
--------
Run all eight cases::

    pixi run smoke

Run bilinear in one direction::

    pixi run smoke --method bilinear --direction coarse_to_fine

Run Pyresample's radius example in both directions::

    pixi run smoke --method pyresample_nearest

The tracer values are assigned cell means, not exact integrals of their
smooth generating formula. No redesigned-study estate or held-out data is used.
"""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from time import perf_counter

import esmpy
import numpy as np
import xesmf as xe
from cases import GridCase, coarse_to_fine_case, fine_to_coarse_case
from operators import bilinear, conservative, nearest
from pyresample import geometry, kd_tree


def check_esmf(case: GridCase, method: str) -> dict:
    """Check one ESMF operator on a named source/target grid pair.

    Checks shape and finite coverage, then constant preservation on mapped
    cells. Conservative also checks the integral of an arbitrary cell-mean
    tracer using ESMF spherical areas (relative tolerance 1e-10). This tests
    operator wiring and invariants, not accuracy against geographic truth.
    Timings are single calls, with weight setup separate from application.

    Examples
    --------
    >>> row = check_esmf(coarse_to_fine_case(), "bilinear")
    >>> row["target_shape"]
    [45, 90]
    """
    source, target = case.source, case.target
    builders = {"nearest": nearest, "bilinear": bilinear, "conservative": conservative}
    tracer = xe.data.wave_smooth(source.lon, source.lat)
    start = perf_counter()
    regridder = builders[method](source, target)
    setup_s = perf_counter() - start
    start = perf_counter()
    result = np.asarray(regridder(tracer))
    apply_s = perf_counter() - start
    assert result.shape == target.lon.shape
    mapped = np.isfinite(result)
    assert mapped.any(), (case.name, method, "no mapped cells")
    constant_result = np.asarray(regridder(np.ones(source.lon.shape)))
    np.testing.assert_array_equal(np.isfinite(constant_result), mapped)
    np.testing.assert_allclose(constant_result[mapped], 1.0, atol=1e-10, rtol=0)
    defect = None
    if method in {"nearest", "conservative"}:
        assert mapped.all(), (case.name, method, "unexpected unmapped cells")
    if method == "conservative":
        source_area = xe.util.cell_area(source)
        target_area = xe.util.cell_area(target)
        source_integral = float(np.sum(np.asarray(tracer) * source_area.values))
        target_integral = float(np.sum(result * target_area.values))
        defect = abs(target_integral - source_integral) / abs(source_integral)
        assert defect < 1e-10, (case.name, "conservation", defect)
    return {
        "backend": "xesmf/esmf",
        "method": method,
        "direction": case.name,
        "source_shape": list(source.lon.shape),
        "target_shape": list(target.lon.shape),
        "unmapped_cells": int((~mapped).sum()),
        "relative_integral_defect": defect,
        "setup_s_single_call": setup_s,
        "apply_s_single_call": apply_s,
    }


def check_pyresample_nearest(case: GridCase, radius_m: float = 1_000_000) -> dict:
    """Check Pyresample nearest-neighbor with a geocentric cutoff in metres.

    The default 1,000 km cutoff covers these small global fixtures. Shape,
    coverage and constants are checked. A separate 1 m query must leave some
    targets unmapped, verifying cutoff handling. This is not an assertion
    that Pyresample and ESMF share a boundary policy or resolve ties alike.
    Search and application are timed together in the convenience API.

    Examples
    --------
    >>> row = check_pyresample_nearest(fine_to_coarse_case())
    >>> row["one_metre_cutoff_unmapped_cells"] > 0
    True
    """
    if not np.isfinite(radius_m) or radius_m <= 0:
        raise ValueError("radius_m must be finite and positive")
    source, target = case.source, case.target
    source_geometry = geometry.GridDefinition(lons=source.lon.values, lats=source.lat.values)
    target_geometry = geometry.GridDefinition(lons=target.lon.values, lats=target.lat.values)
    tracer = np.asarray(xe.data.wave_smooth(source.lon, source.lat))
    ones = np.ones(source.lon.shape)
    kwargs = {"radius_of_influence": radius_m, "epsilon": 0, "fill_value": np.nan}
    start = perf_counter()
    result = kd_tree.resample_nearest(source_geometry, tracer, target_geometry, **kwargs)
    elapsed = perf_counter() - start
    assert result.shape == target.lon.shape
    assert np.isfinite(result).all(), "cutoff does not cover this fixture"
    constant_result = kd_tree.resample_nearest(source_geometry, ones, target_geometry, **kwargs)
    np.testing.assert_allclose(constant_result, 1.0, atol=1e-10, rtol=0)
    restricted = kd_tree.resample_nearest(
        source_geometry, ones, target_geometry,
        radius_of_influence=1, epsilon=0, fill_value=np.nan,
    )
    assert np.isnan(restricted).any()
    return {
        "backend": "pyresample",
        "method": "nearest",
        "direction": case.name,
        "source_shape": list(source.lon.shape),
        "target_shape": list(target.lon.shape),
        "radius_of_influence_m": radius_m,
        "unmapped_cells": int(np.isnan(result).sum()),
        "one_metre_cutoff_unmapped_cells": int(np.isnan(restricted).sum()),
        "search_and_apply_s_single_call": elapsed,
    }


def run(method: str = "all", direction: str = "all") -> dict:
    """Run selected named cases and return JSON-compatible diagnostic rows.

    Parameters
    ----------
    method : str
        all, nearest, bilinear, conservative, or pyresample_nearest.
    direction : str
        all, coarse_to_fine, or fine_to_coarse.

    Examples
    --------
    >>> report = run(method="conservative", direction="fine_to_coarse")
    >>> len(report["results"])
    1
    """
    methods = ("nearest", "bilinear", "conservative", "pyresample_nearest")
    factories = {
        "coarse_to_fine": coarse_to_fine_case,
        "fine_to_coarse": fine_to_coarse_case,
    }
    if method not in ("all", *methods) or direction not in ("all", *factories):
        raise ValueError("unknown method or direction")
    rows = []
    for name, factory in factories.items():
        if direction not in {"all", name}:
            continue
        case = factory()
        for candidate in methods if method == "all" else (method,):
            if candidate == "pyresample_nearest":
                rows.append(check_pyresample_nearest(case))
            else:
                rows.append(check_esmf(case, candidate))
    return {
        "purpose": "installation_and_operator_smoke_test_not_accuracy_benchmark",
        "versions": {
            "xesmf": version("xesmf"),
            "esmpy": esmpy.__version__,
            "pyresample": version("pyresample"),
        },
        "geometry": "global longitude/latitude on ESMF sphere",
        "extent_degrees": {"longitude": [-180, 180], "latitude": [-90, 90]},
        "results": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method", default="all",
        choices=("all", "nearest", "bilinear", "conservative", "pyresample_nearest"),
    )
    parser.add_argument(
        "--direction", default="all", choices=("all", "coarse_to_fine", "fine_to_coarse")
    )
    args = parser.parse_args()
    print(json.dumps(run(args.method, args.direction), indent=2, allow_nan=False))
