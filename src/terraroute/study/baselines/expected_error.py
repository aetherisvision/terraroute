"""Routing by geostatistical expected error, the second comparison of H1 (Phase 3).

For one config the covariance model of ``covariance_fit`` is fitted to the
coarse source field of the config's pair file, which the user holds before any
plan runs. ``predicted_rmse`` then gives the expected rmse of each method on
the config's two grids, read from the bounds of the same pair file, and the
routing names the method with the lowest one among the methods the config has
a row for. No other variable of a pair file is read, and no outcome is.

The rule is fixed here and nothing in it is fitted across configs or tuned on
any split.

* The fit has no nugget, on every estate. A nugget needs a native grid, which
  Tier A does not have.
* A tie goes to the cheaper method of ``COST_ORDER``.
* A config whose fit fails, or one of whose methods has no expected error, is
  routed to ``FALLBACK``, the ladder's baseline.

Operator weights are kept per grid pair, since the configs of one window and
geometry share their grids.

Run it on the exports of one estate, on validation rows::

    python -m terraroute.study.baselines.expected_error EXPORT [EXPORT ...]

Rubric element: Model Training.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from terraroute.study.baselines.cnn import read_coarse
from terraroute.study.baselines.covariance_fit import fit_covariance, predicted_rmse
from terraroute.study.baselines.estimation_variance import PlanWeights, operator_weights
from terraroute.study.baselines.physics_rule import (
    complete_configs,
    pool_frames,
    score_choice,
    select_baseline,
)
from terraroute.study.features.frame import LadderFrame, load_ladder_frame
from terraroute.study.operators.geographic import GeoGrid

ROUTING_NAME = "expected_error"
COST_ORDER = ("nearest", "bilinear", "conservative")
FALLBACK = "bilinear"
_KEPT_GRID_PAIRS = 64


def _edges(bounds: np.ndarray) -> np.ndarray:
    return np.concatenate([bounds[:, 0], bounds[-1:, 1]]).astype(float)


def read_pair(path: Path) -> tuple[np.ndarray, GeoGrid, GeoGrid]:
    """The coarse field of one pair file and its source and target grids."""
    with h5py.File(path, "r") as pair:
        source = GeoGrid(_edges(pair["lon_src_bounds"][()]), _edges(pair["lat_src_bounds"][()]))
        target = GeoGrid(_edges(pair["lon_bounds"][()]), _edges(pair["lat_bounds"][()]))
    return read_coarse(path), source, target


@lru_cache(maxsize=_KEPT_GRID_PAIRS * len(COST_ORDER))
def _weights(method: str, source: bytes, target: bytes, shapes: tuple[int, ...]) -> PlanWeights:
    edges = np.split(np.frombuffer(source + target), np.cumsum(shapes)[:-1])
    return operator_weights(method, GeoGrid(edges[0], edges[1]), GeoGrid(edges[2], edges[3]))


def expected_errors(path: Path, methods: Sequence[str]) -> dict[str, float] | None:
    """The expected rmse of each method on one config, or None when there is none.

    None stands for a failed fit and for a method whose weights the estimation
    variance refuses or whose expected error is not finite.
    """
    coarse, source, target = read_pair(path)
    fit = fit_covariance(coarse, source)
    if fit.model is None:
        return None
    grids = (source.lon_edges, source.lat_edges, target.lon_edges, target.lat_edges)
    key = (
        source.lon_edges.tobytes() + source.lat_edges.tobytes(),
        target.lon_edges.tobytes() + target.lat_edges.tobytes(),
        tuple(len(edges) for edges in grids),
    )
    errors = {}
    for method in methods:
        try:
            errors[method] = predicted_rmse(_weights(method, *key), fit)
        except ValueError:
            return None
    return errors if np.isfinite(list(errors.values())).all() else None


def route(frame: LadderFrame, fields: Mapping[str, Path]) -> pd.Series:
    """The method with the lowest expected error for every config of ``frame``.

    ``fields`` names the pair file of each config. Raises ValueError for a
    config without one, for a method outside ``COST_ORDER``, and for a failed
    fit on a config that has no row of ``FALLBACK``.
    """
    methods = frame.inputs["method"].astype(str).groupby(frame.keys["config_id"]).unique()
    missing = sorted(set(methods.index) - set(fields))
    if missing:
        raise ValueError(f"no pair file is named for {len(missing)} config(s): {missing[:3]}")
    unknown = sorted({m for found in methods for m in found} - set(COST_ORDER))
    if unknown:
        raise ValueError(f"method(s) {unknown} have no place in the cost order {COST_ORDER}")
    chosen = {}
    for config, found in methods.items():
        ordered = [method for method in COST_ORDER if method in set(found)]
        errors = expected_errors(fields[config], ordered)
        if errors is None:
            if FALLBACK not in ordered:
                raise ValueError(f"config {config} has no expected error and no {FALLBACK} row")
            chosen[config] = FALLBACK
        else:
            # ``min`` keeps the first of equal values, so a tie goes to the cheaper method.
            chosen[config] = min(ordered, key=errors.__getitem__)
    return pd.Series(chosen, name="method").rename_axis("config_id")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Route the validation configs of one estate's exports by geostatistical "
        "expected error and compare the routing with the baseline chosen on validation."
    )
    parser.add_argument("exports", nargs="+", type=Path, help="export directories of one estate")
    args = parser.parse_args(argv)

    frames, fields = [], {}
    for export in args.exports:
        frame = load_ladder_frame(export)
        frames.append(frame)
        for config in frame.keys["config_id"].unique():
            fields[config] = export / "pairs" / f"{config}.nc"
    validation = complete_configs(pool_frames(frames).rows("validation"))
    choice = select_baseline(validation)
    started = time.perf_counter()
    chosen = route(validation, fields)
    seconds = time.perf_counter() - started
    rows = [
        (ROUTING_NAME, score_choice(validation, chosen)),
        (choice.name, choice.scores[choice.name]),
    ]
    columns = list(rows[0][1])
    print(f"{'candidate':<20}" + "".join(f"{column:>30}" for column in columns))
    for name, score in rows:
        print(f"{name:<20}" + "".join(f"{score[column]:>30.10g}" for column in columns))
    shares = chosen.value_counts(normalize=True).reindex(COST_ORDER, fill_value=0.0)
    print(
        "share of configs routed to each method: "
        + ", ".join(f"{method} {share:.4f}" for method, share in shares.items())
    )
    print(f"{len(chosen)} configs routed in {seconds:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
