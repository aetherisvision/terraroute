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
import logging
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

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

logger = logging.getLogger(__name__)

ROUTING_NAME = "expected_error"
COST_ORDER = ("nearest", "bilinear", "conservative")
FALLBACK = "bilinear"
_KEPT_GRID_PAIRS = 64

_LAST_FAILURE_REASON: str | None = None
_LAST_ROUTE_TELEMETRY: FitFailureTelemetry | None = None


class UnsupportedVectorFieldError(ValueError):
    """Raised when geostatistical expected-error routing is invoked on a vector field.

    The isotropic scalar covariance kernel and scalar operator variance
    propagation ``W Sigma W^T`` in this module are scoped strictly to scalar
    grids; two-component horizontal vector fields ``(u, v)`` require vector
    frame rotation and cross-component covariances not modeled here.
    """


@dataclass(frozen=True)
class FitFailureTelemetry:
    """Structured counter and fit-failure rate telemetry for one routing pass."""

    n_configs: int
    n_succeeded: int
    n_failed: int
    fit_failure_rate: float
    failure_reasons: Mapping[str, int]
    failed_configs: tuple[str, ...]
    fallback_method: str = FALLBACK

    def to_dict(self) -> dict[str, object]:
        return {
            "n_configs": self.n_configs,
            "n_succeeded": self.n_succeeded,
            "n_failed": self.n_failed,
            "fit_failure_rate": self.fit_failure_rate,
            "failure_reasons": dict(self.failure_reasons),
            "failed_configs": list(self.failed_configs),
            "fallback_method": self.fallback_method,
        }


def last_route_telemetry() -> FitFailureTelemetry | None:
    """Return telemetry from the most recent :func:`route` or :func:`route_with_telemetry` call."""
    return _LAST_ROUTE_TELEMETRY


def _decode_attr(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _edges(bounds: np.ndarray) -> np.ndarray:
    return np.concatenate([bounds[:, 0], bounds[-1:, 1]]).astype(float)


def read_pair(path: Path) -> tuple[np.ndarray, GeoGrid, GeoGrid]:
    """The coarse scalar field of one pair file and its source and target grids.

    Refuses vector pair files cleanly with :class:`UnsupportedVectorFieldError`.
    """
    with h5py.File(path, "r") as pair:
        semantics_attr = pair.attrs.get("semantics")
        if semantics_attr is not None and _decode_attr(semantics_attr).strip().lower() == "vector":
            raise UnsupportedVectorFieldError(
                f"{path} carries semantics='vector'; expected_error is scoped to scalar grids"
            )
        has_vector_vars = ("u_coarse" in pair or "v_coarse" in pair) and "coarse" not in pair
        if has_vector_vars:
            raise UnsupportedVectorFieldError(
                f"{path} stores vector components (u_coarse/v_coarse); "
                "expected_error is scoped to scalar grids"
            )
        source = GeoGrid(_edges(pair["lon_src_bounds"][()]), _edges(pair["lat_src_bounds"][()]))
        target = GeoGrid(_edges(pair["lon_bounds"][()]), _edges(pair["lat_bounds"][()]))
    coarse = read_coarse(path)
    if coarse.ndim != 2:
        raise UnsupportedVectorFieldError(
            f"{path} coarse field has {coarse.ndim} dimensions (shape {coarse.shape}); "
            "expected_error requires a 2-D scalar grid"
        )
    return coarse, source, target


@lru_cache(maxsize=_KEPT_GRID_PAIRS * len(COST_ORDER))
def _weights(method: str, source: bytes, target: bytes, shapes: tuple[int, ...]) -> PlanWeights:
    edges = np.split(np.frombuffer(source + target), np.cumsum(shapes)[:-1])
    return operator_weights(method, GeoGrid(edges[0], edges[1]), GeoGrid(edges[2], edges[3]))


def expected_errors_with_reason(
    path: Path, methods: Sequence[str]
) -> tuple[dict[str, float] | None, str | None]:
    """Return ``(errors, failure_reason)`` for one scalar config pair file.

    Raises :class:`UnsupportedVectorFieldError` if ``path`` stores a vector field.
    Returns ``(None, reason)`` with an explicit reason token when covariance
    fitting fails, operator weights are refused, or expected RMSE is non-finite.
    """
    coarse, source, target = read_pair(path)
    fit = fit_covariance(coarse, source)
    if fit.model is None:
        return None, "covariance_fit_failed"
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
            return None, "operator_weights_refused"
    if not np.isfinite(list(errors.values())).all():
        return None, "non_finite_expected_error"
    return errors, None


def expected_errors(path: Path, methods: Sequence[str]) -> dict[str, float] | None:
    """The expected rmse of each method on one config, or None when there is none.

    None stands for a failed fit and for a method whose weights the estimation
    variance refuses or whose expected error is not finite.
    """
    global _LAST_FAILURE_REASON
    errors, reason = expected_errors_with_reason(path, methods)
    _LAST_FAILURE_REASON = reason
    return errors


def _refuse_vector_rows(frame: LadderFrame) -> None:
    if "semantics" not in frame.inputs.columns:
        return
    is_vector = frame.inputs["semantics"].astype(str).str.strip().str.lower() == "vector"
    if is_vector.any():
        bad = sorted(frame.keys.loc[is_vector, "config_id"].unique())
        raise UnsupportedVectorFieldError(
            f"expected_error is scoped to scalar grids and refuses {len(bad)} vector config(s): "
            f"{bad[:3]}"
        )


def route_with_telemetry(
    frame: LadderFrame, fields: Mapping[str, Path]
) -> tuple[pd.Series, FitFailureTelemetry]:
    """Route every scalar config of ``frame`` and return explicit fit-failure telemetry.

    Refuses vector fields with :class:`UnsupportedVectorFieldError`, logs the
    covariance fit-failure count and rate explicitly via ``logging``, and routes
    failed scalar fits to ``FALLBACK``.
    """
    global _LAST_FAILURE_REASON, _LAST_ROUTE_TELEMETRY
    _refuse_vector_rows(frame)
    methods = frame.inputs["method"].astype(str).groupby(frame.keys["config_id"]).unique()
    missing = sorted(set(methods.index) - set(fields))
    if missing:
        raise ValueError(f"no pair file is named for {len(missing)} config(s): {missing[:3]}")
    unknown = sorted({m for found in methods for m in found} - set(COST_ORDER))
    if unknown:
        raise ValueError(f"method(s) {unknown} have no place in the cost order {COST_ORDER}")

    chosen: dict[str, str] = {}
    reasons: Counter[str] = Counter()
    failed_configs: list[str] = []
    for config, found in methods.items():
        ordered = [method for method in COST_ORDER if method in set(found)]
        _LAST_FAILURE_REASON = None
        errors = expected_errors(fields[config], ordered)
        if errors is None:
            reason = _LAST_FAILURE_REASON or "covariance_fit_failed"
            reasons[reason] += 1
            failed_configs.append(str(config))
            if FALLBACK not in ordered:
                logger.error(
                    "expected_error covariance fit failed without fallback row: "
                    "config_id=%s reason=%s fallback=%s",
                    config,
                    reason,
                    FALLBACK,
                )
                raise ValueError(f"config {config} has no expected error and no {FALLBACK} row")
            logger.warning(
                "expected_error fallback routed: config_id=%s reason=%s fallback=%s",
                config,
                reason,
                FALLBACK,
            )
            chosen[config] = FALLBACK
        else:
            # ``min`` keeps the first of equal values, so a tie goes to the cheaper method.
            chosen[config] = min(ordered, key=errors.__getitem__)

    n_configs = len(chosen)
    n_failed = len(failed_configs)
    n_succeeded = n_configs - n_failed
    failure_rate = float(n_failed / n_configs) if n_configs > 0 else 0.0
    telemetry = FitFailureTelemetry(
        n_configs=n_configs,
        n_succeeded=n_succeeded,
        n_failed=n_failed,
        fit_failure_rate=failure_rate,
        failure_reasons=MappingProxyType(dict(sorted(reasons.items()))),
        failed_configs=tuple(failed_configs),
        fallback_method=FALLBACK,
    )
    _LAST_ROUTE_TELEMETRY = telemetry
    log_fn = logger.warning if n_failed > 0 else logger.info
    log_fn(
        "expected_error routing complete: n_configs=%d n_succeeded=%d n_failed=%d "
        "fit_failure_rate=%.4f failure_reasons=%s",
        n_configs,
        n_succeeded,
        n_failed,
        failure_rate,
        dict(telemetry.failure_reasons),
    )
    return pd.Series(chosen, name="method").rename_axis("config_id"), telemetry


def route(frame: LadderFrame, fields: Mapping[str, Path]) -> pd.Series:
    """The method with the lowest expected error for every config of ``frame``.

    ``fields`` names the pair file of each config. Raises
    :class:`UnsupportedVectorFieldError` on vector fields, and ``ValueError``
    for a config without a pair file, for a method outside ``COST_ORDER``, and
    for a failed fit on a config that has no row of ``FALLBACK``.
    """
    chosen, _ = route_with_telemetry(frame, fields)
    return chosen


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
    chosen, telemetry = route_with_telemetry(validation, fields)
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
    print(
        f"covariance fit-failure rate: {telemetry.n_failed}/{telemetry.n_configs} "
        f"({telemetry.fit_failure_rate:.2%})"
    )
    print(f"{len(chosen)} configs routed in {seconds:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
