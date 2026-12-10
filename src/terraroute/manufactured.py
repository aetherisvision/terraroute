"""Exact manufactured-field benchmark for the TerraRoute scientific MVP.

This is a planar numerical-verification layer, not an Earth-observation
validation set. Source and destination cell means are computed independently
from closed-form fields, so no interpolated satellite product is called truth.

Rubric element: Data Cleaning.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from terraroute.budgets import add_joint_pass

METHODS = ("nearest", "bilinear", "conservative")
DOMAIN_SIZE_KM = 1000.0
NEAREST_TIE_REL_TOL = 1e-9


class ManufacturedBudgets(BaseModel):
    """Fixed normalized screening budgets used before the real-data study.

    Immutable (Fable review item 10, 2026-09-03): a screening budget is a
    frozen, preregistered value -- mirrors ``tierb_budgets.TierBBudgets``'s
    identical freeze and its own reasoning.
    """

    model_config = ConfigDict(frozen=True)

    # A two-percent normalized MAE is deliberately demanding enough to make
    # method choice consequential in this numerical-verification layer.  It
    # is an exploratory screening tolerance, not a universal scientific
    # acceptability threshold.
    accuracy: float = Field(default=0.02, gt=0)
    bias: float = Field(default=0.05, gt=0)
    conservation: float = Field(default=0.01, gt=0)
    spectrum: float = Field(default=0.30, gt=0)
    latency_s: float = Field(default=0.10, gt=0)


@dataclass(frozen=True)
class RectilinearGrid:
    """A small regular Cartesian grid represented by cell edges."""

    x_edges: np.ndarray
    y_edges: np.ndarray

    def __post_init__(self) -> None:
        for name, edges in (("x_edges", self.x_edges), ("y_edges", self.y_edges)):
            values = np.asarray(edges, dtype=float)
            if values.ndim != 1 or len(values) < 2 or np.any(np.diff(values) <= 0):
                raise ValueError(f"{name} must be a strictly increasing one-dimensional array")
            object.__setattr__(self, name, values)

    @classmethod
    def unit_square(cls, nx: int, ny: int | None = None) -> RectilinearGrid:
        ny = nx if ny is None else ny
        if nx < 2 or ny < 2:
            raise ValueError("grid dimensions must each be at least two")
        return cls(np.linspace(0.0, 1.0, nx + 1), np.linspace(0.0, 1.0, ny + 1))

    @property
    def x_centers(self) -> np.ndarray:
        return 0.5 * (self.x_edges[:-1] + self.x_edges[1:])

    @property
    def y_centers(self) -> np.ndarray:
        return 0.5 * (self.y_edges[:-1] + self.y_edges[1:])

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.y_edges) - 1, len(self.x_edges) - 1)

    @property
    def cell_areas(self) -> np.ndarray:
        return np.outer(np.diff(self.y_edges), np.diff(self.x_edges))


@dataclass(frozen=True)
class ManufacturedField:
    """A closed-form field with exact rectangular-cell means."""

    family: str
    base: float
    amplitude: float
    p1: float
    p2: float
    p3: float = 0.0
    p4: float = 0.0

    def cell_means(self, grid: RectilinearGrid) -> np.ndarray:
        """Return the exact analytic per-cell mean of this field on ``grid``.

        Each family (affine, wave, front, pulse) has a closed-form cell
        average, so the returned array is the true integral mean rather than
        a point sample -- the manufactured benchmark's ground truth.
        """
        x0, x1 = grid.x_edges[:-1], grid.x_edges[1:]
        y0, y1 = grid.y_edges[:-1], grid.y_edges[1:]
        xmid = 0.5 * (x0 + x1)
        ymid = 0.5 * (y0 + y1)
        if self.family == "affine":
            return self.base + np.add.outer(self.p2 * ymid, self.p1 * xmid)
        if self.family == "wave":
            xmean = _sinusoid_mean(x0, x1, self.p1, self.p3, sine=True)
            ymean = _sinusoid_mean(y0, y1, self.p2, self.p4, sine=False)
            return self.base + self.amplitude * np.outer(ymean, xmean)
        if self.family == "front":
            fraction = np.clip((x1 - np.maximum(x0, self.p1)) / (x1 - x0), 0.0, 1.0)
            return self.base + self.amplitude * np.broadcast_to(fraction, grid.shape)
        if self.family == "pulse":
            xfraction = _interval_fraction(x0, x1, self.p1, self.p2)
            yfraction = _interval_fraction(y0, y1, self.p3, self.p4)
            return self.base + self.amplitude * np.outer(yfraction, xfraction)
        raise ValueError(f"unknown manufactured field family: {self.family}")

    @property
    def feature_scale_fraction(self) -> float:
        if self.family == "affine":
            return 1.0
        if self.family == "wave":
            return 1.0 / max(self.p1, self.p2)
        if self.family == "front":
            return 0.02
        return min(self.p2 - self.p1, self.p4 - self.p3)


def nearest_regrid(
    values: np.ndarray, source: RectilinearGrid, target: RectilinearGrid
) -> np.ndarray:
    """Nearest-center remapping of source cell means.

    Ties go to ``argmin``'s choice: the lower-numbered cell when the two
    distances are bit-identical, otherwise whichever cell floating-point
    rounding made nearer.

    The operator treats both grids as flat rectangles. The x axis does not
    wrap and the y extremes are ordinary edges, not poles, so a global
    latitude-longitude field is out of scope.
    """
    _validate_source(values, source)
    x_index = _center_distances(source.x_centers, target.x_centers).argmin(axis=1)
    y_index = _center_distances(source.y_centers, target.y_centers).argmin(axis=1)
    return values[np.ix_(y_index, x_index)]


def nearest_tie_fraction(source: RectilinearGrid, target: RectilinearGrid) -> float:
    """Share of target cells whose nearest source centre is not unique.

    A target centre is tied along an axis when its second-nearest source
    centre is at most ``1 + NEAREST_TIE_REL_TOL`` times as far as its
    nearest. A target cell counts when its column or its row is tied.
    """
    tied_x = _tied_nearest_centers(source.x_centers, target.x_centers)
    tied_y = _tied_nearest_centers(source.y_centers, target.y_centers)
    return float(np.logical_or.outer(tied_y, tied_x).mean())


def _center_distances(source_centers: np.ndarray, target_centers: np.ndarray) -> np.ndarray:
    return np.abs(source_centers[None, :] - target_centers[:, None])


def _tied_nearest_centers(source_centers: np.ndarray, target_centers: np.ndarray) -> np.ndarray:
    if len(source_centers) < 2:
        return np.zeros(len(target_centers), dtype=bool)
    distances = np.sort(_center_distances(source_centers, target_centers), axis=1)
    return distances[:, 1] <= distances[:, 0] * (1.0 + NEAREST_TIE_REL_TOL)


def bilinear_regrid(
    values: np.ndarray, source: RectilinearGrid, target: RectilinearGrid
) -> np.ndarray:
    """Bilinear interpolation between source-cell centers.

    The operator treats both grids as flat rectangles. The x axis does not
    wrap and the y extremes are ordinary edges, not poles, so a global
    latitude-longitude field is out of scope.
    """
    _validate_source(values, source)
    along_x = np.vstack([np.interp(target.x_centers, source.x_centers, row) for row in values])
    return np.column_stack(
        [
            np.interp(target.y_centers, source.y_centers, along_x[:, column])
            for column in range(along_x.shape[1])
        ]
    )


def conservative_regrid(
    values: np.ndarray, source: RectilinearGrid, target: RectilinearGrid
) -> np.ndarray:
    """First-order conservative remapping by exact rectangular overlap.

    Source values must be finite; the operator raises ``ValueError`` on NaN
    or inf. Remap a field with missing cells with ``overlap_weighted_average``
    in ``terraroute.data.products.common``.

    The operator treats both grids as flat rectangles. The x axis does not
    wrap and the y extremes are ordinary edges, not poles, so a global
    latitude-longitude field is out of scope.
    """
    _validate_source(values, source)
    if not np.isfinite(values).all():
        raise ValueError(
            "conservative_regrid needs finite source values: a NaN or inf would spread to "
            "every target cell through the overlap products. Remap a field with missing "
            "cells with terraroute.data.products.common.overlap_weighted_average, "
            "which keeps only target cells with full finite support"
        )
    x_weights = _overlap_weights(source.x_edges, target.x_edges)
    y_weights = _overlap_weights(source.y_edges, target.y_edges)
    return y_weights @ values @ x_weights.T


def make_manufactured_plan_outcomes(
    n_events: int = 160,
    seed: int = 0,
    *,
    timing_repeats: int = 3,
    budgets: ManufacturedBudgets | None = None,
    return_fields: bool = False,
    cross_semantics: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Run real numerical operators against independently computed exact means.

    Every row of an event carries ``nearest_tie_fraction``, the share of that
    event's target cells whose nearest source centre is tied. It is a geometry
    diagnostic, not one of ``model.py``'s features.

    ``return_fields``, when true, additionally returns ``fields``: a
    ``dict`` mapping each ``event_id`` to that event's ``source_means``
    ndarray (the same array ``measured_field_features`` is computed from,
    on the ``source`` grid, before any candidate method runs). This is
    purely an additional capture of an array the loop already computes --
    it consumes no extra draws from ``rng`` and does not change a single
    value in the returned outcomes frame, only whether a second object is
    returned alongside it. Added for a Tier A CNN's own future source-image
    input (the coarse field an M3 rung 4 CNN reads for Tier B); no Tier A
    CNN is built yet -- this flag only makes the array retrievable without
    recomputing the field from generator parameters a real model would
    never have.

    ``cross_semantics``, when true, sets each event's quantity type from its
    position rather than its family. The type flips every ``len(families)``
    events, so each run of ``2 * len(families)`` events (eight) scores every
    family once as an intensive quantity and once as an extensive one. An
    ``n_events`` that is not a multiple of eight leaves the remainder leaning
    intensive. The default keeps the September rule (``front`` and ``pulse``
    extensive, the others intensive), so the seed-0 development data is
    unchanged. The choice consumes no draw from ``rng``, so grids and fields
    at a given seed are identical under both settings.
    """
    if n_events < 12:
        raise ValueError("manufactured benchmark needs at least twelve events")
    if timing_repeats < 1:
        raise ValueError("timing_repeats must be positive")
    budgets = budgets or ManufacturedBudgets()
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    fields: dict[str, np.ndarray] = {}
    families = ("affine", "wave", "front", "pulse")
    source_sizes = (8, 12, 16, 20, 24, 32)
    refinement_factors = (1.5, 2.0, 3.0, 4.0)

    for event_number in range(n_events):
        family = families[event_number % len(families)]
        n_source = int(rng.choice(source_sizes))
        refinement = float(rng.choice(refinement_factors))
        # The small non-multiple perturbation prevents every cell boundary from
        # being commensurate while retaining a coarse-to-fine experiment.
        n_target = max(
            n_source + 1, int(round(n_source * refinement)) + int(rng.choice([-1, 0, 1]))
        )
        source = RectilinearGrid.unit_square(n_source)
        target = RectilinearGrid.unit_square(n_target)
        tie_fraction = nearest_tie_fraction(source, target)
        field = _sample_field(family, rng, n_source)
        source_means = field.cell_means(source)
        exact_target = field.cell_means(target)
        features = _field_features(source_means, source, field)
        if cross_semantics:
            semantics = "extensive" if (event_number // len(families)) % 2 else "intensive"
        else:
            semantics = "extensive" if family in {"front", "pulse"} else "intensive"
        event_id = f"manufactured-{event_number:04d}"
        if return_fields:
            fields[event_id] = source_means

        for method in METHODS:
            prediction, latency = _timed_regrid(
                method, source_means, source, target, timing_repeats
            )
            scale = max(float(np.ptp(exact_target)), abs(float(exact_target.mean())) * 0.05, 1e-12)
            error = prediction - exact_target
            target_integral = float(np.sum(exact_target * target.cell_areas))
            predicted_integral = float(np.sum(prediction * target.cell_areas))
            conservation_defect = abs(predicted_integral - target_integral) / max(
                abs(target_integral), 1e-12
            )
            rows.append(
                {
                    "event_id": event_id,
                    "plan_id": f"{event_id}:{method}",
                    "method": method,
                    "eligible": True,
                    "source_family": f"analytic_{family}",
                    "variable": "manufactured_scalar",
                    "semantics": semantics,
                    "source_crs": "analytic_cartesian",
                    "target_crs": "analytic_cartesian",
                    "src_resolution_km": DOMAIN_SIZE_KM / n_source,
                    "dst_resolution_km": DOMAIN_SIZE_KM / n_target,
                    "resolution_ratio": n_target / n_source,
                    **features,
                    "missing_fraction": 0.0,
                    "domain_area_km2": DOMAIN_SIZE_KM**2,
                    "latitude_center": 0.0,
                    "valid_bounds": True,
                    "accuracy_budget": budgets.accuracy,
                    "bias_budget": budgets.bias,
                    "conservation_budget": (
                        budgets.conservation if semantics == "extensive" else np.nan
                    ),
                    "spectrum_budget": budgets.spectrum,
                    "latency_budget": budgets.latency_s,
                    "accuracy_error": float(np.mean(np.abs(error)) / scale),
                    "abs_bias": float(abs(np.mean(error)) / scale),
                    "conservation_defect_rel": conservation_defect,
                    "spectrum_deviation": _spectrum_deviation(prediction, exact_target),
                    "cold_latency_s": latency,
                    "peak_mem_mb": _working_memory_mb(method, source, target),
                    "reference_provenance": "analytic-exact",
                    "benchmark_layer": "planar_manufactured_numerical_verification",
                    "field_family": family,
                    "n_source": n_source,
                    "n_target": n_target,
                    "nearest_tie_fraction": tie_fraction,
                }
            )
    outcomes = add_joint_pass(pd.DataFrame(rows))
    if return_fields:
        return outcomes, fields
    return outcomes


def _sample_field(family: str, rng: np.random.Generator, n_source: int) -> ManufacturedField:
    if family == "affine":
        return ManufacturedField(
            family=family,
            base=4.0,
            amplitude=0.0,
            p1=float(rng.uniform(-1.6, 1.6)),
            p2=float(rng.uniform(-1.6, 1.6)),
        )
    if family == "wave":
        maximum_frequency = max(1, min(6, n_source // 3))
        return ManufacturedField(
            family=family,
            base=2.5,
            amplitude=float(rng.uniform(0.7, 1.5)),
            p1=float(rng.integers(1, maximum_frequency + 1)),
            p2=float(rng.integers(1, maximum_frequency + 1)),
            p3=float(rng.uniform(0.0, 2.0 * np.pi)),
            p4=float(rng.uniform(0.0, 2.0 * np.pi)),
        )
    if family == "front":
        return ManufacturedField(
            family=family,
            base=0.5,
            amplitude=float(rng.uniform(1.5, 3.0)),
            p1=float(rng.uniform(0.12, 0.88)),
            p2=0.0,
        )
    width_x = float(rng.uniform(0.08, 0.40))
    width_y = float(rng.uniform(0.08, 0.40))
    x0 = float(rng.uniform(0.05, 0.95 - width_x))
    y0 = float(rng.uniform(0.05, 0.95 - width_y))
    return ManufacturedField(
        family=family,
        base=0.2,
        amplitude=float(rng.uniform(2.0, 5.0)),
        p1=x0,
        p2=x0 + width_x,
        p3=y0,
        p4=y0 + width_y,
    )


def sample_manufactured_field(
    family: str, rng: np.random.Generator, n_source: int
) -> ManufacturedField:
    """Sample a manufactured field for a controlled downstream experiment."""
    return _sample_field(family, rng, n_source)


def measured_field_features(source_means: np.ndarray, source: RectilinearGrid) -> dict:
    """Pre-transformation descriptors computable from source cell means alone.

    Unlike the generator's own parameters (wave frequency, pulse widths,
    ...), everything returned here is measured off ``source_means`` and the
    source grid geometry, so it is a legitimate model feature: a real
    downstream user has the source cell means and grid, never the closed-form
    generator that produced them.

    ``feature_scale_km`` in particular used to read
    ``ManufacturedField.feature_scale_fraction`` directly -- a feature leak,
    since that fraction is derived from generator parameters the model would
    never see for a real field. It is now the smaller of the along-x and
    along-y FFT autocorrelation e-folding lengths of ``source_means`` (see
    ``_autocorrelation_efold_km``), floored at 1.0 km so a near-zero measured
    scale never collapses to an unusable feature value.
    """
    dy_km = float(np.diff(source.y_edges).mean() * DOMAIN_SIZE_KM)
    dx_km = float(np.diff(source.x_edges).mean() * DOMAIN_SIZE_KM)
    gradient_y, gradient_x = np.gradient(source_means, dy_km, dx_km)
    gradient = np.hypot(gradient_x, gradient_y)
    value_range = float(np.ptp(source_means))
    intermittent = (
        float(np.mean(np.abs(source_means - np.median(source_means)) > 0.30 * value_range))
        if value_range > 0
        else 0.0
    )
    scale_x_km = _autocorrelation_efold_km(source_means, axis=1, cell_km=dx_km)
    scale_y_km = _autocorrelation_efold_km(source_means, axis=0, cell_km=dy_km)
    return {
        "gradient_p50": float(np.quantile(gradient, 0.50)),
        "gradient_p95": float(np.quantile(gradient, 0.95)),
        "intermittency": intermittent,
        "feature_scale_km": max(min(scale_x_km, scale_y_km), 1.0),
    }


def _autocorrelation_efold_km(field: np.ndarray, *, axis: int, cell_km: float) -> float:
    """FFT-based e-folding autocorrelation length along one grid axis, in km.

    Same recipe as ``terraroute.data.grid_ops.correlation_range_km``
    (2D circular autocorrelation via FFT, then the first crossing below
    ``1/e`` of the zero-other-lag profile along one axis), generalized to
    either grid axis and to a per-axis km cell size rather than a single
    degree resolution.

    The search is bounded to ``n // 2`` lags along the chosen axis. When the
    field is smoother than that half-window can resolve, no crossing is
    found and the returned value is the clamped upper bound
    ``(n // 2) * cell_km`` -- a *lower bound* on the true correlation length,
    not a measurement of it, exactly as documented on ``correlation_range_km``.

    A field that is spatially constant (zero variance) has no decay to
    detect at all. ``correlation_range_km`` returns 0.0 for that case; this
    function instead treats "no decay to find" the same as "decay not found
    within the window" and also returns the clamped upper bound, so that a
    constant or near-constant field reads as maximally smooth (large
    feature scale) rather than collapsing ``feature_scale_km`` toward zero.
    """
    n = field.shape[axis]
    half = max(n // 2, 1)
    profile = _axis_autocorrelation_profile(field, axis=axis, half=half)
    if profile is None:
        return float(half * cell_km)
    below = np.nonzero(profile < 1.0 / np.e)[0]
    lag = int(below[0]) if below.size else half
    return float(lag * cell_km)


def _axis_autocorrelation_profile(field: np.ndarray, *, axis: int, half: int) -> np.ndarray | None:
    f = field - field.mean()
    var = f.var()
    if var < 1e-12:
        return None
    spec = np.fft.fft2(f)
    ac = np.real(np.fft.ifft2(spec * np.conj(spec))) / (f.size * var)
    return ac[0, :half] if axis == 1 else ac[:half, 0]


def _field_features(
    source_means: np.ndarray, source: RectilinearGrid, field: ManufacturedField
) -> dict:
    """Model features plus a generator-parameter value kept for audit only.

    ``field`` is used exclusively to populate
    ``audit_generator_feature_scale_km``; it plays no part in computing the
    measured features themselves (those come from ``measured_field_features``,
    a pure function of ``source_means`` and the source grid). The audit
    column is not one of ``model.py``'s ``NUMERIC_FEATURES`` /
    ``CATEGORICAL_FEATURES``, so it never reaches the model -- it exists only
    so the excluded generator-truth value stays inspectable alongside the
    measured ``feature_scale_km``.
    """
    features = measured_field_features(source_means, source)
    features["audit_generator_feature_scale_km"] = max(
        field.feature_scale_fraction * DOMAIN_SIZE_KM, 1.0
    )
    return features


def manufactured_field_features(
    source_means: np.ndarray, source: RectilinearGrid, field: ManufacturedField
) -> dict:
    """Return pre-transformation descriptors for a manufactured field.

    Kept as a thin wrapper around ``_field_features`` (measured features plus
    the generator-only audit column) so existing callers that pass ``field``
    positionally keep working; use ``measured_field_features`` directly for
    the model-feature-only computation.
    """
    return _field_features(source_means, source, field)


def _timed_regrid(
    method: str,
    values: np.ndarray,
    source: RectilinearGrid,
    target: RectilinearGrid,
    repeats: int,
) -> tuple[np.ndarray, float]:
    operators = {
        "nearest": nearest_regrid,
        "bilinear": bilinear_regrid,
        "conservative": conservative_regrid,
    }
    operator = operators[method]
    timings: list[float] = []
    result: np.ndarray | None = None
    for _ in range(repeats):
        start = perf_counter()
        result = operator(values, source, target)
        timings.append(perf_counter() - start)
    assert result is not None
    return result, float(np.median(timings))


def _sinusoid_mean(
    lower: np.ndarray,
    upper: np.ndarray,
    cycles: float,
    phase: float,
    *,
    sine: bool,
) -> np.ndarray:
    angular = 2.0 * np.pi * cycles
    if sine:
        integral = np.cos(angular * lower + phase) - np.cos(angular * upper + phase)
    else:
        integral = np.sin(angular * upper + phase) - np.sin(angular * lower + phase)
    return integral / (angular * (upper - lower))


def _interval_fraction(
    lower: np.ndarray, upper: np.ndarray, interval_lower: float, interval_upper: float
) -> np.ndarray:
    overlap = np.maximum(
        0.0,
        np.minimum(upper, interval_upper) - np.maximum(lower, interval_lower),
    )
    return overlap / (upper - lower)


def _overlap_weights(source_edges: np.ndarray, target_edges: np.ndarray) -> np.ndarray:
    source_lower = source_edges[:-1][None, :]
    source_upper = source_edges[1:][None, :]
    target_lower = target_edges[:-1][:, None]
    target_upper = target_edges[1:][:, None]
    overlap = np.maximum(
        0.0,
        np.minimum(source_upper, target_upper) - np.maximum(source_lower, target_lower),
    )
    weights = overlap / (target_upper - target_lower)
    if not np.allclose(weights.sum(axis=1), 1.0, atol=1e-12):
        raise ValueError("target grid is not fully covered by the source grid")
    return weights


def _spectrum_deviation(prediction: np.ndarray, reference: np.ndarray) -> float:
    def normalized_power(values: np.ndarray) -> np.ndarray | None:
        centered = values - values.mean()
        power = np.abs(np.fft.rfft2(centered)) ** 2
        power[0, 0] = 0.0
        total = float(power.sum())
        return None if total <= 1e-20 else power / total

    predicted_power = normalized_power(prediction)
    reference_power = normalized_power(reference)
    if predicted_power is None and reference_power is None:
        return 0.0
    if predicted_power is None or reference_power is None:
        return 1.0
    return float(0.5 * np.abs(predicted_power - reference_power).sum())


def _working_memory_mb(method: str, source: RectilinearGrid, target: RectilinearGrid) -> float:
    source_bytes = np.prod(source.shape) * 8
    target_bytes = np.prod(target.shape) * 8
    if method == "nearest":
        extra = (target.shape[0] + target.shape[1]) * 8
    elif method == "bilinear":
        extra = source.shape[0] * target.shape[1] * 8
    else:
        extra = (target.shape[0] * source.shape[0] + target.shape[1] * source.shape[1]) * 8
    return float((source_bytes + target_bytes + extra) / (1024**2))


def _validate_source(values: np.ndarray, source: RectilinearGrid) -> None:
    if np.asarray(values).shape != source.shape:
        raise ValueError(
            f"source values have shape {np.asarray(values).shape}, expected {source.shape}"
        )
