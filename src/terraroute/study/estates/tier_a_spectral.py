"""The continuous Tier A generator: power-law sums of separable modes on the sphere.

Promotes ``SpectralField`` from ``notes/worked-examples/tier_a.py`` (training
data plan, Section 7.2) and puts it on a longitude-latitude domain so that
every family draws its latitude, cell size, spectral slope, anisotropy and
support fraction (``notes/estates-spec-2026-11-08.md``, Section 5.3). The
cell means are exact area-weighted means over longitude-latitude boxes, so
Tier A keeps an exact reference and the library operators are scored against
the sphere they work on.

The field in the domain's normalised coordinates ``u`` (longitude) and ``v``
(latitude), each in ``[0, 1]``, is

    f(u, v) = [BASE + sum_m a_m sin(2 pi i u + phi_m) cos(2 pi j v + psi_m) / norm] 1_R(u, v)

with modes ``i, j = 1..kmax``, amplitudes
``a_m = ((sqrt(A) i)^2 + (j / sqrt(A))^2)^(-beta/4)`` for anisotropy ``A``
(the ratio of east-west to north-south correlation lengths), ``norm`` the
root of the summed squared amplitudes, and ``R`` the support square of side
``sqrt(wet_fraction)``. Outside ``R`` the field is exactly zero.

Every draw states the five parameters the Tier A amendment holds out and
passes through :meth:`HoldoutGuard.check_tier_a`; a guard without Tier A
ranges is refused, which is the rule "freeze the Tier A ranges by amendment
before any draw" in code.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from terraroute.data.products.common import shifted_edges
from terraroute.manufactured import _sinusoid_mean
from terraroute.study.estates.cases import EstateCase, unnested_edges
from terraroute.study.holdout import HeldOutDataError, HoldoutGuard, HoldoutManifest
from terraroute.study.holdout_wave1 import Wave1HoldoutGuard, Wave1HoldoutManifest
from terraroute.study.operators.geographic import EARTH_RADIUS_KM, GeoGrid
from terraroute.study.operators.projected import (
    HRAP_SPHERE_RADIUS_M,
    NCEP_SPHERE_RADIUS_M,
    ProjectedGrid,
)
from terraroute.study.operators.vector import rotate_earth_to_grid

TIER_A_PARAMETERS: tuple[str, ...] = (
    "spectral_slope_beta",
    "anisotropy",
    "wet_fraction",
    "latitude_center_deg",
    "source_cell_deg",
)
N_SOURCE_CHOICES: tuple[int, ...] = (8, 12, 16, 20, 24, 32)
REFINEMENT_CHOICES: tuple[float, ...] = (1.5, 2.0, 3.0, 4.0)
KMAX = 6
BASE = 3.0
GRID_KIND = "rectilinear-lonlat-analytic"


@dataclass(frozen=True)
class Range:
    """A closed sampling interval, uniform in the value or in its logarithm."""

    low: float
    high: float
    log: bool = False

    def __post_init__(self) -> None:
        if not (self.low <= self.high):
            raise ValueError("a range needs low <= high")
        if self.log and self.low <= 0:
            raise ValueError("a log-uniform range needs a positive low bound")

    def sample(self, rng: np.random.Generator) -> float:
        if self.low == self.high:
            return self.low
        if self.log:
            return float(np.exp(rng.uniform(np.log(self.low), np.log(self.high))))
        return float(rng.uniform(self.low, self.high))


DEVELOPMENT_RANGES: dict[str, Range] = {
    "spectral_slope_beta": Range(1.0, 5.0),
    "anisotropy": Range(0.5, 2.0, log=True),
    # The amendment holds out (0.1, 0.3]; the development interval starts just above 0.3.
    "wet_fraction": Range(float(np.nextafter(0.3, 1.0)), 1.0),
    "latitude_center_deg": Range(25.0, 50.0),
    "source_cell_deg": Range(0.01, 0.25, log=True),
}
"""Development draws; each ends where the amendment's held-out range begins."""


def held_out_ranges(manifest: HoldoutManifest, names: Sequence[str]) -> dict[str, Range]:
    """The development ranges, with each named parameter drawn from its frozen held-out range."""
    frozen = {held.parameter: held for held in manifest.tier_a_ranges}
    if len(set(names)) != len(names) or not set(names) <= set(frozen):
        raise HeldOutDataError("name distinct parameters that each have a frozen held-out range")
    ranges = dict(DEVELOPMENT_RANGES)
    for name in names:
        low = float(np.nextafter(frozen[name].low_exclusive, frozen[name].high_inclusive))
        ranges[name] = Range(low, frozen[name].high_inclusive, log=DEVELOPMENT_RANGES[name].log)
    return ranges


class SpectralParameters(BaseModel):
    """One family of the generator: the five amendment parameters and the grid draw."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    spectral_slope_beta: float = Field(gt=0.0)
    anisotropy: float = Field(gt=0.0)
    wet_fraction: float = Field(gt=0.0, le=1.0)
    latitude_center_deg: float = Field(ge=-90.0, le=90.0)
    source_cell_deg: float = Field(gt=0.0)
    n_source: int = Field(ge=4)
    refinement: float = Field(gt=1.0)
    seed: int = Field(ge=0)
    semantics: Literal["intensive", "extensive"]

    @model_validator(mode="after")
    def _within_the_sphere(self) -> SpectralParameters:
        half = 0.5 * self.n_source * self.source_cell_deg
        if abs(self.latitude_center_deg) + half > 90.0:
            raise ValueError("the domain reaches past a pole; lower the latitude or the span")
        if half > 180.0:
            raise ValueError("the domain spans more than 360 degrees of longitude")
        return self

    @property
    def span_deg(self) -> float:
        return self.n_source * self.source_cell_deg

    @property
    def n_target(self) -> int:
        return int(round(self.n_source * self.refinement))

    def held_out_view(self) -> dict[str, float]:
        """The five parameters the amendment holds out, as ``check_tier_a`` reads them."""
        return {name: float(getattr(self, name)) for name in TIER_A_PARAMETERS}

    def sha256(self) -> str:
        return hashlib.sha256(
            json.dumps(self.model_dump(mode="json"), sort_keys=True).encode("utf-8")
        ).hexdigest()


class SpectralField:
    """Exact cell means and point values of one parameter set."""

    def __init__(self, parameters: SpectralParameters, *, kmax: int = KMAX) -> None:
        if kmax < 1:
            raise ValueError("kmax must be at least 1")
        self.parameters = parameters
        rng = np.random.default_rng(parameters.seed)
        stretch = np.sqrt(parameters.anisotropy)
        modes = []
        for i in range(1, kmax + 1):
            for j in range(1, kmax + 1):
                wavenumber = np.hypot(stretch * i, j / stretch)
                modes.append(
                    (
                        i,
                        j,
                        wavenumber ** (-parameters.spectral_slope_beta / 2.0),
                        rng.uniform(0.0, 2.0 * np.pi),
                        rng.uniform(0.0, 2.0 * np.pi),
                    )
                )
        norm = float(np.sqrt(sum(amp * amp for _, _, amp, _, _ in modes)))
        self.modes = tuple((i, j, amp / norm, px, py) for i, j, amp, px, py in modes)
        side = float(np.sqrt(parameters.wet_fraction))
        self.support = (
            float(rng.uniform(0.0, 1.0 - side)),
            float(rng.uniform(0.0, 1.0 - side)),
            side,
        )
        half = 0.5 * parameters.span_deg
        self.lon_domain = (-half, half)
        self.lat_domain = (
            parameters.latitude_center_deg - half,
            parameters.latitude_center_deg + half,
        )

    def source_grid(self) -> GeoGrid:
        return self._grid(self.parameters.n_source)

    def target_grid(self) -> GeoGrid:
        return self._grid(self.parameters.n_target)

    def _grid(self, cells: int) -> GeoGrid:
        return GeoGrid(
            np.linspace(self.lon_domain[0], self.lon_domain[1], cells + 1),
            np.linspace(self.lat_domain[0], self.lat_domain[1], cells + 1),
        )

    def _normalised(self, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u = (np.asarray(lon, dtype=float) - self.lon_domain[0]) / self.parameters.span_deg
        v = (np.asarray(lat, dtype=float) - self.lat_domain[0]) / self.parameters.span_deg
        return u, v

    def point_values(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        """The field at longitude-latitude points (degrees); broadcastable inputs."""
        u, v = self._normalised(lon, lat)
        u0, v0, side = self.support
        total = np.zeros(np.broadcast_shapes(u.shape, v.shape))
        for i, j, amp, px, py in self.modes:
            total = total + amp * np.sin(2 * np.pi * i * u + px) * np.cos(2 * np.pi * j * v + py)
        inside = (u >= u0) & (u <= u0 + side) & (v >= v0) & (v <= v0 + side)
        return np.where(inside, BASE + total, 0.0)

    def cell_means(self, grid: GeoGrid) -> np.ndarray:
        """Exact area-weighted means over the grid's boxes, indexed ``[lat, lon]``."""
        u0, v0, side = self.support
        u_lo = self._normalised(grid.lon_edges[:-1], 0.0)[0]
        u_hi = self._normalised(grid.lon_edges[1:], 0.0)[0]
        lo = np.maximum(u_lo, u0)
        hi = np.minimum(u_hi, u0 + side)
        covered_x = hi > lo
        frac_x = np.where(covered_x, (hi - lo) / (u_hi - u_lo), 0.0)
        safe_lo, safe_hi = np.where(covered_x, lo, 0.0), np.where(covered_x, hi, 1.0)

        phi_lo, phi_hi = np.deg2rad(grid.lat_edges[:-1]), np.deg2rad(grid.lat_edges[1:])
        phi0, phi1 = np.deg2rad(self.lat_domain)
        delta = phi1 - phi0
        support_lo, support_hi = phi0 + v0 * delta, phi0 + (v0 + side) * delta
        lo_y, hi_y = np.maximum(phi_lo, support_lo), np.minimum(phi_hi, support_hi)
        covered_y = hi_y > lo_y
        weight = np.sin(phi_hi) - np.sin(phi_lo)
        frac_y = np.where(covered_y, (np.sin(hi_y) - np.sin(lo_y)) / weight, 0.0)
        safe_lo_y, safe_hi_y = np.where(covered_y, lo_y, 0.0), np.where(covered_y, hi_y, 0.0)

        total = BASE * np.outer(frac_y, frac_x)
        for i, j, amp, px, py in self.modes:
            x_mean = np.where(
                covered_x, _sinusoid_mean(safe_lo, safe_hi, i, px, sine=True) * frac_x, 0.0
            )
            a = 2.0 * np.pi * j / delta
            c = py - a * phi0
            if np.isclose(a, 1.0):
                raise ValueError("a latitude mode of one radian per radian has no closed form")
            integral = 0.5 * (
                (np.sin((a + 1) * safe_hi_y + c) - np.sin((a + 1) * safe_lo_y + c)) / (a + 1)
                + (np.sin((a - 1) * safe_hi_y + c) - np.sin((a - 1) * safe_lo_y + c)) / (a - 1)
            )
            y_mean = np.where(covered_y, integral / weight, 0.0)
            total += amp * np.outer(y_mean, x_mean)
        return total


class SpectralGenerator:
    """Draw families through the guard and build their estate cases."""

    def __init__(
        self,
        guard: HoldoutGuard,
        seed: int,
        *,
        ranges: Mapping[str, Range] = DEVELOPMENT_RANGES,
        n_source_choices: Sequence[int] = N_SOURCE_CHOICES,
        refinement_choices: Sequence[float] = REFINEMENT_CHOICES,
    ) -> None:
        if not guard.manifest.tier_a_ranges:
            raise HeldOutDataError(
                "the manifest holds no Tier A ranges; freeze the Tier A amendment before any draw"
            )
        missing = set(TIER_A_PARAMETERS) - set(ranges)
        if missing:
            raise ValueError(f"ranges must cover every Tier A parameter; missing {sorted(missing)}")
        self.guard = guard
        self.seed = int(seed)
        self.ranges = dict(ranges)
        self.n_source_choices = tuple(n_source_choices)
        self.refinement_choices = tuple(refinement_choices)
        self._rng = np.random.default_rng(self.seed)
        self._drawn = 0

    def draw(self, n: int) -> list[SpectralParameters]:
        """``n`` development families, each checked by the guard before it is returned."""
        out: list[SpectralParameters] = []
        for _ in range(n):
            values = {name: self.ranges[name].sample(self._rng) for name in TIER_A_PARAMETERS}
            parameters = SpectralParameters(
                **values,
                n_source=int(self._rng.choice(self.n_source_choices)),
                refinement=float(self._rng.choice(self.refinement_choices)),
                seed=int(self._rng.integers(0, 2**31 - 1)),
                semantics="intensive" if self._drawn % 2 == 0 else "extensive",
            )
            self.guard.check_tier_a(parameters.held_out_view())
            self._drawn += 1
            out.append(parameters)
        return out

    def case(self, parameters: SpectralParameters, index: int) -> EstateCase:
        """The estate case of one family: exact means on its source and target grids."""
        self.guard.check_tier_a(parameters.held_out_view())
        field = SpectralField(parameters)
        source, target = field.source_grid(), field.target_grid()
        label = f"{self.seed}-{index:05d}"
        attributes: dict[str, str | int | float] = {
            **parameters.model_dump(mode="json"),
            "support_u0": field.support[0],
            "support_v0": field.support[1],
            "support_side": field.support[2],
            "kmax": KMAX,
            "base": BASE,
        }
        return EstateCase(
            estate="tier-a",
            config_id=f"tiera-spectral-{label}",
            family=f"spectral-{label}",
            variable="spectral",
            units="field-units",
            semantics=parameters.semantics,
            source=source,
            target=target,
            coarse=field.cell_means(source),
            reference=field.cell_means(target),
            geometry=f"downscale-r{parameters.refinement:g}",
            src_grid_kind=GRID_KIND,
            dst_grid_kind=GRID_KIND,
            reference_provenance="analytic-cell-average",
            identity=f"terraroute-spectral/{parameters.sha256()}",
            attributes=attributes,
        )

    def cases(self, n: int) -> list[EstateCase]:
        start = self._drawn
        return [self.case(p, start + k) for k, p in enumerate(self.draw(n))]


# ---------------------------------------------------------------------------
# Wave-1 Tier A v2: exact analytic truth across lat-lon, LCC, Polar Stereo,
# smooth_intensive, flux_extensive, rotated 2D vector, coarsening (2x/4x/8x),
# refinement, non-nested, and shifted grids (20,000+ deterministic cases).
# ---------------------------------------------------------------------------

TierAV2GridFamily = Literal["latlon", "lcc", "polar_stereographic"]
TierAV2QuantityClass = Literal["smooth_intensive", "flux_extensive", "vector"]
TierAV2Operation = Literal[
    "coarsening-f2",
    "coarsening-f4",
    "coarsening-f8",
    "refinement-f2",
    "refinement-f4",
    "unnested-4to3",
    "unnested-5to3",
    "shifted",
]

TIER_A_V2_GRID_FAMILIES: tuple[TierAV2GridFamily, ...] = (
    "latlon",
    "lcc",
    "polar_stereographic",
)
TIER_A_V2_QUANTITY_CLASSES: tuple[TierAV2QuantityClass, ...] = (
    "smooth_intensive",
    "flux_extensive",
    "vector",
)
TIER_A_V2_OPERATIONS: tuple[TierAV2Operation, ...] = (
    "coarsening-f2",
    "coarsening-f4",
    "coarsening-f8",
    "refinement-f2",
    "refinement-f4",
    "unnested-4to3",
    "unnested-5to3",
    "shifted",
)
TIER_A_V2_MIN_TARGET_CASES = 20_000
TIER_A_V2_DEFAULT_TARGET_CASES = 20_160
"""72 strata (3 grid families x 3 quantity classes x 8 operations) x 280 draws = 20,160 cases."""

KMAX_V2 = 8
BASE_V2_FLUX = 5.0
WIND_BASE_U_MS = 10.0
WIND_BASE_V_MS = -4.0
WIND_PERTURB_MS = 6.0
DEFAULT_V2_LONGITUDE_RANGE = Range(-120.0, -75.0)

TIER_A_V2_LCC_PROJ4 = (
    "+proj=lcc +lat_1=38.5 +lat_2=38.5 +lat_0=38.5 +lon_0=-97.5 "
    f"+a={NCEP_SPHERE_RADIUS_M} +b={NCEP_SPHERE_RADIUS_M} +nadgrids=@null +units=m +no_defs"
)
TIER_A_V2_PS_PROJ4 = (
    "+proj=stere +lat_0=90.0 +lat_ts=60.0 +lon_0=-105.0 "
    f"+a={HRAP_SPHERE_RADIUS_M} +b={HRAP_SPHERE_RADIUS_M} +nadgrids=@null +units=m +no_defs"
)

_V2_N_SOURCE_BY_OPERATION: dict[TierAV2Operation, tuple[int, ...]] = {
    "coarsening-f2": (16, 24, 32),
    "coarsening-f4": (16, 24, 32),
    "coarsening-f8": (32,),
    "refinement-f2": (8, 12, 16),
    "refinement-f4": (8, 12),
    "unnested-4to3": (12, 18, 24),
    "unnested-5to3": (12, 15, 18),
    "shifted": (12, 16, 24),
}

_V2_GRID_KIND_MAP: dict[TierAV2GridFamily, str] = {
    "latlon": "rectilinear-lonlat-analytic",
    "lcc": "lcc-analytic",
    "polar_stereographic": "polar-stereographic-analytic",
}

_V2_CRS_AND_DATUM: dict[TierAV2GridFamily, tuple[str, str]] = {
    "latlon": ("EPSG:4326", "WGS84"),
    "lcc": (TIER_A_V2_LCC_PROJ4, "NCEP_sphere_6371229"),
    "polar_stereographic": (TIER_A_V2_PS_PROJ4, "HRAP_sphere_6371200"),
}

_V2_UNITS_BY_CLASS: dict[TierAV2QuantityClass, str] = {
    "smooth_intensive": "K",
    "flux_extensive": "mm/h",
    "vector": "m/s",
}

_V2_VAR_BY_CLASS: dict[TierAV2QuantityClass, str] = {
    "smooth_intensive": "spectral_temperature",
    "flux_extensive": "spectral_flux",
    "vector": "spectral_wind_10m",
}


def held_out_ranges_wave1(
    manifest: Wave1HoldoutManifest, names: Sequence[str]
) -> dict[str, Range]:
    """Development ranges with each named parameter swapped to its frozen Wave-1 held-out range."""
    frozen = {held.parameter: held for held in manifest.tier_a_v2_ranges}
    if len(set(names)) != len(names) or not set(names) <= set(frozen):
        raise HeldOutDataError(
            "name distinct parameters that each have a frozen Wave-1 Tier A v2 held-out range"
        )
    ranges = dict(DEVELOPMENT_RANGES)
    for name in names:
        low = float(np.nextafter(frozen[name].low_exclusive, frozen[name].high_inclusive))
        ranges[name] = Range(low, frozen[name].high_inclusive, log=DEVELOPMENT_RANGES[name].log)
    return ranges


def _operation_target_count(operation: TierAV2Operation, n_source: int) -> int:
    if operation == "shifted":
        return n_source
    if operation.startswith("coarsening-f"):
        factor = int(operation.removeprefix("coarsening-f"))
        if n_source % factor != 0 or n_source // factor < 2:
            raise ValueError(
                f"n_source={n_source} must be divisible by {factor} with n_target >= 2"
            )
        return n_source // factor
    if operation.startswith("refinement-f"):
        factor = int(operation.removeprefix("refinement-f"))
        return n_source * factor
    if operation == "unnested-4to3":
        if n_source % 3 != 0:
            raise ValueError(f"unnested-4to3 requires n_source divisible by 3, got {n_source}")
        return (n_source // 3) * 4
    if operation == "unnested-5to3":
        if n_source % 3 != 0:
            raise ValueError(f"unnested-5to3 requires n_source divisible by 3, got {n_source}")
        return (n_source // 3) * 5
    raise ValueError(f"unsupported Tier A v2 operation {operation!r}")


class TierAV2Parameters(BaseModel):
    """One Wave-1 Tier A v2 analytic draw across grid family, quantity class, and geometry."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    spectral_slope_beta: float = Field(gt=0.0)
    anisotropy: float = Field(gt=0.0)
    wet_fraction: float = Field(gt=0.0, le=1.0)
    latitude_center_deg: float = Field(ge=-85.0, le=85.0)
    source_cell_deg: float = Field(gt=0.0)
    longitude_center_deg: float = Field(default=-97.5, ge=-180.0, le=180.0)
    n_source: int = Field(ge=4)
    operation: TierAV2Operation
    grid_family: TierAV2GridFamily
    quantity_class: TierAV2QuantityClass
    seed: int = Field(ge=0)
    kmax: int = Field(default=KMAX_V2, ge=1)

    @model_validator(mode="after")
    def _validate_geometry_and_sphere(self) -> TierAV2Parameters:
        _operation_target_count(self.operation, self.n_source)
        half = 0.5 * self.n_source * self.source_cell_deg
        if abs(self.latitude_center_deg) + half > 89.5:
            raise ValueError("the domain reaches past a pole; lower latitude or span")
        if half > 179.5:
            raise ValueError("the domain spans more than 359 degrees of longitude")
        return self

    @property
    def span_deg(self) -> float:
        return self.n_source * self.source_cell_deg

    @property
    def n_target(self) -> int:
        return _operation_target_count(self.operation, self.n_source)

    @property
    def operation_direction(self) -> str:
        if self.operation == "shifted":
            return "same_scale_shift"
        if self.operation.startswith("coarsening-"):
            return "coarsening"
        return "refinement"

    def held_out_view(self) -> dict[str, float]:
        """The five parameters checked by :meth:`Wave1HoldoutGuard.check_tier_a_v2`."""
        return {name: float(getattr(self, name)) for name in TIER_A_PARAMETERS}

    def sha256(self) -> str:
        return hashlib.sha256(
            json.dumps(self.model_dump(mode="json"), sort_keys=True).encode("utf-8")
        ).hexdigest()


@dataclass(frozen=True)
class ProjectedTierAV2Case:
    """Exact analytic Tier A v2 case on ``ProjectedGrid`` (LCC or Polar Stereographic)."""

    parameters: TierAV2Parameters
    config_id: str
    source_projected: ProjectedGrid
    target_projected: ProjectedGrid
    coarse: np.ndarray
    reference: np.ndarray
    meridian_convergence_source_deg: np.ndarray
    meridian_convergence_target_deg: np.ndarray
    uv_relative_to_grid: bool = False
    u_grid_source: np.ndarray | None = None
    v_grid_source: np.ndarray | None = None
    u_earth_source: np.ndarray | None = None
    v_earth_source: np.ndarray | None = None
    u_earth_target: np.ndarray | None = None
    v_earth_target: np.ndarray | None = None


def _build_spectral_modes(
    *,
    beta: float,
    anisotropy: float,
    kmax: int,
    seed: int,
    flux_nonnegative_base: float | None = None,
) -> tuple[tuple[int, int, float, float, float], ...]:
    rng = np.random.default_rng(seed)
    stretch = np.sqrt(anisotropy)
    raw: list[tuple[int, int, float, float, float]] = []
    for i in range(1, kmax + 1):
        for j in range(1, kmax + 1):
            wavenumber = float(np.hypot(stretch * i, j / stretch))
            raw.append(
                (
                    i,
                    j,
                    wavenumber ** (-beta / 2.0),
                    float(rng.uniform(0.0, 2.0 * np.pi)),
                    float(rng.uniform(0.0, 2.0 * np.pi)),
                )
            )
    l2_norm = float(np.sqrt(sum(amp * amp for _, _, amp, _, _ in raw)))
    scale = 1.0 / l2_norm
    if flux_nonnegative_base is not None:
        l1_after_l2 = sum(amp * scale for _, _, amp, _, _ in raw)
        if l1_after_l2 > 0.75 * flux_nonnegative_base:
            scale *= (0.75 * flux_nonnegative_base) / l1_after_l2
    return tuple((i, j, amp * scale, px, py) for i, j, amp, px, py in raw)


def _spherical_cell_means_for_modes(
    modes: tuple[tuple[int, int, float, float, float], ...],
    base: float,
    support: tuple[float, float, float],
    lon_domain: tuple[float, float],
    lat_domain: tuple[float, float],
    grid: GeoGrid,
) -> np.ndarray:
    span_lon = lon_domain[1] - lon_domain[0]
    u0, v0, side = support
    u_lo = (grid.lon_edges[:-1] - lon_domain[0]) / span_lon
    u_hi = (grid.lon_edges[1:] - lon_domain[0]) / span_lon
    lo = np.maximum(u_lo, u0)
    hi = np.minimum(u_hi, u0 + side)
    covered_x = hi > lo
    frac_x = np.where(covered_x, (hi - lo) / (u_hi - u_lo), 0.0)
    safe_lo, safe_hi = np.where(covered_x, lo, 0.0), np.where(covered_x, hi, 1.0)

    phi_lo, phi_hi = np.deg2rad(grid.lat_edges[:-1]), np.deg2rad(grid.lat_edges[1:])
    phi0, phi1 = np.deg2rad(lat_domain)
    delta = phi1 - phi0
    support_lo, support_hi = phi0 + v0 * delta, phi0 + (v0 + side) * delta
    lo_y, hi_y = np.maximum(phi_lo, support_lo), np.minimum(phi_hi, support_hi)
    covered_y = hi_y > lo_y
    weight = np.sin(phi_hi) - np.sin(phi_lo)
    frac_y = np.where(covered_y, (np.sin(hi_y) - np.sin(lo_y)) / weight, 0.0)
    safe_lo_y, safe_hi_y = np.where(covered_y, lo_y, 0.0), np.where(covered_y, hi_y, 0.0)

    total = base * np.outer(frac_y, frac_x)
    for i, j, amp, px, py in modes:
        x_mean = np.where(
            covered_x, _sinusoid_mean(safe_lo, safe_hi, i, px, sine=True) * frac_x, 0.0
        )
        a = 2.0 * np.pi * j / delta
        c = py - a * phi0
        if np.isclose(a, 1.0):
            raise ValueError("a latitude mode of one radian per radian has no closed form")
        integral = 0.5 * (
            (np.sin((a + 1) * safe_hi_y + c) - np.sin((a + 1) * safe_lo_y + c)) / (a + 1)
            + (np.sin((a - 1) * safe_hi_y + c) - np.sin((a - 1) * safe_lo_y + c)) / (a - 1)
        )
        y_mean = np.where(covered_y, integral / weight, 0.0)
        total += amp * np.outer(y_mean, x_mean)
    return total


def _cartesian_cell_means_for_modes(
    modes: tuple[tuple[int, int, float, float, float], ...],
    base: float,
    support: tuple[float, float, float],
    x_domain: tuple[float, float],
    y_domain: tuple[float, float],
    x_edges: np.ndarray,
    y_edges: np.ndarray,
) -> np.ndarray:
    """Exact 2-D analytic cell average on a Cartesian projected grid ``[y, x]``."""
    span_x = x_domain[1] - x_domain[0]
    span_y = y_domain[1] - y_domain[0]
    u0, v0, side = support

    u_lo = (x_edges[:-1] - x_domain[0]) / span_x
    u_hi = (x_edges[1:] - x_domain[0]) / span_x
    lo_x = np.maximum(u_lo, u0)
    hi_x = np.minimum(u_hi, u0 + side)
    cov_x = hi_x > lo_x
    frac_x = np.where(cov_x, (hi_x - lo_x) / (u_hi - u_lo), 0.0)
    safe_lo_x, safe_hi_x = np.where(cov_x, lo_x, 0.0), np.where(cov_x, hi_x, 1.0)

    v_lo = (y_edges[:-1] - y_domain[0]) / span_y
    v_hi = (y_edges[1:] - y_domain[0]) / span_y
    lo_y = np.maximum(v_lo, v0)
    hi_y = np.minimum(v_hi, v0 + side)
    cov_y = hi_y > lo_y
    frac_y = np.where(cov_y, (hi_y - lo_y) / (v_hi - v_lo), 0.0)
    safe_lo_y, safe_hi_y = np.where(cov_y, lo_y, 0.0), np.where(cov_y, hi_y, 1.0)

    total = base * np.outer(frac_y, frac_x)
    for i, j, amp, px, py in modes:
        x_mean = np.where(
            cov_x, _sinusoid_mean(safe_lo_x, safe_hi_x, i, px, sine=True) * frac_x, 0.0
        )
        y_mean = np.where(
            cov_y, _sinusoid_mean(safe_lo_y, safe_hi_y, j, py, sine=False) * frac_y, 0.0
        )
        total += amp * np.outer(y_mean, x_mean)
    return total


class TierAV2Field:
    """Exact analytic truth field for Wave-1 Tier A v2 (smooth, flux, and rotated 2-D vector)."""

    def __init__(self, parameters: TierAV2Parameters) -> None:
        self.parameters = parameters
        half = 0.5 * parameters.span_deg
        self.lon_domain = (
            parameters.longitude_center_deg - half,
            parameters.longitude_center_deg + half,
        )
        self.lat_domain = (
            parameters.latitude_center_deg - half,
            parameters.latitude_center_deg + half,
        )

        if parameters.quantity_class == "flux_extensive":
            self.modes = _build_spectral_modes(
                beta=parameters.spectral_slope_beta,
                anisotropy=parameters.anisotropy,
                kmax=parameters.kmax,
                seed=parameters.seed,
                flux_nonnegative_base=BASE_V2_FLUX,
            )
            rng_sup = np.random.default_rng(parameters.seed + 17)
            side = float(np.sqrt(parameters.wet_fraction))
            self.support = (
                float(rng_sup.uniform(0.0, 1.0 - side)),
                float(rng_sup.uniform(0.0, 1.0 - side)),
                side,
            )
            self.base = BASE_V2_FLUX
            self.v_modes = None
        elif parameters.quantity_class == "smooth_intensive":
            self.modes = _build_spectral_modes(
                beta=parameters.spectral_slope_beta,
                anisotropy=parameters.anisotropy,
                kmax=parameters.kmax,
                seed=parameters.seed,
            )
            self.support = (0.0, 0.0, 1.0)
            self.base = BASE
            self.v_modes = None
        else:
            self.modes = _build_spectral_modes(
                beta=parameters.spectral_slope_beta,
                anisotropy=parameters.anisotropy,
                kmax=parameters.kmax,
                seed=parameters.seed,
            )
            self.v_modes = _build_spectral_modes(
                beta=parameters.spectral_slope_beta,
                anisotropy=parameters.anisotropy,
                kmax=parameters.kmax,
                seed=parameters.seed ^ 0x5A5A5A5A,
            )
            self.support = (0.0, 0.0, 1.0)
            self.base = WIND_BASE_U_MS

    def _geo_edges_pair(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        op = self.parameters.operation
        n_src = self.parameters.n_source
        n_dst = self.parameters.n_target
        lon0, lon1 = self.lon_domain
        lat0, lat1 = self.lat_domain
        if op == "shifted":
            src_lon = np.linspace(lon0, lon1, n_src + 1)
            src_lat = np.linspace(lat0, lat1, n_src + 1)
            dst_lon = shifted_edges(src_lon)
            dst_lat = shifted_edges(src_lat)
        elif op in ("unnested-4to3", "unnested-5to3"):
            factor = 4 if op == "unnested-4to3" else 5
            dst_lon = np.linspace(lon0, lon1, n_dst + 1)
            dst_lat = np.linspace(lat0, lat1, n_dst + 1)
            src_lon = unnested_edges(dst_lon, factor, 3)
            src_lat = unnested_edges(dst_lat, factor, 3)
        else:
            src_lon = np.linspace(lon0, lon1, n_src + 1)
            src_lat = np.linspace(lat0, lat1, n_src + 1)
            dst_lon = np.linspace(lon0, lon1, n_dst + 1)
            dst_lat = np.linspace(lat0, lat1, n_dst + 1)
        return src_lon, src_lat, dst_lon, dst_lat

    def source_grid(self) -> GeoGrid:
        src_lon, src_lat, _, _ = self._geo_edges_pair()
        return GeoGrid(src_lon, src_lat)

    def target_grid(self) -> GeoGrid:
        _, _, dst_lon, dst_lat = self._geo_edges_pair()
        return GeoGrid(dst_lon, dst_lat)

    def _projected_pair(self) -> tuple[ProjectedGrid, ProjectedGrid]:
        family = self.parameters.grid_family
        if family == "latlon":
            raise ValueError("latlon grid_family does not define a ProjectedGrid")
        dx_m = max(
            1000.0,
            float(
                EARTH_RADIUS_KM
                * 1000.0
                * np.deg2rad(self.parameters.source_cell_deg)
            ),
        )
        n_src = self.parameters.n_source
        n_dst = self.parameters.n_target
        lon1 = self.lon_domain[0]
        lat1 = self.lat_domain[0]
        if family == "lcc":
            base_src = ProjectedGrid.hrrr_lcc(
                nx=n_src,
                ny=n_src,
                dx_m=dx_m,
                dy_m=dx_m,
                lon1_deg=lon1,
                lat1_deg=lat1,
                uv_relative_to_grid=True,
                name="tier_a_v2_lcc_src",
            )
            proj4 = base_src.proj4
            radius = NCEP_SPHERE_RADIUS_M
        else:
            base_src = ProjectedGrid.stage4_polar_stereographic(
                nx=n_src,
                ny=n_src,
                dx_m=dx_m,
                dy_m=dx_m,
                lon1_deg=lon1,
                lat1_deg=lat1,
                uv_relative_to_grid=True,
                name="tier_a_v2_ps_src",
            )
            proj4 = base_src.proj4
            radius = HRAP_SPHERE_RADIUS_M

        x0, x1 = float(base_src.x_edges[0]), float(base_src.x_edges[-1])
        y0, y1 = float(base_src.y_edges[0]), float(base_src.y_edges[-1])
        op = self.parameters.operation
        if op == "shifted":
            src_x, src_y = base_src.x_edges, base_src.y_edges
            dst_x, dst_y = shifted_edges(src_x), shifted_edges(src_y)
        elif op in ("unnested-4to3", "unnested-5to3"):
            factor = 4 if op == "unnested-4to3" else 5
            dst_x = np.linspace(x0, x1, n_dst + 1)
            dst_y = np.linspace(y0, y1, n_dst + 1)
            src_x = unnested_edges(dst_x, factor, 3)
            src_y = unnested_edges(dst_y, factor, 3)
        else:
            src_x, src_y = base_src.x_edges, base_src.y_edges
            dst_x = np.linspace(x0, x1, n_dst + 1)
            dst_y = np.linspace(y0, y1, n_dst + 1)

        src_grid = ProjectedGrid(
            x_edges=src_x,
            y_edges=src_y,
            proj4=proj4,
            projection_family=family,
            earth_radius_m=radius,
            datum_policy="nadgrids_null",
            uv_relative_to_grid=True,
            name=f"tier_a_v2_{family}_src",
        )
        dst_grid = ProjectedGrid(
            x_edges=dst_x,
            y_edges=dst_y,
            proj4=proj4,
            projection_family=family,
            earth_radius_m=radius,
            datum_policy="nadgrids_null",
            uv_relative_to_grid=True,
            name=f"tier_a_v2_{family}_dst",
        )
        return src_grid, dst_grid

    def source_projected_grid(self) -> ProjectedGrid:
        return self._projected_pair()[0]

    def target_projected_grid(self) -> ProjectedGrid:
        return self._projected_pair()[1]

    def cell_means(self, grid: GeoGrid) -> np.ndarray:
        """Exact area-weighted spherical cell means on ``grid``."""
        if self.parameters.quantity_class == "vector":
            u_m, v_m = self.vector_cell_means(grid)
            return np.hypot(u_m, v_m)
        return _spherical_cell_means_for_modes(
            self.modes,
            self.base,
            self.support,
            self.lon_domain,
            self.lat_domain,
            grid,
        )

    def vector_cell_means(self, grid: GeoGrid) -> tuple[np.ndarray, np.ndarray]:
        """Exact Earth-relative ``(u_east, v_north)`` spherical cell means on ``grid``."""
        if self.parameters.quantity_class != "vector" or self.v_modes is None:
            raise ValueError("vector_cell_means requires quantity_class='vector'")
        u_raw = _spherical_cell_means_for_modes(
            self.modes, 0.0, self.support, self.lon_domain, self.lat_domain, grid
        )
        v_raw = _spherical_cell_means_for_modes(
            self.v_modes, 0.0, self.support, self.lon_domain, self.lat_domain, grid
        )
        return WIND_BASE_U_MS + WIND_PERTURB_MS * u_raw, WIND_BASE_V_MS + WIND_PERTURB_MS * v_raw

    def projected_cell_means(
        self,
        grid: ProjectedGrid,
        *,
        domain_grid: ProjectedGrid | None = None,
    ) -> np.ndarray:
        """Exact Cartesian projected cell means on ``grid``."""
        ref = self.source_projected_grid() if domain_grid is None else domain_grid
        x_dom = (float(ref.x_edges[0]), float(ref.x_edges[-1]))
        y_dom = (float(ref.y_edges[0]), float(ref.y_edges[-1]))
        if self.parameters.quantity_class == "vector":
            u_m, v_m = self.projected_vector_cell_means(grid, domain_grid=ref)
            return np.hypot(u_m, v_m)
        return _cartesian_cell_means_for_modes(
            self.modes,
            self.base,
            self.support,
            x_dom,
            y_dom,
            grid.x_edges,
            grid.y_edges,
        )

    def projected_vector_cell_means(
        self,
        grid: ProjectedGrid,
        *,
        domain_grid: ProjectedGrid | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact Earth-relative ``(u_east, v_north)`` Cartesian cell means on ``grid``."""
        if self.parameters.quantity_class != "vector" or self.v_modes is None:
            raise ValueError("projected_vector_cell_means requires quantity_class='vector'")
        ref = self.source_projected_grid() if domain_grid is None else domain_grid
        x_dom = (float(ref.x_edges[0]), float(ref.x_edges[-1]))
        y_dom = (float(ref.y_edges[0]), float(ref.y_edges[-1]))
        u_raw = _cartesian_cell_means_for_modes(
            self.modes, 0.0, self.support, x_dom, y_dom, grid.x_edges, grid.y_edges
        )
        v_raw = _cartesian_cell_means_for_modes(
            self.v_modes, 0.0, self.support, x_dom, y_dom, grid.x_edges, grid.y_edges
        )
        return WIND_BASE_U_MS + WIND_PERTURB_MS * u_raw, WIND_BASE_V_MS + WIND_PERTURB_MS * v_raw

    def projected_grid_relative_winds(
        self,
        grid: ProjectedGrid,
        *,
        domain_grid: ProjectedGrid | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Grid-relative ``(u_grid, v_grid)`` rotated via ``grid.meridian_convergence_deg()``."""
        u_east, v_north = self.projected_vector_cell_means(grid, domain_grid=domain_grid)
        return rotate_earth_to_grid(u_east, v_north, grid.meridian_convergence_deg())


class TierAV2Generator:
    """Wave-1 Tier A v2 stratified analytic generator honoring :class:`Wave1HoldoutGuard`."""

    def __init__(
        self,
        guard: Wave1HoldoutGuard,
        seed: int,
        *,
        ranges: Mapping[str, Range] = DEVELOPMENT_RANGES,
        grid_families: Sequence[TierAV2GridFamily] = TIER_A_V2_GRID_FAMILIES,
        quantity_classes: Sequence[TierAV2QuantityClass] = TIER_A_V2_QUANTITY_CLASSES,
        operations: Sequence[TierAV2Operation] = TIER_A_V2_OPERATIONS,
        longitude_range: Range = DEFAULT_V2_LONGITUDE_RANGE,
        kmax: int = KMAX_V2,
    ) -> None:
        guard.check_product("tier_a_v2")
        if not guard.manifest.tier_a_v2_ranges:
            raise HeldOutDataError(
                "Wave-1 manifest holds no tier_a_v2_ranges; freeze Stage E0 before any draw"
            )
        missing = set(TIER_A_PARAMETERS) - set(ranges)
        if missing:
            raise ValueError(f"ranges must cover every Tier A parameter; missing {sorted(missing)}")
        if not grid_families or not quantity_classes or not operations:
            raise ValueError("grid_families, quantity_classes, and operations must be non-empty")
        if kmax < 1:
            raise ValueError("kmax must be at least 1")
        self.guard = guard
        self.seed = int(seed)
        self.ranges = dict(ranges)
        self.grid_families = tuple(grid_families)
        self.quantity_classes = tuple(quantity_classes)
        self.operations = tuple(operations)
        self.longitude_range = longitude_range
        self.kmax = int(kmax)
        self._strata: tuple[
            tuple[TierAV2GridFamily, TierAV2QuantityClass, TierAV2Operation], ...
        ] = tuple(
            (gf, qc, op)
            for op in self.operations
            for qc in self.quantity_classes
            for gf in self.grid_families
        )
        self._rng = np.random.default_rng(self.seed)
        self._drawn = 0

    @property
    def n_strata(self) -> int:
        return len(self._strata)

    def draw(self, n: int = TIER_A_V2_DEFAULT_TARGET_CASES) -> list[TierAV2Parameters]:
        """Draw ``n`` stratified Tier A v2 parameter sets checked by ``Wave1HoldoutGuard``."""
        if n < 0:
            raise ValueError("n must be non-negative")
        out: list[TierAV2Parameters] = []
        n_strata = len(self._strata)
        for _ in range(n):
            grid_family, quantity_class, operation = self._strata[self._drawn % n_strata]
            values = {name: self.ranges[name].sample(self._rng) for name in TIER_A_PARAMETERS}
            n_src_choices = _V2_N_SOURCE_BY_OPERATION[operation]
            n_source = int(n_src_choices[int(self._rng.integers(0, len(n_src_choices)))])
            lon_center = self.longitude_range.sample(self._rng)
            params = TierAV2Parameters(
                **values,
                longitude_center_deg=lon_center,
                n_source=n_source,
                operation=operation,
                grid_family=grid_family,
                quantity_class=quantity_class,
                seed=int(self._rng.integers(0, 2**31 - 1)),
                kmax=self.kmax,
            )
            self.guard.check_tier_a_v2(params.held_out_view())
            self._drawn += 1
            out.append(params)
        return out

    def projected_case(
        self, parameters: TierAV2Parameters, index: int
    ) -> ProjectedTierAV2Case:
        """Build exact analytic arrays on ``ProjectedGrid`` for LCC / Polar Stereo draws."""
        self.guard.check_tier_a_v2(parameters.held_out_view())
        if parameters.grid_family == "latlon":
            raise ValueError("projected_case requires grid_family 'lcc' or 'polar_stereographic'")
        field = TierAV2Field(parameters)
        src_proj, dst_proj = field._projected_pair()
        conv_src = src_proj.meridian_convergence_deg()
        conv_dst = dst_proj.meridian_convergence_deg()
        label = f"{self.seed}-{index:05d}"
        config_id = (
            f"tiera-v2-{parameters.grid_family}-{parameters.quantity_class}-"
            f"{parameters.operation}-{label}"
        )
        if parameters.quantity_class == "vector":
            u_e_src, v_n_src = field.projected_vector_cell_means(src_proj, domain_grid=src_proj)
            u_e_dst, v_n_dst = field.projected_vector_cell_means(dst_proj, domain_grid=src_proj)
            u_g_src, v_g_src = rotate_earth_to_grid(u_e_src, v_n_src, conv_src)
            return ProjectedTierAV2Case(
                parameters=parameters,
                config_id=config_id,
                source_projected=src_proj,
                target_projected=dst_proj,
                coarse=np.hypot(u_e_src, v_n_src),
                reference=np.hypot(u_e_dst, v_n_dst),
                meridian_convergence_source_deg=conv_src,
                meridian_convergence_target_deg=conv_dst,
                uv_relative_to_grid=True,
                u_grid_source=u_g_src,
                v_grid_source=v_g_src,
                u_earth_source=u_e_src,
                v_earth_source=v_n_src,
                u_earth_target=u_e_dst,
                v_earth_target=v_n_dst,
            )
        return ProjectedTierAV2Case(
            parameters=parameters,
            config_id=config_id,
            source_projected=src_proj,
            target_projected=dst_proj,
            coarse=field.projected_cell_means(src_proj, domain_grid=src_proj),
            reference=field.projected_cell_means(dst_proj, domain_grid=src_proj),
            meridian_convergence_source_deg=conv_src,
            meridian_convergence_target_deg=conv_dst,
            uv_relative_to_grid=False,
        )

    def case(self, parameters: TierAV2Parameters, index: int) -> EstateCase:
        """Build one Schema 0.8 ``EstateCase`` with exact analytic truth."""
        self.guard.check_tier_a_v2(parameters.held_out_view())
        field = TierAV2Field(parameters)
        source, target = field.source_grid(), field.target_grid()
        crs_str, datum_str = _V2_CRS_AND_DATUM[parameters.grid_family]
        grid_kind = _V2_GRID_KIND_MAP[parameters.grid_family]
        label = f"{self.seed}-{index:05d}"
        config_id = (
            f"tiera-v2-{parameters.grid_family.replace('_', '')}-"
            f"{parameters.quantity_class.replace('_', '')}-{parameters.operation}-{label}"
        )

        max_conv_deg = 0.0
        uv_rel_flag = 0
        if parameters.grid_family != "latlon":
            src_proj = field.source_projected_grid()
            max_conv_deg = float(np.max(np.abs(src_proj.meridian_convergence_deg())))
            uv_rel_flag = 1 if parameters.quantity_class == "vector" else 0

        attributes: dict[str, str | int | float] = {
            "spectral_slope_beta": parameters.spectral_slope_beta,
            "anisotropy": parameters.anisotropy,
            "wet_fraction": parameters.wet_fraction,
            "latitude_center_deg": parameters.latitude_center_deg,
            "longitude_center_deg": parameters.longitude_center_deg,
            "source_cell_deg": parameters.source_cell_deg,
            "n_source": parameters.n_source,
            "n_target": parameters.n_target,
            "grid_family": parameters.grid_family,
            "quantity_class": parameters.quantity_class,
            "operation": parameters.operation,
            "kmax": parameters.kmax,
            "support_u0": field.support[0],
            "support_v0": field.support[1],
            "support_side": field.support[2],
            "uv_relative_to_grid": uv_rel_flag,
            "meridian_convergence_max_deg": max_conv_deg,
            "tier_a_version": "v2",
        }

        if parameters.quantity_class == "vector":
            u_coarse, v_coarse = field.vector_cell_means(source)
            u_ref, v_ref = field.vector_cell_means(target)
            coarse = np.hypot(u_coarse, v_coarse)
            reference = np.hypot(u_ref, v_ref)
        else:
            u_coarse = v_coarse = u_ref = v_ref = None
            coarse = field.cell_means(source)
            reference = field.cell_means(target)

        return EstateCase(
            estate="tier-a",
            config_id=config_id,
            family=f"tier-a-v2-{parameters.grid_family}-{label}",
            variable=_V2_VAR_BY_CLASS[parameters.quantity_class],
            units=_V2_UNITS_BY_CLASS[parameters.quantity_class],
            semantics=parameters.quantity_class,
            source=source,
            target=target,
            coarse=coarse,
            reference=reference,
            geometry=parameters.operation,
            src_grid_kind=grid_kind,
            dst_grid_kind=grid_kind,
            reference_provenance="analytic-cell-average",
            identity=f"terraroute-spectral-v2/{parameters.sha256()}",
            vacuous_methods=(),
            attributes=attributes,
            src_crs=crs_str,
            dst_crs=crs_str,
            src_datum=datum_str,
            dst_datum=datum_str,
            u_coarse=u_coarse,
            v_coarse=v_coarse,
            u_reference=u_ref,
            v_reference=v_ref,
        )

    def cases(self, n: int) -> list[EstateCase]:
        start = self._drawn
        return [self.case(p, start + k) for k, p in enumerate(self.draw(n))]
