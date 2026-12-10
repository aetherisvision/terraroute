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

from terraroute.manufactured import _sinusoid_mean
from terraroute.study.estates.cases import EstateCase
from terraroute.study.holdout import HeldOutDataError, HoldoutGuard, HoldoutManifest
from terraroute.study.operators.geographic import GeoGrid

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
