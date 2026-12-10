"""The continuous Tier A generator with exact spherical cell means (spec Section 5.3).

The guard is built from the proposal plus the Tier A amendment of
``feat/holdout-tier-a-amendment`` mirrored in memory, until both branches
merge and the frozen chain holds the ranges.
"""

from __future__ import annotations

import numpy as np
import pytest

from terraroute.study.estates.cases import EstateCase
from terraroute.study.estates.tier_a_spectral import (
    BASE,
    DEVELOPMENT_RANGES,
    TIER_A_PARAMETERS,
    Range,
    SpectralField,
    SpectralGenerator,
    SpectralParameters,
    held_out_ranges,
)
from terraroute.study.holdout import (
    ConfirmatoryGuard,
    HeldOutDataError,
    HeldOutRange,
    HoldoutGuard,
    amend,
    proposed_manifest,
)
from terraroute.study.operators.geographic import GeoGrid, spherical_cell_areas

HELD_OUT = {
    "spectral_slope_beta": (5.0, 6.0),
    "anisotropy": (2.0, 4.0),
    "wet_fraction": (0.1, 0.3),
    "latitude_center_deg": (50.0, 65.0),
    "source_cell_deg": (0.25, 1.0),
}


def _guard(*, with_ranges: bool = True) -> HoldoutGuard:
    manifest = proposed_manifest()
    if with_ranges:
        ranges = tuple(
            HeldOutRange(parameter=name, low_exclusive=low, high_inclusive=high, note="test")
            for name, (low, high) in HELD_OUT.items()
        )
        manifest = amend(manifest, "2026-11-09", tier_a_ranges=ranges)
    return HoldoutGuard(manifest)


def _parameters(**overrides) -> SpectralParameters:
    values = dict(
        spectral_slope_beta=2.5,
        anisotropy=1.0,
        wet_fraction=1.0,
        latitude_center_deg=40.0,
        source_cell_deg=0.25,
        n_source=8,
        refinement=1.5,
        seed=7,
        semantics="intensive",
    )
    values.update(overrides)
    return SpectralParameters(**values)


def _quadrature_means(field: SpectralField, grid: GeoGrid, points: int = 400) -> np.ndarray:
    """Midpoint-rule cell means with the cos(lat) area weight, for a smooth field."""
    out = np.empty(grid.shape)
    for iy in range(grid.shape[0]):
        lat = np.linspace(grid.lat_edges[iy], grid.lat_edges[iy + 1], points + 1)
        lat = 0.5 * (lat[:-1] + lat[1:])
        weight = np.cos(np.deg2rad(lat))
        for ix in range(grid.shape[1]):
            lon = np.linspace(grid.lon_edges[ix], grid.lon_edges[ix + 1], points + 1)
            lon = 0.5 * (lon[:-1] + lon[1:])
            values = field.point_values(lon[None, :], lat[:, None])
            out[iy, ix] = (values * weight[:, None]).sum() / (weight.sum() * points)
    return out


def test_one_mode_cell_means_match_quadrature():
    field = SpectralField(_parameters(), kmax=1)
    grid = field.source_grid()
    np.testing.assert_allclose(
        field.cell_means(grid), _quadrature_means(field, grid), rtol=0, atol=1e-6
    )


def test_full_field_cell_means_match_quadrature_and_vary_with_latitude():
    field = SpectralField(_parameters(anisotropy=1.7, spectral_slope_beta=1.2))
    grid = field.target_grid()
    means = field.cell_means(grid)
    np.testing.assert_allclose(means, _quadrature_means(field, grid), rtol=0, atol=2e-6)
    assert means.std() > 0.1


def test_the_integral_is_the_same_on_the_source_and_target_grids_with_a_dry_region():
    field = SpectralField(_parameters(wet_fraction=0.3, n_source=12, refinement=1.5))
    source, target = field.source_grid(), field.target_grid()
    coarse, fine = field.cell_means(source), field.cell_means(target)
    total_source = float((coarse * spherical_cell_areas(source)).sum())
    total_target = float((fine * spherical_cell_areas(target)).sum())
    assert total_source == pytest.approx(total_target, rel=1e-10)
    assert (fine == 0.0).any(), "cells outside the support are exactly dry"
    assert np.isfinite(fine).all()


def test_the_support_square_covers_the_stated_fraction_of_the_domain():
    field = SpectralField(_parameters(wet_fraction=0.25, n_source=32, refinement=2.0))
    grid = field.target_grid()
    lon = 0.5 * (grid.lon_edges[:-1] + grid.lon_edges[1:])
    lat = 0.5 * (grid.lat_edges[:-1] + grid.lat_edges[1:])
    wet = field.point_values(lon[None, :], lat[:, None]) != 0.0
    assert wet.mean() == pytest.approx(0.25, abs=0.02)
    inside = field.point_values(lon[None, :], lat[:, None])[wet]
    assert inside.mean() == pytest.approx(BASE, abs=0.5)


def test_parameters_validate_their_domain_and_expose_the_held_out_view():
    view = _parameters().held_out_view()
    assert tuple(view) == TIER_A_PARAMETERS
    with pytest.raises(ValueError, match="pole"):
        _parameters(latitude_center_deg=89.0, source_cell_deg=1.0, n_source=8)
    with pytest.raises(ValueError):
        _parameters(wet_fraction=0.0)
    with pytest.raises(ValueError):
        _parameters(refinement=1.0)
    assert _parameters().sha256() == _parameters().sha256()
    assert _parameters().sha256() != _parameters(seed=8).sha256()


def test_development_ranges_stay_clear_of_the_held_out_ranges():
    for name, (low, high) in HELD_OUT.items():
        development = DEVELOPMENT_RANGES[name]
        assert development.high <= low or development.low > high, name


def test_generator_refuses_a_guard_without_tier_a_ranges():
    with pytest.raises(HeldOutDataError, match="Tier A ranges"):
        SpectralGenerator(_guard(with_ranges=False), seed=0)


def test_generator_refuses_a_held_out_draw_before_it_builds_anything():
    ranges = dict(DEVELOPMENT_RANGES, spectral_slope_beta=Range(5.5, 5.5))
    generator = SpectralGenerator(_guard(), seed=0, ranges=ranges)
    with pytest.raises(HeldOutDataError, match="held-out range"):
        generator.draw(1)


def test_generator_draws_reproducible_development_parameters():
    first = SpectralGenerator(_guard(), seed=3).draw(40)
    second = SpectralGenerator(_guard(), seed=3).draw(40)
    assert first == second
    assert len({p.seed for p in first}) == 40
    assert [p.semantics for p in first[:4]] == ["intensive", "extensive", "intensive", "extensive"]
    for parameters in first:
        for name, bounds in DEVELOPMENT_RANGES.items():
            value = getattr(parameters, name)
            assert bounds.low <= value <= bounds.high, name
        assert parameters.n_source in (8, 12, 16, 20, 24, 32)
        assert parameters.refinement in (1.5, 2.0, 3.0, 4.0)


def test_generator_builds_an_estate_case_with_exact_means_and_the_parameters():
    generator = SpectralGenerator(_guard(), seed=5)
    parameters = _parameters(n_source=8, refinement=1.5)
    case = generator.case(parameters, 3)
    assert isinstance(case, EstateCase)
    assert case.estate == "tier-a" and case.config_id == "tiera-spectral-5-00003"
    assert case.family == "spectral-5-00003"
    assert case.source.shape == (8, 8) and case.target.shape == (12, 12)
    assert case.geometry == "downscale-r1.5"
    assert case.reference_provenance == "analytic-cell-average"
    assert case.identity == f"terraroute-spectral/{parameters.sha256()}"
    assert case.src_grid_kind == case.dst_grid_kind == "rectilinear-lonlat-analytic"
    for name in TIER_A_PARAMETERS:
        assert case.attributes[name] == getattr(parameters, name)
    field = SpectralField(parameters)
    np.testing.assert_array_equal(case.coarse, field.cell_means(case.source))
    np.testing.assert_array_equal(case.reference, field.cell_means(case.target))
    assert case.source.lat_edges[0] == pytest.approx(39.0) and case.source.lon_edges[0] == -1.0
    cases = generator.cases(3)
    assert [c.config_id for c in cases] == [f"tiera-spectral-5-0000{k}" for k in range(3)]


def test_held_out_ranges_swap_exactly_the_named_parameters_and_keep_the_log_flag():
    manifest = _guard().manifest
    ranges = held_out_ranges(manifest, ["anisotropy", "latitude_center_deg"])
    assert set(ranges) == set(TIER_A_PARAMETERS)
    assert ranges["anisotropy"] == Range(float(np.nextafter(2.0, 4.0)), 4.0, log=True)
    assert ranges["latitude_center_deg"] == Range(float(np.nextafter(50.0, 65.0)), 65.0)
    for name in set(TIER_A_PARAMETERS) - {"anisotropy", "latitude_center_deg"}:
        assert ranges[name] == DEVELOPMENT_RANGES[name], name
    assert DEVELOPMENT_RANGES["anisotropy"] == Range(0.5, 2.0, log=True)


def test_held_out_ranges_refuse_a_duplicate_or_unfrozen_name():
    manifest = _guard().manifest
    for names in (["anisotropy", "anisotropy"], ["kmax"]):
        with pytest.raises(HeldOutDataError, match="held-out range"):
            held_out_ranges(manifest, names)
    with pytest.raises(HeldOutDataError, match="held-out range"):
        held_out_ranges(_guard(with_ranges=False).manifest, ["anisotropy"])


def test_held_out_ranges_with_no_name_are_the_development_ranges():
    assert held_out_ranges(_guard().manifest, []) == DEVELOPMENT_RANGES


@pytest.mark.parametrize("names", [("wet_fraction",), ("source_cell_deg", "latitude_center_deg")])
def test_a_held_out_draw_passes_the_confirmatory_guard_and_stays_in_its_ranges(names):
    manifest = _guard().manifest
    guard = ConfirmatoryGuard(manifest, "5e" * 32)
    generator = SpectralGenerator(guard, seed=11, ranges=held_out_ranges(manifest, names))
    families = generator.draw(25)
    assert len(families) == 25
    for parameters in families:
        for name in TIER_A_PARAMETERS:
            value = getattr(parameters, name)
            if name in names:
                low, high = HELD_OUT[name]
                assert low < value <= high, name
            else:
                bounds = DEVELOPMENT_RANGES[name]
                assert bounds.low <= value <= bounds.high, name
        with pytest.raises(HeldOutDataError):
            _guard().check_tier_a(parameters.held_out_view())


def test_the_confirmatory_guard_refuses_the_first_development_draw():
    generator = SpectralGenerator(ConfirmatoryGuard(_guard().manifest, "5e" * 32), seed=11)
    with pytest.raises(HeldOutDataError, match="no parameter of the draw lies in a held-out range"):
        generator.draw(1)
