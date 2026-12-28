"""The continuous Tier A generator with exact spherical cell means (spec Section 5.3).

The guard is built from the proposal plus the Tier A amendment of
``feat/holdout-tier-a-amendment`` mirrored in memory, until both branches
merge and the frozen chain holds the ranges.
"""

from __future__ import annotations

import numpy as np
import pytest

from terraroute.data.contract import MAX_ESTATE_OBJECTS, SweepExportReader
from terraroute.eval import metrics
from terraroute.study.estates.cases import EstateCase
from terraroute.study.estates.tier_a_spectral import (
    BASE,
    DEVELOPMENT_RANGES,
    TIER_A_PARAMETERS,
    TIER_A_V2_DEFAULT_TARGET_CASES,
    TIER_A_V2_GRID_FAMILIES,
    TIER_A_V2_MIN_TARGET_CASES,
    TIER_A_V2_OPERATIONS,
    TIER_A_V2_QUANTITY_CLASSES,
    Range,
    SpectralField,
    SpectralGenerator,
    SpectralParameters,
    TierAV2Field,
    TierAV2Generator,
    TierAV2Parameters,
    held_out_ranges,
    held_out_ranges_wave1,
)
from terraroute.study.estates.writer import SCHEMA_VERSION_08, EstateWriter
from terraroute.study.holdout import (
    ConfirmatoryGuard,
    HeldOutDataError,
    HeldOutRange,
    HoldoutGuard,
    amend,
    proposed_manifest,
)
from terraroute.study.holdout_wave1 import Wave1HoldoutGuard, proposed_wave1_manifest
from terraroute.study.operators.geographic import (
    GeoGrid,
    regrid_timed,
    spherical_cell_areas,
)
from terraroute.study.operators.vector import rotate_grid_to_earth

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


# ---------------------------------------------------------------------------
# Wave-1 Tier A v2 tests
# ---------------------------------------------------------------------------


def _wave1_guard() -> Wave1HoldoutGuard:
    return Wave1HoldoutGuard(proposed_wave1_manifest())


def test_tier_a_v2_draws_20000_plus_balanced_cases_honoring_wave1_holdout():
    guard = _wave1_guard()
    gen = TierAV2Generator(guard, seed=2026)
    assert TIER_A_V2_DEFAULT_TARGET_CASES >= TIER_A_V2_MIN_TARGET_CASES >= 20_000
    assert gen.n_strata == 72

    draws = gen.draw(TIER_A_V2_DEFAULT_TARGET_CASES)
    assert len(draws) == TIER_A_V2_DEFAULT_TARGET_CASES
    assert {d.grid_family for d in draws} == set(TIER_A_V2_GRID_FAMILIES)
    assert {d.quantity_class for d in draws} == set(TIER_A_V2_QUANTITY_CLASSES)
    assert {d.operation for d in draws} == set(TIER_A_V2_OPERATIONS)

    # Every stratum has equal representation (280 per stratum).
    counts: dict[tuple[str, str, str], int] = {}
    for d in draws:
        key = (d.grid_family, d.quantity_class, d.operation)
        counts[key] = counts.get(key, 0) + 1
    assert len(counts) == 72
    assert set(counts.values()) == {TIER_A_V2_DEFAULT_TARGET_CASES // 72}

    # Held-out draw is refused fail-closed by Wave1HoldoutGuard.
    bad_ranges = dict(DEVELOPMENT_RANGES, spectral_slope_beta=Range(5.5, 5.5))
    bad_gen = TierAV2Generator(guard, seed=1, ranges=bad_ranges)
    with pytest.raises(HeldOutDataError, match="held-out"):
        bad_gen.draw(1)

    # held_out_ranges_wave1 swaps only the named parameters.
    ho = held_out_ranges_wave1(guard.manifest, ["anisotropy", "wet_fraction"])
    assert ho["anisotropy"].low > 2.0 and ho["anisotropy"].high == 4.0
    assert ho["wet_fraction"].low > 0.1 and ho["wet_fraction"].high == 0.3
    assert ho["spectral_slope_beta"] == DEVELOPMENT_RANGES["spectral_slope_beta"]


def test_tier_a_v2_conservative_beats_bilinear_on_high_wavenumber_coarsening():
    guard = _wave1_guard()
    gen = TierAV2Generator(guard, seed=77)
    # High-wavenumber (flat spectrum beta=1.0, kmax=10) field coarsened 4x and 8x.
    for op in ("coarsening-f4", "coarsening-f8"):
        params = TierAV2Parameters(
            spectral_slope_beta=1.0,
            anisotropy=1.0,
            wet_fraction=0.6,
            latitude_center_deg=40.0,
            longitude_center_deg=-97.5,
            source_cell_deg=0.05,
            n_source=32,
            operation=op,
            grid_family="latlon",
            quantity_class="flux_extensive",
            seed=1234,
            kmax=10,
        )
        case = gen.case(params, 0)
        assert case.operation_direction == "coarsening"
        assert (case.coarse >= 0.0).all() and (case.reference >= 0.0).all()

        pred_cons = regrid_timed("conservative", case.coarse, case.source, case.target).values
        pred_bili = regrid_timed("bilinear", case.coarse, case.source, case.target).values
        weights = case.target.cell_areas_km2
        mask = np.isfinite(case.reference) & np.isfinite(pred_cons) & np.isfinite(pred_bili)

        rmse_cons = metrics.rmse(pred_cons, case.reference, mask, weights)
        rmse_bili = metrics.rmse(pred_bili, case.reference, mask, weights)
        assert rmse_cons < 1e-2 * rmse_bili, (
            f"expected conservative ({rmse_cons:.3e}) << bilinear ({rmse_bili:.3e}) on {op}"
        )


def test_tier_a_v2_projected_lcc_and_polar_stereo_rotated_vectors_and_conservation():
    guard = _wave1_guard()
    gen = TierAV2Generator(guard, seed=19)
    for family in ("lcc", "polar_stereographic"):
        # Flux integral conservation on projected Cartesian cells.
        flux_p = TierAV2Parameters(
            spectral_slope_beta=2.0,
            anisotropy=1.3,
            wet_fraction=0.5,
            latitude_center_deg=42.0,
            longitude_center_deg=-115.0,
            source_cell_deg=0.04,
            n_source=16,
            operation="coarsening-f4",
            grid_family=family,
            quantity_class="flux_extensive",
            seed=91,
        )
        proj_flux = gen.projected_case(flux_p, 0)
        assert "+nadgrids=@null" in proj_flux.source_projected.proj4
        assert (proj_flux.coarse >= 0.0).all() and (proj_flux.reference >= 0.0).all()
        assert (proj_flux.coarse == 0.0).any()
        dx_s = np.diff(proj_flux.source_projected.x_edges)
        dy_s = np.diff(proj_flux.source_projected.y_edges)
        dx_t = np.diff(proj_flux.target_projected.x_edges)
        dy_t = np.diff(proj_flux.target_projected.y_edges)
        src_int = float((proj_flux.coarse * np.outer(dy_s, dx_s)).sum())
        dst_int = float((proj_flux.reference * np.outer(dy_t, dx_t)).sum())
        assert src_int == pytest.approx(dst_int, rel=1e-10)

        # Rotated 2D vector field on LCC / Polar Stereo round-trips meridian convergence.
        vec_p = TierAV2Parameters(
            spectral_slope_beta=2.5,
            anisotropy=1.1,
            wet_fraction=1.0,
            latitude_center_deg=42.0,
            longitude_center_deg=-115.0,
            source_cell_deg=0.04,
            n_source=16,
            operation="coarsening-f2",
            grid_family=family,
            quantity_class="vector",
            seed=92,
        )
        proj_vec = gen.projected_case(vec_p, 1)
        assert proj_vec.uv_relative_to_grid is True
        assert proj_vec.u_grid_source is not None and proj_vec.v_grid_source is not None
        assert proj_vec.u_earth_source is not None and proj_vec.v_earth_source is not None
        assert np.max(np.abs(proj_vec.meridian_convergence_source_deg)) > 1.0
        u_rot, v_rot = rotate_grid_to_earth(
            proj_vec.u_grid_source,
            proj_vec.v_grid_source,
            proj_vec.meridian_convergence_source_deg,
        )
        np.testing.assert_allclose(u_rot, proj_vec.u_earth_source, atol=1e-12)
        np.testing.assert_allclose(v_rot, proj_vec.v_earth_source, atol=1e-12)
        field = TierAV2Field(vec_p)
        u_g, v_g = field.projected_grid_relative_winds(proj_vec.source_projected)
        np.testing.assert_allclose(u_g, proj_vec.u_grid_source, atol=1e-12)
        np.testing.assert_allclose(v_g, proj_vec.v_grid_source, atol=1e-12)


def test_tier_a_v2_cases_round_trip_through_sharded_schema_08_writer(tmp_path):
    guard = _wave1_guard()
    gen = TierAV2Generator(
        guard,
        seed=55,
        operations=("coarsening-f2", "coarsening-f4", "refinement-f2", "unnested-4to3", "shifted"),
    )
    # Draw 15 cases spanning all 3 grid families x 3 quantity classes x 5 operations.
    cases = gen.cases(15)
    assert len(cases) == 15
    assert {c.semantics for c in cases} == {"smooth_intensive", "flux_extensive", "vector"}
    assert {c.attributes["grid_family"] for c in cases} == {
        "latlon",
        "lcc",
        "polar_stereographic",
    }

    export = EstateWriter(
        tmp_path / "tier-a-v2-export",
        sweep_id="wave1-tiera-v2-test",
        generator="tier_a_v2",
        seed=55,
        timing_repeats=1,
        schema_version=SCHEMA_VERSION_08,
        sharded=True,
        cases_per_shard=5,
    ).write(cases)

    files = [p for p in export.rglob("*") if p.is_file()]
    assert len(files) < MAX_ESTATE_OBJECTS

    reader = SweepExportReader(export)
    assert reader.manifest.schema_version == "0.8"
    assert reader.manifest.n_configs == 15
    assert set(reader.labels["semantics"]) == {"smooth_intensive", "flux_extensive", "vector"}
    vec_rows = reader.labels[reader.labels["semantics"] == "vector"]
    assert np.isfinite(
        vec_rows[["vector_rmse", "vector_curl_rmse", "vector_divergence_rmse", "nrmse"]].to_numpy()
    ).all()
