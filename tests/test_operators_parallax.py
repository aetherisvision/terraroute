"""Unit, BDD, and regression tests for cloud-top parallax displacement helpers.

Verifies:
* Exact zero-height identity (cloud_top_height_m = 0 -> zero shift).
* Exact nadir identity (VZA = 0 -> zero horizontal shift for any cloud height).
* Physical direction (correction shifts navigated ground location toward the
  sub-satellite point) and magnitude agreement with z * tan(VZA).
* Linear scaling with cloud-top height and monotonic growth with VZA.
* Occlusion-fold risk detection under steep cloud-top height gradients.
* Off-disk NaN propagation and GOES + target-grid parallax sensitivity workflow.
"""

from __future__ import annotations

import numpy as np
import pytest

from terraroute.study.operators.geographic import GeoGrid
from terraroute.study.operators.geos import (
    GOES_19_EAST_LON_DEG,
    GeosGrid,
)
from terraroute.study.operators.parallax import (
    ParallaxDisplacement,
    apply_parallax_shift_to_grid,
    compute_geos_parallax,
    compute_parallax_displacement,
)

# ---------------------------------------------------------------------------
# Unit tests: cloud-top parallax physical invariants
# ---------------------------------------------------------------------------


def test_parallax_zero_cloud_height_exact_identity() -> None:
    """Zero cloud-top height produces exact zero horizontal geolocation shift."""
    lons = np.array([[-95.0, -75.0, -55.0], [-100.0, -80.0, -60.0]])
    lats = np.array([[20.0, 35.0, 45.0], [10.0, 0.0, -30.0]])

    disp = compute_parallax_displacement(
        lons,
        lats,
        cloud_top_height_m=0.0,
        sat_lon_deg=GOES_19_EAST_LON_DEG,
    )
    assert isinstance(disp, ParallaxDisplacement)
    assert np.allclose(disp.horizontal_shift_m, 0.0, atol=1e-9)
    assert np.allclose(disp.east_shift_m, 0.0, atol=1e-9)
    assert np.allclose(disp.north_shift_m, 0.0, atol=1e-9)
    assert np.allclose(disp.true_lon_deg, lons, atol=1e-12)
    assert np.allclose(disp.true_lat_deg, lats, atol=1e-12)


def test_parallax_nadir_zero_shift_for_tall_cloud() -> None:
    """At the sub-satellite nadir point (VZA=0), even a 15 km anvil has zero parallax."""
    disp = compute_parallax_displacement(
        np.array([[GOES_19_EAST_LON_DEG]]),
        np.array([[0.0]]),
        cloud_top_height_m=15_000.0,
        sat_lon_deg=GOES_19_EAST_LON_DEG,
    )
    assert float(disp.viewing_zenith_deg[0, 0]) < 1e-6
    assert float(disp.horizontal_shift_m[0, 0]) < 1e-4


def test_parallax_direction_and_tan_vza_magnitude() -> None:
    """North of GOES-19, correction shifts southward with magnitude ~ z * tan(VZA)."""
    lat_deg = np.array([[40.0]])
    lon_deg = np.array([[GOES_19_EAST_LON_DEG]])
    cloud_h = 10_000.0

    disp = compute_parallax_displacement(
        lon_deg,
        lat_deg,
        cloud_top_height_m=cloud_h,
        sat_lon_deg=GOES_19_EAST_LON_DEG,
    )

    # Along the sub-satellite meridian in the Northern Hemisphere, true sub-cloud
    # point lies due south of the apparent navigated point (toward equator/satellite).
    assert float(disp.north_shift_m[0, 0]) < -8_000.0
    assert abs(float(disp.east_shift_m[0, 0])) < 1e-2
    assert float(disp.true_lat_deg[0, 0]) < float(lat_deg[0, 0])

    # Magnitude agrees with first-order z * tan(VZA) within 2%.
    vza_rad = np.deg2rad(float(disp.viewing_zenith_deg[0, 0]))
    approx_shift_m = cloud_h * np.tan(vza_rad)
    assert float(disp.horizontal_shift_m[0, 0]) == pytest.approx(approx_shift_m, rel=0.02)


def test_parallax_scales_with_height_and_vza() -> None:
    """Horizontal parallax grows linearly with height and monotonically with VZA."""
    lons = np.array([[-75.0, -75.0, -75.0]])
    lats = np.array([[15.0, 35.0, 55.0]])

    disp_5km = compute_parallax_displacement(
        lons, lats, cloud_top_height_m=5_000.0, sat_lon_deg=GOES_19_EAST_LON_DEG
    )
    disp_10km = compute_parallax_displacement(
        lons, lats, cloud_top_height_m=10_000.0, sat_lon_deg=GOES_19_EAST_LON_DEG
    )

    # Monotonic increase with latitude (VZA).
    assert np.all(np.diff(disp_10km.horizontal_shift_m[0]) > 0.0)
    # Doubling cloud height approximately doubles shift.
    ratio = disp_10km.horizontal_shift_m / disp_5km.horizontal_shift_m
    assert np.allclose(ratio, 2.0, rtol=0.01)


def test_parallax_rejects_negative_cloud_height() -> None:
    """Negative cloud-top heights are unphysical and raise ValueError."""
    with pytest.raises(ValueError, match="non-negative"):
        compute_parallax_displacement(
            np.array([[GOES_19_EAST_LON_DEG]]),
            np.array([[30.0]]),
            cloud_top_height_m=-500.0,
            sat_lon_deg=GOES_19_EAST_LON_DEG,
        )


# ---------------------------------------------------------------------------
# BDD & Regression tests: GOES parallax grid shift and occlusion-fold risk
# ---------------------------------------------------------------------------


def test_bdd_goes_parallax_shift_moves_convective_feature_toward_subsat() -> None:
    """Given a GOES-19 ABI sector containing a compact cold cloud top at 12 km over OK,
    When apply_parallax_shift_to_grid regrids both uncorrected and parallax-corrected fields,
    Then the cold-top centroid in the corrected field shifts southeast toward GOES-19.
    """
    geos = GeosGrid.abi_sector(
        satellite="goes19",
        x_bounds_rad=(-0.075, -0.045),
        y_bounds_rad=(0.085, 0.115),
        n_x=31,
        n_y=31,
    )
    lon, lat, on_disk = geos.lon_lat_centers()
    assert np.all(on_disk)

    # Synthetic brightness temperature with a Gaussian cold convective core near (-97, 36).
    dist2 = (lon - (-97.0)) ** 2 + (lat - 36.0) ** 2
    tb_field = 295.0 - 70.0 * np.exp(-dist2 / (0.35**2))

    target = GeoGrid(
        lon_edges=np.linspace(-99.0, -95.0, 21),
        lat_edges=np.linspace(34.0, 38.0, 21),
    )
    uncorrected, corrected, disp = apply_parallax_shift_to_grid(
        tb_field,
        geos,
        target,
        cloud_top_height_m=12_000.0,
        method="gaussian",
    )

    assert disp.max_shift_m > 10_000.0
    # Compute brightness-temperature-depression-weighted centroids in both outputs.
    t_lon, t_lat = np.meshgrid(target.lon_centers, target.lat_centers)
    w_unc = np.clip(295.0 - np.nan_to_num(uncorrected.values, nan=295.0), 0.0, None)
    w_cor = np.clip(295.0 - np.nan_to_num(corrected.values, nan=295.0), 0.0, None)
    lat_unc = float(np.sum(w_unc * t_lat) / np.sum(w_unc))
    lon_unc = float(np.sum(w_unc * t_lon) / np.sum(w_unc))
    lat_cor = float(np.sum(w_cor * t_lat) / np.sum(w_cor))
    lon_cor = float(np.sum(w_cor * t_lon) / np.sum(w_cor))

    # GOES-19 is at (-75, 0), southeast of (-97, 36): corrected core moves south & east.
    assert lat_cor < lat_unc
    assert lon_cor > lon_unc


def test_parallax_occlusion_fold_risk_and_off_disk_nan_regression() -> None:
    """Regression: off-disk pixels stay NaN cleanly and steep CTH steps flag occlusion fold risk."""
    full_disk = GeosGrid.goes19_east(
        x_rad=np.linspace(-0.16, 0.16, 17),
        y_rad=np.linspace(0.16, -0.16, 17),
    )
    disp_disk = compute_geos_parallax(full_disk, cloud_top_height_m=10_000.0)
    # Corner space pixels remain NaN without raising or emitting spurious shifts.
    assert np.isnan(disp_disk.horizontal_shift_m[0, 0])
    assert np.isnan(disp_disk.true_lon_deg[0, 0])

    # Oblique mid-latitude ABI sector (~2.5 km native ABI spacing, VZA ~48 deg)
    # with a sharp convective anvil wall (0 m -> 16 km in a single pixel) triggers
    # occlusion-fold risk because parallax jump (~18 km) exceeds pixel spacing.
    sector = GeosGrid.abi_sector(
        satellite="goes19",
        x_bounds_rad=(-0.065, -0.0638),
        y_bounds_rad=(0.095, 0.0962),
        n_x=21,
        n_y=21,
    )
    cth = np.zeros(sector.shape, dtype=float)
    cth[:, 10:] = 16_000.0
    disp_sector = compute_geos_parallax(sector, cloud_top_height_m=cth)

    assert disp_sector.horizontal_shift_m[10, 5] == pytest.approx(0.0, abs=1e-9)
    assert disp_sector.occlusion_fold_fraction > 0.0
