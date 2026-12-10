from __future__ import annotations

import numpy as np
import pytest

from terraroute.data.grid_ops import KM_PER_DEG, correlation_range_km


def _efold_lag_of_sinusoid(period: int) -> int:
    autocorrelation = np.cos(2.0 * np.pi * np.arange(period) / period)
    return int(np.argmax(autocorrelation < 1.0 / np.e))


def test_correlation_range_km_measures_longitude_lags_in_ground_distance():
    period = 32
    field = np.tile(np.sin(2.0 * np.pi * np.arange(2 * period) / period), (4, 1))
    efold_lag = _efold_lag_of_sinusoid(period)
    res_deg = 0.5

    at_equator = correlation_range_km(field, res_deg, lat_deg=0.0)
    at_60n = correlation_range_km(field, res_deg, lat_deg=60.0)

    assert at_equator == pytest.approx(efold_lag * res_deg * KM_PER_DEG)
    assert at_60n == pytest.approx(efold_lag * res_deg * KM_PER_DEG * np.cos(np.radians(60.0)))
    assert at_60n == pytest.approx(0.5 * at_equator)


@pytest.mark.parametrize("lat_deg", [np.nan, 90.0, -95.0])
def test_correlation_range_km_rejects_latitudes_outside_the_open_interval(lat_deg):
    field = np.tile(np.sin(2.0 * np.pi * np.arange(8) / 4), (2, 1))
    with pytest.raises(ValueError):
        correlation_range_km(field, 0.5, lat_deg=lat_deg)
