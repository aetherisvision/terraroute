"""Tests for terraroute.data_walkthrough (the Module 3 worked examples).

AI-tool use (course disclosure): written with help from Claude (Anthropic) through
Claude Code from Marston Ward's idea, and reviewed by Marston Ward.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pytest
import xarray as xr

from terraroute import data_walkthrough as dw

matplotlib.use("Agg")

SAMPLE_ROOT = Path(__file__).resolve().parents[1] / "data" / "course_sample"


def test_rain_rate_inverts_z_equals_a_r_to_the_b() -> None:
    # Marshall-Palmer: 40 dBZ is Z = 10^4 mm^6 m^-3, so R = (10^4 / 200)^(1/1.6) = 11.53 mm/h.
    assert dw.rain_rate_from_dbz(40.0, 200.0, 1.6) == pytest.approx(11.53, abs=0.01)
    rates = dw.rain_rate_from_dbz(np.array([20.0, 35.0, 55.0]), 300.0, 1.4)
    z = 300.0 * rates**1.4
    assert np.allclose(10.0 * np.log10(z), [20.0, 35.0, 55.0])


def test_toy_reconstruction_numbers() -> None:
    toy = dw.toy_reconstruction()
    assert toy["coarse"].tolist() == [[0.25, 3.0], [1.0, 7.75]]
    nearest, bilinear, conservative = (toy["results"][m] for m in dw.METHOD_ORDER)
    # Under exact 2 x 2 nesting nearest and conservative are the same operator.
    assert np.array_equal(nearest["values"], conservative["values"])
    assert nearest["conservation_defect"] == 0.0
    assert conservative["conservation_defect"] == 0.0
    assert bilinear["conservation_defect"] == pytest.approx(0.229, abs=0.001)
    assert nearest["rmse"] == pytest.approx(1.759, abs=0.001)
    assert bilinear["rmse"] == pytest.approx(1.836, abs=0.001)
    # Bilinear holds the outermost source value beyond the outermost source centres.
    assert bilinear["values"][0, 0] == 0.25
    assert bilinear["values"][-1, -1] == 7.75


def _small_field() -> xr.DataArray:
    lat = 35.0 + 0.01 * (np.arange(8) + 0.5)
    lon = -98.0 + 0.01 * (np.arange(8) + 0.5)
    yy, xx = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
    values = np.maximum(0.0, 6.0 - np.hypot(yy - 5.0, xx - 4.0) * 1.5)
    return xr.DataArray(
        values, dims=("lat", "lon"), coords={"lat": lat, "lon": lon},
        attrs={"units": "mm", "semantics": "extensive", "region": "test-window"},
    )


def test_real_reconstruction_maps_match_the_writer_labels() -> None:
    case = dw.real_reconstruction(_small_field())
    assert case["coarse"].shape == (4, 4)
    for method in dw.METHOD_ORDER:
        assert case["rmse_check"][method] == pytest.approx(case["labels"].loc[method, "rmse"])
    assert np.array_equal(case["maps"]["nearest"], case["maps"]["conservative"])


def test_stored_real_hour_reproduces_its_training_label() -> None:
    """The stored MRMS hour is the September estate's own training event."""
    from terraroute.course_sample import course_sample_paths
    from terraroute.tierb_data import load_tierb_estate

    field = dw.load_walkthrough_field()
    assert field.shape == (100, 100)
    case = dw.real_reconstruction(field)
    estate = load_tierb_estate(
        course_sample_paths(SAMPLE_ROOT)["tier_b_mrms_dir"], require_pairs=False
    )
    stored = estate.loc[estate["config_id"] == case["config_id"]].set_index("method")
    assert set(stored["split"]) == {"train"}
    for method in dw.METHOD_ORDER:
        assert case["labels"].loc[method, "rmse"] == pytest.approx(
            stored.loc[method, "rmse"], rel=1e-9
        )


def test_figures_build_without_writing() -> None:
    field = _small_field()
    for fig in (dw.fig_pipeline(), dw.fig_toy_example(), dw.fig_radar_to_rain(field),
                dw.fig_real_case(field), dw.fig_library_labelling()):
        assert fig is not None
        matplotlib.pyplot.close(fig)
