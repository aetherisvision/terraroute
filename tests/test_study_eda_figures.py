"""Figures of the redesigned estates (Phase 2).

The course-sample figures are checked against facts of the sample. The
hand-built frames plant every count a panel has to show. The command runs on
a small root of recorded exports copied from the course sample, and on the
recorded exports themselves when ``TERRAROUTE_ESTATE_EXPORTS`` names them.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from matplotlib import pyplot as plt  # noqa: E402

from terraroute import data_summary as ds  # noqa: E402
from terraroute.study import eda, eda_figures  # noqa: E402
from terraroute.study.features.frame import LADDER_OUTCOMES  # noqa: E402

TERRAROUTE = Path(__file__).resolve().parents[1]
COURSE_SAMPLE = TERRAROUTE / "data" / "course_sample" / "tier_b"
METHODS = ["nearest", "bilinear", "conservative"]
# The course sample holds three constant inputs, so ten of the thirteen vary.
VARYING = [
    "src_dy_km",
    "src_dx_km",
    "dst_dx_km",
    "extent_ew_km",
    "resolution_ratio",
    "gradient_p50",
    "gradient_p95",
    "variogram_range_km",
    "zero_fraction",
    "value_discreteness",
]
KNOBS = ("semantics", "refinement", "spectral_slope_beta", "anisotropy", "wet_fraction")
FILES = {f"fig_ds{number}-estates.{suffix}" for number in range(1, 6) for suffix in ("pdf", "png")}
COMMITTED = TERRAROUTE.parent / "report" / "figures"
# A PNG is written at 120 dots per inch, and a figure is 3.45 or 6.9 inches wide.
PNG_WIDTHS = {"fig_ds2-estates.png": 414} | {f"fig_ds{n}-estates.png": 828 for n in (1, 3, 4, 5)}


@pytest.fixture(scope="module")
def sample():
    return {product: eda.load_estate([COURSE_SAMPLE / product]) for product in ("mrms", "imerg")}


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _panels(figure) -> list:
    """The axes that carry a title, which leaves out a colour bar."""
    return [ax for ax in figure.axes if ax.get_title()]


def _labels(ticks) -> list[str]:
    return [tick.get_text() for tick in ticks]


def test_outcomes_draw_one_log_panel_per_estate_with_a_box_per_method(sample):
    figure = eda_figures.fig_outcomes(sample)

    panels = _panels(figure)
    assert ["MRMS" in panels[0].get_title(), "IMERG" in panels[1].get_title()] == [True, True]
    assert len(panels) == len(figure.axes) == 2
    for ax in panels:
        assert ax.get_yscale() == "log"
        assert _labels(ax.get_xticklabels()) == METHODS
        assert "RMSE" in ax.get_ylabel() and "outcome" in ax.get_ylabel()


def test_outcomes_leave_out_rows_a_log_axis_cannot_show():
    # Nearest is 0, 1, 3 and 100. Without the 0 its median is 3, and with it the median is 2.
    rows = [
        (case, "nearest", rmse) for case, rmse in zip("abcd", (0.0, 1.0, 3.0, 100.0), strict=True)
    ]
    rows += [(case, "bilinear", 7.0) for case in "abcd"]
    planted = pd.DataFrame(rows, columns=["config_id", "method", "rmse"])

    (ax,) = _panels(eda_figures.fig_outcomes({"mrms": planted}))

    assert _labels(ax.get_xticklabels()) == ["nearest", "bilinear"]
    levels = [line.get_ydata() for line in ax.lines if len(set(line.get_ydata())) == 1]
    assert any(np.allclose(level, 3.0) for level in levels)
    assert not any(np.allclose(level, 2.0) for level in levels)
    assert ax.get_ylim()[0] > 0


def test_correlation_shows_the_inputs_that_vary_and_no_outcome(sample):
    figure = eda_figures.fig_correlation(sample)

    panels = _panels(figure)
    assert len(panels) == 2
    for ax in panels:
        names = _labels(ax.get_yticklabels())
        assert names == _labels(ax.get_xticklabels()) == [ds.plain(name) for name in VARYING]
        assert not set(names) & {*LADDER_OUTCOMES, *map(ds.plain, LADDER_OUTCOMES)}
        rho = np.asarray(ax.images[0].get_array())
        assert rho.shape == (10, 10)
        assert np.allclose(np.diag(rho), 1.0) and np.allclose(rho, rho.T)
        # The target cell width and the window width are one cosine times a constant.
        assert rho[VARYING.index("dst_dx_km"), VARYING.index("extent_ew_km")] == pytest.approx(1.0)
    assert len(_panels(eda_figures.fig_correlation({"mrms": sample["mrms"]}))) == 1


def test_feature_against_outcome_puts_the_input_on_x_and_colours_by_method(sample):
    figure = eda_figures.fig_feature_vs_outcome(sample)

    panels = _panels(figure)
    assert len(panels) == 2
    for ax, frame in zip(panels, sample.values(), strict=True):
        assert "gradient_p95" in ax.get_xlabel() and "input" in ax.get_xlabel()
        assert "RMSE" in ax.get_ylabel() and "outcome" in ax.get_ylabel()
        assert (ax.get_xscale(), ax.get_yscale()) == ("log", "log")
        drawable = frame[(frame["rmse"] > 0) & (frame["gradient_p95"] > 0)]
        drawn = {c.get_label(): len(c.get_offsets()) for c in ax.collections}
        assert drawn == drawable["method"].value_counts().to_dict()
        assert _labels(ax.get_legend().get_texts()) == METHODS
    # The five rows of the two all-dry MRMS cases cannot be drawn on a log axis.
    assert sum(len(c.get_offsets()) for c in panels[0].collections) == 370 - 5


def _tier_a() -> pd.DataFrame:
    """Six cases of three rows each, so a panel that counted rows would show 18."""
    cases = pd.DataFrame(
        {
            "config_id": list("abcdef"),
            "knob_semantics": ["intensive"] * 4 + ["extensive"] * 2,
            "knob_refinement": [1.5, 2.0, 2.0, 4.0, 4.0, 4.0],
            "knob_spectral_slope_beta": [1.0, 2.0, 3.0, 4.0, 5.0, 5.0],
            "knob_anisotropy": [0.5, 0.8, 1.1, 1.4, 1.7, 2.0],
            "knob_wet_fraction": [0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
        }
    )
    return cases.merge(pd.DataFrame({"method": ["nearest", "bilinear", "conservative"]}), "cross")


def test_knobs_count_tier_a_cases_over_the_five_generator_settings():
    figure = eda_figures.fig_knobs({"tier-a": _tier_a()})

    panels = _panels(figure)
    assert [ax.get_title() for ax in panels] == list(KNOBS)
    heights = [[patch.get_height() for patch in ax.patches] for ax in panels]
    assert dict(zip(_labels(panels[0].get_xticklabels()), heights[0], strict=True)) == {
        "extensive": 2,
        "intensive": 4,
    }
    assert dict(zip(_labels(panels[1].get_xticklabels()), heights[1], strict=True)) == {
        "1.5": 1,
        "2.0": 2,
        "4.0": 3,
    }
    assert [sum(panel) for panel in heights] == [6, 6, 6, 6, 6]
    assert "cases" in panels[0].get_ylabel()


def test_a_figure_function_takes_the_estates_alone_and_writes_no_file(tmp_path, sample):
    with pytest.raises(TypeError):
        eda_figures.fig_outcomes(sample, tmp_path / "outcomes.pdf")

    assert not list(tmp_path.iterdir())
    assert eda_figures.fig_correlation(sample) is plt.gcf()


def test_figures_table_names_the_estates_each_file_shows():
    assert {name: shown for name, _, shown in eda_figures.FIGURES} == {
        "fig_ds1-estates": ("tier-a", "mrms", "imerg"),
        "fig_ds2-estates": ("tier-a",),
        "fig_ds3-estates": ("mrms", "imerg"),
        "fig_ds4-estates": ("tier-a", "mrms", "imerg"),
        "fig_ds5-estates": ("tier-a",),
    }


def _recorded_root(tmp_path: Path) -> tuple[Path, Path]:
    """One recorded export per estate, with generator settings on the Tier A stand-in."""
    root, lines = tmp_path / "exports", []
    copies = {"tier-a": "mrms", "mrms-kansas": "mrms", "imerg-kansas": "imerg"}
    for name, product in copies.items():
        export = root / name.replace("-kansas", "/kansas")
        shutil.copytree(COURSE_SAMPLE / product, export)
        digest = hashlib.sha256((export / "manifest.json").read_bytes()).hexdigest()
        lines.append(f"{digest}  manifests/{name}.manifest.json\n")
    index_path = root / "tier-a" / "event_index.json"
    index = json.loads(index_path.read_text())
    for position, config_id in enumerate(sorted(index)):
        share = position / len(index)
        index[config_id] |= {"semantics": "intensive", "refinement": 2.0 if position % 2 else 4.0}
        index[config_id] |= {"spectral_slope_beta": 1.0 + 4.0 * share, "anisotropy": 0.5 + share}
        index[config_id] |= {"wet_fraction": 0.3 + 0.5 * share}
    index_path.write_text(json.dumps(index))
    sums = tmp_path / "SHA256SUMS"
    sums.write_text("".join(lines))
    return root, sums


def test_command_writes_each_figure_as_a_pdf_and_a_png(tmp_path, monkeypatch):
    root, sums = _recorded_root(tmp_path)
    out = tmp_path / "figures"
    out.mkdir()
    monkeypatch.setenv(eda.EXPORTS_ENV, str(root))
    drawn = []

    def counted(name, draw):
        return lambda estates: drawn.append(name) or draw(estates)

    table = tuple((name, counted(name, draw), shown) for name, draw, shown in eda_figures.FIGURES)
    monkeypatch.setattr(eda_figures, "FIGURES", table)

    assert eda_figures.main(["--sums", str(sums), "--out-dir", str(out)]) == 0

    assert {path.name for path in out.iterdir()} == FILES
    for path in out.iterdir():
        magic = b"%PDF" if path.suffix == ".pdf" else b"\x89PNG"
        assert path.read_bytes().startswith(magic), path.name
        assert path.stat().st_size > 2000, path.name
    # One drawing serves both files of a figure, and the command leaves no figure open.
    assert drawn == [name for name, _, _ in eda_figures.FIGURES]
    assert not plt.get_fignums()
    widths = {name: struct.unpack(">I", (out / name).read_bytes()[16:20])[0] for name in PNG_WIDTHS}
    assert widths == PNG_WIDTHS


def test_command_refuses_to_run_without_an_exports_root(tmp_path, monkeypatch):
    monkeypatch.delenv(eda.EXPORTS_ENV, raising=False)

    with pytest.raises(SystemExit):
        eda_figures.main(["--out-dir", str(tmp_path)])

    assert not list(tmp_path.iterdir())


def test_committed_figures_are_the_ones_the_command_draws_from_the_recorded_exports(tmp_path):
    if not os.environ.get(eda.EXPORTS_ENV):
        pytest.skip(f"{eda.EXPORTS_ENV} is not set, so the recorded exports cannot be read")

    assert eda_figures.main(["--out-dir", str(tmp_path)]) == 0

    for name in sorted(PNG_WIDTHS):
        assert (tmp_path / name).read_bytes() == (COMMITTED / name).read_bytes(), name
