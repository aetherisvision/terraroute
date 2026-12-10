"""Worked examples of how TerraRoute's data are made, for the Module 3 data summary.

Rubric elements: Data Cleaning and Exploratory Data Analysis (the "how was the
dataset produced" part of the data summary).

Five figures; the first four are built from the project's own code paths:

1. ``fig_pipeline``: the processing chain from a product file to a labelled,
   split row, with the Tier A generator alongside.
2. ``fig_radar_to_rain``: what an MRMS value is. MRMS does not observe rain; a
   radar measures reflectivity, and MRMS turns it into a rain rate with
   relations of the Marshall-Palmer form Z = aR^b (and, in newer versions,
   dual-polarization relations), then accumulates and gauge-adjusts it. The
   left panel draws two such relations; the right panel is one real hour of
   the hourly product the project uses.
3. ``fig_toy_example``: an idealized 4 x 4 field, its 2 x 2 coarse version and
   the three methods' results, with every number printed, plus the shifted
   geometry drawn in one dimension.
4. ``fig_real_case``: the same reconstruction steps on one real MRMS hour (a
   training-split event), run through ``TierBSweepWriter`` so the scores are
   the writer's own labels.
5. ``fig_library_labelling``: a schematic of the planned labelling loop with
   library operators (ESMF, pyresample, GDAL) and the grid types it extends to,
   HEALPix included. It is a plan, not a result.

Nothing here reads a test or held-out row. The real hour is stored in
``data/walkthrough/`` with its source URL and checksum::

    uv run --locked python -m terraroute.data_walkthrough

AI-tool use (course disclosure): Marston Ward drafted the idea for this
walkthrough; Claude (Anthropic), through Claude Code, helped write this module
and its tests; Marston Ward reviewed the code and checked its output.
"""

from __future__ import annotations

import argparse
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from terraroute import manufactured as mf
from terraroute.data.contract import SweepExportReader
from terraroute.data.grid_ops import block_average
from terraroute.data.products.common import TierBSweepWriter
from terraroute.data.products.pilot import _build_event_pair
from terraroute.data_summary import METHOD_COLORS, METHOD_ORDER

REPO = Path(__file__).resolve().parents[2]


def _finish(fig: plt.Figure, path: Path | None) -> plt.Figure | None:
    """Save cropped to the drawing and close when ``path`` is given; otherwise return ``fig``."""
    if path is None:
        return fig
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return None
WALKTHROUGH_FIELD = REPO / "data/walkthrough/mrms_southern-plains_20250712T2300Z.nc"

# --- radar reflectivity to rain rate ---------------------------------------------------------
# Z = a R^b with Z in mm^6 m^-3 and R in mm/h. Stratiform: Marshall and Palmer (1948).
# Convective: the relation MRMS applies to convective pixels (Zhang et al., 2016).
ZR_RELATIONS: dict[str, tuple[float, float]] = {
    "stratiform, Z = 200 R^1.6 (Marshall-Palmer)": (200.0, 1.6),
    "convective, Z = 300 R^1.4": (300.0, 1.4),
}


def rain_rate_from_dbz(dbz: np.ndarray | float, a: float, b: float) -> np.ndarray | float:
    """Rain rate R (mm/h) from reflectivity in dBZ for Z = a R^b.

    dBZ = 10 log10(Z), so Z = 10^(dBZ/10) and R = (Z / a)^(1/b).
    """
    z = np.power(10.0, np.asarray(dbz, dtype=np.float64) / 10.0)
    rate = np.power(z / a, 1.0 / b)
    return float(rate) if np.ndim(rate) == 0 else rate


# --- idealized 4 x 4 example -------------------------------------------------------------------
# A small rain cell in mm over one hour: dry in the upper left, heaviest at lower right.
TOY_FINE = np.array(
    [
        [0.0, 0.0, 1.0, 2.0],
        [0.0, 1.0, 3.0, 6.0],
        [1.0, 2.0, 8.0, 12.0],
        [0.0, 1.0, 4.0, 7.0],
    ]
)


def toy_reconstruction(fine: np.ndarray = TOY_FINE, factor: int = 2) -> dict[str, object]:
    """Coarsen ``fine`` by block means, regrid back with each method, score each result.

    The same steps the Tier B writer runs on a reconstruction case: the coarse
    source is the block average of the reference; each method maps it back to
    the reference grid; RMSE compares the result with the reference cell by
    cell; the conservation defect re-averages the result over each coarse block
    and compares the block totals with the coarse values (sum of absolute
    differences over sum of coarse values; all cells here have equal area).
    """
    n = fine.shape[0]
    coarse = block_average(fine, factor)
    source = mf.RectilinearGrid.unit_square(n // factor)
    target = mf.RectilinearGrid.unit_square(n)
    operators = {
        "nearest": mf.nearest_regrid,
        "bilinear": mf.bilinear_regrid,
        "conservative": mf.conservative_regrid,
    }
    results: dict[str, dict[str, object]] = {}
    for method in METHOD_ORDER:
        out = operators[method](coarse, source, target)
        reblocked = block_average(out, factor)
        results[method] = {
            "values": out,
            "rmse": float(np.sqrt(np.mean((out - fine) ** 2))),
            "conservation_defect": float(np.abs(reblocked - coarse).sum() / np.abs(coarse).sum()),
        }
    return {"fine": fine, "coarse": coarse, "results": results}


def _grid_numbers(ax: plt.Axes, values: np.ndarray, title: str, vmax: float, fmt: str) -> None:
    ax.imshow(values, cmap="Blues", vmin=0, vmax=vmax)
    for (i, j), v in np.ndenumerate(values):
        ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=6.5,
                color="white" if v > 0.6 * vmax else "black")
    ax.set_xticks(np.arange(-0.5, values.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, values.shape[0], 1), minor=True)
    ax.grid(which="minor", color="0.4", linewidth=0.6)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    ax.set_title(title, fontsize=7.5)


def fig_toy_example(path: Path | None = None) -> plt.Figure | None:
    """Idealized reconstruction case with every number printed, and the shifted geometry."""
    toy = toy_reconstruction()
    vmax = float(TOY_FINE.max())
    fig = plt.figure(figsize=(7.2, 3.35))
    grid = fig.add_gridspec(2, 5, height_ratios=[1.0, 0.42], hspace=0.62, wspace=0.18)
    _grid_numbers(fig.add_subplot(grid[0, 0]), toy["fine"], "(a) Reference (mm)", vmax, ".0f")
    _grid_numbers(fig.add_subplot(grid[0, 1]), toy["coarse"], "(b) Source:\n2 × 2 block means",
                  vmax, ".2f")
    letters = "cde"
    for k, method in enumerate(METHOD_ORDER):
        res = toy["results"][method]
        ax = fig.add_subplot(grid[0, 2 + k])
        _grid_numbers(ax, res["values"], f"({letters[k]}) {method}\nback on 4 × 4", vmax, ".2f")
        defect = res["conservation_defect"]
        ax.set_xlabel(f"RMSE {res['rmse']:.2f} mm\nconservation off {defect:.0%}", fontsize=6.8)
    # One-dimensional view of the shifted geometry: native edges and half-shifted target edges.
    ax = fig.add_subplot(grid[1, :])
    native = np.arange(5.0)
    shifted = native.copy()
    shifted[1:-1] += 0.5
    for x in native:
        ax.plot([x, x], [0.55, 0.95], color="0.2", lw=1.2)
    for x in shifted:
        ax.plot([x, x], [0.05, 0.45], color=METHOD_COLORS["bilinear"], lw=1.2)
    ax.plot([0, 4], [0.95, 0.95], color="0.2", lw=0.8)
    ax.plot([0, 4], [0.55, 0.55], color="0.2", lw=0.8)
    ax.plot([0, 4], [0.45, 0.45], color=METHOD_COLORS["bilinear"], lw=0.8)
    ax.plot([0, 4], [0.05, 0.05], color=METHOD_COLORS["bilinear"], lw=0.8)
    ax.text(4.1, 0.75, "native cells (the source grid)", va="center", fontsize=6.8)
    ax.text(4.1, 0.25, "shifted target: inner edges moved half a cell,\nouter edges kept; "
            "each target value is the\noverlap-weighted average of the source cells it overlaps",
            va="center", fontsize=6.8, color=METHOD_COLORS["bilinear"])
    ax.set_xlim(-0.1, 7.6)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("(f) The shifted geometry, drawn along one axis", fontsize=7.5, loc="left")
    return _finish(fig, path)


# --- the pipeline diagram ----------------------------------------------------------------------
PIPELINE_STEPS: tuple[tuple[str, str], ...] = (
    ("1  Fetch one file", "MRMS 1-h QPE (GRIB2, 0.01°)\nor IMERG Final daily\n(NetCDF, 0.1°)"),
    ("2  Decode and check",
     "MRMS code 209-6-37 → mm\n(NOAA's MRMS table)\nIMERG mm/day; fills → missing"),
    ("3  Crop the window", "1° × 1° box\nMRMS 100 × 100 cells\nIMERG 10 × 10 cells"),
    ("4  Two geometries", "reconstruction:\n2 × 2 block means\nshifted: target moved ½ cell"),
    ("5  Measure inputs", "on the coarse source only:\ngradients, pattern size,\ndry share"),
    ("6  Run 3 methods", "nearest, bilinear,\nconservative; missing\ncells never spread"),
    ("7  Score each result", "against the reference:\nRMSE, MAE, bias,\nconservation, time"),
    ("8  Write and validate", "labelled rows + manifest\nschema recount\ndrop vacuous rows"),
    ("9  Split, then check", "whole region-season\ngroups; cleaning and\nEDA on non-test rows"),
)


def _box(ax: plt.Axes, x: float, y: float, w: float, h: float, title: str, body: str,
         color: str) -> None:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015",
                                linewidth=0.9, edgecolor=color, facecolor="white"))
    ax.text(x + w / 2, y + h - 0.03, title, ha="center", va="top", fontsize=7, weight="bold")
    ax.text(x + w / 2, y + h / 2 - 0.04, body, ha="center", va="center", fontsize=6.2,
            linespacing=1.2)


def _arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=8, lw=0.9,
                                 color="0.35", shrinkA=0, shrinkB=0))


def fig_pipeline(path: Path | None = None) -> plt.Figure | None:
    """Boxes-and-arrows diagram of the processing chain, Tier B on top, Tier A below."""
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    ax.set_xlim(-0.02, 1.03)
    ax.set_ylim(0, 1.06)
    ax.axis("off")
    w, h, gap = 0.225, 0.25, 0.035
    rows = (0.70, 0.38)
    blue, grey = METHOD_COLORS["conservative"], "0.45"
    positions = [(i * (w + gap), rows[0]) for i in range(4)]
    positions += [((3 - i) * (w + gap), rows[1]) for i in range(4)]
    for (title, body), (x, y) in zip(PIPELINE_STEPS[:8], positions, strict=True):
        _box(ax, x, y, w, h, title, body, blue)
    for i in range(3):
        x, y = positions[i]
        _arrow(ax, (x + w, y + h / 2), (x + w + gap, y + h / 2))
    x3, y3 = positions[3]
    _arrow(ax, (x3 + w / 2, y3), (x3 + w / 2, rows[1] + h))
    for i in range(4, 7):
        x, y = positions[i]
        _arrow(ax, (x, y + h / 2), (x - gap, y + h / 2))
    # Step 9 and the Tier A branch on the bottom row.
    x8, y8 = positions[7]
    _box(ax, x8, 0.03, w, h, *PIPELINE_STEPS[8], blue)
    _arrow(ax, (x8 + w / 2, y8), (x8 + w / 2, 0.03 + h))
    tier_a = (
        "Tier A (analytic) replaces steps 1-4: the generator draws a field family\n"
        "(plane, front, pulse or wave), a source grid of 8-32 cells per side and a\n"
        "refinement of about 1.5-4; exact cell means come from the formula, so the\n"
        "reference is the exact answer. Steps 5-9 are the same."
    )
    ax.add_patch(FancyBboxPatch((w + gap, 0.03), 3 * w + 2 * gap, h,
                                boxstyle="round,pad=0.01,rounding_size=0.015", linewidth=0.9,
                                edgecolor=grey, facecolor="0.96", linestyle="--"))
    ax.text(w + gap + (3 * w + 2 * gap) / 2, 0.03 + h / 2, tier_a, ha="center", va="center",
            fontsize=6.6, linespacing=1.3)
    _arrow(ax, (w + gap, 0.03 + h / 2), (x8 + w, 0.03 + h / 2))
    ax.text(0.0, 1.05, "Tier B (MRMS, IMERG): from one product file to labelled rows",
            fontsize=7.5, va="top", color=blue, weight="bold")
    return _finish(fig, path)


# --- planned labelling with library operators (a schematic, not a result) -----------------------
LABELLING_STEPS: tuple[tuple[str, str], ...] = (
    ("Fine field", "on its own grid\nand projection\n(the reference)"),
    ("Coarsen", "conservative mean:\nESMF, or 4 HEALPix\nchildren → 1 parent"),
    ("Candidate methods",
     "ESMF, pyresample,\nGDAL: nearest,\nbilinear, conservative"),
    ("Compare and label",
     "error, conservation,\npass or fail per\nmethod vs. fine field"),
    ("Train the CNN", "in: coarse field\n+ grid description\nout: error per method"),
)


def _sketch_latlon(ax: plt.Axes) -> None:
    for v in np.linspace(0, 1, 6):
        ax.plot([v, v], [0, 1], color="0.3", lw=0.7)
        ax.plot([0, 1], [v, v], color="0.3", lw=0.7)


def _sketch_lambert(ax: plt.Axes) -> None:
    apex = np.array([0.5, 1.9])
    for r in np.linspace(1.0, 1.9, 6):
        t = np.linspace(-0.3, 0.3, 40)
        ax.plot(apex[0] + r * np.sin(t), apex[1] - r * np.cos(t), color="0.3", lw=0.7)
    for t in np.linspace(-0.3, 0.3, 6):
        ax.plot([apex[0] + 1.0 * np.sin(t), apex[0] + 1.9 * np.sin(t)],
                [apex[1] - 1.0 * np.cos(t), apex[1] - 1.9 * np.cos(t)], color="0.3", lw=0.7)


def _sketch_polar(ax: plt.Axes) -> None:
    t = np.linspace(0, 2 * np.pi, 80)
    for r in np.linspace(0.1, 0.5, 5):
        ax.plot(0.5 + r * np.cos(t), 0.5 + r * np.sin(t), color="0.3", lw=0.7)
    for a in np.linspace(0, 2 * np.pi, 13)[:-1]:
        ax.plot([0.5, 0.5 + 0.5 * np.cos(a)], [0.5, 0.5 + 0.5 * np.sin(a)], color="0.3", lw=0.7)


def _sketch_healpix(ax: plt.Axes) -> None:
    # One HEALPix base pixel drawn as a diamond, split into 4 children, one of them into 4 more.
    def diamond(cx: float, cy: float, s: float, **kw: object) -> None:
        ax.plot([cx, cx + s, cx, cx - s, cx], [cy - s, cy, cy + s, cy, cy - s], **kw)

    diamond(0.5, 0.5, 0.5, color="0.2", lw=1.1)
    for dx, dy in ((0.25, 0.0), (-0.25, 0.0), (0.0, 0.25), (0.0, -0.25)):
        diamond(0.5 + dx, 0.5 + dy, 0.25, color="0.3", lw=0.7)
    for dx, dy in ((0.125, 0.0), (-0.125, 0.0), (0.0, 0.125), (0.0, -0.125)):
        diamond(0.75 + dx, 0.5 + dy, 0.125, color=METHOD_COLORS["bilinear"], lw=0.6)


def fig_library_labelling(path: Path | None = None) -> plt.Figure | None:
    """Planned labelling loop with library operators, and the grid types it extends to."""
    fig = plt.figure(figsize=(7.2, 3.3))
    grid = fig.add_gridspec(2, 4, height_ratios=[1.0, 0.95], hspace=0.35, wspace=0.3)
    ax = fig.add_subplot(grid[0, :])
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(0, 1)
    ax.axis("off")
    n = len(LABELLING_STEPS)
    w = 0.18
    gap = (1.0 - n * w) / (n - 1)
    blue = METHOD_COLORS["conservative"]
    for i, (title, body) in enumerate(LABELLING_STEPS):
        x = i * (w + gap)
        _box(ax, x, 0.08, w, 0.84, title, body, blue)
        if i < n - 1:
            _arrow(ax, (x + w, 0.5), (x + w + gap, 0.5))
    sketches = (
        (_sketch_latlon, "regular latitude-longitude\n(MRMS, IMERG)"),
        (_sketch_lambert, "Lambert conformal\n(e.g., HRRR)"),
        (_sketch_polar, "polar stereographic"),
        (_sketch_healpix, "HEALPix: equal-area cells,\neach split into 4 children"),
    )
    for k, (draw, label) in enumerate(sketches):
        sub = fig.add_subplot(grid[1, k])
        draw(sub)
        sub.set_aspect("equal")
        sub.axis("off")
        sub.set_title(label, fontsize=6.8)
    return _finish(fig, path)


# --- one real MRMS hour ------------------------------------------------------------------------
def load_walkthrough_field(path: Path = WALKTHROUGH_FIELD) -> xr.DataArray:
    """The stored real MRMS hour (100 x 100 cells at 0.01°, mm)."""
    with xr.open_dataset(path, engine="h5netcdf") as ds:
        field = ds["qpe_01h"].load()
    return field.astype(np.float64)


def real_reconstruction(field: xr.DataArray) -> dict[str, object]:
    """Run one real hour through ``TierBSweepWriter`` and return its maps and its labels.

    The labels (RMSE and the rest) are the writer's own. The method maps are
    recomputed with the writer's own preparation and operator steps, which the
    writer does not store; ``rmse_check`` recomputes RMSE from those maps for
    comparison with the label.
    """
    events = _build_event_pair(
        product="mrms", region=str(field.attrs.get("region", "walkthrough")),
        timestamp=datetime(2025, 7, 12, 23, tzinfo=UTC), field=field, units="mm",
        variable="qpe_01h", fetch_identity=str(field.attrs.get("source_url", "walkthrough")),
        factor=2,
    )
    recon = next(e for e in events if e.geometry == "reconstruction")
    with tempfile.TemporaryDirectory() as tmp:
        writer = TierBSweepWriter(Path(tmp) / "export", sweep_id="walkthrough", timing_repeats=1)
        labels = SweepExportReader(writer.write(events)).labels
        item = writer._prepare_event(recon)
        maps = {
            m: writer._measure_operator(m, item.coarse, item.source, item.target).prediction
            for m in METHOD_ORDER
        }
    rows = labels.loc[labels["config_id"] == item.config_id].set_index("method")
    weights = item.target.cell_areas
    rmse_check = {
        m: float(np.sqrt(np.sum(weights * (maps[m] - item.reference) ** 2) / np.sum(weights)))
        for m in METHOD_ORDER
    }
    return {
        "config_id": item.config_id,
        "reference": item.reference,
        "coarse": item.coarse,
        "maps": maps,
        "labels": rows,
        "rmse_check": rmse_check,
    }


def fig_real_case(field: xr.DataArray, path: Path | None = None) -> plt.Figure | None:
    """Reference, coarse source, bilinear result and two error maps for one real hour."""
    case = real_reconstruction(field)
    ref, coarse, maps, labels = case["reference"], case["coarse"], case["maps"], case["labels"]
    vmax = float(np.nanpercentile(ref, 99.5))
    err_lim = float(np.nanpercentile(np.abs(maps["bilinear"] - ref), 99.5))
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 1.95), constrained_layout=True)
    panels = [
        (ref, "(a) Reference hour,\n0.01°, 100 × 100", "Blues", 0, vmax),
        (coarse, "(b) Source: 2 × 2 means,\n0.02°, 50 × 50", "Blues", 0, vmax),
        (maps["bilinear"], "(c) Bilinear back\nto 0.01°", "Blues", 0, vmax),
        (maps["bilinear"] - ref,
         f"(d) Bilinear error\nRMSE {labels.loc['bilinear', 'rmse']:.2f} mm", "RdBu_r",
         -err_lim, err_lim),
        (maps["conservative"] - ref,
         f"(e) Conservative error\nRMSE {labels.loc['conservative', 'rmse']:.2f} mm",
         "RdBu_r", -err_lim, err_lim),
    ]
    for ax, (data, title, cmap, lo, hi) in zip(axes, panels, strict=True):
        im = ax.imshow(data, origin="lower", cmap=cmap, vmin=lo, vmax=hi)
        ax.set_title(title, fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
        if ax in (axes[2], axes[4]):
            cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
            cb.ax.tick_params(labelsize=6)
            cb.set_label("mm", fontsize=6)
    return _finish(fig, path)


def fig_radar_to_rain(field: xr.DataArray, path: Path | None = None) -> plt.Figure | None:
    """Two Z-R relations (left) and one real hour of the MRMS hourly QPE (right)."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 2.6), constrained_layout=True,
                                      gridspec_kw={"width_ratios": [1.25, 1.0]})
    dbz = np.linspace(10, 60, 200)
    styles = ["-", "--"]
    for (label, (a, b)), style in zip(ZR_RELATIONS.items(), styles, strict=True):
        left.plot(dbz, rain_rate_from_dbz(dbz, a, b), style, color="0.15", lw=1.2, label=label)
    for mark in (30, 40, 50):
        rate = rain_rate_from_dbz(mark, 200.0, 1.6)
        left.plot([mark], [rate], "o", color=METHOD_COLORS["bilinear"], ms=3.5)
        left.annotate(f"{mark} dBZ → {rate:.1f} mm/h", (mark, rate), textcoords="offset points",
                      xytext=(-58, 6), fontsize=6.3)
    left.set_yscale("log")
    left.set_xlabel("radar reflectivity (dBZ)", fontsize=7)
    left.set_ylabel("rain rate R (mm/h)", fontsize=7)
    left.tick_params(labelsize=6.5)
    left.legend(fontsize=6.3, frameon=False, loc="upper left")
    left.set_title("(a) Reflectivity to rain rate, Z = a R^b", fontsize=7.5)
    lon = field["lon"].values
    lat = field["lat"].values
    im = right.pcolormesh(lon, lat, field.values, cmap="Blues", shading="nearest",
                          vmax=float(np.nanpercentile(field.values, 99.5)))
    right.set_title("(b) MRMS 1-h QPE, 2025-07-12 23 UTC,\nsouthwest of Oklahoma City",
                    fontsize=7.5)
    right.set_xlabel("longitude (°)", fontsize=7)
    right.set_ylabel("latitude (°)", fontsize=7)
    right.tick_params(labelsize=6.5)
    right.set_aspect(1.0 / np.cos(np.deg2rad(float(lat.mean()))))
    cb = fig.colorbar(im, ax=right, shrink=0.9, pad=0.02)
    cb.set_label("mm in the hour", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    return _finish(fig, path)


def build_figures(fig_dir: Path) -> dict[str, object]:
    """Write the four walkthrough figures; return the numbers the report quotes."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.switch_backend("Agg")
    field = load_walkthrough_field()
    fig_pipeline(fig_dir / "fig_dw1_pipeline.pdf")
    fig_radar_to_rain(field, fig_dir / "fig_dw2_radar_to_rain.pdf")
    fig_toy_example(fig_dir / "fig_dw3_toy_example.pdf")
    fig_real_case(field, fig_dir / "fig_dw4_real_case.pdf")
    fig_library_labelling(fig_dir / "fig_dw5_library_labelling.pdf")
    return {"toy": toy_reconstruction(), "real": real_reconstruction(field)}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fig-dir", type=Path, default=REPO / "report/figures")
    args = parser.parse_args(argv)
    out = build_figures(args.fig_dir)
    toy, real = out["toy"], out["real"]
    print("toy coarse:", toy["coarse"].tolist())
    for m in METHOD_ORDER:
        r = toy["results"][m]
        print(f"toy {m}: rmse {r['rmse']:.3f} conservation {r['conservation_defect']:.3f}")
        print("   ", np.round(r["values"], 2).tolist())
    print("real config:", real["config_id"])
    print(real["labels"][["rmse", "mae", "bias", "conservation_defect_rel"]].round(4).to_string())
    print("rmse recomputed from maps:", {k: round(v, 4) for k, v in real["rmse_check"].items()})
    for name, (a, b) in ZR_RELATIONS.items():
        print(name, {d: round(rain_rate_from_dbz(d, a, b), 1) for d in (30, 40, 50)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
