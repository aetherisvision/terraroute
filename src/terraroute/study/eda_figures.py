"""Figures of the redesigned estates, in the style of September's data summary (Phase 2).

``python -m terraroute.study.eda_figures --exports <root>`` writes each as a PDF and a PNG.

Rubric element: Exploratory Data Analysis.
"""

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt

from terraroute import data_summary as ds
from terraroute.study import eda

TITLES = {e: ds.TIER_TITLES[t] for e, t in (("tier-a", "A"), ("mrms", "MRMS"), ("imerg", "IMERG"))}
FEATURE = "gradient_p95"
_RC = ds._RC | {"savefig.dpi": 200, "figure.constrained_layout.use": True}
_FLIERS = {"marker": "o", "markersize": 2, "markerfacecolor": "none", "rasterized": True}
_BOXES = {"patch_artist": True, "flierprops": _FLIERS, "medianprops": {"color": "black"}}
_DOTS = {"s": 2, "alpha": 0.3, "linewidths": 0, "rasterized": True}
_OUTCOME = {"yscale": "log", "ylabel": "RMSE (outcome, in the field's units)"}


def fig_outcomes(estates: eda.Estates) -> plt.Figure:
    """RMSE per method and estate. A log axis cannot show a row with RMSE 0, so it is left out."""
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(1, len(estates), figsize=(2.3 * len(estates), 2.5), squeeze=False)
        for ax, (name, frame) in zip(axes[0], estates.items(), strict=True):
            by = frame[frame["rmse"] > 0].groupby("method")["rmse"]
            methods = [m for m in ds.METHOD_ORDER if m in by.groups]
            box = ax.boxplot([by.get_group(m) for m in methods], tick_labels=methods, **_BOXES)
            for patch, method in zip(box["boxes"], methods, strict=True):
                patch.set(facecolor=ds.METHOD_COLORS[method], alpha=0.8)
            ax.set(title=TITLES[name], **_OUTCOME)
        return fig


def fig_correlation(estates: eda.Estates) -> plt.Figure:
    """Spearman correlation of the numeric inputs that vary, per estate, with one row per case."""
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(1, len(estates), figsize=(3.45 * len(estates), 3.5), squeeze=False)
        for ax, (name, frame) in zip(axes[0], estates.items(), strict=True):
            corr = ds.spearman_matrix(frame.drop_duplicates("config_id"), eda.NUMERIC)
            image = ds._heatmap(ax, corr, TITLES[name])
        fig.colorbar(image, ax=axes, fraction=0.04, pad=0.02, label="Spearman rho between inputs")
        return fig


def fig_feature_vs_outcome(estates: eda.Estates) -> plt.Figure:
    """RMSE against ``gradient_p95`` per estate, by method. Log axes leave out a 0 on either."""
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(1, len(estates), figsize=(2.3 * len(estates), 2.6), squeeze=False)
        for ax, (name, frame) in zip(axes[0], estates.items(), strict=True):
            drawn = frame[(frame["rmse"] > 0) & (frame[FEATURE] > 0)]
            for method in ds.METHOD_ORDER:
                rows, colour = drawn[drawn["method"] == method], ds.METHOD_COLORS[method]
                ax.scatter(rows[FEATURE], rows["rmse"], color=colour, label=method, **_DOTS)
            ax.set(title=TITLES[name], xscale="log", xlabel=f"{FEATURE} (input)", **_OUTCOME)
            ax.xaxis.set_minor_formatter("")  # minor labels run into each other
            plt.setp(ax.legend(loc="upper left", frameon=False).legend_handles, alpha=1, sizes=[9])
        return fig


def fig_knobs(estates: eda.Estates) -> plt.Figure:
    """Tier A cases per generator setting, from ``knobs``. ``semantics`` and ``refinement`` reach
    the ladder as the inputs ``semantics`` and ``resolution_ratio``, and the other three do not."""
    counts = eda.table("knobs", {"tier-a": estates["tier-a"]})
    with plt.rc_context(_RC):
        fig, axes = plt.subplots(1, len(eda.KNOBS), figsize=(6.9, 2.3))
        for ax, (knob, rows) in zip(axes, counts.groupby("setting", sort=False), strict=True):
            ax.bar(rows["value"], rows["cases"], color="0.45")
            ax.set(title=knob, xlabel="generator setting")
            plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
        axes[0].set_ylabel("Tier A cases")
        return fig


FIGURES = (
    ("fig_ds1-estates", fig_outcomes, eda.ESTATES),
    ("fig_ds2-estates", fig_correlation, ("tier-a",)),
    ("fig_ds3-estates", fig_correlation, ("mrms", "imerg")),
    ("fig_ds4-estates", fig_feature_vs_outcome, eda.ESTATES),
    ("fig_ds5-estates", fig_knobs, ("tier-a",)),
)


def main(argv: list[str] | None = None) -> int:
    repo = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    root = os.environ.get(eda.EXPORTS_ENV)
    parser.add_argument("--exports", type=Path, default=root, required=not root)
    parser.add_argument("--sums", type=Path, default=repo / "data/estates/SHA256SUMS")
    parser.add_argument("--out-dir", type=Path, default=repo / "report/figures")
    args = parser.parse_args(argv)
    plt.switch_backend("Agg")
    estates = eda.load_recorded_estates(args.exports, args.sums)
    for name, draw, shown in FIGURES:
        with plt.rc_context(_RC):  # sets the PDF font type and the dpi of its points
            fig = draw({estate: estates[estate] for estate in shown})
            fig.savefig(args.out_dir / f"{name}.pdf")
            fig.savefig(args.out_dir / f"{name}.png", dpi=120)
        plt.close(fig)
        print(f"wrote {name}.pdf and {name}.png from {', '.join(shown)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
