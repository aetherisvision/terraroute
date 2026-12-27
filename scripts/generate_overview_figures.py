#!/usr/bin/env python3
"""Generate clean executive, technical, and dataset-regime overview figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "figures"

NAVY = "#0F2942"
BLUE = "#1D4ED8"
TEAL = "#0F766E"
AMBER = "#B45309"
SLATE = "#475569"
BORDER = "#CBD5E1"
BG_BLUE = "#EFF6FF"
BG_TEAL = "#F0FDFA"
BG_AMBER = "#FFFBEB"
BG_SLATE = "#F1F5F9"
WHITE = "#FFFFFF"


def _add_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list[str],
    *,
    facecolor: str = WHITE,
    edgecolor: str = NAVY,
    header_color: str = NAVY,
    title_size: float = 10.5,
    body_size: float = 8.4,
    header_h: float = 4.6,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.3,rounding_size=1.2",
        linewidth=1.4,
        edgecolor=edgecolor,
        facecolor=facecolor,
        zorder=2,
    )
    ax.add_patch(box)

    header = FancyBboxPatch(
        (x, y + h - header_h),
        w,
        header_h,
        boxstyle="round,pad=0.3,rounding_size=1.0",
        linewidth=0,
        facecolor=header_color,
        zorder=3,
    )
    ax.add_patch(header)

    ax.text(
        x + w / 2,
        y + h - header_h / 2,
        title,
        ha="center",
        va="center",
        color=WHITE,
        fontsize=title_size,
        fontweight="bold",
        family="DejaVu Sans",
        zorder=4,
    )

    body_text = "\n".join(lines)
    ax.text(
        x + 1.3,
        y + h - header_h - 1.5,
        body_text,
        ha="left",
        va="top",
        color="#1E293B",
        fontsize=body_size,
        linespacing=1.42,
        family="DejaVu Sans",
        zorder=4,
    )


def _arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = NAVY,
    lw: float = 1.8,
) -> None:
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=6.5,head_width=4",
        linewidth=lw,
        color=color,
        zorder=5,
    )
    ax.add_patch(arr)


def make_executive_overview(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13.5, 6.2), dpi=300)
    fig.patch.set_facecolor(WHITE)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    ax.text(
        50,
        53.2,
        "TerraRoute Executive Overview: Safe Weather & Earth-Data Remapping",
        ha="center",
        va="center",
        fontsize=15.5,
        fontweight="bold",
        color=NAVY,
        family="DejaVu Sans",
    )
    ax.text(
        50,
        49.8,
        (
            "Before moving weather, wind, energy, or ocean maps to a new grid, "
            "TerraRoute predicts error and blocks unsafe shortcuts."
        ),
        ha="center",
        va="center",
        fontsize=10.2,
        color=SLATE,
        family="DejaVu Sans",
    )

    _add_card(
        ax,
        2.5,
        11.0,
        28.0,
        34.0,
        "1. Focused 4-Regime Inputs",
        [
            "Grid Geometries & Directions:",
            "• Lat-Lon, LCC (HRRR), Polar (Stage IV)",
            "• Coarsening (2x/4x/8x) & refinement",
            "",
            "Physical Quantity Classes:",
            "• Analytic Tier A v2 (exact cell truth)",
            "• Precipitation flux (MRMS, Stage IV)",
            "• 10m Earth-rotated winds & DSWRF",
            "• Coastal smooth SST (MUR v4.1)",
        ],
        facecolor=BG_BLUE,
        edgecolor=BLUE,
        header_color=BLUE,
        body_size=8.6,
    )

    _add_card(
        ax,
        36.0,
        11.0,
        28.0,
        34.0,
        "2. TerraRoute Risk Advisor",
        [
            "Four Automated Preflight Checks:",
            "• Regularized OOD applicability gate",
            "  (Ledoit-Wolf + ensemble spread)",
            "• Predict added error for nearest,",
            "  bilinear, bicubic/patch, conservative",
            "• Split family CQR + LTT/RCPS bound",
            "  (NRMSE scale, lambda >= 0)",
            "• Weigh accuracy vs. conservation",
            "  & compute to Execute or Abstain",
        ],
        facecolor=BG_TEAL,
        edgecolor=TEAL,
        header_color=TEAL,
        body_size=8.6,
    )

    _add_card(
        ax,
        69.5,
        11.0,
        28.0,
        34.0,
        "3. Verified Scientific Outcomes",
        [
            "Trusted Decision Support:",
            "• Execute safe budget-feasible method",
            "• Flag 'Validate First' on sharp fronts,",
            "  unrotated winds, or OOD regimes",
            "",
            "Open Public-Domain Checks:",
            "• Cross-resolution (1 km -> 4 km)",
            "• USDA ARS Micronets (sub-grid var.)",
            "• NOAA USCRN & SURFRAD (DSWRF)",
        ],
        facecolor=BG_AMBER,
        edgecolor=AMBER,
        header_color=AMBER,
        body_size=8.6,
    )

    _arrow(ax, 30.8, 28.0, 35.7, 28.0, color=NAVY, lw=2.2)
    _arrow(ax, 64.3, 28.0, 69.2, 28.0, color=NAVY, lw=2.2)

    footer = FancyBboxPatch(
        (2.5, 2.2),
        95.0,
        5.8,
        boxstyle="round,pad=0.3,rounding_size=1.0",
        linewidth=1.1,
        edgecolor=BORDER,
        facecolor=BG_SLATE,
        zorder=2,
    )
    ax.add_patch(footer)
    ax.text(
        50,
        5.1,
        (
            "Project Goal: Expand Study 1 baseline (72,616 cases; H1 & H2 confirmed) "
            "-> Wave 1 AMS AIES Paper\n"
            "-> Wave 2 EGU GMD (Satellites, Lifecycle, Meshes & Engine Integration)"
        ),
        ha="center",
        va="center",
        fontsize=8.5,
        fontweight="bold",
        linespacing=1.35,
        color=NAVY,
        family="DejaVu Sans",
        zorder=3,
    )

    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18, dpi=300)
    plt.close(fig)


def make_technical_architecture(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(14.0, 7.2), dpi=300)
    fig.patch.set_facecolor(WHITE)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 64)
    ax.axis("off")

    ax.text(
        50,
        61.2,
        "TerraRoute Technical Architecture: Wave-1 Hardened Pipeline",
        ha="center",
        va="center",
        fontsize=15.0,
        fontweight="bold",
        color=NAVY,
        family="DejaVu Sans",
    )
    ax.text(
        50,
        58.0,
        (
            "Schema 0.8 Coarsening & Refinement, NCEP Datum/Vector Operators, "
            "Valid Split Conformal Routing, & Vertex Spot Compute"
        ),
        ha="center",
        va="center",
        fontsize=9.6,
        color=SLATE,
        family="DejaVu Sans",
    )

    _add_card(
        ax,
        2.0,
        29.5,
        21.5,
        24.5,
        "A. Grids & Operators",
        [
            "• Lat-Lon, HRRR 3 km LCC",
            "• Stage IV Polar Stereographic",
            "• +nadgrids=@null (<1 m datum)",
            "• uvRelativeToGrid=1 rotation",
            "• nearest, bilinear, bicubic/",
            "  patch, conservative",
            "• FRACAREA / DESTAREA masks",
        ],
        facecolor=BG_BLUE,
        edgecolor=BLUE,
        header_color=BLUE,
        body_size=8.1,
    )

    _add_card(
        ax,
        26.5,
        29.5,
        21.5,
        24.5,
        "B. Schema 0.8 & Storage",
        [
            "• 6 unified classes: smooth,",
            "  flux_extensive, cell_total,",
            "  bounded, categorical, vector",
            "• Coarsening (2x/4x/8x) +",
            "  refinement + scale_src NRMSE",
            "• Sharded Zarr / Parquet",
            "  (<500 GCS objects/estate)",
        ],
        facecolor=BG_SLATE,
        edgecolor=NAVY,
        header_color=NAVY,
        body_size=8.1,
    )

    _add_card(
        ax,
        51.0,
        29.5,
        22.5,
        24.5,
        "C. Models & Calibration",
        [
            "• Quantile GBDT + T4 CNN",
            "  (multi-channel, cosine LR)",
            "• Constraint-aware H1 regret",
            "• Split family CQR (K >= 30)",
            "• LTT/RCPS selective risk",
            "• Ledoit-Wolf Mahalanobis +",
            "  ensemble spread OOD gate",
        ],
        facecolor=BG_TEAL,
        edgecolor=TEAL,
        header_color=TEAL,
        body_size=8.1,
    )

    _add_card(
        ax,
        76.5,
        29.5,
        21.5,
        24.5,
        "D. Output & Compute",
        [
            "• Execute best feasible plan",
            "  or 'Validate First' abstain",
            "• Wall-time & RSS telemetry",
            "• Isolated Cloud Build Pixi CI",
            "• Vertex AI Spot (CPU / T4)",
            "• Exploratory model_metrics",
            "• Cluster-bootstrap Holm tests",
        ],
        facecolor=BG_AMBER,
        edgecolor=AMBER,
        header_color=AMBER,
        body_size=8.1,
    )

    _arrow(ax, 23.8, 41.8, 26.2, 41.8, color=NAVY)
    _arrow(ax, 48.3, 41.8, 50.7, 41.8, color=NAVY)
    _arrow(ax, 73.8, 41.8, 76.2, 41.8, color=NAVY)

    _add_card(
        ax,
        2.0,
        3.0,
        46.0,
        21.8,
        "E. Two-Stage Freeze & Anti-Leakage (Holdout Guard)",
        [
            "• E0 freezes holdout blocks (>= 400 km, >= 7-day gap) before any fetch",
            "• E4b freezes NRMSE tolerances & Holm-Bonferroni rules post-validation",
            "• Frozen Study 1 baseline (data/holdout/ & data/confirmatory/) untouched",
            "• Ablations: Fixed vs. Physics Rule vs. Geostat vs. ML vs. Calibrated",
        ],
        facecolor=WHITE,
        edgecolor=SLATE,
        header_color=SLATE,
        body_size=8.0,
    )

    _add_card(
        ax,
        51.0,
        3.0,
        47.0,
        21.8,
        "F. Ground Truth & Public-Domain Sensitivity Checks",
        [
            "• Tier A v2: Exact analytic cell averages, flux & rotated vector closure",
            "• Cross-resolution support matching: 1 km MRMS -> 4 km Stage IV",
            "• USDA ARS Micronets: Dense sub-grid clusters (intra-cell variance)",
            "• NOAA USCRN & SURFRAD (DSWRF): 100% public-domain Zenodo-safe data",
        ],
        facecolor=BG_BLUE,
        edgecolor=BLUE,
        header_color=BLUE,
        body_size=8.0,
    )

    _arrow(ax, 25.0, 24.8, 36.0, 29.2, color=SLATE, lw=1.5)
    _arrow(ax, 74.5, 24.8, 63.0, 29.2, color=BLUE, lw=1.5)

    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18, dpi=300)
    plt.close(fig)


def make_dataset_regimes_matrix(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(14.0, 7.6), dpi=300)
    fig.patch.set_facecolor(WHITE)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 68)
    ax.axis("off")

    ax.text(
        50,
        65.2,
        "TerraRoute Dataset Scope & Public-Domain Validation Matrix",
        ha="center",
        va="center",
        fontsize=15.0,
        fontweight="bold",
        color=NAVY,
        family="DejaVu Sans",
    )
    ax.text(
        50,
        62.1,
        (
            "Focused 4-Regime Wave-1 Core (AMS AIES) with Coarsening & Refinement, "
            "Plus Deferred Wave-2 Expansions (EGU GMD)"
        ),
        ha="center",
        va="center",
        fontsize=9.6,
        color=SLATE,
        family="DejaVu Sans",
    )

    columns = [
        ("Regime / Domain", 2.0, 23.0),
        ("Datasets & Variables", 25.5, 26.5),
        ("Geometry & Key Challenge", 52.5, 25.5),
        ("Wave & Truth Layer", 78.5, 19.5),
    ]

    y_hdr = 54.0
    h_hdr = 5.2
    for label, cx, cw in columns:
        rect = FancyBboxPatch(
            (cx, y_hdr),
            cw,
            h_hdr,
            boxstyle="round,pad=0.2,rounding_size=0.8",
            linewidth=0,
            facecolor=NAVY,
            zorder=2,
        )
        ax.add_patch(rect)
        ax.text(
            cx + cw / 2,
            y_hdr + h_hdr / 2,
            label,
            ha="center",
            va="center",
            color=WHITE,
            fontsize=9.2,
            fontweight="bold",
            family="DejaVu Sans",
            zorder=3,
        )

    rows = [
        (
            "1. Tier A v2 Analytic\n(Exact Closure Suite)",
            "Synthetic smooth, flux_extensive,\nand rotated 2D vector fields",
            "Lat-Lon, LCC, Polar Stereo; 2x/4x/8x\ncoarsening, refinement, shifted grids",
            "Wave 1 (AIES #12)\nExact analytic truth",
            BG_BLUE,
        ),
        (
            "2. Precipitation Flux\n(Multi-Year Stratified)",
            "MRMS (0.01 deg CONUS) &\nNCEP Stage IV (4 km Polar Stereo)",
            "Zero-inflated heavy tails; mass vs.\nNRMSE; +nadgrids=@null datum policy",
            "Wave 1 (AIES #12)\n1 km -> 4 km + ARS",
            BG_TEAL,
        ),
        (
            "3. Projected Winds &\nRadiative Energy Flux",
            "NOAA HRRR 3 km (.idx byte-range):\n10m U/V winds & DSWRF flux",
            "LCC grid-relative uvRelativeToGrid=1\nrotation; vorticity, div & KE ratio",
            "Wave 1 (AIES #12)\nSURFRAD & closure",
            BG_BLUE,
        ),
        (
            "4. Coastal Smooth\nIntensive SST",
            "JPL MUR SST v4.1 (0.01 deg)\nvia Harmony regional subsets",
            "4x/8x coarsening; coastal FRACAREA\nvs. DESTAREA; bicubic vs. bilinear",
            "Wave 1 (AIES #13)\nSelf-consistent mask",
            BG_TEAL,
        ),
        (
            "5. Public-Domain\nFederal Checks",
            "USDA ARS Micronets (sub-grid),\nNOAA USCRN, NOAA SURFRAD",
            "100% redistributable Zenodo-safe;\ndirect intra-cell variance checks",
            "Wave 1 (AIES #14)\nUpper-bound checks",
            BG_AMBER,
        ),
        (
            "6. Deferred Wave 2\n(GMD / Satellite)",
            "GOES ABI parallax, VIIRS, CCMP,\nCERES, HEALPix, ESMF Mesh, lifecycle",
            "Parallax folds, spherical meshes,\nkriging, drift/retrain MLOps (#18)",
            "Wave 2 (GMD)\nIssues #11, #18",
            BG_SLATE,
        ),
    ]

    row_y = 44.5
    row_h = 7.7
    gap = 1.2
    for col1, col2, col3, col4, bg in rows:
        vals = [col1, col2, col3, col4]
        for idx, ((_, cx, cw), text) in enumerate(zip(columns, vals, strict=True)):
            rect = FancyBboxPatch(
                (cx, row_y),
                cw,
                row_h,
                boxstyle="round,pad=0.2,rounding_size=0.7",
                linewidth=0.9,
                edgecolor=BORDER,
                facecolor=bg,
                zorder=2,
            )
            ax.add_patch(rect)
            weight = "bold" if idx == 0 else "normal"
            ax.text(
                cx + 1.0,
                row_y + row_h / 2,
                text,
                ha="left",
                va="center",
                color="#0F172A",
                fontsize=8.2,
                fontweight=weight,
                linespacing=1.35,
                family="DejaVu Sans",
                zorder=3,
            )
        row_y -= row_h + gap

    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18, dpi=300)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_executive_overview(OUT_DIR / "executive_overview.png")
    make_technical_architecture(OUT_DIR / "technical_architecture.png")
    make_dataset_regimes_matrix(OUT_DIR / "dataset_regimes_matrix.png")
    print(f"Generated 3 figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
