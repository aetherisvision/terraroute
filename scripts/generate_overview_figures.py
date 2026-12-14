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
BG_LIGHT = "#F8FAFC"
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
    body_size: float = 8.6,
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
            "Before moving weather, wind, energy, or satellite maps to a new grid, "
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
        "1. Diverse Earth Data Inputs",
        [
            "Grid & Sensor Geometries:",
            "• Lat-Lon, LCC (HRRR), Polar (Stage IV)",
            "• Geostationary (GOES-18/19) & VIIRS",
            "",
            "Six Physical Quantities:",
            "• Rainfall rates & soil/humidity bounds",
            "• 10m vector winds (Earth-relative)",
            "• Radiative & turbulent energy fluxes",
            "• High-res coastal SST & radiances",
        ],
        facecolor=BG_BLUE,
        edgecolor=BLUE,
        header_color=BLUE,
        body_size=8.7,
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
            "• Check out-of-distribution envelope",
            "  (Mahalanobis + Energy OOD detector)",
            "• Estimate added regridding error for",
            "  nearest, bilinear, conservative & vector",
            "• Compute calibrated conformal upper",
            "  error bound (selective risk <= alpha)",
            "• Weigh runtime speed vs. safety margin",
            "  to Execute Best Method or Abstain",
        ],
        facecolor=BG_TEAL,
        edgecolor=TEAL,
        header_color=TEAL,
        body_size=8.7,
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
            "• Execute fast method when bound is safe",
            "• Flag 'Validate First' on sharp fronts,",
            "  severe storms, or unseen regimes",
            "",
            "Global Independent Ground Truth:",
            "• Multi-state US Mesonets (OK, TX, NY, KY)",
            "• Global land stations (ISD, METAR, GHCN)",
            "• Global marine buoys & drifters (SST/wind)",
        ],
        facecolor=BG_AMBER,
        edgecolor=AMBER,
        header_color=AMBER,
        body_size=8.7,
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
            "Project Goal: Expand USD Capstone baseline (72,616 cases; H1 & H2 confirmed) "
            "-> Wave 1 AMS AIES Paper\n"
            "-> Wave 2 EGU GMD + Pinned Downstream Engine Integration"
        ),
        ha="center",
        va="center",
        fontsize=8.6,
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
        "TerraRoute Technical Architecture: Wave-1 Expansion Pipeline",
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
            "Schema 0.8 Data Contract, Projection/Vector/Satellite Operators, "
            "Calibrated Conformal Routing, & Global Validation"
        ),
        ha="center",
        va="center",
        fontsize=9.8,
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
            "• Lat-Lon regular grids",
            "• HRRR 3 km LCC + Vector",
            "  Rotation (uvRelativeToGrid)",
            "• Stage IV Polar Stereographic",
            "• GOES ABI fixed-grid & CTH",
            "  parallax + VIIRS swaths",
            "• Wall-time & RSS telemetry",
        ],
        facecolor=BG_BLUE,
        edgecolor=BLUE,
        header_color=BLUE,
        body_size=8.2,
    )

    _add_card(
        ax,
        26.5,
        29.5,
        21.5,
        24.5,
        "B. Schema 0.8 & Features",
        [
            "• 6 quantity classes (fluxes,",
            "  winds, bounded, smooth,",
            "  discrete, radiances)",
            "• Circular angle + vorticity /",
            "  divergence invariants",
            "• Stationary physical vs.",
            "  temporal drift features",
        ],
        facecolor=BG_SLATE,
        edgecolor=NAVY,
        header_color=NAVY,
        body_size=8.2,
    )

    _add_card(
        ax,
        51.0,
        29.5,
        22.5,
        24.5,
        "C. Models & Calibration",
        [
            "• Quantile GBDT (q10/q50/q90)",
            "  + physics conservation priors",
            "• Cross-fitted Mondrian CQR",
            "• Marginal CRC + conditional",
            "  selective risk P(viol | exec)",
            "• Mahalanobis + Energy OOD",
            "• model_metrics primary eval",
        ],
        facecolor=BG_TEAL,
        edgecolor=TEAL,
        header_color=TEAL,
        body_size=8.2,
    )

    _add_card(
        ax,
        76.5,
        29.5,
        21.5,
        24.5,
        "D. Output & Lifecycle",
        [
            "• Preflight plan recommendation",
            "  or 'Validate First' abstention",
            "• Versioned Drift Store",
            "  (PSI / KS / Wasserstein)",
            "• Champion vs. Challenger",
            "  shadow gate + rollback",
            "• Immutable forecast ledger",
        ],
        facecolor=BG_AMBER,
        edgecolor=AMBER,
        header_color=AMBER,
        body_size=8.2,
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
        "E. Preregistration & Anti-Leakage Protocol (Holdout Guard)",
        [
            "• Spatial-region blocking & temporal gap splits (2020-2025 sequences)",
            "• Locked Holm-Bonferroni H1-H6a tolerances before test evaluation",
            "• Frozen Capstone baseline (data/holdout/ & data/confirmatory/) untouched",
            "• Ablations: Uncalibrated Heuristic vs. Physics Rule vs. Calibrated Advisor",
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
        "F. Three-Tier Ground Truth & Independent In-Situ Verification",
        [
            "• Tier A: Exact analytic manufactured cells + energy/vorticity closure",
            "• Multi-State US Mesonets: OK, West TX, NY, KY (varied weather regimes)",
            "• Global Land Stations: NOAA ISD / METAR / ASOS & GHCN-Daily gauges",
            "• Global Ocean Truth: NDBC, TAO/PIRATA/RAMA & GDP drifters (split err.)",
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
        "Dataset Expansion & Global Independent Validation Matrix",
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
            "From Capstone Lat-Lon Precipitation to Multi-Projection Winds, Fluxes, "
            "Satellites, Multi-State Mesonets & Global Stations"
        ),
        ha="center",
        va="center",
        fontsize=9.6,
        color=SLATE,
        family="DejaVu Sans",
    )

    columns = [
        ("Physical Domain / Network", 2.0, 23.0),
        ("Datasets & Variables", 25.5, 26.5),
        ("Geometry & Special Challenges", 52.5, 25.5),
        ("Wave & Independent Truth", 78.5, 19.5),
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
            "1. Precipitation Grids\n(Capstone -> Multi-Year)",
            "MRMS (0.01 deg), IMERG V07 (0.1 deg),\nNCEP Stage IV (4 km Polar Stereo)",
            "Zero-inflated heavy tails; extensive flux\nrates; 2020-2025 seasonal regimes",
            "Wave 1 (AIES)\nGHCN + Mesonet gauges",
            BG_BLUE,
        ),
        (
            "2. Regional Vector Winds\n& Surface Energy Fluxes",
            "NOAA HRRR 3 km 10m U/V winds,\nDSWRF, SHTFL, LHTFL fluxes",
            "Lambert Conformal Conic (LCC);\nuvRelativeToGrid = 1 Earth rotation",
            "Wave 1 (AIES)\nMulti-state Mesonets",
            BG_TEAL,
        ),
        (
            "3. Global Ocean Winds\n& Radiative Fluxes",
            "RSS CCMP V3.1 0.25 deg winds;\nNASA CERES SYN1deg TOA/sfc flux",
            "Antimeridian periodicity; continuous\nenergy balance closure errors",
            "Wave 1 (AIES)\nGlobal buoys & drifters",
            BG_BLUE,
        ),
        (
            "4. Coastal SST &\nSatellite Imagery / Swaths",
            "JPL MUR SST v4.1 (0.01 deg);\nGOES-18/19 ABI & VIIRS swaths",
            "Land/coast masks, limb stretching,\nCTH parallax & bowtie footprint",
            "Wave 1 (AIES)\nNDBC / GDP + sensors",
            BG_TEAL,
        ),
        (
            "5. Multi-State US &\nGlobal In-Situ Truth",
            "OK, W. TX, NY, KY Mesonets; Global\nNOAA ISD/METAR; GHCN-Daily; Buoys",
            "Point-to-cell representativeness vs.\nregridding error; Köppen climate tags",
            "Wave 1 Core Guard\nEliminates overlap bias",
            BG_AMBER,
        ),
        (
            "6. Wave 2 Complex &\nGlobal Meshes (GMD)",
            "HEALPix climate sims, MPAS/UGRID,\nNLCD categorical, CORDEX, ASOS/PointList",
            "Icosphere/unstructured duals, mode\nremapping, kriging & spectral truth",
            "Wave 2 (GMD)\nZenodo v1.0 & ONNX",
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
