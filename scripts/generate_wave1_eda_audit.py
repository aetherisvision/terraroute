#!/usr/bin/env python3
"""Wave-1 EDA, Georeferenced Coastline Orientation Audit, and HTML Dashboard Generator.

Produces peer-review-grade visual and quantitative verification across all six
TerraRoute Wave-1 regimes (``hrrr``, ``stage4``, ``mrms``, ``mur-sst``,
``satellite-swath``, ``tier-a-v2``) before freezing Stage E4b or opening Stage E5:

1. ``docs/audit/eda_summary.json`` — descriptive statistics, orientation checks,
   live source URL provenance, and cryptographic SHA-256 checksums.
2. ``docs/audit/figures/*.png`` — seven 160-DPI georeferenced coastline and
   validation diagnostic figures using Public Domain (CC0) Natural Earth 1:50m
   vector overlays from ``data/reference/``.
3. ``docs/audit/wave1-transparency-dashboard.html`` — self-contained scientific
   progress chart and transparency dashboard (no external CDN dependencies,
   US Central timestamps only, zero local workstation paths).

Strict Anti-Leakage Guarantee:
    Loads ``split_assignments.csv`` (or deterministic family splits when absent)
    and strictly excludes all held-out ``test`` rows and pair groups. Any attempt
    to read or plot a ``test`` config raises :class:`TestSplitLeakageError`.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import logging
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import h5netcdf
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

from terraroute.logging_utils import configure_structured_logging  # noqa: E402
from terraroute.study.features.frame import assign_split  # noqa: E402

DEFAULT_GCS_BUCKET = "gs://av-terraroute-wave1-data"
CONFIRMATORY_GCS_BUCKET = "av-terraroute-wave1-confirmatory"
GITHUB_BLOB_BASE = "https://github.com/aetherisvision/terraroute/blob/main"
GCS_CONSOLE_BASE = "https://console.cloud.google.com/storage/browser"
CENTRAL_TZ = ZoneInfo("America/Chicago")

REGIMES: tuple[str, ...] = (
    "hrrr",
    "stage4",
    "mrms",
    "mur-sst",
    "satellite-swath",
    "tier-a-v2",
)

MUR_SST_DEV_WINDOWS: tuple[tuple[str, str], ...] = (
    ("wave1-dev-sst-norcal-upwelling", "Northern California Upwelling"),
    ("wave1-dev-sst-mid-atlantic-bight", "Mid-Atlantic Bight / Gulf Stream"),
    ("wave1-dev-sst-northern-gulf", "Northern Gulf of Mexico"),
)

COASTAL_SATELLITE_REGIONS: tuple[str, ...] = (
    "wave1-dev-sst-northern-gulf",
    "wave1-dev-sst-norcal-upwelling",
    "wave1-dev-sst-mid-atlantic-bight",
    "wave1-dev-mid-atlantic",
    "wave1-dev-great-lakes",
)

FIGURE_DPI = 160
MIN_CALIBRATION_FAMILIES = 30

VectorSegment = tuple[tuple[float, float, float, float], np.ndarray]
NaturalEarthLayers = Mapping[str, list[VectorSegment]]


class TestSplitLeakageError(RuntimeError):
    """Raised when any code path attempts to read or plot a held-out ``test`` config."""


def format_central_timestamp(dt_utc: datetime | None = None) -> str:
    """Format a UTC datetime into US Central time (CST/CDT) without Zulu/UTC text.

    Args:
        dt_utc: Timezone-aware UTC datetime; defaults to current UTC time.

    Returns:
        Formatted string such as ``"December 29, 2026 at 10:15 PM CST"``.
    """
    current = dt_utc if dt_utc is not None else datetime.now(tz=UTC)
    if current.tzinfo is None:
        current = current.replace(tzinfo=UTC)
    local_dt = current.astimezone(CENTRAL_TZ)
    tz_abbr = local_dt.tzname() or "CST"
    hour_12 = local_dt.strftime("%I").lstrip("0") or "12"
    return (
        f"{local_dt.strftime('%B')} {local_dt.day}, {local_dt.year} "
        f"at {hour_12}:{local_dt.strftime('%M %p')} {tz_abbr}"
    )


def sha256_file(path: Path) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_split_assignments_strict(
    csv_path: Path,
) -> tuple[dict[str, str], dict[str, int]]:
    """Load ``split_assignments.csv`` and count splits without touching any data payloads.

    Args:
        csv_path: Path to ``split_assignments.csv`` containing ``config_id`` and ``split``.

    Returns:
        Tuple of ``(config_id -> split mapping, split -> row count mapping)``.
    """
    frame = pd.read_csv(csv_path)
    if "config_id" not in frame.columns or "split" not in frame.columns:
        raise ValueError(f"split_assignments.csv missing required columns: {csv_path.name}")
    split_map: dict[str, str] = {}
    counts: dict[str, int] = {"train": 0, "validation": 0, "calibration": 0, "test": 0}
    for cid, split_val in zip(frame["config_id"], frame["split"], strict=True):
        s_cid = str(cid)
        s_split = str(split_val).strip().lower()
        split_map[s_cid] = s_split
        counts[s_split] = counts.get(s_split, 0) + 1
    return split_map, counts


def build_split_map_for_regime(
    estate_dir: Path,
    labels_df: pd.DataFrame,
    event_index: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, str], dict[str, int], str, dict[str, str]]:
    """Resolve ``config_id -> split`` and ``config_id -> family`` for one regime.

    Returns:
        ``(split_map, split_counts, split_source, family_map)``.
    """
    csv_path = estate_dir / "split_assignments.csv"
    family_map: dict[str, str] = {}
    for cid, meta in event_index.items():
        if "family" in meta:
            family_map[str(cid)] = str(meta["family"])

    if csv_path.exists():
        split_map, counts = load_split_assignments_strict(csv_path)
        frame = pd.read_csv(csv_path)
        fam_col = "family_key" if "family_key" in frame.columns else "family"
        if fam_col in frame.columns:
            for cid, fam in zip(frame["config_id"], frame[fam_col], strict=True):
                family_map[str(cid)] = str(fam)
        return split_map, counts, "split_assignments.csv", family_map

    split_map = {}
    counts = {"train": 0, "validation": 0, "calibration": 0, "test": 0}
    for cid, meta in event_index.items():
        fam = str(meta.get("family", cid))
        sp = assign_split(fam)
        split_map[str(cid)] = sp
        counts[sp] = counts.get(sp, 0) + 1

    if "config_id" in labels_df.columns and "family" in labels_df.columns:
        for cid, fam in (
            labels_df[["config_id", "family"]].drop_duplicates().itertuples(index=False)
        ):
            s_cid = str(cid)
            family_map.setdefault(s_cid, str(fam))
            if s_cid not in split_map:
                sp = assign_split(str(fam))
                split_map[s_cid] = sp
                counts[sp] = counts.get(sp, 0) + 1

    return split_map, counts, "deterministic_family_hash", family_map


def count_split_families(
    dev_labels: pd.DataFrame,
    event_index: Mapping[str, Mapping[str, Any]],
    family_lookup: Mapping[str, str] | None = None,
) -> dict[str, int]:
    """Count distinct families in ``train`` and ``validation`` splits.

    Schema 0.8 label parquet files omit the ``family`` column, so this resolves
    ``config_id -> family`` from ``family_lookup``, ``event_index``, or ``dev_labels``.
    """
    lookup: dict[str, str] = {}
    for cid, meta in event_index.items():
        if "family" in meta:
            lookup[str(cid)] = str(meta["family"])
    if family_lookup:
        lookup.update({str(k): str(v) for k, v in family_lookup.items()})

    if "family" in dev_labels.columns:
        fam_series = dev_labels["family"].astype(str)
    else:
        fam_series = dev_labels["config_id"].astype(str).map(lambda c: lookup.get(c, c))

    out: dict[str, int] = {}
    for sp in ("train", "validation"):
        mask = dev_labels["_eda_split"] == sp
        out[sp] = int(fam_series.loc[mask].nunique())
    return out


def assert_not_test_config(config_id: str, split_map: Mapping[str, str]) -> None:
    """Fail closed if ``config_id`` belongs to the held-out ``test`` split.

    Raises:
        TestSplitLeakageError: Whenever ``split_map.get(config_id) == "test"``.
    """
    if split_map.get(config_id, "").strip().lower() == "test":
        raise TestSplitLeakageError(
            f"Refused to read or plot held-out test split config_id={config_id!r}."
        )


def filter_dev_labels_no_test(
    labels_df: pd.DataFrame,
    split_map: Mapping[str, str],
) -> pd.DataFrame:
    """Return only ``train`` and ``validation`` label rows, strictly excluding ``test``.

    Args:
        labels_df: Raw label table with a ``config_id`` column.
        split_map: Mapping from ``config_id`` to split name.

    Returns:
        Copy of ``labels_df`` containing only ``train`` and ``validation`` rows with
        an explicit ``_eda_split`` column.
    """
    if "config_id" not in labels_df.columns:
        raise ValueError("labels DataFrame missing 'config_id' column")
    mapped = labels_df["config_id"].astype(str).map(lambda c: split_map.get(c, "unknown"))
    keep = mapped.isin({"train", "validation"})
    out = labels_df.loc[keep].copy()
    out["_eda_split"] = mapped.loc[keep].to_numpy()
    return out


def inspect_grid_orientation(lat: np.ndarray, lon: np.ndarray) -> dict[str, Any]:
    """Verify latitude monotonicity, longitude convention, and north-up alignment.

    Args:
        lat: 1-D or 2-D latitude array in degrees north.
        lon: 1-D or 2-D longitude array in degrees east.

    Returns:
        Dictionary with ``lat_monotonic``, ``lon_convention``, ``north_up_verified``,
        and finite ``lat_min``/``lat_max``/``lon_min``/``lon_max``.
    """
    lat_arr = np.asarray(lat, dtype=np.float64)
    lon_arr = np.asarray(lon, dtype=np.float64)
    lat_1d = lat_arr if lat_arr.ndim == 1 else np.nanmean(lat_arr, axis=1)
    finite_lat = lat_1d[np.isfinite(lat_1d)]

    if finite_lat.size < 2:
        lat_monotonic = "non-monotonic"
    else:
        diffs = np.diff(finite_lat)
        if np.all(diffs > 0):
            lat_monotonic = "ascending"
        elif np.all(diffs < 0):
            lat_monotonic = "descending"
        else:
            lat_monotonic = "non-monotonic"

    finite_lon = lon_arr[np.isfinite(lon_arr)]
    lon_max = float(np.max(finite_lon)) if finite_lon.size else float("nan")
    lon_min = float(np.min(finite_lon)) if finite_lon.size else float("nan")
    lon_convention = "[0, 360]" if (np.isfinite(lon_max) and lon_max > 180.0) else "[-180, 180]"

    return {
        "lat_monotonic": lat_monotonic,
        "lon_convention": lon_convention,
        "north_up_verified": bool(lat_monotonic == "ascending"),
        "lat_min": float(np.nanmin(lat_arr)),
        "lat_max": float(np.nanmax(lat_arr)),
        "lon_min": lon_min,
        "lon_max": lon_max,
    }


def summarize_array_stats(arr: np.ndarray) -> dict[str, float]:
    """Compute robust finite descriptive statistics and NaN/mask fractions for a 2-D field."""
    data = np.asarray(arr, dtype=np.float64)
    total = int(data.size)
    finite_mask = np.isfinite(data)
    n_finite = int(np.sum(finite_mask))
    finite_frac = float(n_finite / total) if total > 0 else 0.0
    nan_frac = float(1.0 - finite_frac)
    if n_finite == 0:
        return {
            "min": float("nan"),
            "p05": float("nan"),
            "median": float("nan"),
            "mean": float("nan"),
            "p95": float("nan"),
            "max": float("nan"),
            "finite_fraction": finite_frac,
            "nan_mask_fraction": nan_frac,
        }
    vals = data[finite_mask]
    q05, q50, q95 = np.percentile(vals, [5.0, 50.0, 95.0])
    return {
        "min": float(np.min(vals)),
        "p05": float(q05),
        "median": float(q50),
        "mean": float(np.mean(vals)),
        "p95": float(q95),
        "max": float(np.max(vals)),
        "finite_fraction": finite_frac,
        "nan_mask_fraction": nan_frac,
    }


def select_representative_dev_config(
    pairs_index: Mapping[str, Mapping[str, Any]],
    event_index: Mapping[str, Mapping[str, Any]],
    split_map: Mapping[str, str],
    *,
    region_filter: str | None = None,
    sensor_filter: str | None = None,
    prefer_variable: str | None = None,
    prefer_regions: Sequence[str] | None = None,
) -> str:
    """Select an active ``train``/``validation`` config_id, strictly refusing ``test`` configs.

    Prefers scenes with ``is_active == 1`` and positive ``std_coarse`` so visual maps
    display informative physical gradients rather than flat/all-dry nighttime fields.
    When ``prefer_regions`` is supplied, coastal/preferred development regions are
    prioritized so Natural Earth coastlines intersect the plotted domain.

    Raises:
        RuntimeError: When no eligible ``train``/``validation`` config matches filters.
    """
    preferred_set = set(prefer_regions or ())
    candidates: list[tuple[int, float, str]] = []
    for cid in sorted(pairs_index):
        sp = split_map.get(cid, "").strip().lower()
        if sp not in {"train", "validation"}:
            continue
        meta = event_index.get(cid, {})
        region_val = str(meta.get("region", ""))
        if region_filter and region_val != region_filter:
            if region_filter not in cid:
                continue
        if sensor_filter:
            sf = str(meta.get("sensor_family", "")).lower()
            if sf != sensor_filter.lower() and sensor_filter.lower() not in cid.lower():
                continue
        coastal_bonus = (
            1
            if (
                preferred_set
                and (
                    region_val in preferred_set
                    or any(r.replace("wave1-dev-", "") in cid for r in preferred_set)
                )
            )
            else 0
        )
        var_bonus = 1 if (not prefer_variable or prefer_variable.lower() in cid.lower()) else 0
        default_active = 1 if float(meta.get("std_coarse", 0.0) or 0.0) > 0 else 0
        is_active = int(meta.get("is_active", default_active))
        std_val = float(meta.get("std_coarse", 0.0) or 0.0)
        score_tier = coastal_bonus * 4 + is_active * 2 + var_bonus
        candidates.append((score_tier, std_val, cid))

    if not candidates:
        raise RuntimeError(
            f"No eligible train/validation pair found "
            f"(region={region_filter!r}, sensor={sensor_filter!r})"
        )
    candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
    chosen = candidates[0][2]
    assert_not_test_config(chosen, split_map)
    return chosen


def _extract_timestamp_token(config_id: str) -> str:
    """Extract an ``YYYYMMDDTHH`` timestamp token from a Wave-1 satellite config ID."""
    import re

    m = re.search(r"(\d{8}T\d{2})", config_id)
    return m.group(1) if m else ""


def _infer_satellite_region(
    config_id: str,
    meta: Mapping[str, Any],
    prefer_regions: Sequence[str],
) -> str:
    """Return canonical region slug for a satellite pair config."""
    region_val = str(meta.get("region", "")).strip()
    if region_val:
        return region_val
    for reg in prefer_regions:
        short = reg.removeprefix("wave1-dev-")
        if short in config_id:
            return reg
    return ""


def select_colocated_satellite_pair(
    pairs_index: Mapping[str, Mapping[str, str]],
    event_index: Mapping[str, Mapping[str, Any]],
    split_map: Mapping[str, str],
    *,
    prefer_regions: Sequence[str] = COASTAL_SATELLITE_REGIONS,
) -> tuple[str, str]:
    """Select a spatially (and, when available, temporally) matched GOES + VIIRS dev pair.

    Guarantees both configs belong strictly to ``train`` or ``validation`` splits
    (never ``test``) and share the same coastal development window so coastlines
    and thermal structures align side-by-side across both panels.
    """
    goes_by_region: dict[str, list[tuple[str, str, float]]] = {}
    viirs_by_region: dict[str, list[tuple[str, str, float]]] = {}
    for cid in sorted(pairs_index):
        sp = split_map.get(cid, "").strip().lower()
        if sp not in {"train", "validation"}:
            continue
        meta = event_index.get(cid, {})
        sf = str(meta.get("sensor_family", "")).strip().lower()
        is_goes = sf == "geos" or "goes" in cid.lower()
        is_viirs = sf == "swath" or "viirs" in cid.lower()
        if not (is_goes or is_viirs):
            continue
        reg = _infer_satellite_region(cid, meta, prefer_regions)
        ts = _extract_timestamp_token(cid)
        std_val = float(meta.get("std_coarse", 0.0) or 0.0)
        bucket = goes_by_region if is_goes else viirs_by_region
        bucket.setdefault(reg, []).append((cid, ts, std_val))

    region_order = list(prefer_regions) + [
        r for r in sorted(viirs_by_region) if r not in prefer_regions
    ]
    best_pair: tuple[tuple[int, int, int, float, str, str], str, str] | None = None
    for rank_idx, reg in enumerate(region_order):
        g_list = goes_by_region.get(reg)
        v_list = viirs_by_region.get(reg)
        if not g_list or not v_list:
            continue
        region_priority = len(region_order) - rank_idx
        for g_cid, g_ts, g_std in g_list:
            for v_cid, v_ts, v_std in v_list:
                exact_hour = 1 if (g_ts and v_ts and g_ts == v_ts) else 0
                same_day = 1 if (g_ts and v_ts and g_ts[:8] == v_ts[:8]) else 0
                coarsen_bonus = (
                    1 if ("coarsening" in g_cid and "coarsening" in v_cid) else 0
                )
                key = (
                    region_priority,
                    exact_hour * 2 + same_day,
                    coarsen_bonus,
                    g_std + v_std,
                    g_cid,
                    v_cid,
                )
                if best_pair is None or key > best_pair[0]:
                    best_pair = (key, g_cid, v_cid)

    if best_pair is not None:
        _, g_cid, v_cid = best_pair
        assert_not_test_config(g_cid, split_map)
        assert_not_test_config(v_cid, split_map)
        return g_cid, v_cid

    g_cid = select_representative_dev_config(
        pairs_index, event_index, split_map, sensor_filter="geos", prefer_regions=prefer_regions
    )
    v_cid = select_representative_dev_config(
        pairs_index, event_index, split_map, sensor_filter="swath", prefer_regions=prefer_regions
    )
    return g_cid, v_cid


def _extract_linestrings(geojson_path: Path) -> list[VectorSegment]:
    """Parse a GeoJSON FeatureCollection into ``(bbox, coords_Nx2)`` line segments."""
    payload = json.loads(geojson_path.read_text(encoding="utf-8"))
    segments: list[VectorSegment] = []
    for feat in payload.get("features", []):
        geom = feat.get("geometry") or {}
        gtype = geom.get("type")
        coords = geom.get("coordinates")
        if not coords:
            continue
        lines: list[Any]
        if gtype == "LineString":
            lines = [coords]
        elif gtype == "MultiLineString":
            lines = coords
        else:
            continue
        for line in lines:
            arr = np.asarray(line, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
                continue
            xy = arr[:, :2]
            bbox = (
                float(np.min(xy[:, 0])),
                float(np.max(xy[:, 0])),
                float(np.min(xy[:, 1])),
                float(np.max(xy[:, 1])),
            )
            segments.append((bbox, xy))
    return segments


def load_natural_earth_layers(reference_dir: Path) -> dict[str, list[VectorSegment]]:
    """Load CC0 Natural Earth 1:50m coastlines, international borders, and state lines."""
    return {
        "coastline": _extract_linestrings(reference_dir / "ne_50m_coastline.geojson"),
        "borders": _extract_linestrings(
            reference_dir / "ne_50m_admin_0_boundary_lines_land.geojson"
        ),
        "states": _extract_linestrings(
            reference_dir / "ne_50m_admin_1_states_provinces_lines.geojson"
        ),
    }


def draw_natural_earth_overlays(
    ax: plt.Axes,
    layers: NaturalEarthLayers,
    *,
    draw_states: bool = True,
    coast_color: str = "#111827",
    border_color: str = "#334155",
    state_color: str = "#475569",
) -> int:
    """Draw Natural Earth 1:50m vector overlays clipped to the active axes extent.

    Returns:
        Total number of vector polylines intersecting the axes bounding box.
    """
    xmin, xmax = sorted(ax.get_xlim())
    ymin, ymax = sorted(ax.get_ylim())
    pad_x = max(0.25, (xmax - xmin) * 0.08)
    pad_y = max(0.25, (ymax - ymin) * 0.08)
    vx0, vx1 = xmin - pad_x, xmax + pad_x
    vy0, vy1 = ymin - pad_y, ymax + pad_y

    def _visible(items: Sequence[VectorSegment]) -> list[np.ndarray]:
        return [
            xy
            for (bx0, bx1, by0, by1), xy in items
            if not (bx1 < vx0 or bx0 > vx1 or by1 < vy0 or by0 > vy1)
        ]

    drawn = 0
    if draw_states and "states" in layers:
        segs = _visible(layers["states"])
        if segs:
            ax.add_collection(
                LineCollection(segs, colors=state_color, linewidths=0.7, linestyles="--", zorder=6)
            )
            drawn += len(segs)
    if "borders" in layers:
        segs = _visible(layers["borders"])
        if segs:
            ax.add_collection(LineCollection(segs, colors=border_color, linewidths=1.0, zorder=7))
            drawn += len(segs)
    if "coastline" in layers:
        segs = _visible(layers["coastline"])
        if segs:
            ax.add_collection(
                LineCollection(segs, colors="#ffffff", linewidths=2.4, alpha=0.85, zorder=7.8)
            )
            ax.add_collection(LineCollection(segs, colors=coast_color, linewidths=1.35, zorder=8))
            drawn += len(segs)
    return drawn


def _add_north_arrow(ax: plt.Axes) -> None:
    """Place a clean ``N↑`` orientation badge in the upper-right corner of a map axes."""
    bbox_style = {
        "boxstyle": "round,pad=0.25",
        "facecolor": "white",
        "edgecolor": "#334155",
        "alpha": 0.88,
    }
    ax.text(
        0.97,
        0.95,
        "N ↑",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        fontweight="bold",
        color="#0f172a",
        bbox=bbox_style,
        zorder=10,
    )


def _format_geo_axes(ax: plt.Axes, *, title: str) -> None:
    """Apply consistent geographic graticules, labels, and aspect styling."""
    ax.set_title(title, fontsize=10, fontweight="bold", pad=6)
    ax.set_xlabel("Longitude (°E)", fontsize=8.5)
    ax.set_ylabel("Latitude (°N)", fontsize=8.5)
    ax.grid(True, linestyle=":", linewidth=0.55, color="#64748b", alpha=0.55, zorder=5)
    ax.tick_params(labelsize=8)
    _add_north_arrow(ax)


def _read_pair_group(
    shard_path: Path,
    group_name: str,
    split_map: Mapping[str, str],
) -> dict[str, Any]:
    """Read a single ``train``/``validation`` HDF5 pair group with strict anti-leakage check."""
    assert_not_test_config(group_name, split_map)
    with h5netcdf.File(shard_path, "r") as h5f:
        grp = h5f.groups[group_name]
        attrs = {k: str(v) for k, v in grp.attrs.items()}
        return {
            "config_id": group_name,
            "coarse": np.asarray(grp.variables["coarse"][:], dtype=np.float64),
            "fine_truth": np.asarray(grp.variables["fine_truth"][:], dtype=np.float64),
            "lat_src": np.asarray(grp.variables["lat_src"][:], dtype=np.float64),
            "lon_src": np.asarray(grp.variables["lon_src"][:], dtype=np.float64),
            "lat": np.asarray(grp.variables["lat"][:], dtype=np.float64),
            "lon": np.asarray(grp.variables["lon"][:], dtype=np.float64),
            "attrs": attrs,
        }


def _short_url(url: str, max_len: int = 96) -> str:
    """Truncate long granule URLs cleanly for figure subtitles."""
    if len(url) <= max_len:
        return url
    return url[: max_len - 3] + "..."


def plot_mur_sst_coastal_verification(
    window_samples: Sequence[tuple[str, dict[str, Any]]],
    layers: NaturalEarthLayers,
    out_path: Path,
) -> None:
    """Render 3-panel georeferenced MUR SST coastal land-mask alignment verification."""
    fig, axes = plt.subplots(1, len(window_samples), figsize=(15.5, 5.2), dpi=FIGURE_DPI)
    if len(window_samples) == 1:
        axes = [axes]

    cmap = plt.get_cmap("turbo").with_extremes(bad="#d8d4cc")

    for ax, (label, sample) in zip(axes, window_samples, strict=True):
        field = sample["fine_truth"]
        lat = sample["lat"]
        lon = sample["lon"]
        finite = field[np.isfinite(field)]
        vmin, vmax = (
            (float(np.percentile(finite, 2)), float(np.percentile(finite, 98)))
            if finite.size
            else (280.0, 305.0)
        )
        mesh = ax.pcolormesh(lon, lat, field, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xlim(float(np.nanmin(lon)), float(np.nanmax(lon)))
        ax.set_ylim(float(np.nanmin(lat)), float(np.nanmax(lat)))
        draw_natural_earth_overlays(ax, layers, draw_states=True)
        cid_parts = sample["config_id"].split("-")
        suffix = (
            f"{cid_parts[-2]} · {cid_parts[-1]}"
            if len(cid_parts) >= 2
            else sample["config_id"]
        )
        _format_geo_axes(ax, title=f"{label}\n({suffix})")
        cbar = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("SST (K)  [°C = K − 273.15]", fontsize=8)
        cbar.ax.tick_params(labelsize=7.5)
        nan_pct = 100.0 * float(np.mean(~np.isfinite(field)))
        ax.text(
            0.03,
            0.04,
            f"Land/NaN mask: {nan_pct:.1f}%",
            transform=ax.transAxes,
            fontsize=7.5,
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.85},
            zorder=10,
        )

    src_url = window_samples[0][1]["attrs"].get("identity", "NASA PODAAC JPL MUR SST v4.1")
    fig.suptitle(
        "JPL MUR SST v4.1 — 3-Window Georeferenced Coastal Land-Mask Verification (Train/Val Only)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    footer = (
        "Natural Earth 1:50m (CC0) coastlines & state borders | "
        f"Sample granule: {_short_url(src_url, 100)}"
    )
    fig.text(0.5, 0.01, footer, ha="center", fontsize=8, color="#334155")
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_side_by_side_geo_regime(
    regime_title: str,
    sample: dict[str, Any],
    layers: NaturalEarthLayers,
    out_path: Path,
    *,
    cmap_name: str = "viridis",
) -> None:
    """Render side-by-side ``coarse`` vs ``fine_truth`` georeferenced verification map."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.1), dpi=FIGURE_DPI)
    cmap = plt.get_cmap(cmap_name).with_extremes(bad="#d8d4cc")

    combined = np.concatenate(
        [
            sample["coarse"][np.isfinite(sample["coarse"])],
            sample["fine_truth"][np.isfinite(sample["fine_truth"])],
        ]
    )
    if combined.size:
        vmin = float(np.percentile(combined, 1))
        vmax = float(np.percentile(combined, 99))
        if vmin == vmax:
            vmax = vmin + 1.0
    else:
        vmin, vmax = 0.0, 1.0

    units = sample["attrs"].get("units", "")
    var_name = sample["attrs"].get("variable", "field")
    panels = [
        ("Source (coarse)", sample["lon_src"], sample["lat_src"], sample["coarse"]),
        ("Target Reference (fine_truth)", sample["lon"], sample["lat"], sample["fine_truth"]),
    ]

    for ax, (ptitle, lon, lat, field) in zip(axes, panels, strict=True):
        mesh = ax.pcolormesh(lon, lat, field, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xlim(float(np.nanmin(lon)), float(np.nanmax(lon)))
        ax.set_ylim(float(np.nanmin(lat)), float(np.nanmax(lat)))
        draw_natural_earth_overlays(ax, layers, draw_states=True)
        _format_geo_axes(ax, title=f"{ptitle}  [{field.shape[0]}×{field.shape[1]}]")
        cbar = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(f"{var_name} ({units})" if units else var_name, fontsize=8.5)
        cbar.ax.tick_params(labelsize=8)

    src_url = sample["attrs"].get("identity", "")
    src_crs = sample["attrs"].get("src_crs", "EPSG:4326")[:42]
    dst_crs = sample["attrs"].get("dst_crs", "EPSG:4326")
    fig.suptitle(
        f"{regime_title} — Georeferenced Orientation Verification",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.935,
        f"Config: {sample['config_id']}",
        ha="center",
        fontsize=8.8,
        color="#334155",
    )
    footer = f"CRS: {src_crs} → {dst_crs} | Source: {_short_url(src_url, 88)}"
    fig.text(0.5, 0.012, footer, ha="center", fontsize=8, color="#334155")
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.905))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)


def _parse_finite_float(attrs: Mapping[str, Any], keys: Sequence[str]) -> float | None:
    """Return the first finite float found among ``keys`` in ``attrs``."""
    for key in keys:
        raw = attrs.get(key)
        if raw is None or str(raw).strip() == "":
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            continue
        if np.isfinite(val):
            return val
    return None


def format_satellite_metadata_badge(attrs: Mapping[str, Any]) -> str:
    """Format a clean numeric VZA and stretch badge for GOES ABI or VIIRS panels.

    Args:
        attrs: Pair attribute mapping containing viewing geometry metrics.

    Returns:
        Compact single-line annotation such as ``"VZA: 32.5° | Off-nadir stretch: 2.18x"``.
    """
    sensor = str(attrs.get("sensor_family", "")).strip().lower()
    vza_val = _parse_finite_float(attrs, ("vza_mean_deg", "vza_max_deg"))
    stretch_val = _parse_finite_float(
        attrs, ("limb_area_stretch_max", "bowtie_stretch_max", "max_widening_ratio")
    )
    vza_label = "VZA mean" if "vza_mean_deg" in attrs else "VZA max"
    stretch_label = "Off-nadir stretch" if sensor == "swath" else "Limb stretch"
    vza_txt = f"{vza_val:.1f}°" if vza_val is not None else "n/a"
    stretch_txt = f"{stretch_val:.2f}x" if stretch_val is not None else "n/a"
    return f"{vza_label}: {vza_txt} | {stretch_label}: {stretch_txt}"


def plot_satellite_swath_verification(
    goes_sample: dict[str, Any],
    viirs_sample: dict[str, Any],
    layers: NaturalEarthLayers,
    out_path: Path,
) -> None:
    """Render side-by-side co-located real NOAA GOES-16/18 ABI and NOAA-20 VIIRS maps."""
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.4), dpi=FIGURE_DPI)
    cmap = plt.get_cmap("inferno").with_extremes(bad="#e2e8f0")

    panels = [
        ("GOES-16/18 ABI Band 13 Clean IR (2 km)", goes_sample),
        ("NOAA-20 VIIRS Band I5 Thermal IR (375 m)", viirs_sample),
    ]
    combined_finite = np.concatenate(
        [
            s["fine_truth"][np.isfinite(s["fine_truth"])]
            for _, s in panels
            if np.isfinite(s["fine_truth"]).any()
        ]
    )
    vmin, vmax = (
        (float(np.percentile(combined_finite, 2)), float(np.percentile(combined_finite, 98)))
        if combined_finite.size
        else (220.0, 300.0)
    )
    shared_lon_min = min(float(np.nanmin(s["lon"])) for _, s in panels)
    shared_lon_max = max(float(np.nanmax(s["lon"])) for _, s in panels)
    shared_lat_min = min(float(np.nanmin(s["lat"])) for _, s in panels)
    shared_lat_max = max(float(np.nanmax(s["lat"])) for _, s in panels)

    for ax, (ptitle, sample) in zip(axes, panels, strict=True):
        field = sample["fine_truth"]
        lon = sample["lon"]
        lat = sample["lat"]
        mesh = ax.pcolormesh(lon, lat, field, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xlim(shared_lon_min, shared_lon_max)
        ax.set_ylim(shared_lat_min, shared_lat_max)
        draw_natural_earth_overlays(ax, layers, draw_states=True)
        attrs = sample["attrs"]
        sat_name = attrs.get("satellite", attrs.get("sensor_family", "sensor")).upper()
        grid_dim = f"{field.shape[0]}×{field.shape[1]}"
        _format_geo_axes(
            ax,
            title=f"{ptitle}\n{sat_name} · {sample['config_id']} [{grid_dim}]",
        )
        ax.text(
            0.03,
            0.04,
            format_satellite_metadata_badge(attrs),
            transform=ax.transAxes,
            fontsize=7.6,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "alpha": 0.88},
            zorder=10,
        )
        cbar = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(
            f"{attrs.get('variable', 'BT')} ({attrs.get('units', 'K')})",
            fontsize=8.5,
        )
        cbar.ax.tick_params(labelsize=8)

    fig.suptitle(
        "Satellite & Swath Regime — Co-Located Real NOAA GOES ABI & VIIRS Verification (Train/Val)",
        fontsize=11.5,
        fontweight="bold",
        y=0.985,
    )
    goes_url = _short_url(goes_sample["attrs"].get("identity", "noaa-goes16/18"), 52)
    viirs_url = _short_url(viirs_sample["attrs"].get("identity", "noaa-nesdis-n20-pds"), 52)
    footer = f"Natural Earth 1:50m (CC0) | GOES: {goes_url} | VIIRS: {viirs_url}"
    fig.text(0.5, 0.012, footer, ha="center", fontsize=7.6, color="#334155")
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.93))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_tier_a_v2_verification(
    sample: dict[str, Any],
    out_path: Path,
) -> None:
    """Render 3-panel Tier A v2 analytic verification: coarse, fine_truth, and distribution."""
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.7), dpi=FIGURE_DPI)
    cmap = plt.get_cmap("cividis").with_extremes(bad="#d8d4cc")

    coarse = sample["coarse"]
    fine = sample["fine_truth"]
    vals = np.concatenate([coarse[np.isfinite(coarse)], fine[np.isfinite(fine)]])
    vmin, vmax = (
        (float(np.percentile(vals, 1)), float(np.percentile(vals, 99)))
        if vals.size
        else (0.0, 1.0)
    )
    if vmin == vmax:
        vmax = vmin + 1.0

    units = sample["attrs"].get("units", "")
    var_name = sample["attrs"].get("variable", "spectral_field")
    c_shape = f"{coarse.shape[0]}×{coarse.shape[1]}"
    f_shape = f"{fine.shape[0]}×{fine.shape[1]}"

    panel_specs = (
        (
            axes[0],
            f"Analytic Source (coarse) [{c_shape}]",
            sample["lon_src"],
            sample["lat_src"],
            coarse,
        ),
        (axes[1], f"Exact Analytic Reference [{f_shape}]", sample["lon"], sample["lat"], fine),
    )
    for ax, title, lon, lat, arr in panel_specs:
        mesh = ax.pcolormesh(lon, lat, arr, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        _format_geo_axes(ax, title=title)
        cbar = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(f"{var_name} ({units})" if units else var_name, fontsize=8)
        cbar.ax.tick_params(labelsize=7.5)

    ax_hist = axes[2]
    ax_hist.hist(
        coarse[np.isfinite(coarse)],
        bins=24,
        alpha=0.65,
        label="coarse",
        color="#2563eb",
        density=True,
    )
    ax_hist.hist(
        fine[np.isfinite(fine)],
        bins=24,
        alpha=0.65,
        label="fine_truth",
        color="#d97706",
        density=True,
    )
    ax_hist.set_title("Value Distribution Diagnostic", fontsize=10, fontweight="bold", pad=6)
    ax_hist.set_xlabel(f"{var_name} ({units})" if units else var_name, fontsize=8.5)
    ax_hist.set_ylabel("Density", fontsize=8.5)
    ax_hist.grid(True, linestyle=":", alpha=0.55)
    ax_hist.legend(fontsize=8.5)

    fig.suptitle(
        "Tier A v2 Analytic Benchmark — Field & Distribution Verification",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.935,
        f"Config: {sample['config_id']}",
        ha="center",
        fontsize=8.8,
        color="#334155",
    )
    sem = sample["attrs"].get("semantics", "n/a")
    prov = sample["attrs"].get("reference_provenance", "analytic-cell-average")
    ident = _short_url(sample["attrs"].get("identity", ""), 72)
    footer = f"Semantics: {sem} | Provenance: {prov} | Identity: {ident}"
    fig.text(0.5, 0.012, footer, ha="center", fontsize=8, color="#334155")
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.905))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_validation_diagnostics(
    regimes_summary: Mapping[str, Mapping[str, Any]],
    out_path: Path,
) -> None:
    """Render 4-panel Stage E2-E4a validation diagnostics across all six Wave-1 regimes."""
    names = [r for r in REGIMES if r in regimes_summary]
    x = np.arange(len(names))
    w = 0.36

    train_fams = [regimes_summary[r]["train_families"] for r in names]
    val_fams = [regimes_summary[r]["validation_families"] for r in names]
    vm_list = [regimes_summary[r]["validation_metrics"] for r in names]
    gbdt_nrmse = [m["gbdt_mean_nrmse"] for m in vm_list]
    phys_nrmse = [m["physics_mean_nrmse"] for m in vm_list]
    gbdt_regret = [m["gbdt_mean_regret"] for m in vm_list]
    phys_regret = [m["physics_mean_regret"] for m in vm_list]
    gbdt_zr = [100.0 * m["gbdt_zero_regret_rate"] for m in vm_list]
    phys_zr = [100.0 * m["physics_zero_regret_rate"] for m in vm_list]
    feas = [100.0 * m["gbdt_feasible_rate"] for m in vm_list]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), dpi=FIGURE_DPI)

    ax1 = axes[0, 0]
    ax1.bar(x - w / 2, train_fams, width=w, label="Train Families", color="#1d4ed8")
    ax1.bar(x + w / 2, val_fams, width=w, label="Validation Families", color="#0ea5e9")
    ax1.axhline(
        MIN_CALIBRATION_FAMILIES,
        color="#dc2626",
        linestyle="--",
        linewidth=1.4,
        label="K_g = 30 Floor",
    )
    ax1.set_yscale("log")
    ax1.set_xticks(x, names, rotation=18, ha="right", fontsize=8.5)
    ax1.set_ylabel("Distinct Families (log scale)", fontsize=9)
    ax1.set_title(
        "1. Train vs. Validation Families (K_g ≥ 30 Gate)", fontsize=10.5, fontweight="bold"
    )
    ax1.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax1.legend(fontsize=8)

    ax2 = axes[0, 1]
    ax2.bar(x - w / 2, gbdt_nrmse, width=w, label="Constrained GBDT", color="#059669")
    ax2.bar(x + w / 2, phys_nrmse, width=w, label="Physics Rule", color="#64748b")
    ax2.set_xticks(x, names, rotation=18, ha="right", fontsize=8.5)
    ax2.set_ylabel("Mean NRMSE (lower is better)", fontsize=9)
    ax2.set_title(
        "2. Validation Mean NRMSE (GBDT vs. Physics Rule)", fontsize=10.5, fontweight="bold"
    )
    ax2.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax2.legend(fontsize=8)

    ax3 = axes[1, 0]
    eps = 1e-6
    g_reg = [max(v, eps) for v in gbdt_regret]
    p_reg = [max(v, eps) for v in phys_regret]
    ax3.bar(x - w / 2, g_reg, width=w, label="Constrained GBDT", color="#7c3aed")
    ax3.bar(x + w / 2, p_reg, width=w, label="Physics Rule", color="#f59e0b")
    ax3.set_yscale("log")
    ax3.set_xticks(x, names, rotation=18, ha="right", fontsize=8.5)
    ax3.set_ylabel("Mean Regret (log scale; floor 1e-6 = 0)", fontsize=9)
    ax3.set_title(
        "3. Validation Mean Regret (GBDT vs. Physics Rule)", fontsize=10.5, fontweight="bold"
    )
    ax3.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax3.legend(fontsize=8)

    ax4 = axes[1, 1]
    w3 = 0.25
    ax4.bar(x - w3, gbdt_zr, width=w3, label="GBDT Zero-Regret %", color="#0284c7")
    ax4.bar(x, phys_zr, width=w3, label="Physics Zero-Regret %", color="#94a3b8")
    ax4.bar(x + w3, feas, width=w3, label="Physical Feasibility %", color="#16a34a")
    ax4.set_ylim(0, 112)
    ax4.set_xticks(x, names, rotation=18, ha="right", fontsize=8.5)
    ax4.set_ylabel("Percentage (%)", fontsize=9)
    ax4.set_title(
        "4. Zero-Regret Rate & 100% Physical Feasibility", fontsize=10.5, fontweight="bold"
    )
    ax4.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax4.legend(fontsize=8, loc="lower right")

    fig.suptitle(
        "TerraRoute Wave-1 — Stage E2–E4a Validation Diagnostics (Train/Validation Splits Only)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.01, 1.0, 0.955))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)


def _download_gcs_object(gcs_uri: str, dest: Path) -> bool:
    """Download a single GCS object via ``gcloud storage cp``; return False if missing."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["gcloud", "storage", "cp", gcs_uri, str(dest)],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and dest.exists()


def _list_gcs_uris(gcs_prefix: str) -> list[str]:
    """List GCS object URIs under ``gcs_prefix`` via ``gcloud storage ls``."""
    proc = subprocess.run(
        ["gcloud", "storage", "ls", gcs_prefix],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return []
    return [
        line.strip()
        for line in proc.stdout.splitlines()
        if line.strip() and not line.strip().endswith("/")
    ]


def _fetch_regime_workspace(
    regime: str,
    work_root: Path,
    *,
    gcs_bucket: str,
    local_mirror: Path | None,
) -> tuple[Path, Path]:
    """Stage metadata, labels, and model artifacts for ``regime`` into ``work_root``."""
    if local_mirror is not None:
        return (
            local_mirror / "estates" / "wave1" / regime,
            local_mirror / "models" / "wave1" / regime,
        )

    edir = work_root / "estates" / "wave1" / regime
    mdir = work_root / "models" / "wave1" / regime
    estate_prefix = f"{gcs_bucket.rstrip('/')}/estates/wave1/{regime}"
    model_prefix = f"{gcs_bucket.rstrip('/')}/models/wave1/{regime}"

    for fname in ("manifest.json", "event_index.json", "split_assignments.csv"):
        _download_gcs_object(f"{estate_prefix}/{fname}", edir / fname)
    _download_gcs_object(f"{estate_prefix}/pairs/index.json", edir / "pairs" / "index.json")

    for label_uri in _list_gcs_uris(f"{estate_prefix}/labels/"):
        if label_uri.endswith(".parquet"):
            _download_gcs_object(label_uri, edir / "labels" / Path(label_uri).name)

    for mfile in ("e2_validation_report.json", "gbdt_quantile_ensemble.pkl", "h4_envelope.json"):
        _download_gcs_object(f"{model_prefix}/{mfile}", mdir / mfile)

    return edir, mdir


def _ensure_pair_shard(
    regime: str,
    shard_name: str,
    estate_dir: Path,
    *,
    gcs_bucket: str,
    local_mirror: Path | None,
) -> Path:
    """Return local path to ``shard_name``, fetching from GCS only if needed."""
    shard_path = estate_dir / "pairs" / shard_name
    if shard_path.exists():
        return shard_path
    if local_mirror is not None:
        raise FileNotFoundError(f"Missing pair shard in local mirror: {shard_path}")
    uri = f"{gcs_bucket.rstrip('/')}/estates/wave1/{regime}/pairs/{shard_name}"
    if not _download_gcs_object(uri, shard_path):
        raise RuntimeError(f"Failed to download pair shard {uri}")
    return shard_path


def _extract_validation_metrics(report: Mapping[str, Any]) -> dict[str, float]:
    """Normalize Stage E2-E4a GBDT vs. Physics Rule metrics from ``e2_validation_report.json``."""
    gbdt = report.get("gbdt", {})
    c_eval = gbdt.get("constrained_h1_eval", {})
    p_eval = gbdt.get("physics_rule_h1_eval", {})
    return {
        "gbdt_mean_nrmse": float(c_eval.get("mean_nrmse", 0.0)),
        "physics_mean_nrmse": float(p_eval.get("mean_nrmse", 0.0)),
        "gbdt_mean_regret": float(c_eval.get("mean_regret", 0.0)),
        "physics_mean_regret": float(p_eval.get("mean_regret", 0.0)),
        "gbdt_zero_regret_rate": float(c_eval.get("zero_regret_rate", 0.0)),
        "physics_zero_regret_rate": float(p_eval.get("zero_regret_rate", 0.0)),
        "gbdt_feasible_rate": float(c_eval.get("feasible_choice_rate", 1.0)),
        "n_val_configs": int(round(float(c_eval.get("n_configs", 0)))),
    }


def _progress_timeline_svg() -> str:
    """Return a clean inline SVG Stage E0 -> #19 AMS AIES progress timeline."""
    stages = [
        ("E0", "Holdout Freeze", "COMPLETE", "#16a34a", "#dcfce7"),
        ("E1", "Vertex Estates", "COMPLETE", "#16a34a", "#dcfce7"),
        ("AUDIT", "EDA & Coastlines", "ACTIVE GATE", "#d97706", "#fef3c7"),
        ("E2-E4a", "GBDT + H4 Env", "COMPLETE", "#16a34a", "#dcfce7"),
        ("E4b", "Prereg Lock", "HELD (REVIEW)", "#2563eb", "#dbeafe"),
        ("E5", "Confirmatory", "PENDING", "#64748b", "#f1f5f9"),
        ("#19", "AMS AIES Paper", "PENDING", "#64748b", "#f1f5f9"),
    ]
    parts = [
        '<svg viewBox="0 0 1120 132" width="100%" role="img" aria-label="Wave-1 Progress">',
        '<line x1="75" y1="54" x2="1045" y2="54" stroke="#cbd5e1" stroke-width="4"/>',
    ]
    xs = np.linspace(75, 1045, len(stages))
    for cx, (code, title, status, stroke, fill) in zip(xs, stages, strict=True):
        parts.append(
            f'<rect x="{cx - 68:.1f}" y="14" width="136" height="82" rx="10" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="2.2"/>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="37" text-anchor="middle" font-size="12" '
            f'font-weight="700" fill="#0f172a">{html.escape(code)}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="58" text-anchor="middle" font-size="11" '
            f'fill="#1e293b">{html.escape(title)}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="80" text-anchor="middle" font-size="9.5" '
            f'font-weight="700" fill="{stroke}">{html.escape(status)}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _architecture_svg() -> str:
    """Return an inline SVG matching ``docs/ARCHITECTURE.md`` with clickable GitHub links."""
    nodes = [
        (
            20, 24, 185, 76, "Tier A & B Estates",
            "tier_a · hrrr · stage4 · mrms · mur", "src/terraroute/study/estates",
        ),
        (
            240, 24, 185, 76, "Operators & Support",
            "projected · vector · geos · swath", "src/terraroute/study/operators",
        ),
        (
            460, 24, 185, 76, "Schema 0.8 Contract",
            "HoldoutGuard · source features", "src/terraroute/study/features/frame.py",
        ),
        (
            680, 24, 185, 76, "Model & H4 Env",
            "GBDT · physics_rule · Envelope", "src/terraroute/study/baselines/gradient_boosting.py",
        ),
        (
            900, 24, 195, 76, "Prereg & E5",
            "freeze_wave1 → one-shot E5", "src/terraroute/study/confirmatory_wave1.py",
        ),
    ]
    marker = (
        "<defs><marker id='arr' viewBox='0 0 10 10' refX='8' refY='5' "
        "markerWidth='6' markerHeight='6' orient='auto-start-reverse'>"
        "<path d='M 0 1 L 10 5 L 0 9 z' fill='#475569'/></marker></defs>"
    )
    parts = [
        '<svg viewBox="0 0 1120 128" width="100%" role="img" aria-label="Architecture Flow">',
        marker,
    ]
    for i, (x, y, w, h, title, sub, rel_path) in enumerate(nodes):
        href = f"{GITHUB_BLOB_BASE}/{rel_path}"
        parts.append(f'<a href="{href}" target="_blank" rel="noopener">')
        parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" '
            'fill="#f8fafc" stroke="#1e40af" stroke-width="1.8"/>'
        )
        parts.append(
            f'<text x="{x + w / 2:.1f}" y="{y + 28}" text-anchor="middle" font-size="12" '
            f'font-weight="700" fill="#1e3a8a">{html.escape(title)}</text>'
        )
        parts.append(
            f'<text x="{x + w / 2:.1f}" y="{y + 52}" text-anchor="middle" font-size="9.2" '
            f'fill="#334155">{html.escape(sub)}</text>'
        )
        parts.append(
            f'<text x="{x + w / 2:.1f}" y="{y + 66}" text-anchor="middle" font-size="8.5" '
            'fill="#2563eb">Open in GitHub ↗</text>'
        )
        parts.append("</a>")
        if i < len(nodes) - 1:
            nx = nodes[i + 1][0]
            parts.append(
                f'<line x1="{x + w}" y1="{y + h / 2:.1f}" x2="{nx - 4}" y2="{y + h / 2:.1f}" '
                'stroke="#475569" stroke-width="2" marker-end="url(#arr)"/>'
            )
    parts.append("</svg>")
    return "\n".join(parts)


def _build_dashboard_table_rows(
    regimes: Mapping[str, Mapping[str, Any]],
    bucket_name: str,
) -> tuple[str, str]:
    """Build HTML table rows for descriptive statistics and GCS provenance checksums."""
    stat_rows: list[str] = []
    bucket_rows: list[str] = []
    for rname in REGIMES:
        if rname not in regimes:
            continue
        r = regimes[rname]
        ori = r["orientation"]
        cs = r["coarse_stats"]
        fs = r["fine_truth_stats"]
        vm = r["validation_metrics"]
        ori_badge = (
            '<span class="badge pass">PASS · N↑</span>'
            if ori["north_up_verified"]
            else '<span class="badge warn">CHECK · FLIPPED</span>'
        )
        kg_badge = (
            '<span class="badge pass">K_g ≥ 30</span>'
            if r["k_g_ge_30"]
            else '<span class="badge warn">K_g &lt; 30</span>'
        )
        r_esc = html.escape(rname)
        var_esc = html.escape(r["variable"])
        unit_esc = html.escape(r["units"])
        stat_rows.append(
            "<tr>"
            f"<td><strong>{r_esc}</strong><br><small>{var_esc} ({unit_esc})</small></td>"
            f"<td>{r['train_rows']:,} / {r['validation_rows']:,}<br>"
            f"<small>Fam: {r['train_families']} / "
            f"{r['validation_families']} {kg_badge}</small></td>"
            f"<td>{r['test_count_only']:,}<br><small>count only (0 read)</small></td>"
            f"<td>{ori_badge}<br><small>{html.escape(ori['lat_monotonic'])} · "
            f"{html.escape(ori['lon_convention'])}</small></td>"
            f"<td>[{ori['lat_min']:.2f}, {ori['lat_max']:.2f}]°N<br>"
            f"[{ori['lon_min']:.2f}, {ori['lon_max']:.2f}]°E</td>"
            f"<td>{cs['min']:.2f} / {cs['median']:.2f} / {cs['max']:.2f}<br>"
            f"<small>NaN: {100.0 * cs['nan_mask_fraction']:.1f}%</small></td>"
            f"<td>{fs['min']:.2f} / {fs['median']:.2f} / {fs['max']:.2f}<br>"
            f"<small>NaN: {100.0 * fs['nan_mask_fraction']:.1f}%</small></td>"
            f"<td>{vm['gbdt_mean_nrmse']:.4f} vs {vm['physics_mean_nrmse']:.4f}<br>"
            f"<small>ZR: {100.0 * vm['gbdt_zero_regret_rate']:.1f}% · "
            f"Feas: {100.0 * vm['gbdt_feasible_rate']:.0f}%</small></td>"
            "</tr>"
        )
        est_url = f"{GCS_CONSOLE_BASE}/{bucket_name}/estates/wave1/{rname}"
        mdl_url = f"{GCS_CONSOLE_BASE}/{bucket_name}/models/wave1/{rname}"
        sha_m = html.escape(r["sha256"]["estate_manifest"][:16])
        sha_g = html.escape(r["sha256"]["gbdt_model"][:16])
        sha_h = html.escape(r["sha256"]["h4_envelope"][:16])
        bucket_rows.append(
            "<tr>"
            f"<td><strong>{r_esc}</strong></td>"
            f'<td><a href="{est_url}" target="_blank" rel="noopener">'
            f"estates/wave1/{r_esc} ↗</a></td>"
            f'<td><a href="{mdl_url}" target="_blank" rel="noopener">'
            f"models/wave1/{r_esc} ↗</a></td>"
            f"<td><code>{sha_m}…</code></td>"
            f"<td><code>{sha_g}…</code></td>"
            f"<td><code>{sha_h}…</code></td>"
            "</tr>"
        )
    return "\n".join(stat_rows), "\n".join(bucket_rows)


def _build_figure_cards_html(regimes: Mapping[str, Mapping[str, Any]]) -> str:
    """Build HTML figure cards referencing relative PNG paths with provenance captions."""
    figure_cards = [
        (
            "JPL MUR SST v4.1 — 3-Window Coastal Land-Mask Verification",
            "figures/eda_map_mur_sst.png",
            "mur-sst",
            "Verifies true (lon, lat) north-up orientation and coastal land-mask alignment "
            "across all three Wave-1 coastal windows against Natural Earth 1:50m coastlines.",
        ),
        (
            "NOAA HRRR — CONUS Georeferenced Orientation Verification",
            "figures/eda_map_hrrr.png",
            "hrrr",
            "Side-by-side coarse source vs. fine target reference over CONUS with "
            "Natural Earth 1:50m coastlines and US state borders.",
        ),
        (
            "NCEP Stage IV — 24-h Precipitation Orientation Verification",
            "figures/eda_map_stage4.png",
            "stage4",
            "Side-by-side HRAP stereographic-to-WGS84 precipitation field verification "
            "with coastlines and US state borders.",
        ),
        (
            "NOAA MRMS — Radar QPE Orientation Verification",
            "figures/eda_map_mrms.png",
            "mrms",
            "Side-by-side CONUS radar precipitation verification confirming north-up "
            "latitude alignment and active weather gradients.",
        ),
        (
            "GOES-18/19 ABI & VIIRS Polar Swath — Georeferenced Verification",
            "figures/eda_map_satellite_swath.png",
            "satellite-swath",
            "Side-by-side geostationary ABI sector and polar-orbiting VIIRS swath plotted "
            "in true (lon, lat) with viewing zenith angle and limb/bowtie stretch metadata.",
        ),
        (
            "Tier A v2 Analytic Benchmark — Field & Distribution Diagnostic",
            "figures/eda_map_tier_a_v2.png",
            "tier-a-v2",
            "Analytic source vs. exact closed-form cell-average reference alongside "
            "empirical density comparison.",
        ),
        (
            "Stage E2–E4a Validation Diagnostics Across All 6 Regimes",
            "figures/eda_validation_diagnostics.png",
            None,
            "Four-panel validation summary: family support (K_g ≥ 30), mean NRMSE, "
            "mean regret, and zero-regret rate with 100% physical feasibility.",
        ),
    ]
    parts: list[str] = []
    for title, rel_img, rkey, desc in figure_cards:
        prov_line = ""
        if rkey and rkey in regimes:
            src_url = html.escape(regimes[rkey].get("sample_identity_url", ""))
            m_sha = html.escape(regimes[rkey]["sha256"]["estate_manifest"][:24])
            prov_line = (
                f'<p class="prov"><strong>Source provenance:</strong> <code>{src_url}</code> '
                f"| <strong>Manifest SHA-256:</strong> <code>{m_sha}…</code></p>"
            )
        t_esc = html.escape(title)
        parts.append(
            '<article class="fig-card">'
            f"<h3>{t_esc}</h3>"
            f"<p>{html.escape(desc)}</p>"
            f'<img src="{html.escape(rel_img)}" alt="{t_esc}" loading="lazy"/>'
            f"{prov_line}"
            "</article>"
        )
    return "\n".join(parts)


def render_transparency_dashboard_html(
    summary: Mapping[str, Any],
    output_path: Path,
) -> Path:
    """Render the self-contained scientific transparency and EDA progress HTML dashboard."""
    regimes: Mapping[str, Mapping[str, Any]] = summary["regimes"]
    bucket_name = summary["gcs_bucket"].removeprefix("gs://").strip("/")
    generated_cst = html.escape(summary["generated_at_central"])
    holdout_sha = html.escape(summary["holdout_manifest_sha256"])

    stat_rows_html, bucket_rows_html = _build_dashboard_table_rows(regimes, bucket_name)
    figures_html = _build_figure_cards_html(regimes)

    code_links = [
        ("Architecture & Data Flow", "docs/ARCHITECTURE.md"),
        ("Wave-1 Execution Ledger (ATBD)", "docs/atbd/wave1-execution-ledger.md"),
        ("Stage E0 Holdout Manifest", "data/holdout/holdout-wave1.json"),
        ("Stage E4b–E5 Confirmatory ATBD", "docs/atbd/wave1-e4b-e5-confirmatory.md"),
        ("Operators: Projected & Geographic", "src/terraroute/study/operators/projected.py"),
        ("Operators: Satellite & Swath", "src/terraroute/study/operators/swath.py"),
        ("Estates: HRRR & Stage IV", "src/terraroute/study/estates/hrrr_stage4_cases.py"),
        ("Estates: MRMS Scale-Up", "src/terraroute/study/estates/mrms_scaleup.py"),
        ("Estates: JPL MUR SST v4.1", "src/terraroute/study/estates/mur_sst_cases.py"),
        ("Estates: Satellite Swath", "src/terraroute/study/estates/satellite_swath.py"),
        ("Estates: Tier A v2 Spectral", "src/terraroute/study/estates/tier_a_spectral.py"),
        ("Model: Quantile GBDT", "src/terraroute/study/baselines/gradient_boosting.py"),
        ("Model: Physics Rule Constraints", "src/terraroute/study/baselines/physics_rule.py"),
        ("Calibration: Tolerance Levels", "src/terraroute/study/calibration/tolerance_levels.py"),
        ("Envelope: 3-Part H4 Applicability", "src/terraroute/study/envelope/ensemble_spread.py"),
        ("Lifecycle & Drift Monitor", "src/terraroute/lifecycle/drift.py"),
        ("Audit Generator Script", "scripts/generate_wave1_eda_audit.py"),
        ("Audit Anti-Leakage Test Suite", "tests/test_generate_wave1_eda_audit.py"),
    ]
    code_links_html = "\n".join(
        f'<li><a href="{GITHUB_BLOB_BASE}/{path}" target="_blank" rel="noopener">'
        f"{html.escape(label)}</a> <code>{html.escape(path)}</code></li>"
        for label, path in code_links
    )

    confirmatory_console = f"{GCS_CONSOLE_BASE}/{CONFIRMATORY_GCS_BUCKET}"
    page_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>TerraRoute Wave-1 — EDA, Georeferenced Orientation &amp; Progress Dashboard</title>
<style>
  :root {{
    --bg: #f8fafc; --card: #ffffff; --ink: #0f172a; --muted: #475569;
    --border: #cbd5e1; --accent: #1d4ed8; --pass-bg: #dcfce7; --pass-ink: #166534;
    --warn-bg: #fef3c7; --warn-ink: #92400e;
  }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: var(--bg); color: var(--ink); margin: 0; line-height: 1.5; }}
  header {{ background: #0f172a; color: #f8fafc; padding: 28px 32px;
            border-bottom: 4px solid #2563eb; }}
  header h1 {{ margin: 0 0 6px 0; font-size: 1.7rem; }}
  header p {{ margin: 4px 0; color: #cbd5e1; font-size: 0.95rem; }}
  main {{ max-width: 1280px; margin: 0 auto; padding: 24px 20px 60px; }}
  section {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px;
            padding: 20px 24px; margin-bottom: 22px; }}
  h2 {{ margin: 0 0 12px 0; font-size: 1.25rem; color: #0f172a;
       border-bottom: 2px solid #e2e8f0; padding-bottom: 6px; }}
  h3 {{ margin: 0 0 8px 0; font-size: 1.05rem; color: #1e293b; }}
  .banner {{ background: #eff6ff; border-left: 4px solid #2563eb; padding: 12px 16px;
             border-radius: 6px; margin: 12px 0; font-size: 0.93rem; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; margin-top: 10px; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 8px 10px; text-align: left; vertical-align: top; }}
  th {{ background: #f1f5f9; font-weight: 700; color: #1e293b; }}
  code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 0.82rem; }}
  pre {{ background: #0f172a; color: #e2e8f0; padding: 12px 14px; border-radius: 6px;
         overflow-x: auto; font-size: 0.82rem; }}
  .badge {{ display: inline-block; padding: 2px 7px; border-radius: 999px;
            font-size: 0.74rem; font-weight: 700; }}
  .badge.pass {{ background: var(--pass-bg); color: var(--pass-ink); }}
  .badge.warn {{ background: var(--warn-bg); color: var(--warn-ink); }}
  .fig-card {{ border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px;
               margin-bottom: 18px; background: #ffffff; }}
  .fig-card img {{ width: 100%; height: auto; border: 1px solid #e2e8f0;
                   border-radius: 6px; display: block; margin-top: 8px; }}
  .prov {{ font-size: 0.8rem; color: var(--muted); margin-top: 8px; word-break: break-all; }}
  .links-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
                 gap: 6px 18px; padding-left: 18px; font-size: 0.88rem; }}
  a {{ color: var(--accent); text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
</style>
</head>
<body>
<header>
  <h1>TerraRoute Wave-1 — Scientific Transparency, EDA &amp; Coastline Orientation Audit</h1>
  <p>Pre-Freeze Verification Gate prior to Stage E4b Preregistration Lock
     and Stage E5 Confirmatory Evaluation (AMS <em>AIES</em>)</p>
  <p>Generated: <strong>{generated_cst}</strong> &nbsp;|&nbsp;
     Stage E0 Holdout SHA-256: <code>{holdout_sha}</code></p>
</header>
<main>
  <section>
    <h2>1. Wave-1 Stage-by-Stage Progress Chart</h2>
    {_progress_timeline_svg()}
    <div class="banner">
      <strong>Strict Anti-Leakage Guarantee:</strong> Every table and figure below is computed
      exclusively from <code>train</code> and <code>validation</code> splits. Held-out
      <code>test</code> rows are counted strictly as metadata integers from
      <code>split_assignments.csv</code> (zero <code>test</code> records read or plotted).
      Stage E4b preregistration lock and Stage E5 confirmatory execution remain held pending
      owner visual sign-off.
    </div>
  </section>

  <section>
    <h2>2. System Architecture &amp; Data Flow</h2>
    <p>Matches <a href="{GITHUB_BLOB_BASE}/docs/architecture/README.md" target="_blank"
       rel="noopener">docs/architecture/README.md</a>. Click any stage box to inspect
       its source.</p>
    {_architecture_svg()}
  </section>

  <section>
    <h2>3. Descriptive Statistics &amp; Georeferenced Orientation Verification</h2>
    <table>
      <thead>
        <tr>
          <th>Regime / Variable</th>
          <th>Train / Val Rows &amp; Families</th>
          <th>Held-Out Test</th>
          <th>Orientation Check</th>
          <th>Geographic Extent</th>
          <th>Coarse (min / med / max)</th>
          <th>Fine Truth (min / med / max)</th>
          <th>Val NRMSE (GBDT vs Phys)</th>
        </tr>
      </thead>
      <tbody>
        {stat_rows_html}
      </tbody>
    </table>
  </section>

  <section>
    <h2>4. Georeferenced Coastline Verification &amp; Validation Figures</h2>
    {figures_html}
  </section>

  <section>
    <h2>5. Active Cloud Storage Buckets, Provenance Checksums &amp; Commands</h2>
    <p>Confirmatory archive (locked until Stage E5):
       <a href="{confirmatory_console}" target="_blank"
          rel="noopener">gs://{CONFIRMATORY_GCS_BUCKET}/ ↗</a></p>
    <table>
      <thead>
        <tr>
          <th>Regime</th>
          <th>GCS Estate Bucket</th>
          <th>GCS Model Bucket</th>
          <th>Estate manifest.json SHA-256</th>
          <th>GBDT Model SHA-256</th>
          <th>H4 Envelope SHA-256</th>
        </tr>
      </thead>
      <tbody>
        {bucket_rows_html}
      </tbody>
    </table>
    <pre>gcloud storage ls gs://{bucket_name}/estates/wave1/
gcloud storage ls gs://{bucket_name}/models/wave1/
gcloud storage cat gs://{bucket_name}/models/wave1/hrrr/e2_validation_report.json</pre>
  </section>

  <section>
    <h2>6. Codebase, ATBD &amp; Test Links</h2>
    <ul class="links-grid">
      {code_links_html}
    </ul>
  </section>
</main>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(page_html, encoding="utf-8")
    return output_path


def run_audit(
    *,
    gcs_bucket: str = DEFAULT_GCS_BUCKET,
    local_mirror: Path | None = None,
    output_dir: Path = Path("docs/audit"),
    reference_dir: Path = Path("data/reference"),
    holdout_manifest: Path = Path("data/holdout/holdout-wave1.json"),
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Execute the full Wave-1 EDA, orientation check, figure, and HTML dashboard audit.

    Args:
        gcs_bucket: Source GCS bucket URI (used when ``local_mirror`` is None).
        local_mirror: Optional local mirror directory for offline tests.
        output_dir: Destination directory for ``eda_summary.json``, ``figures/``, and HTML.
        reference_dir: Directory containing CC0 Natural Earth 1:50m GeoJSON files.
        holdout_manifest: Path to ``data/holdout/holdout-wave1.json`` for SHA-256 pinning.
        logger: Optional structured logger.

    Returns:
        Full summary dictionary written to ``output_dir / "eda_summary.json"``.
    """
    log = logger or configure_structured_logging("terraroute.eda_audit")
    layers = load_natural_earth_layers(reference_dir)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    holdout_sha = sha256_file(holdout_manifest)

    regimes_summary: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="terraroute_eda_") as tmp_str:
        work_root = Path(tmp_str)
        for regime in REGIMES:
            log.info("Processing Wave-1 regime", extra={"event": "regime_start", "regime": regime})
            estate_dir, model_dir = _fetch_regime_workspace(
                regime, work_root, gcs_bucket=gcs_bucket, local_mirror=local_mirror
            )
            event_index = json.loads((estate_dir / "event_index.json").read_text(encoding="utf-8"))
            pairs_index = json.loads(
                (estate_dir / "pairs" / "index.json").read_text(encoding="utf-8")
            )
            label_files = sorted((estate_dir / "labels").glob("part-*.parquet"))
            if not label_files:
                raise RuntimeError(f"No label parquet shards found for regime {regime!r}")
            raw_labels = pd.concat([pd.read_parquet(p) for p in label_files], ignore_index=True)

            split_map, split_counts, split_source, family_map = build_split_map_for_regime(
                estate_dir, raw_labels, event_index
            )
            dev_labels = filter_dev_labels_no_test(raw_labels, split_map)

            train_df = dev_labels.loc[dev_labels["_eda_split"] == "train"]
            val_df = dev_labels.loc[dev_labels["_eda_split"] == "validation"]
            fam_counts = count_split_families(dev_labels, event_index, family_map)
            train_fams = fam_counts["train"]
            val_fams = fam_counts["validation"]

            if regime == "mur-sst":
                window_samples: list[tuple[str, dict[str, Any]]] = []
                for win_key, win_label in MUR_SST_DEV_WINDOWS:
                    cid = select_representative_dev_config(
                        pairs_index, event_index, split_map, region_filter=win_key
                    )
                    shard_path = _ensure_pair_shard(
                        regime,
                        pairs_index[cid]["shard"],
                        estate_dir,
                        gcs_bucket=gcs_bucket,
                        local_mirror=local_mirror,
                    )
                    sample = _read_pair_group(shard_path, pairs_index[cid]["group"], split_map)
                    window_samples.append((win_label, sample))
                plot_mur_sst_coastal_verification(
                    window_samples, layers, figures_dir / "eda_map_mur_sst.png"
                )
                primary_sample = window_samples[0][1]
            elif regime == "satellite-swath":
                goes_cid, viirs_cid = select_colocated_satellite_pair(
                    pairs_index,
                    event_index,
                    split_map,
                    prefer_regions=COASTAL_SATELLITE_REGIONS,
                )
                goes_shard = _ensure_pair_shard(
                    regime,
                    pairs_index[goes_cid]["shard"],
                    estate_dir,
                    gcs_bucket=gcs_bucket,
                    local_mirror=local_mirror,
                )
                viirs_shard = _ensure_pair_shard(
                    regime,
                    pairs_index[viirs_cid]["shard"],
                    estate_dir,
                    gcs_bucket=gcs_bucket,
                    local_mirror=local_mirror,
                )
                goes_sample = _read_pair_group(
                    goes_shard, pairs_index[goes_cid]["group"], split_map
                )
                viirs_sample = _read_pair_group(
                    viirs_shard, pairs_index[viirs_cid]["group"], split_map
                )
                plot_satellite_swath_verification(
                    goes_sample,
                    viirs_sample,
                    layers,
                    figures_dir / "eda_map_satellite_swath.png",
                )
                primary_sample = goes_sample
            else:
                prefer_var = "wind" if regime == "hrrr" else None
                cid = select_representative_dev_config(
                    pairs_index, event_index, split_map, prefer_variable=prefer_var
                )
                shard_path = _ensure_pair_shard(
                    regime,
                    pairs_index[cid]["shard"],
                    estate_dir,
                    gcs_bucket=gcs_bucket,
                    local_mirror=local_mirror,
                )
                primary_sample = _read_pair_group(
                    shard_path, pairs_index[cid]["group"], split_map
                )
                if regime == "tier-a-v2":
                    plot_tier_a_v2_verification(
                        primary_sample, figures_dir / "eda_map_tier_a_v2.png"
                    )
                else:
                    cmap_map = {"hrrr": "viridis", "stage4": "YlGnBu", "mrms": "PuBuGn"}
                    title_map = {
                        "hrrr": "NOAA HRRR (10-m Winds / DSWRF)",
                        "stage4": "NCEP Stage IV (24-h Precipitation)",
                        "mrms": "NOAA MRMS (MultiSensor QPE)",
                    }
                    plot_side_by_side_geo_regime(
                        title_map[regime],
                        primary_sample,
                        layers,
                        figures_dir / f"eda_map_{regime.replace('-', '_')}.png",
                        cmap_name=cmap_map[regime],
                    )

            orientation = inspect_grid_orientation(primary_sample["lat"], primary_sample["lon"])
            src_orientation = inspect_grid_orientation(
                primary_sample["lat_src"], primary_sample["lon_src"]
            )
            orientation["source_lat_monotonic"] = src_orientation["lat_monotonic"]
            orientation["source_north_up_verified"] = src_orientation["north_up_verified"]
            orientation["north_up_verified"] = bool(
                orientation["north_up_verified"] and src_orientation["north_up_verified"]
            )

            e2_report = json.loads(
                (model_dir / "e2_validation_report.json").read_text(encoding="utf-8")
            )
            val_metrics = _extract_validation_metrics(e2_report)

            attrs = primary_sample["attrs"]
            regimes_summary[regime] = {
                "split_source": split_source,
                "train_rows": int(len(train_df)),
                "validation_rows": int(len(val_df)),
                "train_families": train_fams,
                "validation_families": val_fams,
                "k_g_ge_30": bool(val_fams >= MIN_CALIBRATION_FAMILIES),
                "test_count_only": int(split_counts.get("test", 0)),
                "variable": attrs.get("variable", "unknown"),
                "units": attrs.get("units", ""),
                "semantics": attrs.get("semantics", ""),
                "src_crs": attrs.get("src_crs", "EPSG:4326"),
                "dst_crs": attrs.get("dst_crs", "EPSG:4326"),
                "sample_config_id": primary_sample["config_id"],
                "sample_identity_url": attrs.get("identity", ""),
                "orientation": orientation,
                "coarse_stats": summarize_array_stats(primary_sample["coarse"]),
                "fine_truth_stats": summarize_array_stats(primary_sample["fine_truth"]),
                "validation_metrics": val_metrics,
                "sha256": {
                    "estate_manifest": sha256_file(estate_dir / "manifest.json"),
                    "gbdt_model": sha256_file(model_dir / "gbdt_quantile_ensemble.pkl"),
                    "h4_envelope": sha256_file(model_dir / "h4_envelope.json"),
                },
            }
            log.info(
                "Completed regime audit",
                extra={
                    "event": "regime_done",
                    "regime": regime,
                    "north_up_verified": orientation["north_up_verified"],
                    "train_families": train_fams,
                    "val_families": val_fams,
                    "test_count_only": int(split_counts.get("test", 0)),
                },
            )

    plot_validation_diagnostics(regimes_summary, figures_dir / "eda_validation_diagnostics.png")

    summary: dict[str, Any] = {
        "schema_version": "terraroute-wave1-eda-audit/1",
        "generated_at_central": format_central_timestamp(),
        "gcs_bucket": gcs_bucket,
        "holdout_manifest_sha256": holdout_sha,
        "anti_leakage_policy": "train_and_validation_only_test_split_strictly_refused",
        "regimes": regimes_summary,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "eda_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    render_transparency_dashboard_html(summary, output_dir / "wave1-transparency-dashboard.html")
    log.info(
        "Wave-1 EDA audit complete",
        extra={"event": "audit_complete", "regimes": list(regimes_summary)},
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for generating the Wave-1 EDA audit and HTML dashboard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gcs-bucket", default=DEFAULT_GCS_BUCKET)
    parser.add_argument("--local-mirror", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("docs/audit"))
    parser.add_argument("--reference-dir", type=Path, default=Path("data/reference"))
    parser.add_argument(
        "--holdout-manifest",
        type=Path,
        default=Path("data/holdout/holdout-wave1.json"),
    )
    args = parser.parse_args(argv)
    run_audit(
        gcs_bucket=args.gcs_bucket,
        local_mirror=args.local_mirror,
        output_dir=args.output_dir,
        reference_dir=args.reference_dir,
        holdout_manifest=args.holdout_manifest,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
