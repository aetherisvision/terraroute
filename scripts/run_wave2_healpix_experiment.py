#!/usr/bin/env python3
"""Wave 2A HEALPix Estate, Advisor Training, and Held-Out Confirmatory Runner.

Builds a pure-MIT/Apache spherical HEALPix regridding estate using
:mod:`terraroute.study.operators.healpix` (zero GPL ``healpy`` imports), trains
a 3-seed scikit-learn ``GradientBoostingRegressor`` quantile ensemble
``(q10, q50, q90)`` strictly on ``train``, calibrates one-sided Split CQR
(``alpha = 0.10``, ``0.85`` floor) strictly on ``calibration``, exports a
SHA-256-verified ``terraroute.advisor.v1`` zero-pickle bundle via
:mod:`terraroute.advisor_bundle`, and evaluates:

1. **Validation split** (``50`` families in full mode, ``K_g >= 30``): writes
   ``healpix_validation_scored.parquet`` for ``model-metrics`` verification.
2. **Held-out confirmatory split** (``60`` families in full mode): computes
   family-clustered block-bootstrap H1 routing gain against fixed ``ud_grade``
   and fixed ``bilinear_healpix`` (with exact one-sided bootstrap p-values),
   H2 Split CQR empirical coverage against the ``0.85`` floor, and polar-cap
   chordal (``densify_steps=1``) vs. boundary-densified (``densify_steps=8``)
   area and conservation defect summaries.
3. **Publication figure**: renders a georeferenced HEALPix Mollweide storm/harmonic
   map with Natural Earth coastlines (when present) alongside the polar-cap
   chordal defect curve and operator NRMSE comparison at
   ``docs/audit/figures/eda_map_healpix.png``.
4. **Locked confirmatory record**: writes ``docs/audit/wave2_healpix_record.json``
   and its ``.sha256`` sidecar with strictly repository-relative paths.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

from terraroute.advisor_bundle import (  # noqa: E402
    export_advisor_v1_bundle,
    load_and_verify_advisor_v1_bundle,
)
from terraroute.logging_utils import configure_structured_logging  # noqa: E402
from terraroute.study.operators.healpix import (  # noqa: E402
    HealpixOrdering,
    bilinear_healpix,
    cell_area_sr,
    extract_healpix_topology_features,
    healpix_conservative,
    nside2npix,
    pix2ang,
    pixel_polygon_areas_sr,
    ud_grade,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RECORD_SCHEMA_VERSION = "terraroute.wave2.healpix.confirmatory.v1"
QUANTILES: tuple[float, ...] = (0.10, 0.50, 0.90)
ENSEMBLE_SEEDS: tuple[int, ...] = (11, 29, 47)
CQR_ALPHA = 0.10
CQR_COVERAGE_FLOOR = 0.85
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20270101
FIGURE_DPI = 160

OPERATORS: tuple[str, ...] = (
    "ud_grade",
    "bilinear_healpix",
    "healpix_conservative_chordal",
    "healpix_conservative_densified",
)
PHYSICAL_CLASSES: tuple[str, ...] = (
    "smooth_intensive",
    "flux_extensive",
    "sharp_front",
)
ORDERINGS: tuple[HealpixOrdering, ...] = ("NESTED", "RING")

# Transition schedule balancing coarsening across nside_in in (8, 16, 32) ->
# nside_out in (4, 8, 16) with refinement (8 -> 16) so both regimes are well
# represented in every split.
TRANSITION_SCHEDULE: tuple[tuple[int, int], ...] = (
    (8, 16),
    (16, 8),
    (32, 8),
    (8, 16),
    (16, 4),
    (32, 16),
    (8, 4),
    (8, 16),
    (32, 4),
)

SMOKE_TRANSITION_SCHEDULE: tuple[tuple[int, int], ...] = (
    (4, 8),
    (8, 4),
    (4, 2),
)

MODEL_FEATURE_COLUMNS: tuple[str, ...] = (
    "nside_in",
    "nside_out",
    "resolution_ratio",
    "is_coarsening",
    "ordering_nested",
    "cell_area_km2",
    "nominal_spacing_km",
    "polar_chordal_defect_frac",
    "gradient_p95",
    "mask_fraction",
    "zero_fraction",
    "polar_energy_fraction",
    "class_smooth_intensive",
    "class_flux_extensive",
    "class_sharp_front",
    "op_ud_grade",
    "op_bilinear_healpix",
    "op_conservative_chordal",
    "op_conservative_densified",
)

logger = logging.getLogger("terraroute.wave2_healpix")


@dataclass(frozen=True)
class FamilySpec:
    """Immutable specification of one synthetic spherical HEALPix family.

    Attributes:
        family: Unique family identifier (e.g. ``"hp_train_0001"``).
        split: Disjoint split label (``train``, ``validation``, ``calibration``,
            or ``confirmatory``).
        nside_in: Source HEALPix resolution parameter (power of two).
        nside_out: Target HEALPix resolution parameter (power of two).
        ordering: Pixel ordering scheme (``"NESTED"`` or ``"RING"``).
        physical_class: Physical field family (``smooth_intensive``,
            ``flux_extensive``, or ``sharp_front``).
        seed: Deterministic RNG seed for this family's analytic parameters.
    """

    family: str
    split: str
    nside_in: int
    nside_out: int
    ordering: HealpixOrdering
    physical_class: str
    seed: int


@dataclass(frozen=True)
class SplitCounts:
    """Disjoint family counts across the four Wave 2A HEALPix splits."""

    train: int
    validation: int
    calibration: int
    confirmatory: int

    @property
    def total(self) -> int:
        """Return total number of disjoint families across all splits."""
        return self.train + self.validation + self.calibration + self.confirmatory


FULL_SPLIT_COUNTS = SplitCounts(train=150, validation=50, calibration=40, confirmatory=60)
SMOKE_SPLIT_COUNTS = SplitCounts(train=10, validation=4, calibration=4, confirmatory=6)


class _GeometryCache:
    """Memoize static HEALPix coordinates and topology features by ``(nside, ordering)``."""

    def __init__(self) -> None:
        self._coords: dict[tuple[int, HealpixOrdering], tuple[np.ndarray, np.ndarray]] = {}
        self._topo: dict[tuple[int, HealpixOrdering], dict[str, int | float | str]] = {}

    def coords(self, nside: int, ordering: HealpixOrdering) -> tuple[np.ndarray, np.ndarray]:
        """Return cached ``(lon_deg, lat_deg)`` pixel centers for ``(nside, ordering)``."""
        key = (nside, ordering)
        if key not in self._coords:
            pix = np.arange(nside2npix(nside), dtype=np.int64)
            self._coords[key] = pix2ang(nside, pix, ordering=ordering)
        return self._coords[key]

    def topology(self, nside: int, ordering: HealpixOrdering) -> dict[str, int | float | str]:
        """Return cached metric topology features for ``(nside, ordering)``."""
        key = (nside, ordering)
        if key not in self._topo:
            self._topo[key] = extract_healpix_topology_features(nside, ordering=ordering)
        return self._topo[key]


def build_family_specs(
    counts: SplitCounts, *, base_seed: int = 20270000, smoke: bool = False
) -> list[FamilySpec]:
    """Construct strictly disjoint HEALPix family specifications for all four splits.

    Args:
        counts: Family counts per split (``train``, ``validation``, ``calibration``,
            ``confirmatory``).
        base_seed: Deterministic base integer seed.

    Returns:
        Ordered list of :class:`FamilySpec` with unique ``family`` IDs and balanced
        coverage of transitions, orderings, and physical classes within each split.
    """
    specs: list[FamilySpec] = []
    split_plan = (
        ("train", counts.train),
        ("validation", counts.validation),
        ("calibration", counts.calibration),
        ("confirmatory", counts.confirmatory),
    )
    schedule = SMOKE_TRANSITION_SCHEDULE if smoke else TRANSITION_SCHEDULE
    global_idx = 0
    for split_name, n_fam in split_plan:
        for local_idx in range(n_fam):
            nside_in, nside_out = schedule[local_idx % len(schedule)]
            physical_class = PHYSICAL_CLASSES[local_idx % len(PHYSICAL_CLASSES)]
            ordering = ORDERINGS[(local_idx // len(PHYSICAL_CLASSES)) % len(ORDERINGS)]
            specs.append(
                FamilySpec(
                    family=f"hp_{split_name}_{local_idx + 1:04d}",
                    split=split_name,
                    nside_in=nside_in,
                    nside_out=nside_out,
                    ordering=ordering,
                    physical_class=physical_class,
                    seed=base_seed + global_idx * 97 + 13,
                )
            )
            global_idx += 1
    return specs


def evaluate_analytic_spherical_field(
    lon_deg: np.ndarray,
    lat_deg: np.ndarray,
    *,
    physical_class: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a deterministic analytic spherical field and optional NaN mask.

    Args:
        lon_deg: Longitudes in degrees ``[0, 360)``.
        lat_deg: Latitudes in degrees ``[-90, 90]``.
        physical_class: One of ``smooth_intensive``, ``flux_extensive``, ``sharp_front``.
        rng: Seeded NumPy random generator for this family's analytic parameters.

    Returns:
        Tuple ``(field_values, mask)`` where ``field_values`` is a ``float64`` array
        matching ``lon_deg.shape`` and ``mask`` is a boolean array (``True`` = masked/NaN).
    """
    lon_r = np.radians(lon_deg)
    lat_r = np.radians(lat_deg)
    sin_lat = np.sin(lat_r)
    cos_lat = np.cos(lat_r)

    if physical_class == "smooth_intensive":
        amp1 = float(rng.uniform(0.8, 2.2))
        amp2 = float(rng.uniform(0.4, 1.5))
        amp3 = float(rng.uniform(0.2, 0.9))
        m1 = int(rng.integers(2, 5))
        m2 = int(rng.integers(3, 7))
        ph1 = float(rng.uniform(0.0, 2.0 * math.pi))
        ph2 = float(rng.uniform(0.0, 2.0 * math.pi))
        base = float(rng.uniform(270.0, 300.0))
        field = (
            base
            + amp1 * (cos_lat**2) * np.cos(m1 * lon_r + ph1)
            + amp2 * sin_lat * cos_lat * np.sin(m2 * lon_r + ph2)
            + amp3 * (3.0 * sin_lat**2 - 1.0)
        )
        mask = np.zeros(lon_deg.shape, dtype=bool)
        return field.astype(np.float64), mask

    if physical_class == "flux_extensive":
        # Non-negative localized storms (including polar/high-latitude storm centers)
        n_storms = int(rng.integers(2, 5))
        field = np.zeros(lon_deg.shape, dtype=np.float64)
        for s_idx in range(n_storms):
            c_lon = float(rng.uniform(0.0, 2.0 * math.pi))
            if s_idx == 0:
                # Guarantee at least one high-latitude/polar storm so polar geometry matters
                pole_sign = -1.0 if rng.random() < 0.5 else 1.0
                c_lat = math.radians(pole_sign * float(rng.uniform(62.0, 86.0)))
            else:
                c_lat = math.radians(float(rng.uniform(-65.0, 65.0)))
            cos_dist = np.clip(
                sin_lat * math.sin(c_lat) + cos_lat * math.cos(c_lat) * np.cos(lon_r - c_lon),
                -1.0,
                1.0,
            )
            ang_dist = np.arccos(cos_dist)
            sigma_rad = math.radians(float(rng.uniform(10.0, 24.0)))
            peak = float(rng.uniform(4.0, 18.0))
            field += peak * np.exp(-0.5 * (ang_dist / sigma_rad) ** 2)
        # Zero-threshold dry background so zero_fraction > 0
        thresh = float(rng.uniform(0.25, 0.75))
        field = np.where(field < thresh, 0.0, field)
        mask = np.zeros(lon_deg.shape, dtype=bool)
        return field.astype(np.float64), mask

    if physical_class == "sharp_front":
        tilt = float(rng.uniform(0.15, 0.55))
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        front_lat = float(rng.uniform(-0.35, 0.35)) + tilt * np.sin(lon_r + phase)
        sharpness = float(rng.uniform(12.0, 28.0))
        jump = float(rng.uniform(4.0, 12.0))
        warm_base = float(rng.uniform(12.0, 24.0))
        wave = float(rng.uniform(0.3, 1.0)) * cos_lat * np.cos(4.0 * lon_r - phase)
        field = warm_base + 0.5 * jump * np.tanh(sharpness * (lat_r - front_lat)) + wave

        # Optional circular coastal/continent NaN mask on ~50% of sharp_front families
        if rng.random() < 0.55:
            m_lon = float(rng.uniform(0.0, 2.0 * math.pi))
            m_lat = math.radians(float(rng.uniform(-50.0, 50.0)))
            m_rad = math.radians(float(rng.uniform(14.0, 28.0)))
            cos_d = np.clip(
                sin_lat * math.sin(m_lat) + cos_lat * math.cos(m_lat) * np.cos(lon_r - m_lon),
                -1.0,
                1.0,
            )
            mask = np.arccos(cos_d) < m_rad
        else:
            mask = np.zeros(lon_deg.shape, dtype=bool)
        return field.astype(np.float64), mask

    raise ValueError(f"Unknown physical_class: {physical_class!r}")


def _compute_pre_execution_field_features(
    vals_in: np.ndarray,
    lat_in: np.ndarray,
    nominal_spacing_km: float,
) -> dict[str, float]:
    """Compute strictly pre-execution input-field features without touching reference truth.

    Args:
        vals_in: 1-D input HEALPix array (may contain NaNs).
        lat_in: 1-D input pixel latitudes in degrees.
        nominal_spacing_km: Nominal HEALPix cell spacing in km.

    Returns:
        Dictionary with ``gradient_p95`` (units/km), ``mask_fraction``,
        ``zero_fraction``, and ``polar_energy_fraction``.
    """
    finite = np.isfinite(vals_in)
    mask_fraction = float(1.0 - np.mean(finite))
    if not np.any(finite):
        return {
            "gradient_p95": 0.0,
            "mask_fraction": mask_fraction,
            "zero_fraction": 0.0,
            "polar_energy_fraction": 0.0,
        }

    finite_vals = vals_in[finite]
    zero_fraction = float(np.mean(np.abs(finite_vals) <= 1e-12))

    # Local first-difference gradient proxy along ordered neighbors (strictly pre-execution)
    diffs = np.abs(np.diff(vals_in))
    finite_diffs = diffs[np.isfinite(diffs)]
    grad_p95 = (
        float(np.percentile(finite_diffs, 95)) / max(nominal_spacing_km, 1e-6)
        if finite_diffs.size > 0
        else 0.0
    )

    centered = finite_vals - float(np.mean(finite_vals))
    total_energy = float(np.sum(centered**2))
    polar_mask = finite & (np.abs(lat_in) >= 60.0)
    if total_energy > 1e-18 and np.any(polar_mask):
        polar_centered = vals_in[polar_mask] - float(np.mean(finite_vals))
        polar_energy_fraction = float(np.sum(polar_centered**2) / total_energy)
    else:
        polar_energy_fraction = 0.0

    return {
        "gradient_p95": grad_p95,
        "mask_fraction": mask_fraction,
        "zero_fraction": zero_fraction,
        "polar_energy_fraction": polar_energy_fraction,
    }


def _relative_integral_defect(
    vals_in: np.ndarray,
    vals_out: np.ndarray,
    nside_in: int,
    nside_out: int,
) -> float:
    """Compute exact-area global integral conservation defect between finite cells."""
    fin_in = np.isfinite(vals_in)
    fin_out = np.isfinite(vals_out)
    int_in = float(np.sum(vals_in[fin_in]) * cell_area_sr(nside_in)) if np.any(fin_in) else 0.0
    int_out = float(np.sum(vals_out[fin_out]) * cell_area_sr(nside_out)) if np.any(fin_out) else 0.0
    if int_in == 0.0 and int_out == 0.0:
        return 0.0
    return abs(int_out - int_in) / max(abs(int_in), 1e-30)


def _compute_nrmse(pred: np.ndarray, truth: np.ndarray) -> float:
    """Compute normalized RMSE ``RMSE / std(truth)`` over mutually finite target pixels."""
    valid = np.isfinite(pred) & np.isfinite(truth)
    if not np.any(valid):
        return 1.0
    diff = pred[valid] - truth[valid]
    rmse = float(np.sqrt(np.mean(diff * diff)))
    scale = float(np.std(truth[valid]))
    return rmse / max(scale, 1e-6)


def generate_healpix_estate(
    specs: Sequence[FamilySpec],
    *,
    cache: _GeometryCache | None = None,
) -> pd.DataFrame:
    """Generate the full HEALPix estate DataFrame evaluating all 4 operators per family.

    Args:
        specs: Sequence of disjoint :class:`FamilySpec` configurations.
        cache: Optional shared :class:`_GeometryCache`.

    Returns:
        ``pandas.DataFrame`` with ``4 * len(specs)`` rows containing pre-execution
        features and realized operator error/conservation metrics.
    """
    geom = cache if cache is not None else _GeometryCache()
    rows: list[dict[str, Any]] = []

    for spec in specs:
        lon_in, lat_in = geom.coords(spec.nside_in, spec.ordering)
        lon_out, lat_out = geom.coords(spec.nside_out, spec.ordering)
        nside_ref = min(64, max(spec.nside_in, spec.nside_out) * 2)
        lon_ref, lat_ref = geom.coords(nside_ref, spec.ordering)

        # Draw identical analytic parameters for input (nodal) and supersampled target truth
        rng_in = np.random.default_rng(spec.seed)
        raw_in, mask_in = evaluate_analytic_spherical_field(
            lon_in, lat_in, physical_class=spec.physical_class, rng=rng_in
        )
        vals_in = np.where(mask_in, np.nan, raw_in)

        rng_ref = np.random.default_rng(spec.seed)
        raw_ref, mask_ref = evaluate_analytic_spherical_field(
            lon_ref, lat_ref, physical_class=spec.physical_class, rng=rng_ref
        )
        vals_ref = np.where(mask_ref, np.nan, raw_ref)
        truth_out = ud_grade(
            vals_ref, nside_ref, spec.nside_out, ordering=spec.ordering, extensive=False
        )

        topo = geom.topology(spec.nside_in, spec.ordering)
        cell_area_km2 = float(topo["cell_area_km2"])
        nominal_spacing_km = float(topo["nominal_spacing_km"])
        polar_chordal_defect_frac = float(topo["polar_chordal_defect_frac"])
        resolution_ratio = float(spec.nside_in) / float(spec.nside_out)
        field_feats = _compute_pre_execution_field_features(vals_in, lat_in, nominal_spacing_km)

        # Evaluate all 4 operator policies
        pred_ud = ud_grade(
            vals_in, spec.nside_in, spec.nside_out, ordering=spec.ordering, extensive=False
        )
        pred_bil = bilinear_healpix(
            vals_in, spec.nside_in, lat_out, lon_out, ordering=spec.ordering
        )
        res_chordal = healpix_conservative(
            vals_in, spec.nside_in, spec.nside_out, ordering=spec.ordering, densify_steps=1
        )
        res_densified = healpix_conservative(
            vals_in, spec.nside_in, spec.nside_out, ordering=spec.ordering, densify_steps=8
        )

        op_outputs: tuple[tuple[str, np.ndarray, float, float], ...] = (
            (
                "ud_grade",
                pred_ud,
                _relative_integral_defect(vals_in, pred_ud, spec.nside_in, spec.nside_out),
                0.0,
            ),
            (
                "bilinear_healpix",
                pred_bil,
                _relative_integral_defect(vals_in, pred_bil, spec.nside_in, spec.nside_out),
                0.0,
            ),
            (
                "healpix_conservative_chordal",
                res_chordal.values,
                float(res_chordal.conservation_defect_rel),
                float(res_chordal.chordal_area_defect_frac),
            ),
            (
                "healpix_conservative_densified",
                res_densified.values,
                float(res_densified.conservation_defect_rel),
                float(res_densified.chordal_area_defect_frac),
            ),
        )

        for op_name, pred_vals, cons_defect, op_chordal_defect in op_outputs:
            rows.append(
                {
                    "family": spec.family,
                    "split": spec.split,
                    "regime": "healpix",
                    "nside_in": spec.nside_in,
                    "nside_out": spec.nside_out,
                    "ordering": spec.ordering,
                    "physical_class": spec.physical_class,
                    "operator": op_name,
                    "resolution_ratio": resolution_ratio,
                    "is_coarsening": int(spec.nside_in > spec.nside_out),
                    "ordering_nested": int(spec.ordering == "NESTED"),
                    "cell_area_km2": cell_area_km2,
                    "nominal_spacing_km": nominal_spacing_km,
                    "polar_chordal_defect_frac": polar_chordal_defect_frac,
                    "operator_chordal_defect_frac": op_chordal_defect,
                    "gradient_p95": field_feats["gradient_p95"],
                    "mask_fraction": field_feats["mask_fraction"],
                    "zero_fraction": field_feats["zero_fraction"],
                    "polar_energy_fraction": field_feats["polar_energy_fraction"],
                    "nrmse": _compute_nrmse(pred_vals, truth_out),
                    "conservation_defect_rel": cons_defect,
                }
            )

    return pd.DataFrame(rows)


def build_feature_matrix(
    df: pd.DataFrame,
    feature_columns: Sequence[str] = MODEL_FEATURE_COLUMNS,
) -> np.ndarray:
    """Build the strictly ordered float64 pre-execution design matrix for advisor models.

    Args:
        df: Estate DataFrame containing raw pre-execution columns.
        feature_columns: Ordered feature names matching model training order.

    Returns:
        2-D ``float64`` array of shape ``(len(df), len(feature_columns))``.
    """
    derived: dict[str, np.ndarray] = {
        "class_smooth_intensive": (df["physical_class"] == "smooth_intensive").astype(float).values,
        "class_flux_extensive": (df["physical_class"] == "flux_extensive").astype(float).values,
        "class_sharp_front": (df["physical_class"] == "sharp_front").astype(float).values,
        "op_ud_grade": (df["operator"] == "ud_grade").astype(float).values,
        "op_bilinear_healpix": (df["operator"] == "bilinear_healpix").astype(float).values,
        "op_conservative_chordal": (
            df["operator"] == "healpix_conservative_chordal"
        ).astype(float).values,
        "op_conservative_densified": (
            df["operator"] == "healpix_conservative_densified"
        ).astype(float).values,
    }
    cols: list[np.ndarray] = []
    for name in feature_columns:
        if name in derived:
            cols.append(derived[name])
        else:
            cols.append(df[name].to_numpy(dtype=np.float64))
    return np.column_stack(cols).astype(np.float64)


def fit_quantile_ensemble(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    seeds: Sequence[int] = ENSEMBLE_SEEDS,
    smoke: bool = False,
) -> dict[float, list[GradientBoostingRegressor]]:
    """Fit a multi-seed scikit-learn ``GradientBoostingRegressor`` quantile ensemble.

    Args:
        x_train: Training feature matrix of shape ``(n_train, n_features)``.
        y_train: Training NRMSE target vector of shape ``(n_train,)``.
        seeds: Random seeds for ensemble members.
        smoke: Use compact tree counts when ``True`` for fast smoke tests.

    Returns:
        Mapping of quantile level ``q in (0.10, 0.50, 0.90)`` to list of fitted
        ``GradientBoostingRegressor`` models.
    """
    n_estimators = 40 if smoke else 120
    max_depth = 3
    models: dict[float, list[GradientBoostingRegressor]] = {}
    for q_level in QUANTILES:
        seed_models: list[GradientBoostingRegressor] = []
        for seed in seeds:
            est = GradientBoostingRegressor(
                loss="quantile",
                alpha=q_level,
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=0.06,
                subsample=0.85,
                random_state=seed,
            )
            est.fit(x_train, y_train)
            seed_models.append(est)
        models[q_level] = seed_models
    return models


def predict_quantile_ensemble(
    models: dict[float, list[GradientBoostingRegressor]],
    x_eval: np.ndarray,
) -> dict[str, np.ndarray]:
    """Predict Chernozhukov-rearranged quantile ensemble means and epistemic spread.

    Args:
        models: Fitted multi-seed quantile ensemble from :func:`fit_quantile_ensemble`.
        x_eval: Evaluation feature matrix.

    Returns:
        Dictionary with ``q10``, ``q50``, ``q90`` (monotone, non-negative) and
        ``q50_std`` (across-seed standard deviation).
    """
    raw_means: list[np.ndarray] = []
    q50_seed_preds: list[np.ndarray] = []
    for q_level in QUANTILES:
        per_seed = np.vstack([m.predict(x_eval) for m in models[q_level]])
        raw_means.append(np.mean(per_seed, axis=0))
        if abs(q_level - 0.50) < 1e-9:
            q50_seed_preds = list(per_seed)

    stacked = np.column_stack(raw_means)
    rearranged = np.clip(np.sort(stacked, axis=1), 0.0, None)
    q50_std = np.std(np.vstack(q50_seed_preds), axis=0) if len(q50_seed_preds) > 1 else np.zeros(
        x_eval.shape[0], dtype=np.float64
    )
    return {
        "q10": rearranged[:, 0],
        "q50": rearranged[:, 1],
        "q90": rearranged[:, 2],
        "q50_std": q50_std,
    }


def calibrate_split_cqr(
    y_cal: np.ndarray,
    q90_cal: np.ndarray,
    *,
    alpha: float = CQR_ALPHA,
) -> float:
    """Calibrate one-sided Split CQR upper offset strictly on the calibration split.

    Args:
        y_cal: Observed calibration NRMSE values.
        q90_cal: Uncalibrated ``q90`` predictions on calibration rows.
        alpha: Target miscoverage rate (default ``0.10``).

    Returns:
        Finite-sample conformal offset ``cqr_upper_offset`` (dimensionless).
    """
    n_cal = int(y_cal.size)
    if n_cal == 0:
        raise ValueError("Calibration split must be non-empty")
    scores = np.asarray(y_cal, dtype=np.float64) - np.asarray(q90_cal, dtype=np.float64)
    q_level = min(1.0, math.ceil((1.0 - alpha) * (n_cal + 1)) / float(n_cal))
    return float(np.quantile(scores, q_level, method="higher"))


def fit_h4_mahalanobis_envelope(x_train: np.ndarray, *, quantile: float = 0.99) -> dict[str, Any]:
    """Fit a regularized Mahalanobis H4 applicability envelope strictly on training data."""
    mean = np.mean(x_train, axis=0)
    cov = np.cov(x_train, rowvar=False)
    reg_cov = cov + 1e-5 * np.eye(x_train.shape[1], dtype=np.float64)
    precision = np.linalg.inv(reg_cov)
    delta = x_train - mean
    dist_sq = np.einsum("ij,jk,ik->i", delta, precision, delta)
    threshold = float(np.quantile(dist_sq, quantile))
    return {
        "method": "mahalanobis_sq",
        "mean": [float(v) for v in mean.tolist()],
        "precision_matrix": [[float(c) for c in row] for row in precision.tolist()],
        "threshold": threshold,
        "train_quantile": quantile,
    }


def _select_constrained_operator(family_df: pd.DataFrame) -> pd.Series:
    """Select the physics-admissible operator minimizing predicted ``q50`` for one family.

    Physics constraints:
    - ``healpix_conservative_chordal`` (``densify_steps=1``) is excluded due to its
      known ~10% polar-cap chordal area defect.
    - For ``flux_extensive`` fields, conservation is required so non-conservative
      ``bilinear_healpix`` is excluded.
    """
    physical_class = str(family_df["physical_class"].iloc[0])
    if physical_class == "flux_extensive":
        admissible = family_df[
            family_df["operator"].isin(("ud_grade", "healpix_conservative_densified"))
        ]
    else:
        admissible = family_df[family_df["operator"] != "healpix_conservative_chordal"]
    ordered = admissible.sort_values(by=["q50", "cqr_upper", "operator"], kind="mergesort")
    return ordered.iloc[0]


def _family_clustered_bootstrap_gain(
    gains_by_family: np.ndarray,
    baseline_nrmse_by_family: np.ndarray,
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float | int]:
    """Compute family-clustered block-bootstrap H1 routing gain and one-sided p-value.

    Args:
        gains_by_family: 1-D array ``nrmse_baseline - nrmse_advisor`` per family.
        baseline_nrmse_by_family: 1-D array of baseline NRMSE per family.
        n_resamples: Number of bootstrap resamples.
        seed: Deterministic RNG seed.

    Returns:
        Dictionary with ``n_families``, ``mean_gain``, ``rel_gain_pct``,
        ``ci95_low``, ``ci95_high``, and exact one-sided ``p_value``.
    """
    n_fam = int(gains_by_family.size)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_fam, size=(n_resamples, n_fam))
    boot_means = np.mean(gains_by_family[idx], axis=1)
    mean_gain = float(np.mean(gains_by_family))
    base_mean = float(np.mean(baseline_nrmse_by_family))
    rel_gain_pct = (100.0 * mean_gain / max(base_mean, 1e-12)) if base_mean > 0.0 else 0.0
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    # Exact conservative one-sided bootstrap p-value for H1: mean_gain > 0
    p_value = float((1 + int(np.sum(boot_means <= 0.0))) / (n_resamples + 1))
    return {
        "n_families": n_fam,
        "baseline_mean_nrmse": base_mean,
        "mean_gain": mean_gain,
        "rel_gain_pct": rel_gain_pct,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "p_value": p_value,
    }


def _family_clustered_bootstrap_coverage(
    conf_df: pd.DataFrame,
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED + 7,
) -> dict[str, Any]:
    """Compute empirical Split CQR coverage and family-clustered 95% CI on confirmatory split."""
    covered = (conf_df["nrmse"] <= conf_df["cqr_upper"]).astype(np.float64)
    fam_cov = covered.groupby(conf_df["family"]).mean().to_numpy(dtype=np.float64)
    n_fam = int(fam_cov.size)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_fam, size=(n_resamples, n_fam))
    boot_cov = np.mean(fam_cov[idx], axis=1)
    ci_low, ci_high = np.percentile(boot_cov, [2.5, 97.5])
    by_class = {
        str(cls): float(np.mean(grp["nrmse"] <= grp["cqr_upper"]))
        for cls, grp in conf_df.groupby("physical_class")
    }
    emp_cov = float(np.mean(covered))
    return {
        "target_nominal": 1.0 - CQR_ALPHA,
        "floor": CQR_COVERAGE_FLOOR,
        "empirical_coverage": emp_cov,
        "passes_floor": bool(emp_cov >= CQR_COVERAGE_FLOOR),
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "by_physical_class": by_class,
    }


def _load_natural_earth_coastlines(geojson_path: Path) -> list[np.ndarray]:
    """Load Natural Earth 1:50m coastline polylines in degrees ``(lon in [-180, 180], lat)``."""
    if not geojson_path.is_file():
        return []
    data = json.loads(geojson_path.read_text(encoding="utf-8"))
    lines: list[np.ndarray] = []
    for feat in data.get("features", []):
        geom = feat.get("geometry") or {}
        gtype = geom.get("type")
        coords = geom.get("coordinates") or []
        if gtype == "LineString" and len(coords) >= 2:
            lines.append(np.asarray(coords, dtype=np.float64))
        elif gtype == "MultiLineString":
            for part in coords:
                if len(part) >= 2:
                    lines.append(np.asarray(part, dtype=np.float64))
    return lines


def _plot_coastlines_mollweide(ax: Any, coastlines: list[np.ndarray]) -> None:
    """Overlay Natural Earth coastlines on Mollweide axes without antimeridian wrap."""
    segments: list[np.ndarray] = []
    for line in coastlines:
        lons = line[:, 0]
        lats = line[:, 1]
        # Split at antimeridian jumps so Mollweide never draws horizontal streaks
        jumps = np.flatnonzero(np.abs(np.diff(lons)) > 180.0)
        starts = np.concatenate(([0], jumps + 1))
        ends = np.concatenate((jumps + 1, [len(lons)]))
        for start, end in zip(starts, ends, strict=True):
            if end - start >= 2:
                seg = np.column_stack([np.radians(lons[start:end]), np.radians(lats[start:end])])
                segments.append(seg)
    if segments:
        lc = LineCollection(segments, colors="#1e293b", linewidths=0.45, alpha=0.75, zorder=4)
        ax.add_collection(lc)


def generate_healpix_figure(
    estate_df: pd.DataFrame,
    conf_advisor_nrmse: float,
    figure_path: Path,
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    """Render the publication-quality Wave 2A HEALPix Mollweide + Chordal Defect figure.

    Produces a 3-panel 160-DPI figure:
    - **Panel A (top, wide)**: Mollweide projection of a spherical storm + harmonic
      field on HEALPix ``nside=16`` (3,072 equal-area cells) with Natural Earth
      coastlines (when available) or clean lat/lon graticule.
    - **Panel B (bottom-left)**: Polar-cap chordal area defect curve across
      ``densify_steps in (1, 2, 4, 8, 16)`` for ``nside in (8, 16, 32)``, highlighting
      the analytical ``1 - 2*sqrt(2)/pi ≈ 9.97%`` chordal defect vs. ``densify_steps=8``.
    - **Panel C (bottom-right)**: Mean NRMSE by operator policy on the held-out
      confirmatory split (coarsening vs. refinement) compared to the TerraRoute
      constrained advisor.

    Args:
        estate_df: Full estate DataFrame (with confirmatory split evaluated).
        conf_advisor_nrmse: Held-out confirmatory mean NRMSE of the TerraRoute advisor.
        figure_path: Output PNG path.

    Returns:
        Dictionary summarizing the chordal defect curve values plotted in Panel B.
    """
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(13.5, 9.2), dpi=72 if smoke else FIGURE_DPI, facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.34, wspace=0.25)

    # Panel A: Mollweide projection of HEALPix storm + spherical harmonic field
    ax_map = fig.add_subplot(gs[0, :], projection="mollweide")
    nside_map = 8 if smoke else 16
    pix_map = np.arange(nside2npix(nside_map), dtype=np.int64)
    lon_deg, lat_deg = pix2ang(nside_map, pix_map, ordering="NESTED")
    rng_map = np.random.default_rng(2027055)
    storm_vals, _ = evaluate_analytic_spherical_field(
        lon_deg, lat_deg, physical_class="flux_extensive", rng=rng_map
    )
    harm_vals, _ = evaluate_analytic_spherical_field(
        lon_deg, lat_deg, physical_class="smooth_intensive", rng=np.random.default_rng(2027056)
    )
    combined_field = storm_vals + 0.35 * (harm_vals - float(np.mean(harm_vals)))
    lon_wrapped = ((lon_deg + 180.0) % 360.0) - 180.0
    sc = ax_map.scatter(
        np.radians(lon_wrapped),
        np.radians(lat_deg),
        c=combined_field,
        s=15.0,
        cmap="turbo",
        marker="h",
        edgecolors="none",
        zorder=2,
    )
    coastlines = (
        []
        if smoke
        else _load_natural_earth_coastlines(
            REPO_ROOT / "data" / "reference" / "ne_50m_coastline.geojson"
        )
    )
    _plot_coastlines_mollweide(ax_map, coastlines)
    ax_map.grid(True, linestyle="--", linewidth=0.5, alpha=0.55, color="#475569")
    cbar = fig.colorbar(sc, ax=ax_map, orientation="horizontal", pad=0.07, shrink=0.68, aspect=36)
    cbar.set_label("Spherical Storm + Harmonic Intensity (analytic units)", fontsize=9.5)
    ax_map.set_title(
        "A. HEALPix Equal-Area Spherical Field (nside=16, 3,072 cells, Mollweide + Natural Earth)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )

    # Panel B: Polar-cap chordal area defect curve across densify_steps
    ax_def = fig.add_subplot(gs[1, 0])
    steps = (1, 4, 8) if smoke else (1, 2, 4, 8, 16)
    nsides_curve = (4, 8) if smoke else (8, 16, 32)
    curve_summary: dict[str, dict[str, float]] = {}
    colors = {4: "#0284c7", 8: "#0284c7", 16: "#7c3aed", 32: "#0f766e"}
    markers = {4: "o", 8: "o", 16: "s", 32: "^"}
    for nside_val in nsides_curve:
        exact_sr = cell_area_sr(nside_val)
        defects_pct: list[float] = []
        for s_val in steps:
            areas = pixel_polygon_areas_sr(nside_val, ordering="NESTED", densify_steps=s_val)
            max_def = float(np.max(np.abs(areas - exact_sr) / exact_sr))
            defects_pct.append(100.0 * max_def)
        curve_summary[f"nside_{nside_val}"] = {
            f"S{s_val}": round(d_pct / 100.0, 6)
            for s_val, d_pct in zip(steps, defects_pct, strict=True)
        }
        ax_def.plot(
            steps,
            defects_pct,
            marker=markers[nside_val],
            linewidth=2.0,
            color=colors[nside_val],
            label=f"nside={nside_val}",
        )
    analytic_pct = 100.0 * (1.0 - (2.0 * math.sqrt(2.0)) / math.pi)
    ax_def.axhline(
        analytic_pct,
        color="#dc2626",
        linestyle="--",
        linewidth=1.3,
        label=f"Analytic 4-vertex chordal ({analytic_pct:.2f}%)",
    )
    ax_def.set_xscale("log", base=2)
    ax_def.set_yscale("log")
    ax_def.set_xticks(steps)
    ax_def.set_xticklabels([str(s) for s in steps])
    ax_def.set_xlabel("Boundary Densification Segments per Edge (densify_steps)", fontsize=9.5)
    ax_def.set_ylabel("Max Polar-Cap Area Defect (%)", fontsize=9.5)
    ax_def.set_title(
        "B. Polar-Cap Chordal Area Defect (S=1 vs. S=8 Densified)",
        fontsize=11.0,
        fontweight="bold",
    )
    ax_def.grid(True, which="both", linestyle=":", alpha=0.55)
    ax_def.legend(fontsize=8.3, loc="upper right", frameon=True)

    # Panel C: Held-out confirmatory NRMSE by operator policy
    ax_op = fig.add_subplot(gs[1, 1])
    conf_df = estate_df[estate_df["split"] == "confirmatory"]
    op_labels = [
        ("ud_grade", "ud_grade\n(fixed)"),
        ("bilinear_healpix", "bilinear\n(fixed)"),
        ("healpix_conservative_chordal", "cons.\n(S=1)"),
        ("healpix_conservative_densified", "cons.\n(S=8)"),
    ]
    means_all = [
        float(conf_df.loc[conf_df["operator"] == op, "nrmse"].mean()) for op, _ in op_labels
    ]
    means_all.append(conf_advisor_nrmse)
    labels = [lbl for _, lbl in op_labels] + ["TerraRoute\nAdvisor"]
    bar_colors = ["#64748b", "#f59e0b", "#ef4444", "#0284c7", "#16a34a"]
    bars = ax_op.bar(np.arange(len(labels)), means_all, color=bar_colors, width=0.62, alpha=0.92)
    for bar, val in zip(bars, means_all, strict=True):
        ax_op.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(means_all) * 0.02,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax_op.set_xticks(np.arange(len(labels)))
    ax_op.set_xticklabels(labels, fontsize=8.8)
    ax_op.set_ylabel("Held-Out Confirmatory Mean NRMSE", fontsize=9.5)
    ax_op.set_ylim(0.0, max(means_all) * 1.18)
    ax_op.set_title(
        "C. Held-Out Confirmatory NRMSE by Operator vs. Advisor",
        fontsize=11.0,
        fontweight="bold",
    )
    ax_op.grid(True, axis="y", linestyle=":", alpha=0.55)

    fig.suptitle(
        "TerraRoute Wave 2A: Pure-MIT HEALPix Spherical Regridding & Confirmatory Verification",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )
    fig.savefig(figure_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return curve_summary


def _repo_relative_str(path: Path) -> str:
    """Return a clean POSIX repository-relative path with no absolute host prefix."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def run_experiment(
    *,
    output_dir: Path,
    figure_path: Path,
    record_path: Path,
    smoke: bool = False,
) -> dict[str, Any]:
    """Execute the end-to-end Wave 2A HEALPix estate, training, and confirmatory pipeline.

    Args:
        output_dir: Scratch/output directory for estate parquet, validation scored
            parquet, and ``advisor_bundle/``.
        figure_path: Destination PNG path for ``eda_map_healpix.png``.
        record_path: Destination JSON path for ``wave2_healpix_record.json`` (also
            writes ``<record_path>.sha256``).
        smoke: When ``True``, runs a fast 24-family smoke configuration; otherwise
            executes the full 300-family confirmatory experiment.

    Returns:
        The locked confirmatory record dictionary written to ``record_path``.
    """
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    record_path.parent.mkdir(parents=True, exist_ok=True)

    counts = SMOKE_SPLIT_COUNTS if smoke else FULL_SPLIT_COUNTS
    specs = build_family_specs(counts, smoke=smoke)
    logger.info(
        "Generating HEALPix spherical estate",
        extra={
            "event": "wave2_healpix_estate_start",
            "mode": "smoke" if smoke else "full",
            "total_families": counts.total,
        },
    )

    estate_df = generate_healpix_estate(specs)
    estate_path = output_dir / "healpix_estate.parquet"
    estate_df.to_parquet(estate_path, index=False)

    # Verify strict disjointness across splits fail-closed
    split_sets = {
        split: set(grp["family"].unique()) for split, grp in estate_df.groupby("split")
    }
    split_names = sorted(split_sets)
    for idx, left in enumerate(split_names):
        for right in split_names[idx + 1 :]:
            if split_sets[left] & split_sets[right]:
                raise RuntimeError(f"Family leakage detected between {left} and {right}")

    train_df = estate_df[estate_df["split"] == "train"].reset_index(drop=True)
    val_df = estate_df[estate_df["split"] == "validation"].reset_index(drop=True)
    cal_df = estate_df[estate_df["split"] == "calibration"].reset_index(drop=True)
    conf_df = estate_df[estate_df["split"] == "confirmatory"].reset_index(drop=True)

    x_train = build_feature_matrix(train_df)
    y_train = train_df["nrmse"].to_numpy(dtype=np.float64)
    x_val = build_feature_matrix(val_df)
    x_cal = build_feature_matrix(cal_df)
    y_cal = cal_df["nrmse"].to_numpy(dtype=np.float64)
    x_conf = build_feature_matrix(conf_df)

    # 1. Train 3-seed GBDT quantile ensemble strictly on train
    ensemble = fit_quantile_ensemble(x_train, y_train, smoke=smoke)
    cal_preds = predict_quantile_ensemble(ensemble, x_cal)
    cqr_offset = calibrate_split_cqr(y_cal, cal_preds["q90"], alpha=CQR_ALPHA)

    # 2. Export & SHA-256 verify terraroute.advisor.v1 zero-pickle bundle (primary seed)
    primary_models = {q: ensemble[q][0] for q in QUANTILES}
    primary_cal_q90 = np.clip(primary_models[0.90].predict(x_cal), 0.0, None)
    bundle_cqr_offset = calibrate_split_cqr(y_cal, primary_cal_q90, alpha=CQR_ALPHA)
    h4_envelope = fit_h4_mahalanobis_envelope(x_train)
    bundle_dir = output_dir / "advisor_bundle"
    manifest = export_advisor_v1_bundle(
        quantile_models=primary_models,
        feature_names=MODEL_FEATURE_COLUMNS,
        conformal_offsets={
            "cqr_upper_offset": bundle_cqr_offset,
            "ensemble_cqr_upper_offset": cqr_offset,
        },
        h4_envelope=h4_envelope,
        output_dir=bundle_dir,
        model_name="terraroute-wave2-healpix-v1",
        export_onnx=False,
    )
    verified_bundle = load_and_verify_advisor_v1_bundle(bundle_dir)
    bundle_conf_raw = verified_bundle.predict_quantiles(x_conf)
    sklearn_conf_raw = np.column_stack([primary_models[q].predict(x_conf) for q in QUANTILES])
    bundle_max_abs_diff = float(np.max(np.abs(bundle_conf_raw - sklearn_conf_raw)))
    if bundle_max_abs_diff > 1e-9:
        raise RuntimeError(f"Advisor bundle reload parity violated: max_diff={bundle_max_abs_diff}")
    bundle_conf_cal = verified_bundle.predict_calibrated(x_conf)

    # 3. Score validation split for Leon Shpaner model-metrics diagnostics
    val_preds = predict_quantile_ensemble(ensemble, x_val)
    tau_high = float(np.quantile(y_train, 0.75))
    y_train_high = (y_train >= tau_high).astype(np.int64)
    baseline_clf = LogisticRegression(random_state=ENSEMBLE_SEEDS[0])
    baseline_clf.fit(train_df[["resolution_ratio"]].to_numpy(dtype=np.float64), y_train_high)
    p_baseline_res = baseline_clf.predict_proba(
        val_df[["resolution_ratio"]].to_numpy(dtype=np.float64)
    )[:, 1]

    val_sigma = np.maximum((val_preds["q90"] - val_preds["q10"]) / 2.563103, 1e-4)
    p_high_err = np.clip(ndtr((val_preds["q50"] - tau_high) / val_sigma), 1e-6, 1.0 - 1e-6)
    val_cqr_upper = np.maximum(val_preds["q90"], np.clip(val_preds["q90"] + cqr_offset, 0.0, None))
    p_exceed_q90 = np.clip(
        0.10 + 0.30 * (val_preds["q50_std"] / np.maximum(val_preds["q90"], 1e-3)),
        0.01,
        0.95,
    )

    val_scored = val_df[
        [
            "split",
            "regime",
            "family",
            "operator",
            "physical_class",
            "nside_in",
            "nside_out",
            "ordering",
            "resolution_ratio",
            "gradient_p95",
            "conservation_defect_rel",
            "nrmse",
        ]
    ].copy()
    val_scored["q10"] = val_preds["q10"]
    val_scored["q50"] = val_preds["q50"]
    val_scored["q90"] = val_preds["q90"]
    val_scored["cqr_upper"] = val_cqr_upper
    val_scored["y_high_err"] = (val_scored["nrmse"].to_numpy() >= tau_high).astype(np.int64)
    val_scored["p_high_err"] = p_high_err
    val_scored["p_baseline_res"] = np.clip(p_baseline_res, 1e-6, 1.0 - 1e-6)
    val_scored["y_exceed_q90"] = (
        val_scored["nrmse"].to_numpy() > val_preds["q90"]
    ).astype(np.int64)
    val_scored["p_exceed_q90"] = p_exceed_q90
    val_scored_path = output_dir / "healpix_validation_scored.parquet"
    val_scored.to_parquet(val_scored_path, index=False)

    # 4. Evaluate held-out confirmatory split (H1 routing gain + H2 Split CQR + chordal defect)
    conf_preds = predict_quantile_ensemble(ensemble, x_conf)
    conf_scored = conf_df.copy()
    conf_scored["q10"] = conf_preds["q10"]
    conf_scored["q50"] = conf_preds["q50"]
    conf_scored["q90"] = conf_preds["q90"]
    conf_scored["cqr_upper"] = np.maximum(
        conf_preds["q90"], np.clip(conf_preds["q90"] + cqr_offset, 0.0, None)
    )

    chosen_rows = [
        _select_constrained_operator(grp)
        for _, grp in conf_scored.groupby("family", sort=True)
    ]
    chosen_df = pd.DataFrame(chosen_rows).set_index("family")
    ud_by_fam = (
        conf_scored[conf_scored["operator"] == "ud_grade"]
        .set_index("family")["nrmse"]
        .reindex(chosen_df.index)
    )
    bil_by_fam = (
        conf_scored[conf_scored["operator"] == "bilinear_healpix"]
        .set_index("family")["nrmse"]
        .reindex(chosen_df.index)
    )
    advisor_nrmse = chosen_df["nrmse"].to_numpy(dtype=np.float64)
    ud_nrmse = ud_by_fam.to_numpy(dtype=np.float64)
    bil_nrmse = bil_by_fam.to_numpy(dtype=np.float64)

    h1_vs_ud = _family_clustered_bootstrap_gain(ud_nrmse - advisor_nrmse, ud_nrmse)
    h1_vs_bil = _family_clustered_bootstrap_gain(
        bil_nrmse - advisor_nrmse, bil_nrmse, seed=BOOTSTRAP_SEED + 1
    )
    h2_cqr = _family_clustered_bootstrap_coverage(conf_scored)
    bundle_cqr_cov = float(np.mean(conf_df["nrmse"].to_numpy() <= bundle_conf_cal["cqr_upper"]))

    chordal_rows = conf_df[conf_df["operator"] == "healpix_conservative_chordal"]
    densified_rows = conf_df[conf_df["operator"] == "healpix_conservative_densified"]
    chordal_max_def = float(chordal_rows["operator_chordal_defect_frac"].max())
    densified_max_def = float(densified_rows["operator_chordal_defect_frac"].max())
    defect_reduction = chordal_max_def / max(densified_max_def, 1e-12)

    # 5. Render publication figure
    curve_summary = generate_healpix_figure(
        estate_df,
        conf_advisor_nrmse=float(np.mean(advisor_nrmse)),
        figure_path=figure_path,
        smoke=smoke,
    )

    elapsed_sec = round(time.perf_counter() - t0, 3)
    record: dict[str, Any] = {
        "schema_version": RECORD_SCHEMA_VERSION,
        "generated_utc": datetime.now(tz=UTC).isoformat(),
        "mode": "smoke" if smoke else "full",
        "elapsed_seconds": elapsed_sec,
        "license_isolation": {"gpl_healpy_imported": False},
        "splits": {
            "counts": {
                "train": counts.train,
                "validation": counts.validation,
                "calibration": counts.calibration,
                "confirmatory": counts.confirmatory,
                "total_families": counts.total,
                "total_rows": int(len(estate_df)),
            },
            "disjoint_verified": True,
        },
        "validation_summary": {
            "n_families": int(val_scored["family"].nunique()),
            "n_rows": int(len(val_scored)),
            "tau_high_train_q75": tau_high,
            "mean_nrmse": float(val_scored["nrmse"].mean()),
        },
        "h1_routing_confirmatory": {
            "advisor_mean_nrmse": float(np.mean(advisor_nrmse)),
            "advisor_operator_counts": {
                str(k): int(v) for k, v in chosen_df["operator"].value_counts().items()
            },
            "vs_fixed_ud_grade": h1_vs_ud,
            "vs_fixed_bilinear_healpix": h1_vs_bil,
        },
        "h2_split_cqr_confirmatory": {
            **h2_cqr,
            "cqr_upper_offset": cqr_offset,
            "bundle_cqr_upper_offset": bundle_cqr_offset,
            "bundle_empirical_coverage": bundle_cqr_cov,
        },
        "polar_chordal_defect": {
            "analytic_4vertex_defect_frac": float(1.0 - (2.0 * math.sqrt(2.0)) / math.pi),
            "chordal_densify_1_max_defect_frac": chordal_max_def,
            "densified_8_max_defect_frac": densified_max_def,
            "defect_reduction_factor": defect_reduction,
            "mean_conservation_defect_chordal": float(
                chordal_rows["conservation_defect_rel"].mean()
            ),
            "mean_conservation_defect_densified": float(
                densified_rows["conservation_defect_rel"].mean()
            ),
            "by_nside_and_steps": curve_summary,
        },
        "advisor_bundle": {
            "schema_version": manifest.schema_version,
            "model_name": manifest.model_name,
            "manifest_sha256": manifest.sha256_digest,
            "model_spec_sha256": manifest.model_spec_sha256,
            "reload_max_abs_diff": bundle_max_abs_diff,
            "confirmatory_in_envelope_frac": float(np.mean(bundle_conf_cal["in_envelope"])),
        },
        "artifacts": {
            "figure_relpath": _repo_relative_str(figure_path),
            "record_relpath": _repo_relative_str(record_path),
            "gcs_estate_prefix": "gs://av-terraroute-wave1-data/estates/wave2-healpix/",
            "gcs_confirmatory_prefix": (
                "gs://av-terraroute-wave1-confirmatory/wave2-healpix/"
            ),
        },
    }

    canonical_json = json.dumps(record, indent=2, sort_keys=True) + "\n"
    forbidden_host_prefix = "/" + "Users/"
    if forbidden_host_prefix in canonical_json:
        raise RuntimeError("Refusing to write confirmatory record containing absolute host path")
    record_bytes = canonical_json.encode("utf-8")
    record_path.write_bytes(record_bytes)
    digest = hashlib.sha256(record_bytes).hexdigest()
    sha_path = Path(f"{record_path}.sha256")
    sha_path.write_text(f"{digest}  {record_path.name}\n", encoding="utf-8")

    logger.info(
        "Completed Wave 2A HEALPix confirmatory experiment",
        extra={
            "event": "wave2_healpix_complete",
            "mode": record["mode"],
            "elapsed_seconds": elapsed_sec,
            "record_sha256": digest,
            "h1_gain_vs_ud_grade": round(float(h1_vs_ud["mean_gain"]), 6),
            "h1_gain_vs_bilinear": round(float(h1_vs_bil["mean_gain"]), 6),
            "h2_coverage": round(float(h2_cqr["empirical_coverage"]), 4),
        },
    )
    return record


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Wave 2A HEALPix experiment runner."""
    parser = argparse.ArgumentParser(
        description="Run the Wave 2A pure-MIT HEALPix estate, advisor, and confirmatory study."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".scratch/healpix_run"),
        help="Directory for estate parquet, validation scored parquet, and advisor bundle.",
    )
    parser.add_argument(
        "--figure-path",
        type=Path,
        default=REPO_ROOT / "docs" / "audit" / "figures" / "eda_map_healpix.png",
        help="Output path for the publication HEALPix Mollweide + chordal defect figure.",
    )
    parser.add_argument(
        "--record-path",
        type=Path,
        default=REPO_ROOT / "docs" / "audit" / "wave2_healpix_record.json",
        help="Output path for the locked confirmatory JSON record (plus .sha256 sidecar).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a fast 24-family smoke test instead of the full 300-family study.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``scripts/run_wave2_healpix_experiment.py``."""
    args = parse_args(argv)
    configure_structured_logging("terraroute.wave2_healpix", level=logging.INFO)
    run_experiment(
        output_dir=args.output_dir,
        figure_path=args.figure_path,
        record_path=args.record_path,
        smoke=bool(args.smoke),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
