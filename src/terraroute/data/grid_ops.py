"""Grid-resolution helpers shared across Tier A/B feature computation.

Split out of the earlier synthetic-sweep generator (``data/synthetic.py``,
removed once ``terraroute.manufactured`` and the real Tier B products
replaced it as live code) because these four helpers are load-bearing for
current code, not scaffolding: ``data/products/common.py`` computes source
features from them, and ``terraroute/tierb_cnn.py`` reconstructs a coarse
field with ``block_upsample``.

Rubric element: Data Cleaning.
"""

from __future__ import annotations

import numpy as np

KM_PER_DEG = 111.195


def block_average(fine: np.ndarray, factor: int) -> np.ndarray:
    """Box-average coarsening by an integer factor."""
    ny, nx = fine.shape
    if ny % factor or nx % factor:
        raise ValueError(f"shape {fine.shape} not divisible by factor {factor}")
    return fine.reshape(ny // factor, factor, nx // factor, factor).mean(axis=(1, 3))


def block_upsample(coarse: np.ndarray, factor: int) -> np.ndarray:
    """Piecewise-constant refinement (conservative-regrid surrogate)."""
    return np.repeat(np.repeat(coarse, factor, axis=0), factor, axis=1)


def correlation_range_km(field: np.ndarray, res_deg: float, *, lat_deg: float) -> float:
    """e-folding distance of the along-x autocorrelation, in km.

    ``res_deg`` is the along-x cell spacing in degrees of longitude. Lags
    are converted at ``KM_PER_DEG * cos(lat_deg)`` km per degree, so the
    result is ground distance at the field's latitude.

    The along-x search is bounded to ``field.shape[1] // 2`` lags. When the
    field's true correlation length exceeds what that half-window can
    resolve, ``lag`` clamps to the ceiling and the returned value is a
    *lower bound* on the real e-folding distance, not a measurement of it --
    confirmed live 2026-08-25 (docs/VERIFICATION_MAP.md Known catches): a
    ~10-cell IMERG Tier B pilot crop returned the identical clamped value
    for four genuinely different real precipitation fields. The return type
    does not distinguish the two cases; a caller comparing this feature
    across fields of very different size/resolution should check whether
    the field is small relative to its own correlation length before
    treating the value as a real measurement.
    """
    if not np.isfinite(lat_deg) or abs(lat_deg) >= 90.0:
        raise ValueError("lat_deg must be a finite latitude strictly between -90 and 90 degrees")
    f = field - field.mean()
    var = f.var()
    if var < 1e-12:
        # A near-constant field has no meaningful autocorrelation structure;
        # avoid dividing by ~0 variance below.
        return 0.0
    # Autocorrelation via the FFT (Wiener-Khinchin): |FFT|^2 back-transformed
    # is proportional to the autocorrelation, normalized by size and variance.
    spec = np.fft.fft2(f)
    ac = np.real(np.fft.ifft2(spec * np.conj(spec))) / (f.size * var)
    profile = ac[0, : field.shape[1] // 2]
    below = np.nonzero(profile < 1.0 / np.e)[0]
    # e-folding lag: the first lag where autocorrelation drops below 1/e,
    # clamped to the searchable half-window when it never does (see docstring).
    lag = int(below[0]) if below.size else field.shape[1] // 2
    return float(lag * res_deg * KM_PER_DEG * np.cos(np.radians(lat_deg)))
