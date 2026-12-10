"""Thin ESMF method adapters: the library computes all remapping weights.

No custom distance search, interpolation stencil, or overlap calculation is
implemented here. These wrappers declare policy for the GLOBAL smoke fixtures.
"""

import xarray as xr
import xesmf as xe


def nearest(source: xr.Dataset, target: xr.Dataset) -> xe.Regridder:
    """Build ESMF nearest-source-to-destination weights for global grids.

    Longitude is periodic. Unmapped output is NaN. No distance cutoff is
    imposed; Pyresample's radius-limited example is separate.

    Examples
    --------
    >>> from cases import coarse_to_fine_case
    >>> case = coarse_to_fine_case()
    >>> operator = nearest(case.source, case.target)
    >>> operator.method
    'nearest_s2d'
    """
    return xe.Regridder(source, target, "nearest_s2d", periodic=True, unmapped_to_nan=True)


def bilinear(source: xr.Dataset, target: xr.Dataset) -> xe.Regridder:
    """Build ESMF bilinear weights for global longitude/latitude grids.

    Longitude is periodic and no extrapolation is requested. Unmapped output
    is NaN. ESMF handles the spherical topology; this wrapper adds no stencil.

    Examples
    --------
    >>> from cases import fine_to_coarse_case
    >>> case = fine_to_coarse_case()
    >>> operator = bilinear(case.source, case.target)
    >>> operator.method
    'bilinear'
    """
    return xe.Regridder(source, target, "bilinear", periodic=True, unmapped_to_nan=True)


def conservative(source: xr.Dataset, target: xr.Dataset) -> xe.Regridder:
    """Build ESMF first-order conservative weights using grid cell corners.

    This remaps cell means. ESMF computes overlaps and spherical areas; xESMF
    treats conservative grids as nonperiodic internally, including the
    explicit corners closing this global domain. No extrapolation is used.

    Examples
    --------
    >>> from cases import coarse_to_fine_case
    >>> case = coarse_to_fine_case()
    >>> operator = conservative(case.source, case.target)
    >>> operator.method
    'conservative'
    """
    return xe.Regridder(source, target, "conservative", periodic=False, unmapped_to_nan=True)
