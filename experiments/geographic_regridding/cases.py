"""Named geographic fixtures built with xESMF's existing grid constructors."""

from dataclasses import dataclass

import xarray as xr
import xesmf as xe


@dataclass(frozen=True)
class GridCase:
    """Source and target longitude/latitude grids, including cell corners.

    Coordinates are degrees on ESMF's sphere. Values subsequently assigned to
    these cells are cell means. The name states the transformation direction.
    These fixed fixtures are independent of study estates and holdout records.
    """

    name: str
    source: xr.Dataset
    target: xr.Dataset


def coarse_to_fine_case() -> GridCase:
    """Return a global 10-degree source and 4-degree target (refinement).

    Uses the library constructor, with a shared whole-sphere domain. ESMF
    joins corners by great-circle arcs; regional equal-latitude bounds alone
    do not ensure identical polygon coverage at different resolutions.

    Examples
    --------
    >>> case = coarse_to_fine_case()
    >>> case.source.lon.shape, case.target.lon.shape
    ((18, 36), (45, 90))
    """
    return GridCase("coarse_to_fine", xe.util.grid_global(10, 10), xe.util.grid_global(4, 4))


def fine_to_coarse_case() -> GridCase:
    """Return a global 4-degree source and 10-degree target (coarsening).

    This reverses the same fixture pair; it does not infer fine-scale truth
    or claim that nearest/bilinear output is a target-cell average.

    Examples
    --------
    >>> case = fine_to_coarse_case()
    >>> case.source.lon.shape, case.target.lon.shape
    ((45, 90), (18, 36))
    """
    forward = coarse_to_fine_case()
    return GridCase("fine_to_coarse", forward.target, forward.source)
