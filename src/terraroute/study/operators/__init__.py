"""Phase 1: library regridding engines on geographic grids.

The September 2026 operators in ``terraroute.manufactured``
treat both grids as flat rectangles. This package wraps xESMF and ESMF on
longitude-latitude grids instead. ESMF computes every weight (nearest source
to destination, bilinear, first-order conservative with fractional-area
normalisation); the wrappers only declare policy (periodic longitude,
unmapped cells as NaN, no extrapolation), cache the weights per grid pair and
report weight build and apply times separately.

* ``geographic`` - ``GeoGrid`` (cell edges in degrees and a periodic flag),
  the spherical cell areas, the per-axis and great-circle tie rules for
  ``nearest_tie_fraction``, the three operators with the Tier B writer's
  ``(values, source, target)`` signature, and the engine versions recorded in
  every manifest.

The engines are optional imports. The module loads without them and raises
``EngineUnavailable`` at the first call that needs one, so the locked ``uv``
environment still imports the package and the engine tests skip there.
"""
