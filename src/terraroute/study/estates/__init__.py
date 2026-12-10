"""Phase 2: the redesigned study's training estates, built on the library operators.

Specified in ``notes/estates-spec-2026-11-08.md`` (training data plan,
Sections 7.1 to 7.3). Every builder produces :class:`cases.EstateCase`
instances on :class:`~terraroute.study.operators.geographic.GeoGrid`,
and :class:`writer.EstateWriter` scores them with the ESMF policies of
``study.operators.geographic`` and writes export schema 0.7.

* ``cases`` - the shared case shape, the shifted, reconstruction and
  unnested geometries with the 0.6 validity rules, and the exact
  spherical-box overlap average that coarsens every product field and is
  the shifted geometry's reference.
* ``writer`` - the schema 0.7 export: the September label formulas with
  spherical areas in km2, the engine policy in ``method_params``, the
  weight build timed apart from the apply, the vacuous flag checked against
  the exact reference, and the ``event_index.json`` sidecar.
* ``tier_a_spectral`` - the continuous Tier A generator: power-law sums of
  separable modes with exact spherical cell means, each family a draw of
  spectral slope, anisotropy, support fraction, centre latitude and source
  cell size, so that families are exchangeable. Promotes ``SpectralField``
  from ``notes/worked-examples/tier_a.py``.
* ``mrms_scaleup`` - ASOS wet-hour discovery and cases for the 16 training
  windows of ``data.products.windows``, 2024 and 2025. Promotes the hour
  loop of ``notes/worked-examples/explore_plan.py``.
* ``imerg_harmony`` - IMERG through NASA Harmony spatial subsetting instead
  of whole global files. Promotes ``harmony_subset`` from
  ``notes/worked-examples/tier_b_current.py``.
* ``cli`` - ``terraroute-estates``, which runs from the frozen held-out
  chain alone.

Every builder calls ``study.holdout.HoldoutGuard`` before it crops a
window, takes a time span or draws a parameter, and the generator refuses a
manifest without Tier A ranges.
"""
