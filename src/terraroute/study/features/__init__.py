"""Phases 2-3: labels and plan features recorded in every row.

Built:

* ``frame`` - the ladder's data contract. ``load_ladder_frame`` reads one
  export as keys (config, family, split), pre-execution inputs and outcomes.
  The split is by family; calibration and test rows are returned only when
  named.

Planned modules (training data plan, Sections 7.6-7.7):

* ``weights`` - plan diagnostics from the weight matrix: row-sum defect,
  area-weighted column defect, negative weights, polynomial degree
  reproduced, stencil reach. For a linear plan the conservation defect on a
  given field is computed here exactly, not predicted.
* ``geometry`` - fractional grid offset, an equivalent-stencil flag and a
  nearest-neighbour distance-tie flag (the operator breaks ties by argmin
  over floating-point distances).
* ``scale`` - fitted spectral slope and effective resolution of the source.
* ``outcomes`` - distribution outcomes for intermittent fields: change in
  wet fraction, wet-day mean ratio, 95th and 99th percentile ratios.

Distances are measured on the ground along each axis (cos(latitude) on
latitude-longitude grids; the along-row spacing on projected grids).
"""
