# TerraRoute Algorithm Theoretical Basis Document

**Version 1.7, 2026-11-08**

> **Phases 0 to 5 Supplement and Currency Audit:** Historical Version 1.7 below covers the September 2026 development study and Phase 0 to Phase 2 operators and estates. For the complete Phase 0 through Phase 5 theoretical record (including Phase 3 baselines and models, Phase 4 CQR and conformal risk-control calibration, Phase 5 preregistered confirmatory evaluation, and audited scope boundaries), see [`docs/atbd/README.md`](atbd/README.md). Citation integrity and path-triggered ATBD currency are verified by `scripts/check_atbd_currency.py`.

Prepared for the TerraRoute capstone project (AAI-590, University of San
Diego). Companion documents: `README.md` (project summary and
reproduction commands), `docs/ARCHITECTURE.md` (data flow and component
locations), `docs/VERIFICATION_MAP.md` (claim to code to test mapping),
`docs/ROADMAP.md` (milestone history and change log), and
`notes/scientific-mvp.md` (thesis, falsifiable claims, evidence ladder).

---

## 1. Purpose, scope, and revision history

### 1.1 Purpose

This document describes, in the style of a NASA or NOAA Algorithm
Theoretical Basis Document, the scientific and computational basis of
every algorithm TerraRoute implements: the candidate grid-transformation
operators, the reference fields each candidate is scored against, the
pre-execution features supplied to the estimators, the outcome metrics
computed after execution, the screening budgets, the estimator ladder
from a physics rule through a small convolutional network, the
uncertainty machinery, the decision policy, and the evaluation design
that turns measured outcomes into supported or unsupported claims. Each
algorithm is identified by the function or module that implements it.

### 1.2 Scope

TerraRoute is a preflight transformation-risk advisor for gridded
Earth-system data. It does not implement a new remapping operator.
Given a source field, a complete transformation plan, and declared
scientific budgets, it estimates the numerical error a plan would
inject before execution, reports calibrated uncertainty and an
applicability judgment for every candidate, and recommends a plan only
where a validated policy improves on strong baselines at a predeclared
coverage floor. Otherwise it reports that the case should be validated
directly. TerraRoute never claims a transformation is uncertainty-free,
and it separates the incremental, transformation-induced error from
uncertainty already present in the source, uncertainty in an imperfect
reference, and uncertainty in its own estimates.

Two evidence tiers are covered. Tier A is a planar, exact-truth
manufactured-field benchmark (`terraroute/manufactured.py`) used for
numerical verification. Tier B ingests two real precipitation products,
GPM IMERG and NOAA MRMS (`data/products/imerg.py`, `data/products/
mrms.py`, and the shared machinery in `data/products/common.py`), and
scores candidates against an independently constructed self-reference
rather than an external truth. A third layer envisioned in the capstone
proposal, real-radiance GOES ABI as a self-reference product, is
deferred and decomposed; Section 12 records why.

### 1.3 Revision history

| Version | Date | Change |
|---|---|---|
| 1.0 | 2026-09-03 | First release. Describes the algorithm state as of the M4 test-open run (`terraroute-test-open`, `runs/test-open-2026-09-03/`) and the 2026-09-02 scientific-review fixes and threshold freeze. |
| 1.1 | 2026-09-03 | Adds the disclosed second look (Section 11.6): Tier A whole-family holdout H3 and Tier B H1 on held-out families, the applicability categorical-veto disclosure, and the updated verdict table. No algorithm or threshold changed. |
| 1.2 | 2026-09-03 | Corrects Section 11 (11.6, 11.7) and the H2/H3 evaluation formulas after a code review found five defects affecting reported numbers: event- vs row-level conformal coverage (Section 9), Tier B H2 restricted to reconstruction geometry, the Tier B H1 baseline's missing resolution key, the H3 rule's missing ECE condition (**H3 now correctly fails on all four Tier A families, not one**), and a persisted, reproducible benchmark for H4. Section 12 updated with the calibration-transfer finding. No estimator, operator, or reference construction changed; only the evaluation formulas that score them. |
| 1.3 | 2026-09-03 | Embeds the seven capstone-report figures in Section 11.7, each caption derived from the corrected report JSON at generation time. No algorithm, threshold, or reference changed. |
| 1.4 | 2026-09-03 | Documents two engineering changes made during the repository-completion pass: the shared grid-resolution helpers (block averaging, block upsampling) moved from the removed legacy synthetic generator to `data/grid_ops.py`, and the Tier B loader gained a labels-only opt-in (`require_pairs=False`) that skips the paired netCDF store. Neither changes an operator, a reference construction, a feature, a metric, a budget, an estimator, an uncertainty method, a decision rule, or a frozen threshold; see Section 12. |
| 1.5 | 2026-11-02 | Adds the unnested Tier B geometry (Section 4.2) and the per-block conservation label it carries (Section 6.2), export schema 0.6. Names the quantity `conservation_defect_rel` holds on each row kind: the domain total of equation (15) on shifted rows and in Tier A, the per-block L1 of equation (21) on reconstruction and unnested rows. Records that the IMERG and MRMS lattices nest at 10:1, so the unnested geometry is a controlled construction rather than a model of the product pair. No threshold or frozen record changed; which quantity H4 names on non-nested geometry is left to the preregistration. Also covers the nearest-neighbor tie passages after equation (1) and in Section 6.1 (`nearest_tie_fraction`), added without a version change of their own, and the weight stored beside each block map (`conservation_block_valid_area_<method>`, Section 6.2), added 2026-11-06 before any export carried 0.6 so the scalar can be rebuilt from the stored pair. |
| 1.6 | 2026-11-08 | Adds Section 3.2, the library operators of the redesigned study: `study/operators/geographic.py` wraps xESMF and ESMF on longitude-latitude grids with declared policies (periodicity follows the source grid, no extrapolation, normalized conservative weights, unmapped cells NaN), weights cached per grid pair with build and apply timed separately, spherical cell areas, and two nearest tie rules. Section 3 is split so that 3.1 keeps the handwritten operators the September record and the current writer still run. No operator in use, threshold, frozen record, or September result changed. A same-day pass measured the hand-written pieces against library equivalents and swapped the per-axis tie search to a sorted search (Section 3.2, library equivalents). |
| 1.7 | 2026-11-08 | Adds Section 3.3, the estates on the library operators: `study/estates/` builds cases on `GeoGrid`, scores them with the Section 3.2 operators and writes export schema 0.7, whose rows keep the Section 6 formulas with spherical-box areas in km2, the engine policy in `method_params`, the weight build timed apart from the apply, and the vacuous flag checked against the exact box-overlap reference. Adds the continuous Tier A generator with exact spherical cell means, MRMS wet-hour discovery and IMERG through Harmony, each behind the held-out guard, and `terraroute-estates`, which runs from the frozen chain alone. No operator in use by the September record, threshold, frozen record or September result changed. |

This document is updated on every change that alters an algorithm, a
threshold, or a scientific reference. Engineering-only changes that
touch neither a formula, a threshold value, nor a citation do not
require a revision here, but do require updates to
`docs/VERIFICATION_MAP.md` and, where relevant, `docs/ARCHITECTURE.md`.

---

## 2. Scientific background

### 2.1 The representation problem

Moving a gridded field between grids, whether to change resolution,
coordinate reference system, or alignment, can change the scientific
quantity a field represents: a regional total can drift, a sharp front
or peak can be smoothed or displaced, a bounded fraction can overshoot
its physical range, and a vector interpolated component-by-component
can end up pointing the wrong way after a coordinate change (Bulgin et
al., 2022; Rajulapati et al., 2021). Execution libraries such as GDAL
and xESMF apply a chosen operator correctly, and xESMF can cache and
reuse geometric weights for a fixed source grid, target grid, mask
policy, and method (GDAL/OGR Contributors, n.d.; xESMF Developers,
n.d.). Neither estimates, before execution, how much discrepancy a
specific field and plan will introduce. That gap is TerraRoute's scope:
a plan-specific, field-conditional forecast of risk, not a new operator
and not a claim that one method is universally best (Mahadevan et al.,
2022; Taylor, 2024).

### 2.2 Spatial support classes

The correct transformation and evaluation metric depend on a grid
value's spatial support: point sample, cell mean, cell integral,
bounded fraction, categorical label, or vector with a coordinate basis
(Bulgin et al., 2022). Conservative remapping is defined for cell-mean
or cell-integral (extensive) quantities and requires valid cell bounds
(Jones, 1999; Taylor, 2024); nearest-neighbor is the valid choice for a
categorical field, since averaging labels is meaningless; a vector
field requires basis rotation, not independent component interpolation.
TerraRoute registers semantics per event (`semantics`, always
`"extensive"` for Tier B precipitation) and conditions both the physics
rule (`policy.deterministic_incumbent`, `tierb_policy.
tierb_physics_rule`) and the conservation budget on it. The metric
follows the support because a metric on the wrong support answers a
question the field was never meant to answer. The current scalar
manufactured and product benchmarks implement only the intensive and
extensive scalar cases; categorical, bounded-fraction, and vector
support are not yet built (Section 12).

### 2.3 Incremental transformation uncertainty

Uncertainty is present in every transformation, including a plan that
clears every budget. TerraRoute's target is the incremental error the
transformation itself injects, holding the source field fixed. It is
explicitly not: uncertainty already present in the source before any
transformation; uncertainty from an imperfect reference (Tier B never
claims IMERG or MRMS is truth; Section 4 describes its self-reference);
uncertainty in TerraRoute's own estimates (Section 9); or anything
outside these categories that the current experiments do not measure.
A separate controlled experiment (the v0.2 uncertainty protocol in
`notes/scientific-mvp.md`) confirmed candidate methods can change
propagated random uncertainty from a known source-error ensemble, but
that protocol is not part of the production estimator ladder described
from Section 8 onward and its results are not claimed here.

---

## 3. Candidate operators as implemented

### 3.1 Handwritten operators (the September study and the current writer)

Three operators are shared between Tier A and Tier B's writer:
`terraroute.manufactured.nearest_regrid`, `bilinear_regrid`, and
`conservative_regrid`. Tier B's writer (`data/products/common.py`)
imports these rather than reimplementing them.

**Nearest-neighbor.** For a target center $(x_i, y_j)$:

$$
\hat{y}(x_i, y_j) = x_{\text{source}}\bigl(\arg\min_m |x^{\text{src}}_m - x_i|,\ \arg\min_n |y^{\text{src}}_n - y_j|\bigr) \tag{1}
$$

When a target center lies exactly halfway between two source centers,
the argmin in equation (1) takes the lower-numbered cell if the two
distances are bit-identical, and otherwise whichever cell floating-point
rounding placed nearer. The operator has no tie rule of its own. Rows
the Tier A generator writes record how often this happens in
`nearest_tie_fraction` (Section 6.1). The committed course sample
predates the column. Tier B rows do not record it.

**Bilinear.** Two successive one-dimensional linear interpolations
(`numpy.interp`), first across rows onto the target's x-centers, then
down columns onto the target's y-centers:

$$
z_{r,j} = \operatorname{interp}\bigl(x_j^{\text{tgt}};\ x^{\text{src}}, v_{r,\cdot}\bigr), \qquad
\hat{y}(x_i, y_j) = \operatorname{interp}\bigl(y_i^{\text{tgt}};\ y^{\text{src}}, z_{\cdot,j}\bigr) \tag{2, 3}
$$

`numpy.interp` clamps outside the source center range rather than
extrapolating.

**First-order conservative, exact rectangular overlap.** Per axis, with
source edges $s$ and target edges $t$:

$$
w_{i,m} = \frac{\max\bigl(0,\ \min(s_{m+1}, t_{i+1}) - \max(s_m, t_i)\bigr)}{t_{i+1} - t_i} \tag{4}
$$

enforced to sum to 1.0 across the source index for every target row
(`_overlap_weights`, otherwise `ValueError`: target not fully covered
by source). The two-dimensional remap is the separable weighted sum
$\hat{Y} = W_y\, X\, W_x^{\mathsf T}$ (5), which conserves the area
integral exactly under exact arithmetic
(`test_conservative_operator_preserves_domain_integral_on_misaligned_grids`,
1e-12).

**Conservative equals nearest under nested integer upsampling.** A
proven property (traced to source, `docs/VERIFICATION_MAP.md` §7 item
11): when the target grid is the source grid subdivided by an integer
factor with shared edges, each target cell nests entirely inside one
source cell, so in equation (4) that cell's weight is exactly 1.0 and
every other weight is exactly 0.0. Equation (5) then degenerates to
piecewise-constant injection, identical to what `nearest_regrid`'s
argmin produces. Two independently implemented operators, provably
identical, confirmed bit-exact on every real Tier B reconstruction
configuration (train and calibration: 98/98 MRMS, 87/87 IMERG rows).
The unnested geometry of Section 4.2 coarsens by a coprime ratio so
that some target cells straddle two source cells, and the identity
does not hold there
(`test_unnested_four_to_three_geometry_breaks_the_nesting_identity`).

**Conservative coincides with the reference on product self-reference
(shifted geometry).** The shifted-geometry reference is built by the
same exact-overlap-average formula (`overlap_weighted_average`,
algebraically identical to equation 5), so the conservative candidate
reproduces it by construction. `_write_event` asserts this to 1e-12 at
write time (`AssertionError` otherwise), and the row is labeled
`accuracy_discrimination = "vacuous-exact-agreement"` rather than
silently included in accuracy comparisons.

### 3.2 Library operators for the redesigned study (revision 1.6)

`study/operators/geographic.py` wraps xESMF and ESMF for the redesigned
study. ESMF computes the weights and the module declares the policy. The
September record (Sections 11 to 13) and the Tier B writer at this
revision still run the operators of Section 3.1. The writer switches in a
later revision, which restates Sections 4 to 6 for the engine.

**Grid contract.** `GeoGrid` holds longitude and latitude cell edges in
degrees, finite and strictly increasing, with latitude within
$[-90, 90]$, a longitude span of at most 360 degrees, and a `periodic`
flag that requires a span of exactly 360 degrees.
`GeoGrid.from_rectilinear` converts the September `RectilinearGrid` with
x read as longitude and y as latitude. `to_dataset` builds the `lon`,
`lat`, `lon_b` and `lat_b` coordinates that xESMF reads.
`spherical_cell_areas` gives each cell's area on a sphere of radius
6371.0088 km (the IUGG mean radius),
$R^2 (\sin\phi_{j+1} - \sin\phi_j)(\lambda_{i+1} - \lambda_i)$ in
radians, so the areas sum to $4\pi R^2$ on a global grid.

**Methods and declared policies.** The three callables keep the writer's
`(values, source, target)` signature and the September names in the
`OPERATORS` registry.

| Name | ESMF method | Declared policy |
|---|---|---|
| `nearest` | `nearest_s2d` | One source cell per target center. Periodic across the dateline when the source grid is. Ties are the engine's and are not a rule of the operator; the tie share is measured outside it (below). |
| `bilinear` | `bilinear` | No extrapolation (`extrap_method=None`): a target center outside the outer source centers is NaN, so a bounded target loses its outer half-cell ring. Periodic when the source grid is, and then the rows beyond the outermost source centers take ESMF's artificial-pole average. xESMF 0.9 exposes no `pole_method`, so that average is the engine's default and is pinned by test rather than declared. |
| `conservative` | `conservative_normed` | First-order, with each target cell's weights normalized by the fraction of the cell the source covers, so a constant is preserved to 1e-12 and a target cell with no source overlap is NaN. Never periodic. |

Every method sets `unmapped_to_nan=True`. NaN in the source propagates
through the stencil without `skipna`, so one NaN source cell reaches
every target cell whose weights touch it (on the global 10 to 4 degree
refinement, 7 target cells under nearest, 25 under bilinear, 12 under
conservative).

**Weights, timing and versions.** Weights are built once per method and
pair of grids and cached on the grids' content hash. `regrid_timed`
reports `build_s` and `apply_s` separately, because a weight build costs
two orders of magnitude more than an apply on the estate geometries
measured so far, and a single `runtime_s` would change meaning on a
cached pair. `engine_versions` records the xesmf, esmpy and pyresample
versions for a row's provenance. The engines are optional: without
xesmf the module imports, `EngineUnavailable` is raised on the first
engine call, and the engine tests skip. Pyresample is installed beside
the engines and is not wrapped; nothing calls it at this revision.

**Nearest ties.** `nearest_tie_fraction(source, target, rule=...)`
measures the share of target cells whose nearest source cell is not
unique, under two rules. `per_axis`, the default and the construction
Section 6.1 describes, counts a target cell when its center is
equidistant, to a relative tolerance of 1e-9, from two source centers
along either axis, with wrapped longitude distances on a periodic
source. `great_circle` compares the haversine distances from the target
center to the four candidate source centers around it, so a row tie
breaks toward the pole while a column tie on one parallel survives. On a
half-cell shift of a one-degree window the two rules give 0.99 and
0.90; both give 0 on a nested refinement.

**Library equivalents (2026-11-08).** The module's hand-written pieces
were measured against the library routines that could replace them,
under a rule fixed before running: swap when the library agrees with or
beats the hand code on every correctness case, keeps engine-free
functions engine-free with no new dependency in the locked `uv`
environment, costs at most twice the time at 0.01-degree estate scale,
and removes lines. Measured in the Pixi environment (xesmf 0.9.2, esmpy
8.9.1, scipy 1.18.1, scikit-learn 1.9.1, pyproj 3.8.0).

- Cell areas. `xesmf.util.cell_area` and `pyproj.Geod` on a sphere both
  compute great-circle polygon areas and agree with each other. Against
  the box formula they differ by 1.5e-9 at 0.01 degrees, 1.9e-7 at 0.1,
  5.1e-5 at 1 and 5.0e-3 at 10 degrees, because the formula bounds a cell
  by parallels, which is what a longitude-latitude cell is. The formula
  runs in 0.3 ms where `cell_area` takes 420 ms and needs the engine.
  Kept; the agreement at estate resolution and the divergence at 10
  degrees are pinned by test.
- Great-circle tie rule. A `scipy.spatial.cKDTree` with `k=2` on unit
  vectors gives the same tie fraction on all eight probe cases (half-cell
  shift, nesting, global 10 to 4 degrees, two shifted global grids, two
  polar windows, and a 0.01-degree window of one million source cells)
  and never found a nearer centre than the four-candidate search. It is
  12 times slower at one million cells (990 ms against 82 ms). Kept;
  agreement pinned by test.
- Haversine. `sklearn.metrics.pairwise.haversine_distances` agrees to
  3e-15 radians but has only a pairwise entry point, so 2,000 elementwise
  distances cost a 2,000 by 2,000 matrix (465 ms against 0.6 ms). Kept.
- Per-axis tie search. The dense target-by-source distance matrix was the
  one piece that lost. At the width of the CONUS MRMS grid (7,000 source
  by 3,500 target columns) it cost 0.4 GB and 665 ms per axis, where a
  `numpy.searchsorted` search over four candidates gives identical flags
  in 0.3 ms. The sorted search is also exact beyond one period, where the
  dense wrap `min(d, 360 - d)` went negative, so a 0 to 360 target now
  reads correctly against a -180 to 180 source. Swapped; equality with
  the dense search on 200 random grids and the convention case are
  pinned by test.
- Weight cache. xESMF's `filename` and `reuse_weights` do not replace the
  in-process dictionary (a hit costs 0 ms) but complement it: a 200 by
  200 to 100 by 100 conservative pair that built in 2,984 ms wrote 1.39
  MB in 97 ms and reloaded in 58 ms with bit-identical output. Kept as
  is; the file round trip is pinned by test for the revision that records
  weights as provenance.

**What changes against Section 3.1.** Three properties the September
study relied on hold differently on the sphere.

1. The nesting identity. ESMF's conservative weights follow great-circle
   cell edges, so on a nested factor-2 refinement the exact injection is
   reproduced only to a leak, relative to the field's range, below 1e-4
   at 0.01 degree cells and below 1e-2 at one degree
   (`test_conservative_leak_on_a_nested_refinement_is_bounded`). The
   bit-exact identity of Section 3.1 is a property of the planar
   operators.
2. Bilinear does not clamp. Where `numpy.interp` held the edge value,
   ESMF leaves NaN, so a bounded 20 by 20 target loses 76 cells
   (`test_constant_preserved_and_bilinear_leaves_the_outer_ring`).
3. Dateline and poles. A global source declared bounded leaves the seam
   columns and the pole rows NaN (90 and 180 cells, 266 in all, on the
   10 to 4 degree case). Declared periodic, the seam is interpolated
   (error below 1e-2) and the pole rows are filled from the artificial
   pole, within 1e-3 of a field continuous at the pole and 0.5 to 0.7 of
   the amplitude off on $\cos\lambda$, which has no value there
   (`test_seam_and_pole_policy_on_the_global_refinement`).

### 3.3 The estates on the library operators (revision 1.7)

`study/estates/` builds the redesigned study's training estates on the
operators of Section 3.2 and writes export schema 0.7 (`data/contract.py`).
The September writer and generator of Section 3.1 and the September record
are unchanged; the specification is `notes/estates-spec-2026-11-08.md`.

**Cases.** An `EstateCase` is a source grid, a target grid, the coarse
field a user would hold, the reference on the target and the methods whose
prediction is the reference by construction. `product_cases` builds the
shifted, reconstruction and unnested geometries of Section 4 from one
cropped product field on `GeoGrid`, trimmed once to the least common
multiple of the factors.

**Reference on the sphere.** Every Tier B reference is the exact
area-weighted mean of longitude-latitude boxes,
$$\bar f_t = \frac{\sum_s A_{ts} f_s}{\sum_s A_{ts}}, \qquad
A_{ts} = R^2\,\Delta\lambda_{ts}\,\bigl(\sin\phi^{+}_{ts} - \sin\phi^{-}_{ts}\bigr),$$
where the overlap box of source cell $s$ and target cell $t$ has longitude
span $\Delta\lambda_{ts}$ and latitude edges $\phi^{\pm}_{ts}$. The weights
separate into a longitude overlap share and a sine-of-latitude overlap
share. A target cell whose support includes a missing source cell is NaN,
as in Section 4. The same operator coarsens the native field for the
reconstruction and unnested geometries, so every reference is an exact
statement independent of the engine it scores.

**Labels.** The formulas of Section 6 are unchanged. Areas are these
spherical-box areas in km2 (`area_model: spherical-box` on every pair)
where Section 6.2's block weights were planar degree2, and the block defect
of a coarser source is formed with the same overlap. `runtime_s` is the
median apply time of built weights; the build is timed once per method and
grid pair and stored as `weights_build_s_<method>`. `peak_mem_mb` sees
Python allocations only. `method_params` states the ESMF policy.
`unmapped_target_frac` is nonzero by policy for bilinear on a finer target
(the outer half cell of Section 3.2), where in 0.6 it signalled a
regression.

**Vacuous rows.** The conservative candidate on the shifted geometry is
flagged `vacuous-exact-agreement` as before, and the writer checks it
against the exact box reference within $10^{-3}$ relative. Measured:
$1.2 \times 10^{-6}$ at 0.25-degree cells on a smooth field and
$4.8 \times 10^{-4}$ at 1-degree cells on the 3 by 4 test fixture whose
values double from cell to cell, the great-circle polygons of ESMF against
the boxes.

**The spectral generator.** `tier_a_spectral.py` draws families of
$$f(u, v) = \Bigl[\,b + \frac{1}{N}\sum_{i,j=1}^{6} a_{ij}\,
\sin(2\pi i u + \varphi_{ij})\cos(2\pi j v + \psi_{ij})\Bigr]\,
\mathbf{1}_R(u, v), \qquad
a_{ij} = \bigl((\sqrt{\alpha}\, i)^2 + (j/\sqrt{\alpha})^2\bigr)^{-\beta/4},$$
on the domain's normalised longitude $u$ and latitude $v$, with $b = 3$,
$N = (\sum a_{ij}^2)^{1/2}$, spectral slope $\beta$, anisotropy $\alpha$
(the ratio of east-west to north-south correlation lengths) and $R$ a
support square of side $\sqrt{w}$ for the support fraction $w$, placed at
random; outside $R$ the field is zero. The exact cell mean over a
longitude-latitude box is a sum over modes of a longitude factor, the
sinusoid mean the September generator uses (`_sinusoid_mean`) over the
intersection with $R$ times the intersected fraction of the cell, and a
latitude factor
$$\frac{1}{\sin\phi_1 - \sin\phi_0}\int \cos(a\phi + c)\cos\phi\,d\phi
= \frac{1}{2(\sin\phi_1 - \sin\phi_0)}
\Bigl[\frac{\sin((a+1)\phi + c)}{a+1} + \frac{\sin((a-1)\phi + c)}{a-1}\Bigr]$$
over the intersection, with $a = 2\pi j / (\phi^{D}_{1} - \phi^{D}_{0})$ for
the domain's latitude edges and $c$ the phase shifted to the domain's
origin. The integral over the source grid equals the integral over the
target grid to rounding. Each draw states the five parameters the Tier A
amendment holds out ($\beta$, $\alpha$, $w$, the centre latitude and the
source cell size) and passes `HoldoutGuard.check_tier_a`; the development
ranges end where the held-out ranges begin, and a guard whose manifest has
no Tier A ranges is refused.

**Builders and the guard.** `mrms_scaleup.discover` checks the window and
the span, converts ASOS observation times to MRMS hours and checks every
hour again, since an observation late on 31 December rounds into the next
year. `imerg_harmony.fetch_imerg_subset` checks the window and the day
before the CMR lookup and the Harmony request, and caches only a payload
that decodes. `terraroute-estates` loads the frozen chain and refuses to
run without it.

---

## 4. Reference construction

### 4.1 Tier A: closed-form cell means

`manufactured.ManufacturedField.cell_means` computes exact rectangular-
cell means for four families, so source and target means both come
from a closed form, never a candidate operator.

**Affine.** The mean of a linear field over a cell equals its center
value: $\bar{y} = b + p_2\, y_{\text{mid}} + p_1\, x_{\text{mid}}$ (6).

**Wave.** A separable sinusoid; the exact mean of
$\sin(2\pi c\, x + \phi)$ over $[x_0, x_1]$ (`_sinusoid_mean`):

$$
\overline{\sin}(x_0, x_1; c, \phi) = \frac{\cos(2\pi c\, x_0 + \phi) - \cos(2\pi c\, x_1 + \phi)}{2\pi c\, (x_1 - x_0)} \tag{7}
$$

with the matching cosine form on the other axis; cell mean $= b + A\,
\overline{\sin}_y \cdot \overline{\cos}_x$.

**Front.** A step field whose mean is the fraction of a cell's x-extent
past a threshold $p_1$, clipped to $[0,1]$, broadcast over y (8).

**Pulse.** A rectangular bump whose mean is the product of the x- and
y-interval overlap fractions (`_interval_fraction`):

$$
f(x_0, x_1; a, b) = \frac{\max\bigl(0, \min(x_1, b) - \max(x_0, a)\bigr)}{x_1 - x_0} \tag{9}
$$

### 4.2 Tier B: product self-reference

Tier B never treats a satellite or radar product as truth
(`data/products/common.py`).

**Shifted geometry (primary, factor 1).** Native cells are the source.
The target is the native grid shifted by half a cell via
`shifted_edges`: the two outer edges are anchored at the native
boundary and every interior edge moves halfway toward its right-hand
neighbor, the unique closure that keeps the target fully covered while
the same width. The reference is the exact overlap-weighted average of
the native cells under each shifted target cell, computed
independently of any candidate. As Section 3 shows, the conservative
candidate reproduces this exactly, so shifted rows carry no
discrimination content for it.

**Reconstruction geometry (secondary, factor 2 or more).** Native cells
are the reference (truth). The source is an exact block average at the
declared factor (`data.grid_ops.block_average`), and the three
candidates regrid it back to the native grid. This measures aggregation
loss (a common floor) plus method error together; absolute error values
overstate method-attributable error, but differences between methods
remain meaningful. It is documented as a sensitivity layer in the
export manifest, not a defect-4-clean primary.

**Unnested geometry (sensitivity layer, coprime ratio).** Native cells
are again the reference. The source grid lays `coarse_cells` equal
cells over every run of `factor` native cells, 4:3 in the tests, with
its edges interpolated between native edges (`_unnested_edges`), so
some native cells straddle two source cells and the identity of
Section 3 does not hold. The source field is the exact overlap average of the
native cells under each source cell (`overlap_weighted_average`), and
the candidates regrid it back to the native grid. The event validator
requires `coarse_cells` odd, coprime with `factor` and smaller than
it: an even count puts native centres on source edges and ties
nearest, and a reducible ratio is a smaller one under another name.
The geometry is a controlled construction, not a model of the product
pair. IMERG's 0.1 degree edges and MRMS's 0.01 degree edges both lie
on the 0.01 degree lattice, so the two products nest at 10:1 on every
committed window
(`test_course_sample_product_grids_nest_at_ten_to_one`), and a remap
between them is a nested case, not this one. The unnested geometry
instead gives the rain fields the non-commensurate case Tier A
samples. Like reconstruction it combines aggregation loss with method
error and is labeled a sensitivity layer in the export manifest. The
pilot driver emits shifted and factor-2 reconstruction events only.

**Provenance labels.** Every Tier B row carries `reference_provenance =
"product-self-reference"` (schema 0.5 and later), alongside Tier A's
`"analytic-exact"`. Statistics are always grouped by this column, never
pooled.

**Vacuous-row rule.** A row that is definitionally exact rather than a
real skill comparison, currently only conservative under shifted
geometry, is marked `accuracy_discrimination = "vacuous-exact-
agreement"`. `filter_discriminating_labels` (`data/contract.py`) drops
these before training or evaluation; `tierb_data.load_tierb_estate`
applies it automatically.

---

## 5. Pre-execution features

### 5.1 Tier A measured features

`manufactured.measured_field_features` computes every feature from the
source cell means and grid geometry alone, never generator parameters.

**Gradient percentiles.** The 50th and 95th percentiles of local
gradient magnitude, $\sqrt{(\partial y/\partial x)^2 + (\partial
y/\partial y)^2}$, from `numpy.gradient` in kilometers.

**Intermittency.** The fraction of cells deviating from the median by
more than 30 percent of the field's range:

$$
\text{intermittency} = \frac{1}{N}\sum_k \mathbb{1}\bigl[|y_k - \tilde{y}| > 0.30 \cdot \operatorname{ptp}(y)\bigr] \tag{10}
$$

or 0.0 when the range is zero.

**Feature scale.** `feature_scale_km` is measured: the smaller of the
along-x and along-y FFT autocorrelation e-folding lengths of the source
means (`_autocorrelation_efold_km`), the first lag where the
`fft2`/`ifft2`-based autocorrelation drops below $1/e$, clamped to
$n \mathbin{//} 2$ lags per axis. When no crossing is found within that
half-window, or the field is spatially constant, the value returned is
the clamped upper bound $(n \mathbin{//} 2) \cdot \text{cell\_km}$, a
lower bound rather than a measurement. Final value floored at 1.0 km:
$\max(\min(\text{scale}_x, \text{scale}_y), 1.0)$ (11).

**Audit-only column.** `_field_features` also records
`audit_generator_feature_scale_km` from generator parameters, excluded
from both `model.NUMERIC_FEATURES` and `CATEGORICAL_FEATURES`, so it
never reaches a model.

### 5.2 Tier B features from the coarse source field

`data/products/common.py::compute_field_features` computes the same
family of descriptors from whatever field a user actually holds
pre-execution (`item.coarse`, at `item.source_resolution`), never from
the reference. The feature list (`tierb_data.TIERB_NUMERIC_FEATURES`):
`src_res_deg`, `dst_res_deg`, `resolution_ratio`, `lat_min`, `lat_max`,
`lon_min`, `lon_max` (window geometry), plus `mask_fraction`,
`gradient_p50`, `gradient_p95`, `variogram_range_km`, `zero_fraction`,
and `value_discreteness`; categorical features are `variable`,
`semantics`, `src_grid_kind`, `dst_grid_kind`, `method`
(`TIERB_CATEGORICAL_FEATURES`). Resolution is the median finite
cell-edge spacing on the source grid, in degrees.

**Variogram clamp caveat.** `variogram_range_km` reuses Tier A's
autocorrelation recipe (`data.grid_ops.correlation_range_km`) and
inherits its ceiling. On the M1 pilot's 1-degree IMERG windows, all
four configurations reported the identical 55.5975 km ceiling, since
none decayed below $1/e$ within the search window; MRMS's larger,
finer crops resolved real decay (11 to 16 km). At the pilot window
size this feature cannot discriminate among IMERG rows.

**The 2026-09-02 correction.** Before this date, reconstruction-
geometry features were computed from the reference (fine-truth) field
instead of the coarse source, leaking the fine field's texture
(`gradient_p95`, `variogram_range_km`, `zero_fraction`,
`value_discreteness`) into a supposedly pre-execution feature: a model
trained on it would effectively preview the answer for every
reconstruction configuration. The fix (`_write_event` now calls
`compute_field_features(item.coarse, ...)`) was one of four
rejection-class defects the 2026-09-02 scientific review found; every
Tier B rung's numbers in this document use the corrected features.

---

## 6. Outcome metrics

### 6.1 Tier A

Outcomes are computed in `make_manufactured_plan_outcomes` against the
exact target means (Section 4.1). Every normalized outcome shares one
per-event scale:

$$
\text{scale} = \max\bigl(\operatorname{ptp}(y_{\text{exact}}),\ 0.05\, |\overline{y_{\text{exact}}}|,\ 10^{-12}\bigr) \tag{12}
$$

$$
\text{accuracy\_error} = \frac{\operatorname{mean}(|\hat{y} - y_{\text{exact}}|)}{\text{scale}}, \qquad
\text{abs\_bias} = \frac{|\operatorname{mean}(\hat{y} - y_{\text{exact}})|}{\text{scale}} \tag{13, 14}
$$

**Relative conservation defect**, the discrepancy between candidate and
exact area-weighted integrals, relative to the exact integral's
magnitude ($A_c$ = target cell area):

$$
\text{conservation\_defect} = \frac{\bigl|\sum_c \hat{y}_c A_c - \sum_c y^{\text{exact}}_c A_c\bigr|}{\max(|\sum_c y^{\text{exact}}_c A_c|,\ 10^{-12})} \tag{15}
$$

**Spectrum deviation.** Each field's centered real 2-D FFT power
spectrum is normalized to sum to one (excluding the zero-frequency
mode), and the deviation is half the total absolute difference:

$$
\text{spectrum\_deviation} = \tfrac{1}{2} \sum_{k} |\hat{P}(k) - P^{\text{exact}}(k)| \tag{16}
$$

returning 0.0 when both spectra are degenerate and 1.0 when only one
is. **Runtime** is the median of repeated `perf_counter` timings; **peak
memory** is a working-set estimate from source, target, and each
operator's intermediate-array footprint (`_working_memory_mb`).

**Nearest tie share.** `nearest_tie_fraction` is the share of an
event's target cells whose column or row center has a second source
center at most $1 + 10^{-9}$ times as far away as its nearest one
(`NEAREST_TIE_REL_TOL`). A source axis with one cell marks nothing.
`make_manufactured_plan_outcomes` computes it from the two grids after
the grid draws and before any field is drawn, consuming no random draw,
and writes it to every row of the event. It is not a model feature. It
is in neither `model.NUMERIC_FEATURES` nor `CATEGORICAL_FEATURES`.

### 6.2 Tier B

`eval.metrics` computes:

$$
\text{rmse} = \sqrt{\frac{\sum_c w_c (\hat{y}_c - y_c)^2}{\sum_c w_c}}, \quad
\text{mae} = \frac{\sum_c w_c |\hat{y}_c - y_c|}{\sum_c w_c}, \quad
\text{bias} = \frac{\sum_c w_c (\hat{y}_c - y_c)}{\sum_c w_c} \tag{17, 18, 19}
$$

$$
\text{variance\_ratio} = \frac{\operatorname{var}(\hat{y})}{\max(\operatorname{var}(y),\ \text{tiny})} \tag{20}
$$

(1.0 when both are numerically constant). **Relative conservation
defect.** One column, `conservation_defect_rel`, holds two quantities.
On reconstruction and unnested rows it is the per-block L1 of equation
(21): the prediction is aggregated onto each source cell by valid-area
mean (`block_aggregate` for nested blocks, `_block_conservation` over
exact overlaps for an unnested source) and compared with the source
value that cell holds:

$$
\text{conservation\_defect\_rel} = \frac{\sum_b w_b\, |\operatorname{agg}_b - c_b|}{\max(\sum_b w_b\, |c_b|,\ \text{tiny})} \tag{21}
$$

restricted to source cells with a scored target cell and a finite
source value. Coarsening pairs also store the signed per-cell map
`conservation_defect_block_<method>` and its weight
`conservation_block_valid_area_<method>`, the $w_b$ of equation (21):
the area of the source cell under the target cells the method scored,
zero where it scored none, so a finite defect always has a positive
weight (schema 0.6). On unnested rows the scalar is the stored map's L1
under the stored weight; on reconstruction rows it is still formed by
`metrics.conservation_defect_rel` over nested blocks, whose weights
equal the stored ones to rounding. Either way it comes back from the
pair alone where cells are missing, with no grid rebuilt. On shifted
rows the column is a domain total in the
form of equation (15), the weighted difference integral over the
weighted absolute reference integral, and Tier A's column is the
domain total of equation (15) itself. The two forms coincide only for
an operator that is exact under nesting. Under factor-2 reconstruction
both are machine epsilon for nearest and conservative, while bilinear,
which has no such identity, keeps a domain total at rounding and a
per-block L1 of 0.04 to 0.09 on the real products. Off nesting the
first-order conservative operator still delivers every source cell's
integral to the target grid, so its domain total stays at rounding,
but re-aggregating its output no longer returns each source value, so
its per-block L1 is not zero: 0.160 on an 8 by 8 rain field at 4:3,
against 0.135 for nearest and 0.188 for bilinear
(`test_conservation_label_names_two_quantities_that_agree_only_under_nesting`).
Section 7 compares the column with one budget whatever form the row
holds. Which quantity H4 names on non-nested geometry is left to the
preregistration (the repository-level
`notes/publication-plan-2026-10-23.md`), not decided here.
`unmapped_target_frac`, `nan_bleed_count`, `runtime_s`, `peak_mem_mb`,
and `cost_usd_est` are also measured: `_measure_operator` runs each
candidate twice per repeat (filled field, all-valid support field) to
separate geometric non-mapping from source-NaN bleed, and peak memory
uses a dedicated `tracemalloc` pass that refuses to run if tracing is
already active elsewhere.

---

## 7. Budgets and joint pass

**Tier A: `ManufacturedBudgets`** (`terraroute.budgets`), exploratory
screening values, not a claim of universal acceptability: accuracy
0.02, bias 0.05, conservation 0.01, spectrum 0.30, cold latency 0.10 s.

**Tier B: `TIERB_REGISTERED_BUDGETS`**, preregistered 2026-09-02 before
the test split opened: MRMS accuracy 0.05, IMERG accuracy 0.10,
conservation 0.01 for both. The conservation budget is applied to
`conservation_defect_rel` as each row holds it, a domain total on
shifted rows and in Tier A, a per-block L1 on coarsening rows (Section
6.2). Tier A's 0.02 default is unattainable on
IMERG's reconstruction task (minimum achievable normalized error across
train and calibration is 0.036); 0.05 and 0.10 are the smallest values
in a {0.02, 0.05, 0.10} sweep at which any policy passes at all.
`add_tierb_accuracy_scale` computes `accuracy_error = rmse /
reference_scale` using the scale formula of equation (12), reading
`fine_truth` back from each pair's `.nc` file (cached per config_id,
since the writer does not retain the truth array).

**Joint-pass rule.** An event or configuration passes only if every
applicable budget is met:

$$
\text{joint\_pass} = \text{eligible} \wedge \bigwedge_{\text{outcome}} \bigl(\neg\text{applicable} \vee (\text{outcome} \le \text{budget})\bigr) \tag{22}
$$

(`budgets.add_joint_pass`, `tierb_budgets.add_tierb_joint_pass`). An
ineligible plan is never labeled successful. A missing budget, chiefly
conservation for an intensive quantity, is never a reason to fail;
conservation is checked only when `semantics == "extensive"`.

---

## 8. Estimator ladder

**Physics rule.** Tier A's `policy.deterministic_incumbent`: nearest
for categorical, conservative for extensive with valid bounds, bilinear
otherwise, falling back to nearest then any eligible plan. Tier B's
`tierb_policy.tierb_physics_rule` returns the constant
`"conservative"`, because both conditions are always true for real
data: every product is precipitation and every window is fully covered
by construction. On reconstruction rmse it is not a strong incumbent
(bit-exact identical to nearest, Section 3), and bilinear is the true
rmse oracle on most real configurations; it remains scientifically
correct for mass conservation, which rmse alone does not score.

**Shrinkage lookup.** `evaluation.lookup_baseline_predictions`, used
because a flat per-method mean was found too weak a bar for H1. Returns
the training mean over the finest matching key with at least 3 rows,
falling through a fallback cascade:

$$
(\text{method}, \text{source\_family}, n_{\text{source}}, \text{resolution\_band}) \to (\text{method}, \text{source\_family}, n_{\text{source}}) \to (\text{method}, \text{source\_family}) \to (\text{method}) \tag{23}
$$

falling back to the unconditional training mean if even the coarsest
key has fewer than 3 rows.

**Per-method additive GAM.** `tierb_gam.TierBGAModel` (rung 2) fits one
independent `RidgeCV` over a `SplineTransformer`-preprocessed space per
method (`n_knots=3`, selected by sweeping {2,3,4,5} on calibration
regret), not one pooled model with `method` as an input. A pooled
additive model was tried first and provably cannot route: since every
feature but `method` is identical across a configuration's rows
(Section 5.2), a model with no interaction term can only add `method`
as one global constant offset, so the argmin is the same method for
every configuration, mathematically equivalent to always choosing the
single best fixed method. One curve per method, sharing a preprocessor,
removes that ceiling.

**Pooled gradient boosting.** `tierb_gb.TierBGBModel` (rung 3) is the
opposite design: one pooled `HistGradientBoostingRegressor` with
`method` as a native categorical input
(`categorical_features="from_dtype"`), since tree splits have no
additive-offset limitation and can condition on `method` jointly with
any feature at any depth. Tier A's `model.TerraRouteModel` uses the
same model family (one `HistGradientBoostingRegressor` per outcome,
plus a `HistGradientBoostingClassifier` for joint-pass) with a
`OneHotEncoder` preprocessor rather than native categorical support, a
deliberate, disclosed difference between the two tiers.

**Small CNN.** `tierb_cnn.TierBCNNModel` (rung 4, the ladder's last
rung) reads the coarse source field as a 2-channel image (per-sample
standardized field with NaNs zeroed after standardizing, plus a finite
mask) through two 3x3 convolution blocks (2 to 16, then 16 to 32
channels, padding 1, no pooling between blocks so a 5x5 IMERG window
still has spatial extent), adaptive average pooling to a 32-length
embedding, concatenated with robust-standardized numeric features and a
one-hot method encoding, and a 64-unit MLP head to a single
non-negative softplus output. Optimized with AdamW, L1 loss, batch size
32, up to 200 epochs, early stopping on calibration L1 with patience
20, restoring the best-calibration-loss weights. **Dead-gradient fix:**
because a configuration's shared image feeds rows with divergent
targets, training the encoder at the head's learning rate collapsed the
shared hidden layer into a dead-ReLU or saturated-softplus regime;
scaling the encoder's learning rate to one tenth of the head's
(`_ENCODER_LR_SCALE = 0.1`) resolved this in every test that had
reproduced it, both groups still trained under one `AdamW` instance. On
real data (about 70 configurations per product), the CNN neither adds
routing value over the best fixed method nor passes the budgets; it
predicts rmse about as well as gradient boosting and closes the ladder
with a reportable null result, an outcome the proposal's contingency
plan anticipated, not a defect to tune away.

**Tier A outcome and pass-probability models.**
`model.TerraRouteModel.fit` trains one `HistGradientBoostingRegressor`
per outcome in `model.OUTCOMES` (accuracy_error, abs_bias,
conservation_defect_rel, spectrum_deviation, cold_latency_s,
peak_mem_mb) and one `HistGradientBoostingClassifier` for the
joint-pass label, on a `ColumnTransformer` (median-imputed numeric,
most-frequent-imputed and one-hot categorical). The classifier's raw
positive-class probability is passed through isotonic regression
(`sklearn.isotonic.IsotonicRegression`, fit on calibration) for a
calibrated pass probability, skipped only when calibration lacks two
distinct labels or raw values, in which case the raw probability is
used uncalibrated.

---

## 9. Uncertainty

**Split-conformal intervals.** `conformal.finite_sample_quantile` is
shared by every rung (extracted so Tier A and Tier B cannot silently
drift apart). For calibration residual scores $s$ and coverage $\alpha$:

$$
q = \min\Bigl(1,\ \frac{\lceil (n+1)\, \alpha \rceil}{n}\Bigr), \qquad \text{radius} = \text{Quantile}_{\text{higher}}(s,\ q) \tag{24}
$$

This finite-sample correction (Vovk, Gammerman, & Shafer, 2005) gives
the interval at least nominal coverage on new exchangeable data.
Residuals are grouped by the held-out unit (`event_id` for Tier A,
`config_id` for Tier B) and reduced to one score per unit by the
maximum absolute residual, preserving the unit as the level of
exchangeability.

**The coverage guarantee applies at that same grouped unit, and
evaluation must score it there (revision 1.2, 2026-09-03 correction).**
Because the radius is calibrated from one score per event/config (the
maximum residual over that unit's candidate rows), the exchangeability
argument only bounds P(every candidate row of a new unit is covered),
not the fraction of individual rows covered. Scoring coverage per row
instead of per unit is mechanically optimistic: an event with two of
three rows inside the interval counts as 2/3 covered at the row level
and 0 at the calibrated level. `evaluation.event_interval_coverage`
implements the correct aggregation,
$\text{coverage}_{\text{event}} = \text{mean}_{\text{events}}\bigl(\text{all rows of the event covered}\bigr)$,
and every reported coverage number in Section 11 and
`VERIFICATION_MAP.md` Section 13 uses it. The row-level number is kept
alongside it for reference, never as the number checked against the
frozen band.

**Isotonic pass-probability calibration and ECE.** Calibration quality
is assessed by expected calibration error (`evaluation.
expected_calibration_error`, Guo et al., 2017), over 10 equal-width
bins:

$$
\text{ECE} = \sum_{b=1}^{10} \frac{n_b}{N} |\bar{p}_b - \bar{y}_b| \tag{25}
$$

with an empty bin contributing zero. Applied to Tier A's calibrated
joint-pass probability only; Tier B has no pass-probability model
(`frozen.py` records that building one for about 42 development
configurations per product was not worthwhile).

**Applicability envelope.** `applicability.ApplicabilityModel` answers
"has anything like this been seen before?", not "will this plan pass?",
disclosed as a heuristic, not a calibrated probability. Numeric
features are robustly standardized by the calibration set's own median
and scale (`_robust_scales`): the interquartile range, or a
normal-equivalent fallback when the IQR is degenerate,

$$
\text{scale}_{\text{fallback}} = \frac{Q_{0.95} - Q_{0.05}}{2 \times 1.645} \tag{26}
$$

A feature constant within tolerance across calibration is excluded from
the distance entirely and instead enforced as an exact-value veto (a
real prior incident: dividing a near-zero-spread feature by a
near-zero IQR produced a $10^{11}$ threshold on real IMERG data). The
threshold is the finite-sample quantile (equation 24, coverage 0.95) of
the calibration set's own leave-one-out mean distance to its $k=5$
nearest other rows (`_leave_one_out_distances`, dropping the self-match
by index). A candidate is scored:

$$
\text{applicability} = \begin{cases} \text{high} & \text{knn\_distance} \le \text{threshold} \ \wedge\ \text{unseen} = 0 \ \wedge\ \text{off\_constant} = 0 \\ \text{low} & \text{otherwise} \end{cases} \tag{27}
$$

with hard vetoes on any categorical level never seen during calibration
and on any calibration-constant feature whose candidate value differs
beyond tolerance.

---

## 10. Decision policy

**Tier A: `select_plan`.** Selects among one event's candidates in
three ordered stages: (1) an applicability veto fires `validate_first`
immediately if any candidate scores "low," before the probability
threshold is consulted; (2) among eligible candidates, those meeting
the calibrated joint-pass probability threshold are "supported," and
`validate_first` fires if none qualify; (3) among supported candidates,
the lowest predicted cold latency wins, with candidates within 5
percent of the minimum tied and broken by lowest predicted peak memory,
then plan id. **Validate-first semantics:** `evaluate_routing` treats
this decision as "measure every eligible candidate, then use the
oracle (best observed) choice," scored by the number of candidates
executed and the oracle's resolved outcome, not simply excluded.

**Tier B: `route_with_applicability` and abstention accounting.** Tier
B has no per-event probability model; `route_with_applicability`
overrides a routed choice with the literal string `"validate_first"`
for any configuration scored "low," leaving others untouched.
`evaluate_tierb_routing` and `evaluate_tierb_violations` exclude
abstentions from every regret and violation statistic, reporting
`n_routed`, `n_abstained`, and `coverage = n_routed / total_configs`
separately; a configuration missing entirely (neither routed nor
abstained) still raises as a genuine incompleteness.

---

## 11. Evaluation design

**The event as the sampling unit.** Every candidate plan for one event
stays together through every split and bootstrap resample.
`split.split_by_event` and `family_split.freeze_family_split` permute
whole units before slicing, and `evaluation._event_block_bootstrap_
interval` collapses to one value per event before resampling.

**Splits.** Tier A uses event-level train/calibration/test
(`split.split_by_event`, 60/20/20 default), with a validation partition
carved from train (`split.subdivide_train_events`, 25 percent), so
calibration is not asked to serve three purposes. Tier B splits by
whole `(product, region, season)` family (`family_split.
freeze_family_split`, `tierb_family_key`, season from the timestamp's
month), so two geometry variants of one observation, or nearby-season
events from the same product and region, can never span a split; a
validation bucket is carved from train the same way
(`subdivide_train_split`). As frozen 2026-09-02 (seed 0, validation
fraction 0.25): Tier A is 1,125 train / 375 validation / 500
calibration / 500 test events (of 2,500 total); Tier B is 14 train / 5
validation / 6 calibration / 7 test families per product.

**Decision-value gate.** `opportunity.assess_decision_value`, run on
validation before any router is fit, measures the method rank-reversal
rate, the oracle joint-pass-rate gap over the fixed method, and the
oracle's mean relative accuracy gain, with descriptive bootstrap
intervals. Default thresholds (`DecisionValueConfig`): 0.10 minimum
rank-reversal rate, 0.03 minimum oracle pass-rate gap, 0.05 minimum
mean relative accuracy gain; failing any stops the pipeline before
model fitting (`stopped_before_model_fit`), itself a reported result.

**H1 through H4 statistics.** H1 (predictive skill): event-block
bootstrap interval on the MAE reduction against the strongest
registered baseline (Section 8), reported pooled and per family or
product. H2 (calibration): interval coverage against the frozen bands
and ECE (equation 25) against the frozen maximum. H3 (transfer):
whether H1 and H2 pass on a held-out family; for Tier B this is
structurally the test split itself. H4 (routing value):
`opportunity.compare_router_with_baseline` compares automatic choices
with a fixed baseline at matched coverage, with a bootstrap interval on
the paired violation-rate reduction and an exact two-sided McNemar test
on discordant pairs; Tier B's `evaluate_tierb_violations` plays the
analogous role against the budget vector. `evaluation.sbs_vbs_gap_
closed` reports the single-best-to-virtual-best gap-closed score
(Bischl et al., 2016; Kerschke et al., 2019):

$$
\text{gap\_closed} = \frac{m_{\text{SBS}} - m_{\text{router}}}{m_{\text{SBS}} - m_{\text{VBS}}} \tag{28}
$$

defined only when both baselines reach full coverage on the same
population the router faced (the comparability guard), else `None`.

**Simulation-based power.** `power.bootstrap_power` and
`minimum_events_for_power` simulate the identical bootstrap under an
assumed effect and standard deviation (Arnold, Hogan, Colford, &
Hubbard, 2011; Kleinman & Huang, 2016), since no closed form exists for
percentile-bootstrap power. Calibrated to the pilot's own H1 result
(per-event standard deviation about 0.00494), roughly 300 test events
reach 80 percent power; the 2,500-event Tier A design (500 test events)
reaches roughly 97 percent.

**Frozen thresholds.** `frozen.FROZEN` (immutable) records every
threshold, accepted 2026-09-02: H1 minimum relative MAE improvement
0.10 (interval must exclude zero); H2 overall coverage 0.85-0.95,
by-group coverage 0.80-0.975, ECE maximum 0.05; applicability coverage
0.95, k=5; H4 minimum common coverage 0.80; H4 probability threshold
0.50, hand-recorded from `terraroute-select-threshold`'s validation
output and flagged below the 0.80 target (maximum reachable was
0.635); both tiers' budgets (Section 7). The initial
`terraroute-test-open` ran once, by Marston Ward, 05:22 UTC-5 on
2026-09-03. An authorized second look and corrected third analysis reused
the same frozen test rows; the corrected record is not an independent retest
(see `VERIFICATION_MAP.md` §13).

**Initial 2026-09-03 verdicts (superseded by `VERIFICATION_MAP.md` §13).**

| Hypothesis | Tier A | Tier B (held-out families) |
|---|---|---|
| H1 skill | PASS pooled (0.36, excludes zero); FAIL on affine and front | not computed in this initial pass |
| H2 calibration | Initial row-level PASS overall (0.945); superseded by event-level correction | Initial coverage included shifted geometry; superseded |
| H3 transfer | not tested (family holdout would reuse test events) | is itself the transfer test |
| H4 routing | FAIL: coverage 0.63 vs 0.80 floor; worse than both fixed rules (violation 0.156 vs 0.114 single-best, 0.083 physics rule; McNemar p as low as 1.5e-6) | gate fails by construction; physics rule has zero MRMS violations and the lowest on IMERG; every router violates 60-100% |

This table is retained as the initial-pass audit trail only. Current
event-level coverage, family verdicts, and corrected Tier B restrictions
are recorded in `VERIFICATION_MAP.md` §13.

**Superseded by Section 11.7 (revision 1.2).** The table above used a
row-level H2 coverage statistic where the conformal guarantee applies
at the event level, and H1 has not yet accounted for a resolution key
lacking from the Tier B baseline; both are corrected below. The
headline stands, and is sharpened by the correction, not weakened.

---

### 11.6 Second look (revision 1.1): see 11.7 for the corrected numbers

A disclosed second pass over the same frozen test rows
(`terraroute-test-open --second-look`, `runs/test-open-2026-09-03-second-look/`)
produced the two statistics the first pass omitted. Tier A whole-family
holdout: predictive skill against the strongest baseline transfers to every
unseen family (affine 0.16, front 0.57, pulse 0.63, wave 0.11, all
intervals excluding zero), but calibration does not transfer (90 percent
interval coverage 0.42 on affine and 0.09 on wave; pass-probability ECE
0.10 to 0.68), so H3 passes only for front. The applicability envelope
returned validate-first on 100 percent of held-out events in every family,
because the unseen family label trips the categorical veto of Section 9.3;
the deployed policy therefore abstains on exactly the cases where its
intervals fail, which is the intended behavior, though it is the
categorical guard and not the distance threshold doing the work. Tier B
H1 on held-out region and season families: every rung beats the strongest
baseline for predicted RMSE (MRMS skill 0.80 to 0.86, IMERG 0.51 to 0.64,
intervals excluding zero), with the CNN strongest. Outcome predictability
on real products is therefore established, and Section 11.5 shows that it
does not translate into routing value under the registered budgets.
Verdict table as updated in `VERIFICATION_MAP.md` section 12.4, itself
now superseded by Section 11.7 below.

### 11.7 Corrected evaluation pass (revision 1.2), the current record

A code review found five defects in the H2/H3/H4 evaluation logic after
11.6 was written (Section 9's correction, above, is one of them). Marston
authorized one further disclosed pass, `terraroute-test-open
--corrected-pass`, over the same frozen test rows, re-scoring with the
corrected formulas and a persisted, reproducible benchmark
(`runs/test-open-2026-09-03-corrected/corrected_report.json`). No
threshold, budget, model, or split changed. Full tables:
`VERIFICATION_MAP.md` Section 13, which this section summarizes.

The most consequential correction is to H3: the frozen H3 rule is "H1
and H2 pass on the held-out family" (Section 11), and H2 includes the
ECE bound. The second look's own recomputation (11.6) checked skill,
interval, and coverage but not ECE, and reported front as the one
family passing H3. Every held-out family's ECE is in fact far above the
0.05 bound (0.10 to 0.68), so **H3 now correctly fails on all four
families, 0 of 4, not 1 of 4.** Wave's held-out interval coverage is
exactly zero at the event level: not one held-out wave event had every
candidate row inside its 90 percent interval. Skill still transfers to
every family (11 to 63 percent above the strongest baseline, every
interval excluding zero); the finding is specifically that calibration
does not transfer, not that the estimator has learned nothing about
wave or affine.

H2's event-level correction (Section 9) also moves the Tier A pooled
number from 0.945 (row-level, over the top of the 0.85-0.95 band) to
0.906 (event-level, comfortably inside it), and flips wave's by-family
verdict from a false pass (0.847, row-level, inside the 0.80-0.975
band) to a true fail (0.743, event-level, below it).

H4's coverage verdict is unchanged (FAIL, 0.63 against the 0.80 floor),
but with a reproducible benchmark the paired comparison against
single-best is no longer significant at the conventional level
(McNemar p = 0.071, was 0.035 under a non-reproducible run); the
comparison against the deterministic incumbent remains decisive
(p = 5.7e-6). The router is still directionally worse than both fixed
rules and still fails the coverage floor outright; only the strength of
one specific pairwise claim changed.

Tier B's H1 (10.2) now uses the same kind of geometry-aware baseline
Tier A's does (a fallback cascade including `resolution_ratio`, with
region read from the structured `event_index.json` field rather than
parsed from `family_key` text); every rung still passes on both
products, with the CNN strongest, and Tier B's violation and regret
tables (13.3) are unchanged, since geometry restriction was already
applied there.

**Corrected verdict table:**

| Hypothesis | Tier A | Tier B (held-out families) |
|---|---|---|
| H1 | PASS pooled (0.361); FAIL affine, front | **PASS**, every rung (0.55-0.87) |
| H2 | **FAIL full gate**: pooled coverage (0.906), ECE, and Brier pass; family coverage fails on affine/pulse (over) and wave (under) | exploratory configuration-level coverage; no family-cluster inference |
| H3 | Skill transfers (4/4); **calibration transfers to none (0/4)** | H1 passes; routing still fails on budgets |
| H4 | FAIL (coverage 0.63; still worse than both fixed rules) | gate fails by construction; physics rule wins |

The scientific headline from Sections 11 and 11.6 is unchanged and, on
the calibration-transfer point, sharper than first reported: a
support-aware estimator adds real skill where feature scale is
resolvable, on both the analytic and real-product tiers, but its
calibration does not survive a genuinely unseen family, on any of the
four families tested. The applicability envelope's categorical veto is
what makes that survivable in practice, since it abstains on every one
of those cases rather than silently returning an overconfident
interval. Report the 0-of-4 finding plainly; it is evidence for, not
against, requiring the abstention mechanism in any deployed version.

**Figures** (generated from `corrected_report.json` by
`terraroute-report-figures`; source PNGs in `docs/figures/`, PDFs
alongside the same command's output; every caption below is derived
from the JSON at generation time, not typed by hand).

![Tier A H1 skill by family and pooled, with the frozen 0.10 bar and the valid absolute-MAE-improvement bootstrap interval.](figures/fig01_h1_skill_by_family.png)

*Figure 1. Pooled H1 skill (0.36) clears the frozen 0.10 bar, with its
bootstrap interval (absolute MAE-improvement scale, right panel)
excluding zero, but affine and front fall short individually.*

![Tier A H2 coverage by family, corrected test reanalysis and H3 family holdout.](figures/fig02_h2_calibration.png)

*Figure 2. Both panels show 90 percent interval coverage by family, not
a reliability diagram: corrected test coverage over-covers against the
0.800-0.975 target band for affine and pulse, while the H3 family holdout
under-covers for affine and wave.*

![H4 automatic coverage vs violation rate, Tier A validation curve and the frozen test point.](figures/fig03_h4_coverage_risk.png)

*Figure 3. The validation curve never reaches the 0.80 coverage floor,
and at the frozen 0.50 threshold the test-set violation rate (0.149)
exceeds both fixed baselines at common coverage.*

![Tier B violation rates by policy, MRMS and IMERG, test set.](figures/fig04_tierb_violations_by_policy.png)

*Figure 4. Always-conservative posts the lowest violation rate on both
products (MRMS 0.00, IMERG 0.36), while every learned rung stays
substantially higher on both products.*

![Tier B RMSE regret vs violation rate by policy, test set.](figures/fig05_tierb_regret_vs_violation.png)

*Figure 5. Low regret and low violation never coincide: always-bilinear
and the CNN post near-zero regret but violate on almost every config,
while always-conservative keeps the lowest violation rate at the cost
of higher regret.*

![Tier A H3 whole-family holdout: skill vs coverage, corrected pass.](figures/fig06_h3_family_holdout.png)

*Figure 6. All four held-out families exceed the 0.10 skill bar, but
none also passes H3 overall once coverage and calibration error are
both checked against the frozen band and bound, and applicability
abstains on 100 percent of every family's held-out events.*

![Tier B H1 skill by rung, held-out families, corrected pass.](figures/fig07_tierb_h1_skill.png)

*Figure 7. On held-out families, every rung clears the frozen 0.10 H1
bar on both products (skill 0.55 to 0.87), with the CNN strongest on
each. The bootstrap interval for each rung is reported on the absolute
MAE-improvement scale in Section 11.7's Tier B H1 table; rescaling it
by the point-estimate baseline MAE onto this skill axis is not
statistically valid and is not done here.*

## 12. Known limitations and open items

From `docs/VERIFICATION_MAP.md` Sections 9 through 12, current as of
2026-09-03.

- **Shifted geometry carries no decision content**; every rung
  restricts to reconstruction geometry
  (`evaluate_tierb_routing(reconstruction_only=True)`). Report Tier B
  as a sensitivity layer, not a defect-4-clean primary.
- **Tier B sample size is small**: 28 MRMS and 25 IMERG reconstruction
  test configurations, well short of the roughly 300-event power
  requirement (Section 11); Tier B results are an exploratory pilot. A
  Tier B power analysis now has a fitted model to run against but has
  not been rerun.
- **A single global conformal radius over-covers smooth families and
  fails entirely on transfer**: Tier A H2 by-family coverage (event
  unit) is 1.000 on affine and pulse against a 0.80-0.975 band on the
  test set, and every held-out family's ECE is 0.10 to 0.68 against a
  0.05 bound (Section 11.7): H3 fails on calibration for all four
  families, wave's held-out event coverage is exactly zero. A
  per-family or conformal-prediction-with-covariate-shift radius is a
  natural, unbuilt extension; until built, the applicability envelope's
  abstention is load-bearing for any unseen family.
- **Hyperparameter and calibration double-dip**: every rung from GAM
  onward selects hyperparameters by comparing performance on the same
  calibration split the conformal radius is computed from, standard
  practice, disclosed in each rung's code, mildly optimistic about
  coverage.
- **IMERG's small windows limit certain features**: `variogram_range_km`
  is a window-size ceiling rather than a measurement at IMERG's
  registered sizes, and its smallest station-anchored windows (5x5 to
  10x10 cells) show a real high-zero-fraction tail on a few
  configurations, genuine spatial heterogeneity, not a decode defect.
- **Real-radiance GOES is deferred, not built**: it would need a new
  real-field provenance mode in omni-gridder's sweep exporter (whose
  validator regenerates the analytic suite from seed parameters and
  digest-matches it) and an exact curvilinear-to-rectilinear reference
  operator, for which no lightweight version exists
  (`ARCHITECTURE.md` §5). Field-structure realism instead comes from
  IMERG and MRMS; GOES self-reference is future omni-gridder roadmap
  work (Schmit et al., 2017, describes the ABI sensor involved).
- **Tier A's scope is narrower than the proposal envisioned**: the
  proposal called for cell-mean, cell-integral, bounded, categorical,
  and vector support across geographic, equal-area, conformal, and
  polar grids (Section 2.2). The current build covers scalar intensive
  and extensive fields on one planar geometry (Tier A) and real
  precipitation, always extensive (Tier B); categorical, bounded, and
  vector support, and CRS-family comparison, remain unimplemented, a
  genuine scope reduction, not an oversight.
- **og curvilinear-sweep estate ingestion remains deferred**: og's
  analytic curvilinear sweeps validate correctly through
  `SweepExportReader`, but a safe family key needs a change inside
  omni-gridder itself (its `config_id` has the same hyphen-ambiguity
  problem Tier B's had before its `event_index.json` fix). Deferred at
  M2, not revisited, since M3's rungs were built and gated against
  Tier A and Tier B alone.
- **Two second-look gaps from the 2026-09-03 run, closed.** Tier A's
  whole-family holdout for H3 and Tier B's H1 statistic were both
  computed, first in a disclosed second look (11.6) and then re-scored
  with corrected formulas in a disclosed corrected pass (11.7); both
  passes are on record as second/third looks at the same frozen test
  rows, never silent. Separately, one earlier prior exposure is on
  record: on 2026-08-28, aggregate regret metrics for the three fixed
  methods (not any fitted rung, not individual rows) were briefly
  computed against test during the rung-1 build, caught immediately and
  discarded before commit; the fixed-method baseline numbers on test
  are therefore formally a second look for those three methods, while
  every fitted rung's own numbers are a clean first look.
  `load_tierb_estate` now excludes test by default so this cannot recur
  by accident, and a persistent sentinel now enforces that no first
  pass can be repeated and that a corrected pass can only follow a
  recorded first pass.
- **Hyperparameter/calibration double-dip, benchmark reproducibility,
  and evaluation-formula correctness are now separately tracked
  concerns.** The double-dip bullet above remains open by design
  (standard, disclosed practice). Benchmark reproducibility is closed
  (`benchmark_store.py` persists one frame; `cold_latency_s` is still
  wall-clock in origin, but no longer regenerated per stage). Five
  evaluation-formula defects found by code review are closed (Section
  11.7); the `fix(evaluation)` commit and its message are the audit
  record for why the numbers in this document changed on 2026-09-03.
- **Two engineering-only relocations, no algorithm change (revision
  1.4).** The grid-resolution helpers behind Tier A/B feature computation
  and the CNN rung's coarse-field reconstruction now live in
  `data/grid_ops.py` rather than the removed legacy synthetic generator;
  the functions and their numerical behavior are unchanged, only their
  file moved. Separately, the Tier B loader gained a labels-only opt-in
  (`require_pairs=False` on `SweepExportReader`/`load_tierb_estate`) so a
  reduced-size course sample can ship without the paired netCDF store;
  the default remains fail-closed on a missing pair store for every
  other caller, and no feature, metric, or model changes when the
  opt-in is used, since it only ever governs what a caller may load, not
  what is computed from what it loads.
- **The conservation column holds two quantities (revision 1.5).**
  Shifted rows and Tier A carry a domain total, coarsening rows a
  per-block L1 (Section 6.2), under one budget. On the unnested
  geometry conservative passes the budget by the first and fails it by
  the second. H4 is tested on Tier A only (`FROZEN.h4_tested_on`). The
  quantity it names when it moves to non-nested geometry, and the
  September selectors that pick coarsening rows by
  `resolution_ratio != 1.0` and would pool unnested rows with nested
  ones, are preregistration and frozen-analysis decisions still open.

---

## 13. References

Arnold, B. F., Hogan, D. R., Colford, J. M., & Hubbard, A. E. (2011).
Simulation methods to estimate design power: An overview for applied
research. *BMC Medical Research Methodology, 11*, Article 94.
https://doi.org/10.1186/1471-2288-11-94

Bulgin, C. E., Thomas, C. M., Waller, J. A., & Woolliams, E. R. (2022).
Representation uncertainty in the Earth sciences. *Earth and Space
Science, 9*, Article e2021EA002129.
https://doi.org/10.1029/2021EA002129

Bischl, B., Kerschke, P., Kotthoff, L., Lindauer, M., Malitsky, Y.,
Fréchette, A., Hoos, H., Hutter, F., Leyton-Brown, K., Tierney, K., &
Vanschoren, J. (2016). ASlib: A benchmark library for algorithm
selection. *Artificial Intelligence, 237*, 41-58.
https://doi.org/10.1016/j.artint.2016.04.003

GDAL/OGR Contributors. (n.d.). *gdalwarp*. GDAL documentation. Retrieved
August 19, 2026, from https://gdal.org/en/stable/programs/gdalwarp.html

Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration
of modern neural networks. In *Proceedings of the 34th International
Conference on Machine Learning* (pp. 1321-1330). PMLR.

Jones, P. W. (1999). First- and second-order conservative remapping
schemes for grids in spherical coordinates. *Monthly Weather Review,
127*(9), 2204-2210.
https://doi.org/10.1175/1520-0493(1999)127%3C2204:FASOCR%3E2.0.CO;2

Kerschke, P., Hoos, H. H., Neumann, F., & Trautmann, H. (2019).
Automated algorithm selection: Survey and perspectives. *Evolutionary
Computation, 27*(1), 3-45. https://doi.org/10.1162/evco_a_00242

Kleinman, K., & Huang, S. S. (2016). Calculating power by bootstrap,
with an application to cluster-randomized trials. *eGEMs, 4*(1),
Article 1202. https://doi.org/10.13063/2327-9214.1202

Mahadevan, V. S., Guerra, J. E., Jiao, X., Kuberry, P., Li, Y., Ullrich,
P. A., Marsico, D. H., Jacob, R., Bochev, P., & Jones, P. W. (2022).
Metrics for intercomparison of remapping algorithms (MIRA) protocol
applied to Earth system models. *Geoscientific Model Development, 15*,
6601-6635. https://doi.org/10.5194/gmd-15-6601-2022

Rajulapati, C. R., Papalexiou, S. M., Clark, M. P., & Pomeroy, J. W.
(2021). The perils of regridding: Examples using a global precipitation
dataset. *Journal of Applied Meteorology and Climatology, 60*(11),
1561-1573. https://doi.org/10.1175/JAMC-D-20-0259.1

Schmit, T. J., Griffith, P., Gunshor, M. M., Daniels, J. M., Goodman,
S. J., & Lebair, W. J. (2017). A closer look at the ABI on the GOES-R
series. *Bulletin of the American Meteorological Society, 98*(4),
681-698. https://doi.org/10.1175/BAMS-D-15-00230.1

Taylor, K. E. (2024). Truly conserving with conservative remapping
methods. *Geoscientific Model Development, 17*, 415-430.
https://doi.org/10.5194/gmd-17-415-2024

Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic learning in
a random world*. Springer.

xESMF Developers. (n.d.). *xESMF: Universal regridder for geospatial
data* [Computer software]. Retrieved August 19, 2026, from
https://xesmf.readthedocs.io/en/latest/. Software archive:
https://doi.org/10.5281/zenodo.4294774
