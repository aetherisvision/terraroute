# Geographic regridding smoke test

## Why this experiment exists

TerraRoute should measure transformation discrepancy from established
operators. The historical manufactured benchmark implements nearest-center,
bilinear, and conservative operations on a Cartesian unit square. Its
nearest-center calculation is valid for a full Cartesian rectilinear grid;
the issue is the limited geometry and the extra verification burden of
maintaining custom candidate operators. Those results alone do not establish
geographic behavior for OmniGridder.

This experiment establishes a library-backed geographic starting point.
It does not replace the historical operators or resolve the existing
nearest-tie diagnostic PR. Library tie policies and boundary handling must
remain explicit when future accuracy comparisons are designed.

## Scientific explanation for Dennis

**The concern is fitness for purpose, not a failure of the Cartesian math.**
The historical nearest operator compares physical Cartesian center coordinates
and uses `argmin` to retrieve their nearest indices. On a complete Cartesian
product grid, independently selecting the closest row and column minimizes
the full Euclidean center distance. Different source/target array sizes do
not invalidate that result; vectorization does not remove the comparisons.

TerraRoute's intended contribution for OmniGridder is preflight assessment of
transformations of geographically located Earth-system data. The Cartesian
unit-square benchmark alone could never establish that capability: it has
no Earth geometry, longitude seam, or geographic cell-area model. Assigning
kilometre resolution labels does not supply those missing geometries. Its
generator also tests refinement only, leaving coarsening unassessed.

A projected Cartesian grid can be scientifically appropriate when its CRS,
metric, cell support and transformation are declared. This historical
unit-square experiment is not such a geographic CRS transformation. Likewise,
raw longitude/latitude degrees are not interchangeable with Cartesian
distances or square-degree areas with physical areas.

Maintaining custom candidate algorithms also makes implementation verification
part of the research burden. Established libraries reduce that burden and
identify the actual operator being assessed. They do not eliminate numerical
error or decide quantity semantics and boundary policy for us.

The new functions delegate the kernels to ESMF and Pyresample and expose their
configuration. They establish an executable geographic foundation, not a
replacement scientific result. Point interpolation and conservative cell-mean
remapping require support-appropriate references in the later accuracy study.
Changing engines may change labels; any migration must be explicit and
versioned rather than silently rewriting the historical evidence.

## Run the examples

Run from this directory with the existing Pixi installation:

```sh
pixi run smoke
pixi run lint
pixi run examples
```

Pixi installs the Conda-forge ESMF/ESMPy native stack and Python dependencies
in an isolated `.pixi/` environment. `pixi.lock` records the resolved versions.
The main package's uv environment and historical study operators are untouched.

## Where Dennis can inspect each example

- `cases.py`: `coarse_to_fine_case()` and `fine_to_coarse_case()` explicitly
  construct each grid pair. Shapes, coordinates, support, and domain choice
  are documented in their docstrings.
- `operators.py`: separate `nearest()`, `bilinear()`, and `conservative()`
  functions call xESMF directly and document the selected boundary policies.
- `smoke.py`: `check_esmf()` checks one selected ESMF method;
  `check_pyresample_nearest()` checks nearest-neighbor and the metre cutoff.
  `run()` only selects and assembles these cases.

Each callable includes a usage example. `pixi run examples` executes the
docstring examples. Individual cases can also be run from the command line:

```sh
pixi run smoke --method bilinear --direction coarse_to_fine
pixi run smoke --method conservative --direction fine_to_coarse
pixi run smoke --method nearest
pixi run smoke --method pyresample_nearest
```

Outputs are JSON printed to the terminal. A failed invariant raises an
assertion and exits unsuccessfully; run normally, without Python's `-O` flag.

The script imports ESMPy, uses xESMF's global grid constructor to create
geographic grids, and exercises both 10° → 4° and 4° → 10° transformations
(18 × 36 and 45 × 90 cells):

- xESMF/ESMF: nearest source-to-destination, bilinear, first-order conservative.
- Pyresample: KD-tree nearest-neighbor with an explicit 1,000 km search cutoff;
  a separate 1 m cutoff checks that unmapped targets are returned as NaN.

Assertions check output shape, mapped-cell constant preservation, expected
coverage, and conservative tracer-integral preservation using ESMF cell areas.
Bilinear targets beyond the source-center latitude footprint may be unmapped;
their counts are reported. Longitude is periodic for nonconservative methods;
xESMF handles the closed global geometry for conservative remapping.
No extrapolation is enabled for bilinear. ESMF nearest and Pyresample nearest
have different coverage policies; this is not an equivalence assertion.

The synthetic tracer is assigned as cell means, without claiming it is an
exact integral of the smooth generating formula. No accuracy metric, study
estate, held-out data, frozen record, or confirmatory result is used. Timings
are individual diagnostic calls, not performance benchmarks. Dedicated seam
and pole assertions, curvilinear grids, masks, and independent geographic truth
remain future cases.

The shared whole-sphere domain is deliberate. An initial regional fixture
with equal numeric latitude bounds failed constant preservation at partly
covered conservative boundary cells: ESMF joins corners by great-circle arcs,
so different longitude subdivisions change the regional polygon boundary.
The global fixture avoids this mismatch without relaxing the tolerances.

References: [xESMF API](https://xesmf.readthedocs.io/en/stable/user_api.html),
[installation](https://xesmf.readthedocs.io/en/stable/installation.html),
[ESMF regridding](https://earthsystemmodeling.org/regrid/),
[Pyresample KD-tree API](https://pyresample.readthedocs.io/en/stable/api/pyresample.kd_tree.html).

## Next research steps

Before integrating these operators into TerraRoute's study, define independent
geographic reference fields with the appropriate point/cell support, then
measure discrepancy for refinement, coarsening, shifted grids, and declared
coverage policies. Add targeted seam, pole, mask, and curvilinear cases as
required by the intended application. Record library versions and distinguish
weight construction from repeated application. Any revised-study adoption
needs its own scientific design and provenance; these smoke checks are not
accuracy, calibration, or routing evidence.
