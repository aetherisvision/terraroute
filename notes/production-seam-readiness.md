# TerraRoute production seam readiness

## 2026-08-08 measured gate

The Omni Gridder production seam was executed with its scientific oracle
requirement armed. This prevents a missing Julia runtime from turning the test
into a silent skip.

```bash
OG_REQUIRE_SEAM_ORACLE=1 ./scripts/dev-cargo.sh test --locked \
  -p og-verify --test sweep_gate \
  sweep_small_n_measures_labels_and_asserts_row_optimality \
  -- --exact --nocapture
```

The run used Omni Gridder commit
`0fbc045321c3173469042a1cf48d22473f5fe266` and the repository's pinned
HDF5 1.14, NetCDF, ecCodes, Rust, and Julia toolchain. It generated 36
configurations, measured 78 eligible method rows, and recorded 10 explicit
refusals. The selected row-optimality gate passed.

The run also reproduced an already-filed scientific contradiction. For
`sweep-flux-extensive-rectilinear-rectilinear-aggregation-rq02.00-f0`, the
selected conservative result had error `1.1409482337872753e-5`, while bilinear
had error `1.816700779965203e-6`, a factor of 6.28 lower. This case must remain
visible as a counterexample. It cannot be averaged away or used to claim that
one method is universally appropriate for an extensive quantity.

Twenty categorical rows were marked vacuous by construction. They are useful
for verifying exact agreement, but they are not discriminating accuracy
evidence and must be excluded from method-superiority claims.

## Consumer boundary

TerraRoute now validates the exact Omni Gridder `0.4` production contract. The
boundary enforces:

- all 35 Arrow columns in exact order, with exact type and nullability;
- unsigned `nan_bleed_count` values;
- complete reconciliation of labels, pair files, units, semantics, methods,
  counts, refusals, and manifest records;
- point-reference versus cell-average reference provenance;
- truthful marking of zero-error, non-discriminating rows;
- boolean or numeric 0/1 masks; and
- rectilinear or curvilinear source coordinates identified through CF metadata.

The file-level producer-to-consumer integration now passes. From a clean Omni
Gridder checkout at the recorded commit, the production exporter wrote and
re-read a schema `0.4` directory containing 36 configurations, 78 measured
method rows, 36 NetCDF pair files, and 10 explicit refusals. TerraRoute then
validated the same directory and every pair file:

```bash
uv run terraroute-validate-sweep --sweep-dir /path/to/omni-export
```

The validator reported four methods, rectilinear and curvilinear sources,
rectilinear, HEALPix, and point-list destinations, eight curvilinear-source
pairs, and `EPSG:4326` for every pair. The first consumer attempt exposed a real
wire-contract defect: Omni row and pair semantics use `smooth-intensive`,
`flux-extensive`, and `categorical`, while the optional manifest quantity-class
filter uses `intensive`, `extensive`, and `categorical`. TerraRoute had
incorrectly treated those vocabularies as identical. The reader now preserves
and validates them separately, and a regression test rejects future
conflation.

## What the measured gate establishes

It establishes that the production engine can execute a real small sweep,
record eligible outcomes and refusals, and expose scientifically meaningful
rank reversals and counterexamples. It does not establish the full TerraRoute
thesis. The current Omni sweep declares `EPSG:4326` and therefore does not test
whether alternative target projections are suitable for a variable or region.
It also does not establish uncertainty calibration, out-of-distribution
behavior, or routing value at common coverage.

## Initial multi-CRS diagnostic

The first live CRS-aware diagnostic executed 32 complete plans through Omni
Gridder: four analytic fields, four target CRS families, and nearest-neighbor
or bilinear interpolation. The source was a 1-degree EPSG:4326 CONUS grid. The
targets were a 0.5-degree geographic grid and nominal 50-km Lambert conformal
conic, Lambert azimuthal equal-area, and north polar stereographic grids. Truth
was evaluated independently from the analytic field at each target point. No
interpolated observational product was used as truth.

All measurements passed the integrity and coverage gates. Complete-plan error
varied by as much as 2,644.7 percent, and holding method fixed, CRS-associated
error varied by as much as 24.3 percent. This supports the narrow conclusion
that the submitted plan can materially change transformation error in this
controlled case.

It does not support an adaptive routing opportunity. Among the two tested
point-sampling kernels, geographic bilinear was the best plan for all four
continuous analytic fields. Its mean normalized RMSE was identical to the
event oracle, so fixed-plan regret was 0.0 percent. The registered routing
opportunity gate requires at least two event-winning plans and at least 5
percent regret for the best fixed plan. It failed. Conservative remapping,
EWA, bucket averaging, higher-order interpolation, categorical routing, and
vector-aware methods were not compared. This diagnostic therefore cannot
support a claim that bilinear is generally superior to other transformation
methods.

The first live audit also exposed that error spread alone is not a valid
routing gate. Distinct-winner and fixed-plan-regret requirements were added
after that observation, and the JSON artifact states this timing explicitly.
This run is therefore an exploratory viability audit, not a fully
preregistered confirmatory experiment.

The result has a second important limit. Each target grid was scored against
truth at its own cell centers. That directly measures transformation error and
sampling alignment, but it does not by itself measure whether one CRS is more
suitable for a scientific use. The source-aligned geographic plan has a
structural advantage under that endpoint. A defensible grid-suitability test
must hold a common downstream task and physical resolution or cost budget
fixed, then score projection-relevant outcomes such as cell area, gradients,
front geometry, vector rotation, conservation, or representation on a common
evaluation support.

The complete audit artifact is
`notes/experiments/terraroute-crs-opportunity-v0.1.json`.

## Minimum confirmatory multi-CRS experiment

The next experiment should make the complete transformation plan the candidate
unit. Each event should hold source truth and user budgets fixed while varying
the target CRS, target geometry, resolution, alignment, and eligible method.

| Factor | Minimum registered levels |
|---|---|
| Source geometry | rectilinear geographic, projected rectilinear, curvilinear |
| Target CRS family | geographic, Lambert conformal conic, polar stereographic, equal-area |
| Quantity | smooth intensive scalar, sharp front, extensive flux, categorical boundary |
| Resolution regime | aggregation, near-equal, refinement |
| Alignment | commensurate, half-cell offset, irregular or masked boundary |
| Method | nearest, bilinear, conservative or bucket average when scientifically eligible |
| Reference | analytic point value or analytic cell integral matched to the method's support |

GPM IMERG or another heavily interpolated product may be a real-data comparator,
but it cannot serve as numerical truth. The primary verification layer should
use analytic fields or an independently computed, higher-order reference.

The split unit is the whole transformation event, never an individual method
row. Confirmatory holdouts should remove complete source-target projection
families or product families so nearby configurations cannot leak across
training and test data.

## Predeclared evidence gates

1. **Contract gate:** every exported row and pair passes the `0.4` validator,
   and skipped or refused operations are explicit.
2. **Mechanism gate:** the sweep contains method and complete-plan rank
   reversals plus a material oracle advantage. Otherwise learned routing has no
   demonstrated decision opportunity.
3. **Forecast gate:** held-out event-level error MAE beats a development-only
   per-method and per-CRS mean, with an event-block bootstrap interval excluding
   no improvement.
4. **Calibration gate:** registered prediction intervals meet their coverage
   target overall and within projection, semantics, and resolution groups.
5. **Routing gate:** at the same automatic coverage, TerraRoute lowers the
   joint scientific-budget violation rate against both a fixed method and a
   registered deterministic metadata rule.
6. **Abstention gate:** coverage falls, rather than unsupported confidence
   rising, on a wholly held-out projection or grid family.

If the mechanism gate fails, the scientific conclusion is that the tested
domain does not justify learned routing. If forecast or routing gates fail,
the corresponding claim remains unsupported even if individual examples look
favorable.
