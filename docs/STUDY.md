# The redesigned study: modules, phases and code

The AAI-590 offering runs from Tuesday 2026-10-20 to Monday 2026-12-07; each
module is due on Day 7, a Monday, at 11:59 pm Pacific. The September 2026
study is the development stage: its code, frozen thresholds, splits and
results stay at the root of `src/terraroute/` and
[VERIFICATION_MAP.md](VERIFICATION_MAP.md) §13 as the record, and its test
rows are development data. The redesigned study is one study for both the
capstone report and the planned GMD paper. Its design is in
`capstone/notes/publication-plan-2026-10-23.md` (the publication plan) and
`capstone/notes/training-data-plan-2026-10-23.md` (the training data plan).

## Schedule

| Module (due) | Course deliverable | Phase and study work | Code | Notebook | Gate |
|---|---|---|---|---|---|
| 1 (Mon Oct 26) | Team, topic, dataset, introduction draft | **0** Freeze and hash the held-out set: regions, the year 2026, external tests | `study/holdout.py`, `data/products/windows.py`, `data/holdout/` | — | Fable review; Marston signs by committing the manifest |
| 2 (Mon Nov 2) | Project management plan | **1** The twelve code fixes, each with a test | fixes in place in `terraroute/`, `data/` | — | Copilot and Grok review on every PR |
| 3 (Mon Nov 9) | Data cleaning, EDA, dataset summary | **2** Freeze the Tier A ranges by amendment before any draw; build the estates; record labels and plan features | `study/estates/`, `study/features/`, `study/eda.py` | 01, 02 | Data manifests reviewed |
| 4 (Mon Nov 16) | Methods and tools, background draft | **3** Baselines and models on training and validation data | `study/baselines/`, model ladder | 03, 04 | Fable review of the analysis |
| 5 (Mon Nov 23) | Training begun, methods draft | **4** Preregistration frozen, then the one calibration run | `study/preregistration.py`, `study/calibration/` | 04, 05 | Fable review; Marston signs |
| 6 (Mon Nov 30) | Training complete, results started | **5** The one confirmatory run on the held-out set | `study/confirmatory.py` | 06 | Run once, recorded |
| 7 (Mon Dec 7) | Presentation, repository, report | **6** Report, repository, presentation | `capstone/report/`, this repository | all six, PDFs | Fable review; Marston approves |

The model ladder must keep at least one neural network (the Tier B CNN
rung, `terraroute/tierb_cnn.py`) and real model training, as the course
requires.

## Layout

```
src/terraroute/
  data/           ingestion, contract, splits; windows.py registers the 24 new MRMS windows
  eval/           shared metrics
  (root modules)  the September 2026 study (development record); Phase 1 fixes land here
  study/          the redesigned study, one part per phase
    holdout.py      Phase 0  held-out set, frozen and hashed; HoldoutGuard
    operators/      library regridding operators on longitude-latitude grids (xESMF, ESMF; ATBD 3.2)
    estates/        Phase 2  cases and geometries on GeoGrid, the schema 0.7 writer on the
                             library operators, continuous Tier A generator, MRMS scale-up,
                             IMERG via Harmony, terraroute-estates
    features/       Phase 2-3  weight-matrix diagnostics, grid geometry and ties, scale, outcomes;
                             frame.py is the ladder's loader, split by family
    eda.py          Phase 2  cleaning checks and exploratory tables on the estates' train and
                             validation rows, written to one dated file under report/tables
    baselines/      Phase 3  estimation variance; physics_rule.py is rung 1 and chooses the
                             ladder's baseline on validation; additive.py is rung 2, one
                             additive curve per method; gradient_boosting.py is rung 3, one
                             pooled boosted model under the thread cap; cnn.py is rung 4,
                             September's CNN on the coarse field, stopped on held-out
                             train families; expected_error.py routes a config by the
                             geostatistical expected error of each method; strongest
                             September baseline
    calibration/    Phase 4  upper_quantile.py fits the upper quantile of the log error on
                             train rows; cqr.py is the primary score and
                             locally_weighted.py the secondary; hierarchical.py calibrates
                             either with the family as the unit; risk_control.py sets
                             the execute-or-validate margin; compare.py compares the
                             three scores on validation rows; run.py makes the one
                             calibration run from the frozen preregistration, and its
                             rehearsal on validation rows
    preregistration.py  Phase 4  the preregistration as a typed document with one hash, frozen
                             once, verified on load and cross-checked against the estates'
                             hashes, the held-out chain and the split rule; the frozen file
                             goes to data/preregistration/
    confirmatory.py     Phase 5  (built in its phase)
data/holdout/     the frozen held-out manifest and its hash (Phase 0)
data/preregistration/  the frozen preregistration and its hash (Phase 4)
data/calibration/  the attempt log and the record of the one calibration run (Phase 4)
data/estates/     the built estates' manifests and hashes (Phase 2 record)
notebooks/        the six rubric notebooks; each gains the redesigned study in its module
```

## Prototypes to promote

The worked examples in `capstone/notes/worked-examples/` reproduce the
project's own operators and were reviewed twice; these pieces move into the
package in their phase, with tests:

| Prototype | Destination |
|---|---|
| `tier_a.py` `SpectralField`, `nearest_ties` | `study/estates/tier_a_spectral.py`, `study/features/geometry.py` |
| `explore_plan.py` hour loop and windows | `study/estates/mrms_scaleup.py` (windows already promoted to `data/products/windows.py`) |
| `tier_b_current.py` `harmony_subset` | `study/estates/imerg_harmony.py` |
| `geostat_baseline.py` | `study/baselines/estimation_variance.py` |
| `we_common.py` fetch records and container checks | the estates' download layer |

The three estate prototypes were promoted on 2026-11-08 onto the library
operators of `study/operators/` (`notes/estates-spec-2026-11-08.md`);
`nearest_ties` remains for its phase. The estimation variance and the nugget of
`geostat_baseline.py` were promoted on 2026-11-14 to
`study/baselines/estimation_variance.py`. The fit of the model to the coarse
field in `study/baselines/covariance_fit.py` is the GSTools variogram estimate
and fit, which replaces the prototype's own fit.

The estates were built from the frozen chain on 2026-11-13 and 2026-11-14 (Tier A at
20,000 events; MRMS and IMERG on the 16 training windows); their manifests and
hashes are the record in `data/estates/`, with the IMERG range ending where the
Final Run ended.

Rung 1 was scored on 2026-11-14 with
`python -m terraroute.study.baselines.physics_rule <exports of one estate>`,
under a gate written before the run. The physics rule stays the ladder's
baseline on an estate when its mean rmse regret on validation rows is at most
every fixed method's. It was not on any of the three. Always bilinear had the
lowest validation mean regret on Tier A (0.0054 against the rule's 0.0382, 3,926
configs), on MRMS (0.0001 against 0.0364, 6,360 configs) and on IMERG (0.0203
against 0.0534, 3,772 configs), so always bilinear is the baseline rungs 2 and 3
have to beat. The rule's conservation defect was lower than always bilinear's on
all three, and rmse does not score that.

Three limits go with those numbers. Only configs with a row for every method
are scored, which leaves out shifted geometry (6,360 of 8,480 MRMS validation
configs and 3,772 of 5,658 IMERG ones are scored). Regret is averaged over
configs, and the MRMS and IMERG validation rows come from 25 and 22 families.
Before the gate was written, a probe of the train and validation rows had shown
that bilinear has the lowest rmse on most configs, as it did in September, so
the gate was written expecting the rule to fail it.

Rung 2 was scored on 2026-11-15 with
`python -m terraroute.study.baselines.additive <exports of one estate>`,
under a gate written before the module existed. The additive model clears the
gate on an estate when its routing has a strictly lower mean rmse regret than
the baseline on validation rows of complete configs. It is fitted on train rows
only, with three knots per input as in September, and nothing is tuned on
validation rows. It cleared the gate on Tier A (0.0046 against always bilinear's
0.0054, 3,926 configs) and did not on MRMS (0.0044 against 0.0001, 6,360
configs) or on IMERG (0.0249 against 0.0203, 3,772 configs). So always bilinear
stays the baseline on both products.

The Tier A margin is small. The model routes 3,312 of the 3,926 configs to
bilinear and differs from the baseline on 614, where it is better on 302 and
worse on 312, so the gain comes from the size of the differences. A 95 percent
bootstrap interval over the Tier A families, one config each and 2,000
resamples, puts the gap between 0.0003 and 0.0013 in the model's favour. The model was worse than the baseline in all 25 MRMS validation families
and in 21 of the 22 IMERG ones. The gate was written knowing rung 1's result and
September's, and expecting rung 2 to fail it. The baseline was chosen as the
lowest of four candidates on the same validation rows, and the ridge penalty is
chosen by leaving out single rows, which ignores families. Clearing this gate
does not retain a learned method, because the calibration and coverage gates
belong to Phase 4.

Rung 3 was scored on 2026-11-15 with
`python -m terraroute.study.baselines.gradient_boosting <exports of one estate>`,
under the same gate, written before the module existed. It is one pooled
gradient-boosted model with `method` as an input, fitted on train rows only with
September's settings (60 iterations, learning rate 0.1, 12 rows per leaf, seed
0). Early stopping is off, because the estimator's default would hold out a
tenth of the train rows by row above 10,000 rows. Nothing is tuned on validation
rows. It cleared the gate on Tier A (0.0046 against always bilinear's 0.0054,
3,926 configs) and on MRMS (0.000106 against 0.000111, 6,360 configs), a margin
of 0.000006 that the check below does not separate from zero. It did not clear
it on IMERG (0.0205 against 0.0203, 3,772 configs). Rung 2's regrets on the same
rows were 0.0046, 0.0044 and 0.0249.

Only the Tier A result is separable from the baseline. There the model routes
3,806 of the 3,926 configs to bilinear and differs on 120, where it is better
on 88 and worse on 32. A 95 percent bootstrap interval over the Tier A
families, one config each and 2,000 resamples, puts the gap between 0.0005 and
0.0011 in the model's favour. On MRMS the model's routing differs from the
baseline's on 454 configs and its regret on 444, and it is better in 16 of the
25 validation families, equal in 1 and worse in 8. An interval for the mean gap
over configs, with the 25 families resampled 2,000 times, runs from 0.000020 in
the model's favour to 0.000014 against it. So the MRMS pass meets the gate as
written and cannot be told apart from always bilinear. On IMERG the model was
worse in 15 of the 22 families, and the same interval runs from 0.0005 in the
model's favour to 0.0008 against it. The gate was written knowing the results of rungs 1 and 2 and
expecting rung 3 to fail on MRMS. The settings were selected in September on
other estates and are fixed here. Rung 2's limits on the choice of the baseline
and on what clearing this gate means apply unchanged.

Every fit and prediction runs under the thread cap of
`terraroute/compute_threads.py`. The gate fits took 0.66 s on Tier A (35,994
train rows), 1.13 s on MRMS (92,191) and 0.75 s on IMERG (53,296), each on 4
OpenMP threads, the limit of the shell they ran in. With no limit in the shell
the cap allows 16 threads at these sizes, and three fits each took 0.8 to 0.9 s,
1.1 to 1.3 s and 0.9 to 1.0 s. Four threads were the fastest setting measured
(0.6 s, 0.9 s and 0.6 s) and one thread took 0.9 s, 1.4 s and 0.8 s. With the
cap lifted, one Tier A fit took 10.0 s on 32 threads and 7.7 s on 64.
The routing on validation rows was the same at one thread as under the cap.

Rung 4 was scored on 2026-11-19 with
`python -m terraroute.study.baselines.cnn <exports of one estate>`,
under the same gate, read on the mean regret of three seeds. It is September's
network (`terraroute/tierb_cnn.py`, two 3x3 convolutions and mean pooling,
imported unchanged) with September's optimiser settings. It reads the coarse
source field of each config's pair file as an image, with the numeric inputs
that vary on its fit rows and a one-hot of `method`. It is fitted on train rows
only, on seeds 0, 1 and 2, with a budget of 60 epochs and a patience of 20.
Training stops on the absolute error of whole train families held out by a hash
of the family name, a fifth of them, and the weights are never refitted on those
families. No validation row chooses a weight or an epoch.

| Estate | Validation configs | Always bilinear | Rung 4, mean of three seeds | By seed | Seeds below the baseline | Rung 3 |
|---|---|---|---|---|---|---|
| Tier A | 3,926 | 0.0054 | 0.0019 | 0.0021, 0.0018, 0.0019 | 3 of 3 | 0.0046 |
| MRMS | 6,360 | 0.000111 | 0.000156 | 0.000162, 0.000103, 0.000204 | 1 of 3 | 0.000106 |
| IMERG | 3,772 | 0.0203 | 0.0144 | 0.0133, 0.0156, 0.0142 | 3 of 3 | 0.0205 |

Rung 4 cleared the gate on Tier A and on IMERG, where every seed is below the
baseline, and it is the first rung to clear it on IMERG. It did not clear it on
MRMS. One MRMS seed is below always bilinear and two are above, the seeds differ
from each other by more than any of them differs from the baseline, and the mean
is above it. So rung 4 is a declared failure on MRMS and always bilinear stays
the baseline there. Regret on the train configs was 0.0015 on Tier A (11,998
configs), 0.000146 on MRMS (25,143) and 0.0136 on IMERG (13,324), means of
three seeds.

Four limits go with those numbers. No interval over families was computed for
this rung, so the Tier A and IMERG gaps are stated without one. The validation
rows were not new to this rung. Its design scored earlier candidates on them,
45 fits at 30 epochs and nine fits of a layer change that was not adopted, and
this is the first scoring of the 60-epoch model there. The budget was raised
from 30 to 60 epochs on the stopping families of the train rows, whose score is
optimistic because they also choose the epoch. And 60 epochs is still short on
two estates. Every Tier A and MRMS fit ran all 60 epochs and kept an epoch from
54 to 59, where the IMERG fits kept epochs 35, 29 and 58. Rung 2's limits on the
choice of the baseline and on what clearing this gate means apply unchanged.

Every fit and prediction runs under the thread cap of
`terraroute/compute_threads.py`. One fit took 1,281 to 1,318 s on Tier A (8,081
parameters), 644 to 805 s on IMERG and 7,822 to 7,881 s on MRMS (7,953
parameters on both), each on 4 OpenMP threads with the five gate commands
running at once on one machine. The coarse field is read through h5py, which
gave the arrays xarray decodes on 900 sampled pair files at about a fiftieth of
the time per file.

The routing by geostatistical expected error was scored on 2026-11-19 with
`python -m terraroute.study.baselines.expected_error <exports of one estate>`,
on the complete configs of the validation rows. It is the second comparison of
H1 and no rung of the ladder, so it has no gate. Per config, the covariance
model of `covariance_fit.py` is fitted to the coarse field of the pair file
with no nugget, `predicted_rmse` gives the expected rmse of each method on the
pair file's two grids, and the routing names the lowest. A tie goes to the
cheaper method, in the order nearest, bilinear, conservative, and a config with
no expected error is routed to bilinear. Nothing is fitted across configs, and
no outcome is read.

| Estate | Validation configs | Expected-error routing | Always bilinear | Routed to bilinear, to conservative |
|---|---|---|---|---|
| Tier A | 3,926 | 0.0075 | 0.0054 | 0.875, 0.125 |
| MRMS | 6,360 | 0.000125 | 0.000111 | 0.981, 0.019 |
| IMERG | 3,772 | 0.0203 | 0.0203 | 0.796, 0.204 |

Its mean regret is above always bilinear's on Tier A and on MRMS and level with
it on IMERG (0.02034 against 0.02027), and it routes no config to nearest. So
always bilinear is the stronger of H1's two comparisons on these rows. The rule
was written before it ran on any estate and was not changed after. The choice
of no nugget was made on development records, where the fit with a nugget
over-predicted twofold on MRMS, and Tier A has no native grid to carry one. The
share of configs whose fit failed was not counted. The routing took 815 s on
Tier A, 536 s on MRMS and 148 s on IMERG, one process each.

The three scores of Phase 4 were compared on 2026-11-19 with
`python -m terraroute.study.calibration.compare --alpha 0.1 <exports of one estate>`,
under a rule written before the command ran on any estate. Each score gives an
upper end U for a plan's rmse at 90 percent. CQR is the primary score,
exp(q + correction) - epsilon on the upper quantile of the log error. The
locally weighted score and September's constant radius add a radius to rung 3's
prediction, with the spread from a second rung 3 model of absolute train
residuals. Every model is fitted on train rows only. The validation families are
halved by a hash of their names, each score is calibrated per config on one half
and scored on the other, the halves swap, and both scored halves are pooled.
Coverage is the share of configs whose every row has an error at or below U. A
score is eligible on an estate at a coverage of 0.90 or more, the choice is the
eligible score with the smallest median U, and ties go to CQR, then the locally
weighted score, then the constant radius.

| Estate | Families per half | Configs | CQR coverage, median U, 90th percentile | Locally weighted | Constant radius | Chosen |
|---|---|---|---|---|---|---|
| Tier A | 1,991 and 1,935 | 3,926 | 0.9007, 0.451, 0.661 | 0.9598, 0.481, 0.690 | 0.9567, 0.486, 0.682 | CQR |
| MRMS | 15 and 10 | 8,480 | 0.8986, 0.129, 0.506 | 0.9337, 0.137, 0.521 | 0.9442, 0.171, 0.485 | locally weighted |
| IMERG | 9 and 13 | 5,658 | 0.9008, 0.127, 1.896 | 0.9229, 0.152, 1.918 | 0.9484, 0.469, 1.684 | CQR |

CQR is chosen on two of the three estates, so it is the study's score under the
rule, and that choice is not firm. CQR is calibrated to the nominal level, so
its coverage sits at 0.90 and the gate at 0.90 falls on either side by chance.
It covers 3,536 Tier A configs where 3,534 are needed, 5,097 IMERG configs where
5,093 are needed, and 7,620 MRMS configs where 7,632 are needed. So it passes by
2 and by 4 configs and misses by 12, and the study's choice turns on those 2 or
4 configs. A 95 percent bootstrap interval for its coverage over the validation
families, 2,000 resamples, runs from 0.892 to 0.910 on Tier A, 0.880 to 0.915 on
MRMS and 0.883 to 0.917 on IMERG, and its coverage on the two scored halves is
0.907 and 0.894, 0.891 and 0.910, and 0.894 and 0.905. Where CQR is not
eligible the rule gives the locally weighted score, the next narrowest. CQR has
the smallest median U on all three estates. The constant radius has the smallest
90th percentile of U on both products.

Other limits go with the numbers. The two residual scores are symmetric, so at
90 percent their upper end covers more than 90 percent (0.92 to 0.96 here) and
is wider for it, and the comparison reads the upper end only. The spread of the
locally weighted score comes from in-sample train residuals, so it describes
families the model has seen. The MRMS and IMERG halves hold 9 to 15 families.
The rule was written knowing the family counts, the rung records above, the
train-row floors of the log scale and September's finding that the constant
radius under-covers hard families, and expecting CQR to be narrower on the
products. Before any estate run it was amended in four places. Coverage is read
on each row's score, because an error equal to the calibrated value can fall
outside its own bound by round-off in error units. The spread model was named.
`--alpha` became a required argument. Width percentiles became order
statistics, so infinite values stay. On the three estates the amended read and
the read in error units agree on every row. The runs took 4.2 s, 8.5 s and
5.6 s. The preregistration takes this choice as an input.

## Standing rules

1. Every estate builder calls `HoldoutGuard` before it crops a window
   (`check_window` takes the `SpatialWindow` and refuses a held-out name or
   any overlap with held-out ground), takes data from a time span
   (`check_time` takes the product and a timezone-aware UTC start and end, so
   an accumulation that reaches the held-out year is refused), or draws a
   Tier A parameter (`check_tier_a` refuses a draw that omits a held-out
   parameter). Held-out data, and requests the guard cannot judge, raise.
   The one confirmatory build runs under `ConfirmatoryGuard`, which is bound
   to one registered window and admits only what `HoldoutGuard` refuses (a
   held-out window, a span wholly inside the held-out year, a Tier A draw
   with a parameter in a held-out range).
2. The held-out record is an append-only chain: each manifest is frozen once
   and never overwritten, each amendment links to the one before it by hash
   and may only add, and `load_frozen` refuses a broken hash or link.
3. Nothing that enters a calibration score or loss is fitted on the
   calibration events.
4. The preregistration (hypotheses, α, tolerance grid, metrics, scores,
   baseline specification, analysis order) is frozen before the calibration
   run, and the confirmatory run is made once.
5. Features measure distance on the ground along each axis.

## Deferred to the paper

New quantity types (bounded fractions, categories, vectors); the MIRA and
CERFACS external test, which still needs unstructured-grid operators (Omni
Gridder work; the spherical rectilinear operators it also needs are in
`study/operators/`, ATBD 3.2); Stage IV, MUR and GOES estates.
