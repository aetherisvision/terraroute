# Preregistration clarifications, November 23, 2026

This note records three clarifications to the frozen preregistration. They were decided before any held-out estate was built and before any held-out, test-split or confirmatory row was read. They settle how the confirmatory analysis is computed where the frozen text admits more than one reading. They do not change the frozen document, its hash, the models, the tolerances or any other value.

| Field | Value |
|---|---|
| Frozen document | `terraroute/data/preregistration/preregistration.json` |
| Document sha256 | `d8d6e088b46587cbe1a4e0c6e71eb9dbbacf6ab6f66467cdb126ac2030b2a6d5` |
| Frozen on master | commit `5ed5eaa477544b0cb6ca0b3bec757c76d8fd9263` (pull request #141) |
| Decided | Marston Ward, November 23, 2026, about 10:22 PM CST: "Accept all three clarifications" (Owner Desk item `capstone-three-clarifications`, relayed by the orchestrator session) |
| Data seen before deciding | None of the held-out, test-split or confirmatory data (the held-out estates had not been built) |

## 1. One bootstrap generator for all estates

The comparisons of H1, H2 and H3 say that, per estate in `scores.per_estate` order, the family resample matrix is drawn "once from numpy.random.default_rng(analysis.bootstrap_seed)".

**Clarification:** this is one generator, created once from `analysis.bootstrap_seed` and advanced through the estates in `scores.per_estate` order (Tier A, then MRMS, then IMERG). Each estate's matrix `rng.integers(0, K, size=(B, K))` is drawn once from that generator, and every statistic on that estate uses that matrix. Every estate's matrix is drawn, in order, even when that estate has fewer than `min_families` families. K is all of the estate's families in the confirmatory rows, including families with no complete config. If an estate's export is missing, the run stops before any draw. The MRMS matrix is drawn even though H1 is not declared on MRMS, so each estate's matrix is the same for every hypothesis. This is the reading of the approved draft (`notes/preregistration-draft-2026-11-20.md`, section 1.0, bootstrap step 3: "One generator").

## 2. MRMS coverage for H2

H2 counts a config as covered when "every row has a score at or below the calibrated value of the estate's chosen score". On MRMS the chosen score is the locally weighted score, and the code holds two readings:

- (a) absolute: `abs(error - prediction) / spread` at or below the calibrated value;
- (b) signed: `(error - prediction) / spread` at or below the calibrated value, that is, the error at or below the upper bound.

**Clarification:** reading (b) is the H2 test on MRMS, and only (b) enters the Holm family. The calibrated value is the locally weighted event-unit value at 0.90 in the Phase 4 record, which `calibration/run.py` calibrates on absolute scores; it is not recalibrated. This is how the validation coverage of 0.934 was measured (`compare.py`, the coverage of `score_fold`) and how the draft states the coverage (lines 186-187: "an error at or below U"), and it matches the one-sided upper bound used on the other estates. Reading (a) is reported beside it as a point estimate only, with no p-value. Coverage under (b) is never lower than under (a), so (b) is the less strict of the two; the report states both. Tier A and IMERG use CQR and are not affected.

## 3. H1 on families without a complete config

H1 uses complete configs only.

**Clarification:**
- `min_families` counts, for each estate on which H1 is declared, only the families that have at least one complete config.
- A bootstrap resample that holds no complete config is counted in #{T* <= h1_min_effect} for each comparator and, for rung 4, for each seed. It never stops the run and is never dropped.

## Status

These three clarifications are binding on the code that computes the confirmatory statistics. Any further question about computation that the frozen text does not settle is stopped and decided in a dated note like this one, before the held-out rows are read.
