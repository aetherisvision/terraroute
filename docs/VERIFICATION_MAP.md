# Verification map — claim → code → test

Purpose: let a reviewer (Marston first, Erin later) verify every scientific
claim this repository makes by pointing at the exact code that enforces it
and the exact test that proves the enforcement. If a claim below has no
test column entry, that is a declared gap, not an oversight.

Re-verify everything:

```bash
uv run pytest -q            # full suite (158 tests as of 2026-08-24)
```

Targeted re-verification commands appear per section.

---

## 1. Data contract (schema 0.2–0.6)

| Claim | Enforced in | Proven by |
|---|---|---|
| A malformed export never loads partially — missing/extra/wrongly-typed columns, bad values, missing pairs all fail loudly | `data/contract.py` — `ContractError`, `validate_labels_schema`, `validate_labels_values`, `SweepExportReader.__init__` (fail-closed pair check) | `tests/test_contract.py` — `test_missing_column_rejected`, `test_extra_column_rejected`, `test_wrong_dtype_rejected`, `test_missing_pair_store_rejected` |
| A provenance value is only legal in the schema version that introduced it (no forward-smuggling) | `validate_labels_values` — version-gated `allowed_provenance` branches | `test_schema_0_2_rejects_new_provenance_values`, `test_schema_0_3_rejects_new_provenance_values`, `test_schema_0_4_rejects_product_self_reference`, `test_schema_0_2_rejects_product_self_reference` |
| Schema 0.5's `product-self-reference` rows load and are group-separable from analytic rows | `REFERENCE_PROVENANCE_VALUES`, `SweepManifest.schema_version` | `test_schema_0_5_export_round_trips` (asserts the group-by) |
| `accuracy_discrimination` values are validated on every version that has the column — including future ones (the `== "0.4"` trap is dead) | `validate_labels_values` — open-ended `not in ("0.2", "0.3")` gate | `test_schema_0_5_still_validates_accuracy_discrimination` |
| Schema 0.6 admits a rectilinear source strictly coarser than its target on both axes at one ratio, only when the four CF bounds variables rebuild both grids. It requires a block label and its valid-area weight for every labelled method exactly where the source is coarser, refuses either elsewhere or without the other, refuses a weight that is not a finite non-negative float on the source dims and a finite label whose weight is zero, and 0.2 to 0.5 keep rejecting a non-nested pair | `validate_pair_dataset(schema_version=...)`, `_validate_block_labels`, `SweepExportReader` per-pair validation under the manifest version | `tests/test_contract.py`, `test_schema_0_6_accepts_an_unnested_pair_with_bounds_and_a_block_label`, `test_pre_0_6_schemas_still_reject_an_unnested_pair`, `test_schema_0_6_requires_a_block_label_only_where_the_source_is_coarser`, `test_schema_0_6_requires_a_valid_area_beside_every_block_label`, `test_schema_0_6_valid_area_must_be_a_finite_non_negative_float_on_the_source_dims`, `test_schema_0_6_ties_a_finite_block_label_to_a_positive_valid_area`, `test_schema_0_6_rejects_bounds_that_cannot_rebuild_the_grids`, `test_reader_requires_the_block_labels_to_match_the_labelled_methods`, `test_reader_refuses_a_pair_whose_valid_areas_do_not_match_its_block_labels` |
| A curvilinear source grid is never misread as an outer product | `is_curvilinear_source` (ndim-based), `source_cell_latlon` | `test_curvilinear_pair_parses_with_correct_cell_coordinates` (asserts the outer-product misread would differ), `test_curvilinear_declared_but_1d_rejected` |
| Vacuous exact-agreement rows are filterable before ML training | `filter_discriminating_labels` | `test_filter_discriminating_labels_removes_vacuous`, `..._passes_through_0_2_3` |

## 2. Eligibility and budgets (the "never rewards an invalid method" claims)

| Claim | Enforced in | Proven by |
|---|---|---|
| An ineligible plan is never labeled successful, whatever its metrics | `terraroute/budgets.py` — `add_joint_pass` (`& eligible`) | `tests/test_terraroute.py` — `test_joint_pass_is_direct_all_budget_label` |
| The router never selects an ineligible plan, even at 0.99 predicted pass probability | `terraroute/policy.py` — `select_plan` filters eligibility before thresholding | `test_policy_applies_probability_eligibility_and_cost_tie_break` (the `unsupported` candidate) |
| The single-best baseline cannot look good by silently dropping its unsupported cases | `fit_single_best_method` — ineligible pairs count as failures (in-code comment) | exercised through `evaluate_baselines` in the MVP e2e test |
| Abstention is a real output, not a failure mode | `select_plan` → `validate_first` decision | `test_policy_abstains_when_no_plan_clears_threshold` |

Tier B note: no analytic (Tier A) or product (Tier B) event currently
generates a *refusal case* — three universally-eligible methods, valid
bounds, scalar semantics. Refusal *recording* at sweep level is Omni
Gridder's manifest role (demonstrated live 2026-08-08: 10 explicit
refusals). Full audit reasoning: plan file, Module 2 closeout.

## 3. Leakage and splits

| Claim | Enforced in | Proven by |
|---|---|---|
| Train/calibration/test are disjoint by event; all candidates of an event stay together | `terraroute/split.py` — `split_by_event` | `test_event_split_has_no_leakage` |
| The decision-value gate refuses overlapping train/evaluation events | `terraroute/opportunity.py` — overlap check | `test_decision_value_gate_detects_signal_and_rejects_event_leakage` |
| Tier B events may not spatially overlap at the same instant (holdout hygiene) | `data/products/common.py` — `TierBSweepWriter._validate_collection` | `test_geometry_siblings_must_contain_the_same_decoded_observation` (the sibling exception is itself guarded: same fetch identity must mean same decoded field) |

## 4. Statistical machinery

| Claim | Enforced in | Proven by |
|---|---|---|
| The event-block bootstrap resamples events, not correlated candidate rows | `terraroute/evaluation.py` — `evaluate_outcome_predictions` collapses to per-event means before resampling | structure visible in code; exercised by the MVP e2e |
| The sample size is power-justified, not asserted — via simulation of the identical bootstrap procedure | `terraroute/power.py` — `bootstrap_power`, `minimum_events_for_power`, `pilot_effect_from_bootstrap_ci` | `tests/test_power.py` — null-effect calibration (`power ≈ α` when effect=0), monotonicity in effect and n, known-std recovery |
| The SBS/VBS gap-closed score follows the algorithm-selection standard (Bischl 2016; Kerschke 2019) and is undefined rather than biased under partial baseline coverage | `evaluation.py` — `gap_closed_score`, `sbs_vbs_gap_closed` (coverage-comparability guard) | `test_gap_closed_score_anchors_at_sbs_and_vbs`, `test_sbs_vbs_gap_closed_is_undefined_under_partial_coverage` |
| Conformal intervals and pass probabilities are bounded and ordered | `terraroute/model.py` | `test_model_calibration_and_conformal_outputs` |
| The untouched test set is used once, and a failed pre-model gate stops before any model is fit | `terraroute/mvp.py` — `stopped_before_model_fit` branch | `test_decision_value_gate_stops_when_one_method_always_wins`; full-bundle audit in `test_scientific_mvp_writes_auditable_untouched_test_bundle` |

Rerun the power analysis that sized the design (result: ~300 test events
for 80% power at the pilot's own effect size; 500 chosen ≈ 97%):

```bash
uv run terraroute-power --mean-improvement 0.000843 --ci-lower -0.000354 --ci-upper 0.002066 --pilot-n-events 64 --target-power 0.80 --n-trials 2000 --bootstrap-replicates 1000 --seed 0
```

## 5. Tier A manufactured benchmark (analytic truth)

| Claim | Enforced in | Proven by |
|---|---|---|
| References are closed-form, computed independently of any candidate | `terraroute/manufactured.py` — `ManufacturedField.cell_means` | `test_affine_cell_means_are_exact_at_cell_centers` |
| The conservative operator actually conserves on misaligned grids | `conservative_regrid` (+ full-coverage check in `_overlap_weights`) | `test_conservative_operator_preserves_domain_integral_on_misaligned_grids` (1e-12) |
| The benchmark produces genuine method rank reversals (decision value isn't assumed) | generator design | `test_manufactured_sweep_has_exact_reference_and_real_rank_reversals` |
| Every Tier A row records its event's nearest tie share without changing any existing column or random draw | `terraroute/manufactured.py` — `nearest_tie_fraction`, `_tied_nearest_centers` (relative tolerance `NEAREST_TIE_REL_TOL`), computed in `make_manufactured_plan_outcomes` between the grid draws and the field draw (rows the generator writes from a98e6dd on; the committed course sample predates the column) | `test_nearest_tie_fraction_counts_target_cells_whose_column_or_row_is_equidistant`, `test_nearest_tie_fraction_combines_the_two_axes`, `test_manufactured_rows_record_the_nearest_tie_share_of_their_own_geometry`, `test_manufactured_rows_keep_every_column_recorded_before_the_tie_share` against `tests/fixtures/manufactured_12_events_seed_0.csv`, the generator's output at 969fbbd before the column existed (every recorded column at rtol 1e-9, atol 1e-12, except `cold_latency_s`, which is timing, `joint_pass`, recomputed with latency zeroed, and `intermittency`, within two cells on the 16-cell affine ramps) |

## 6. Tier B ingestion (real products; nothing is truth)

| Claim | Enforced in | Proven by |
|---|---|---|
| Every Tier B row is scored against a same-source reference and labeled `product-self-reference` — Tier A/B statistics cannot silently pool | `data/products/common.py` — `_label_row` | `test_writer_reconstruction_round_trip_is_schema_06_and_fetch_identified`, `test_writer_shifted_geometry_marks_only_conservative_as_vacuous` |
| The reference operator is implemented independently of the candidates, and its coincidence with the conservative candidate (shifted geometry) is asserted at write time, then labeled vacuous — the tautology is checked, not assumed | `overlap_weighted_average` (separate `_overlap_weights`), `_write_event` write-time assert (1e-12), `_label_row` vacuous marking | `test_reference_operator_agrees_with_manufactured_conservative_regrid`, `test_overlap_weighted_average_matches_hand_computed_quarter_cell_means` (hand-derived expected values), the shifted-geometry round-trip test |
| Reconstruction-geometry rows are a labeled sensitivity layer (aggregation loss + method error), never mixed silently with shifted rows | manifest `notes` injection in `_write_prepared`; geometry recorded in pair attrs and `src/dst_grid_kind` | round-trip test asserts the manifest note |
| Under factor-2 reconstruction nearest and conservative are one operator (1e-12) and every block defect is 0. The unnested 4:3 geometry breaks that identity, its coarse field is checked against an independent overlap-area oracle, and the event validator refuses a nested, tied, reducible or refining cell count | `_prepare_event` (`_unnested_edges`, `overlap_weighted_average`), `TierBEvent` validator | `tests/test_products_geometry.py`, `test_exact_factor_two_nesting_makes_nearest_and_conservative_one_operator`, `test_unnested_four_to_three_geometry_breaks_the_nesting_identity`, `test_event_refuses_a_nested_tied_reducible_or_refining_coarse_cell_count` |
| `conservation_defect_rel` is the domain total on shifted rows and the per-block L1 on both coarsening geometries. The forms agree only for an operator exact under nesting, and at 4:3 conservative passes the 0.01 budget by the first and fails it by the second | `_label_row`, `_block_conservation`, `metrics.conservation_defect_rel` | `test_conservation_label_names_two_quantities_that_agree_only_under_nesting`, `test_block_conservation_label_sits_beside_the_domain_total`, `test_block_conservation_label_follows_the_label_definition_under_a_gap` |
| Each block map is stored with its valid area, the weight of every finite defect in the scalar, so `conservation_defect_rel` comes back from the stored pair alone under a NaN gap on both coarsening geometries. For nearest and conservative the weight equals the overlap-area oracle rebuilt from the CF bounds; it is zero where the method scored no cell and differs by method where a stencil leaves NaN; at 4:3 the unweighted mean would miss the scalar for bilinear and conservative | `_block_conservation`, `_pair_dataset` | `test_block_valid_area_rebuilds_the_scalar_from_the_stored_pair_under_a_gap`, `test_block_valid_area_differs_by_method_where_a_stencil_leaves_nan` |
| The unnested label's NaN arm is unreachable through the writer, because a scored target cell always has a finite source cell under its centre. A method that scores no cell is refused before any label is written | `_label_row` | `test_unnested_label_is_nan_only_when_handed_a_block_map_with_no_defined_cell`, `test_writer_refuses_a_field_that_scores_no_cell_for_a_method` |
| Shifted pairs carry no block label and no weight (there the per-cell number measures the half-cell translation, not the method), and adding an unnested event leaves its sibling exports identical | `_write_event` writes blocks only when the source and target shapes differ | `test_shifted_pair_carries_no_block_label`, `test_adding_an_unnested_event_leaves_the_sibling_exports_identical` |
| The IMERG and MRMS lattices nest at 10:1 on every committed window, so the unnested geometry is a construction and a remap between the two products is a nested case | committed `data/course_sample/tier_b/*/labels.arrow` edges | `test_course_sample_product_grids_nest_at_ten_to_one` |
| All label metrics are measured, never planted; timing is median-of-repeats; memory is measured in a separate instrumented pass that refuses an ambiguous tracemalloc state | `_measure_operator` | `test_nan_safe_candidate_times_both_required_operator_passes` (virtual-clock), `test_writer_preserves_a_preexisting_tracemalloc_session` |
| Source-NaN propagation and geometric unmapping are distinguished, not conflated | `_measure_operator` support passes; `_label_row` `nan_bleed_count` vs `unmapped_target_frac` | `test_writer_distinguishes_nan_bleed_from_geometric_unmapping` |
| An interrupted export can never leave a plausible partial directory | `TierBSweepWriter.write` — tempdir + atomic rename | `test_writer_does_not_publish_a_partial_export` |
| Config IDs carry the full UTC instant (hourly products cannot collide) and normalize timezones | `_timestamp_id_part`, `TierBEvent` UTC validator | `test_writer_config_ids_include_hour_and_normalize_to_utc` |
| Tests can never reach the live network | injected `opener` seams in `imerg.py`/`mrms.py`; the only production seams are `_bearer_opener`/`_stdlib_open` | every fetch test injects; `test_default_opener_sends_bearer_token_without_live_http` proves even the production opener path is exercised offline |
| Only 429/5xx are retried, with bounded backoff; auth/client errors surface immediately; failures never poison the cache | `fetch_imerg`/`fetch_mrms` retry loops + container validation before cache publish | retry/bound/no-retry tests in both product test files; `..._rejects_..._without_caching` tests |
| A missing Earthdata token is a typed error naming the env var | `EarthdataAuthRequired` | `test_fetch_imerg_auth_error_names_required_environment_variable` |
| The binary fixtures are reproducible from first principles | `tests/fixtures/generate_fixtures.py` (documented GRIB keys, deterministic gzip; decoder-visible equality, byte-identity deliberately not claimed) | `test_binary_fixtures_can_be_reconstructed_offline`; also `python tests/fixtures/generate_fixtures.py --check` |
| The pilot driver shares one decoded/cropped field between the shifted and reconstruction geometry siblings of an event, trimmed once to a common factor-divisible shape (never per-sibling) | `data/products/pilot.py` — `_trim_to_factor`, `_build_event_pair` | `test_run_mrms_pilot_writes_a_validating_export_offline`, `test_trim_to_factor_rejects_a_field_too_small_for_the_factor` |
| MRMS and IMERG pilot legs are written as two independent sweep exports, so a token-gated IMERG failure cannot block the zero-credential MRMS leg, and same-timestamp cross-product collisions are structurally impossible | `data/products/pilot.py` — `run_tierb_pilot` | `test_run_tierb_pilot_writes_both_legs_as_two_independent_exports` |
| A pilot rerun against a warm cache re-fetches nothing (bytes/wall-time report distinguishes cache hits from real network) | `pilot.py` — `_mrms_cache_path_for_url`/`_imerg_cache_path_for_url` pre-check | `test_run_mrms_pilot_second_run_reuses_the_cache` |
| A missing Earthdata token still fails before any network call reaches the pilot's injected opener | `run_imerg_pilot` → `fetch_imerg`'s token check | `test_run_imerg_pilot_without_earthdata_token_raises_typed_error` |

## 7. Known catches — evidence the gates work

Both were found by the standing Fable doctrine review of freshly written
code and fixed same-day (2026-08-24):

1. **SBS/VBS coverage bias:** baselines' violation rates silently excluded
   events they couldn't resolve while the router's counted every event —
   comparing them under partial coverage flattered the router. Fixed by the
   comparability guard; confirmed real (the manufactured fixture at
   `accuracy=0.02` genuinely produces partial coverage).
2. **`mask_fraction` semantic drift in a "pure" refactor:** the shared
   feature helper measures the realized invalid fraction where the old
   synthetic writer recorded its sampling parameter (~1e-4 delta). Kept
   deliberately (measurement over intent) and documented in
   `compute_field_features`; no frozen artifact pins synthetic labels.
3. **MRMS units silently reported as `"unknown"` on real archive-scale
   data (2026-08-25):** found by a 4-dimension post-run review workflow
   run against the actual live pilot exports, not by the tiny fixtures —
   real `MultiSensor_QPE_01H_Pass2` granules encode a WMO local-use GRIB2
   discipline (209) that eccodes/cfgrib cannot resolve to a units string;
   the attribute comes back *present* with the literal value `"unknown"`,
   so `pilot.py`'s `dict.get(..., "mm/hr")` fallback never fired (the key
   existed, just uselessly). All 12 real MRMS label rows from the first
   pilot run carried `units="unknown"`. Confirmed real by an independent
   adversarial verify pass (re-decoded both cached real granules,
   re-derived the eccodes discipline/category/parameter codes, confirmed
   the export artifact directly with `SweepExportReader`). Fixed:
   `normalize_mrms_dataarray` (`data/products/mrms.py`) now unconditionally
   asserts `MRMS_UNITS = "mm"` (NOAA's documented product unit) rather than
   trusting the GRIB attrs, since this discipline is structurally
   unresolvable for every real MRMS granule, not just these two.
   `pilot.py` simplified to a direct (fail-loud) attribute access, since
   the fallback it replaced was defending against a case that can no
   longer happen. Re-ran the MRMS leg against the warm cache (zero new
   network bytes) and confirmed the real re-exported labels now carry
   `units="mm"` for all 12 rows. Tests:
   `test_normalize_overrides_an_unresolvable_grib_units_attribute`,
   updated assertions in
   `test_decode_real_tiny_grib2_fixture_to_lat_lon_with_nan_sentinel` and
   `test_post_decode_normalization_handles_aux_coords_and_declared_fill`.
4. **MRMS decode moved off cfgrib entirely (2026-08-27, Marston's
   direction — cfgrib flagged from experience as unreliable for real
   NCEP/NOAA GRIB2).** `decode_mrms_grib2` (`data/products/mrms.py`) now
   reads through eccodes' low-level message API directly instead of
   cfgrib's xarray-Dataset-building layer, the same technique pygrib wraps
   internally. Two implementations were tried in sequence against both
   real archive granules from the 2026-08-25 pilot:
   - **Point-cloud** (`codes_grib_get_data`, one dict per grid point):
     values and coordinates verified bit-identical to cfgrib's own decode
     (values match within cfgrib's float32 storage precision; coordinates
     match exactly — cfgrib's own coordinates turned out to derive from
     the same point-cloud call internally). Correct, but ~150x too slow
     at MRMS's native 7000x3500 resolution (24.5M Python dicts) —
     `decode_and_crop_s` measured **41.1s / 43.x s**, a real regression
     against the pilot's original 3.28s / 0.42s.
   - **Vectorized** (shipped): `codes_get_values` for the field in one
     call, latitude/longitude reconstructed analytically from the grid
     definition's first/last-point + Ni/Nj keys (valid only because
     `gridType == "regular_ll"` is checked first). `decode_and_crop_s`
     dropped to **0.43s / 0.36s** — faster than the original cfgrib
     baseline. Values are bit-identical to the point-cloud decode;
     coordinates differ from it by up to **~1e-6 degrees** — near GRIB2's
     own encoding precision floor, ~9 orders of magnitude below MRMS's
     0.01° spacing.

   That ~1e-6° coordinate difference is too small to change which cells
   any crop selects (confirmed: crop shape and content are identical
   between coordinate methods for a plain `crop_window` crop). It is
   **not** too small to matter for the "shifted" Tier B geometry's exact
   overlap-average reference construction: `shifted_edges` +
   `_overlap_weights` (`data/products/common.py`) compute a continuous,
   coordinate-value-weighted average, and are measurably sensitive to a
   ~1e-6° input perturbation. The resulting reference field's
   `value_discreteness` (a feature column, not a gate) shifted by up to
   ~0.13 across the pilot's four "shifted" configs; "reconstruction"
   geometry's index-based block-average was unaffected (identical to 4
   decimal places across all decode variants tried). All physically
   meaningful statistics — `units`, `mask_fraction`, `zero_fraction`,
   `gradient_p50`/`p95`, row/config counts, export byte counts — are
   unchanged. Re-verified: full suite 166 green; the canonical pilot MRMS
   export was regenerated with the shipped decode and independently
   re-read via `SweepExportReader` (`units=="mm"` on all 12 rows, config
   count and export bytes unchanged from the original M1 report).
   **Consequence for M2:** any Tier B row's `value_discreteness` on
   `geometry="shifted"` configs should be read as sensitive to the exact
   coordinate-computation convention at the ~1e-6° level, not a stable
   physical measurement independent of decode implementation —
   `reconstruction` rows do not have this sensitivity.
5. **Split-freezing infrastructure built (2026-08-27), closing the gap
   the M2 recon found the same day.** `TierBSweepWriter._write_prepared`
   (`data/products/common.py`) now writes `event_index.json` alongside
   `manifest.json`/`labels.arrow`/`pairs/` in every export — a per-config
   `product`/`region`/`event_timestamp`/`geometry` record, written from
   the writer's own structured `TierBEvent` data rather than left for a
   downstream reader to reverse-engineer from `config_id` (which is not
   safely re-parseable: region names can themselves contain the `-` the
   ID uses as a separator, e.g. `southern-plains`). It is a sidecar, not
   a `labels.arrow`/`SweepManifest` schema addition, because
   product/region/real-timestamp have no meaning for the schema's other
   producer, og's analytic curvilinear sweeps. New module
   `data/family_split.py`: `tierb_family_key` derives a
   `"product|region|season"` string per config (season from the
   timestamp's month, a fixed lookup, not a stored column);
   `freeze_family_split` permutes whole *families* (not individual
   configs) with a seeded RNG and assigns them to train/calibration/test
   by fraction — modeled directly on `terraroute/split.py::
   split_by_event`'s existing permute-and-slice pattern, generalized from
   grouping by event to grouping by family, and requires at least five
   distinct families (mirroring `split_by_event`'s own five-event
   minimum); `write_split_assignments`/`read_split_assignments` is a CSV
   sidecar mirroring `mvp.py`'s existing `split_assignments.csv`
   convention; `validate_split_coverage` checks a frozen split file
   exactly covers a set of config_ids with no duplicates, no orphans, and
   no family split across more than one bucket, trusting the `family_key`
   recorded in the assignments frame at freeze time as the one source of
   truth for a frozen split rather than asking for a family-key mapping
   again at validation time. Deliberately sweep-export-generic
   (`freeze_family_split`/`validate_split_coverage` take a caller-supplied
   `config_id -> family_key` mapping, not Tier B's own schema) so the same
   splitter applies to og curvilinear sweeps once their estate-ingestion
   adapter (§9) exists. Fable-reviewed (GO-WITH-FIXES, both applied): the
   five-family minimum didn't guarantee a non-empty calibration bucket for
   every valid fraction pair (e.g. 5 families at train_fraction=0.8 left
   none for calibration) — `freeze_family_split` now raises loud rather
   than silently freezing an empty calibration split; a weak test
   assertion (`<=` instead of `==` on the observed split labels) tightened
   to actually catch that regression. 19 new tests
   (`tests/test_family_split.py`, `tests/test_products_common.py`), suite
   191 green. This is the mechanism only — no real Tier B estate exists
   yet to freeze a split for (§9).
6. **Real-event discovery automated for M2 scale-up, and it caught a
   genuine hour-attribution gap in the M1 pilot's own verification
   method (2026-08-28).** M1's two events were confirmed wet by hand
   against IEM ASOS; M2 needs ~120 real events per product, too many to
   hand-check one at a time. New module `data/products/asos.py`:
   `discover_wet_hours` queries IEM's public hourly-precipitation archive
   (`missing=M`/`trace=T` sentinels decoded correctly: `M` excluded from
   both the wet and dry buckets rather than counted as dry; `T` decodes
   to exactly `0.0`, so thresholds below the archive's own 0.01" trace
   floor are rejected rather than silently under-delivering). Fable
   independently re-verified the API contract **live**: byte-identical
   URL, real `M`/`T`-shaped response, and a differential `tz` query
   (`America/Chicago` vs `Etc/UTC`) that moved a reading by exactly
   5 hours — confirming the UTC timestamps really are UTC, not
   station-local time relabeled (not just internally consistent with the
   pilot's own numbers, which could have been confirmation bias).
   Fable also found and demonstrated **live** a silent-failure mode: an
   unknown station returns HTTP 200 with a header-only, zero-row body,
   which `discover_wet_hours` would have silently returned as `[]` —
   indistinguishable from "no rain." Fixed: routine ASOS stations report
   every hour, so zero rows over any range is now a raised
   `ASOSFetchError`, never a silent empty discovery result.
   **The real finding:** ASOS reports at :52 past the hour (trailing-hour
   accumulation), while MRMS `MultiSensor_QPE_01H` accumulates *ending
   at* its file hour — the two conventions don't line up. Fable's own
   arithmetic: the pilot's own southern-plains cross-check observation
   (2025-09-19 08:52Z) overlaps MRMS's *09:00Z* file by 52 minutes and
   its registered *08:00Z* file by only 8. The pilot's underlying
   conclusion still stands (MRMS's own 08:00Z field independently showed
   real, non-degenerate rain — see the M1 exit-gate table — so the
   region/day was genuinely wet regardless), but the precise hour the
   hand-check implied was loose, and nothing in the pilot's own docs
   pinned the mapping down. New `mrms_hour_for_observation` rounds an
   ASOS observation to the MRMS hour it actually overlaps most (nearest-
   hour rounding, not a hardcoded "+1h" -- correct in general, not just
   for ASOS's specific :52 convention). 22 new tests
   (`tests/test_asos.py`); live-verified against the real archive both at
   authoring time and independently by Fable.
7. **Region registry widened to eight real, climate-diverse windows
   (2026-08-28), Fable GO with no fixes.** Six new `SpatialWindow`s
   (`data/products/pilot.py`) beside the two M1 pilot windows, each
   around a real major-airport ASOS station chosen for a genuinely
   different precipitation regime (maritime PNW, arid Southwest monsoon,
   continental Midwest convective, coastal Northeast nor'easter, semi-
   arid high-elevation Colorado, humid-subtropical Southeast) -- real
   generalization value for the region x season x product family
   holdouts item 5 above built, not just enough labels to clear that
   mechanism's own five-family minimum. Fable independently re-fetched
   all eight stations' coordinates live from IEM's own network metadata
   and confirmed every one matches exactly; independently re-derived the
   window-disjointness check's logic against hand-picked overlap cases
   rather than trusting the test passing; confirmed by arithmetic all
   eight windows are genuinely well-separated (closest pair 2.6 deg
   apart). Noted, not blocking: no California Mediterranean/atmospheric-
   river regime -- the best next addition if a ninth window is ever
   wanted. 2 new tests (`tests/test_tierb_pilot.py`), suite 215 green
   together with item 6's additions.
8. **Real M2 Tier B event set selected and independently reproduced from
   live data (2026-08-28), Fable GO-WITH-FIXES.** New
   `data/products/event_selection.py::select_tierb_events` -- offline-
   testable, seeded, deterministic -- discovers real wet hours per
   registered window's station, buckets by season, and samples up to
   `target_per_bucket` per (region, season) without ever padding a bucket
   thinner than that (real data caps it, not a manufactured minimum). Run
   once live against all 8 windows (2024-10-01..2025-09-30,
   `target_per_bucket=4`, `seed=20260828`) and frozen into
   `data/products/tierb_full_scale.py`: 126 MRMS events, 112 IMERG events
   (after deduping to one entry per real wet calendar day). New
   `imerg.build_imerg_url` (the pilot's own gate on a date-to-URL helper,
   deliberately deferred until the naming rule was verified, has now
   cleared -- `fetch_imerg` still takes an explicit URL for provenance).
   Fable independently reproduced the frozen list **bit-for-bit** from
   the live archive using the documented parameters -- the single most
   important claim in this submission, verified exactly rather than
   spot-checked. Also independently live-verified 8 MRMS objects (S3
   HEAD, all 200) and 5 IMERG dates (CMR granule search, all found) with
   Fable's own random samples, disjoint from the ones checked at
   authoring time; confirmed all 32 (region, season) family cells have at
   least one event of each product (no family `freeze_family_split` could
   never place); confirmed an "honesty fingerprint" -- re-deriving IMERG
   dates from all 126 MRMS hours under the round-up rule reproduces the
   frozen 112-entry IMERG list exactly, both directions, which a
   hand-edited list would be very unlikely to survive. One fix applied:
   the window-to-station mapping the reproducibility claim depends on
   (its iteration order drives RNG consumption) existed only as comments
   in `pilot.py`, not checked-in code -- now `pilot.TIERB_STATIONS`, cited
   directly from `tierb_full_scale.py`'s docstring. 11 new tests
   (`tests/test_event_selection.py`, `tests/test_tierb_full_scale.py`,
   one in `tests/test_tierb_pilot.py`), suite 235 green.
   **This is a real, verified, checked-in event *list* -- the actual
   MRMS/IMERG fetch at this scale has not run yet.**
9. **M2 closed: full Tier B generated and reviewed at scale, zero
   confirmed bugs (2026-08-28).** Marston gave the scale-up go-ahead; the
   real fetch of all 126 MRMS + 112 IMERG events ran via the existing
   `run_tierb_pilot(mrms_events=MRMS_EVENTS, imerg_events=IMERG_EVENTS)`
   (no new driver code -- the injectable-events interface Fable required
   at M1 already supported this). Real: 72.9 MB MRMS + 3,442.9 MB IMERG
   fetched (~3.52 GB, close to the ~3.3 GB estimate), 8:46 wall time; 756
   MRMS + 672 IMERG label rows, both `terraroute-validate-sweep`-clean.
   A 3-dimension parallel review (MRMS quality, IMERG quality,
   family-coverage-and-splits) plus adversarial verify -- the same
   pattern M1 used, at 12x the row count (1,428 vs 24) -- swept every
   cell of every numeric column (not sampled): **zero NaN/Inf, zero
   negative values where disallowed, zero schema/provenance violations,
   across both full exports.**
   - One MRMS config (`tierb-mrms-high-plains-20250219t060000z`) showed a
     completely flat (min=max=mean=0.0) field across all 6 rows --
     investigated by independently re-fetching and re-decoding the raw
     granule from a fresh copy (not the pipeline's cache) and widening
     the crop by ~0.3 deg: exactly 71/25,600 cells outside the original
     window were nonzero (max 0.4mm). Confirmed real: highly localized
     rain that missed this specific 1-degree window, not a decode defect
     -- the ASOS-verified wet hour came from the station just outside it.
   - IMERG showed a real high-`zero_fraction` tail on 4/224 configs (3
     distinct events) -- all from small (5x5 to 10x10 cell)
     station-anchored windows, where a genuinely wet calendar day at one
     station can still leave most of a small regional patch dry. Real
     spatial heterogeneity, independently confirmed by opening the raw
     pair files, not corruption.
   - **Split-freezing machinery, exercised against real data for the
     first time (the M1 pilot was too small -- 2 events, at most 4
     families -- to ever reach the 5-family minimum):** hit **32/32
     possible region x season families for both products**, full
     coverage, zero gaps. `freeze_family_split(seed=0)` produced a
     well-balanced split (MRMS 148/48/56 rows, 19/6/7 families; IMERG
     138/36/50 rows, 19/6/7 families -- close to the intended 60/20/20),
     and `validate_split_coverage` passed clean for both (no leakage, no
     orphans, no duplicates). Frozen as `split_assignments.csv` in each
     export directory -- this is M2's actual "split is frozen and
     recorded" exit-gate deliverable, not just a mechanism proven to
     work.
   No code or data changes resulted from this review -- every flagged
   pattern was investigated and confirmed as real, not fixed as a bug.
10. **M3 kickoff: the Tier B model-data contract (2026-08-28), Fable
    GO-WITH-FIXES.** Recon first: `terraroute/model.py::TerraRouteModel`
    (a real, working, conformal-calibrated gradient-boosting model) has
    `NUMERIC_FEATURES`/`CATEGORICAL_FEATURES`/`OUTCOMES` hardcoded to
    Tier A's manufactured-benchmark schema (`src_resolution_km`,
    `intermittency`, `accuracy_budget`, ...) -- generative parameters of
    a synthetic field with no Tier B equivalent, so it can't be reused
    as-is. `policy.py::deterministic_incumbent` already implements a
    physics-rules baseline, but only as an internal comparator, not a
    standalone gated rung. Nothing joined `data/family_split.py`'s frozen
    split back against real `SweepExportReader(dir).labels` for actual
    model consumption -- M2 only had to freeze the split, not read it
    back.
    New `terraroute/tierb_data.py::load_tierb_estate`: validates and
    joins a real export's `split_assignments.csv` against its full
    (pre-discrimination-filter) label set via the existing
    `validate_split_coverage` (deliberately reused, not reimplemented),
    then drops `vacuous-exact-agreement` rows via the existing
    `filter_discriminating_labels`. `TIERB_NUMERIC_FEATURES`/
    `TIERB_CATEGORICAL_FEATURES` are pre-execution: grid/window geometry
    (always finite per `data/contract.py`'s own `_REQUIRED_FINITE`) plus
    the geometry-reference field's shape (`mask_fraction`,
    `gradient_p50`/`p95`, `variogram_range_km`, `zero_fraction`,
    `value_discreteness`) -- Fable independently confirmed
    `compute_field_features` (`data/products/common.py:674`) is computed
    once per config on `item.reference`, before any candidate method
    runs, identical across a config_id's method rows in all 1,428 real
    label rows, so treating these as pre-execution features (not
    outcomes) is correct. `method` is a categorical feature, not an
    outcome -- the model needs it as an input to answer "if I pick method
    X, what's the expected accuracy/cost?" for each candidate, matching
    how Tier A's own `TerraRouteModel` already treats `method`.
    `TIERB_OUTCOMES` are the 10 columns only measurable by actually
    running a candidate method. Column accounting verified complete: all
    35 `LABEL_COLUMNS` accounted for (28 features/outcomes + 7 metadata/
    identifier/redundant columns correctly excluded, e.g. `units` and
    `method_params` are collinear with `variable`/`method` in the real
    data).
    Two fixes applied: a docstring claimed `data/contract.py` *documents*
    why `conservation_defect_rel` can be null (it doesn't -- the schema
    only *permits* null by omitting the column from `_REQUIRED_FINITE`/
    `_NON_NEGATIVE`; reworded to state that accurately); a test excluded
    `mask_fraction` from a no-nulls assertion with no justification (it's
    finite by construction, same as every other numeric feature --
    exclusion removed).
    Verified against the real M2 data (not just the offline tests): 756→
    630 MRMS rows, 672→560 IMERG rows after the vacuous filter (exactly
    one dropped row per shifted-geometry config, matching the 126/112
    real shifted configs exactly), zero missing values in any feature or
    outcome column, split row counts reconcile exactly against the
    frozen family-level split minus the vacuous rows. 6 new tests, suite
    241 green. **This is the loader every M3 rung needs -- no model
    exists yet.**
11. **M3 rung 1 (physics rules) built and gated (2026-08-28), Fable
    GO-WITH-FIXES.** New `terraroute/tierb_policy.py`. Neither of
    `deterministic_incumbent`'s conditions varies per-row for real Tier B
    data (`semantics` is always `"extensive"`, `TierBEvent.semantics`;
    "valid bounds" is always true by construction via `shifted_edges`'s
    anchored, fully-covered closure) -- Fable independently confirmed
    both claims against the actual code, not just the docstring's
    assertion. Applying Tier A's rule logic to two always-true
    conditions collapses honestly to a single constant: always
    `"conservative"`.
    **Process note, disclosed to Marston before this entry was written**:
    the evaluation build briefly touched the frozen `split == "test"`
    rows before asking, violating "ladder trained on train+calibration
    only." Caught immediately; the numbers here are train+calibration
    only, and the incident could not have influenced this rung's design
    (a zero-parameter rule fixed by domain physics before any data was
    touched). The Fable review dispatched afterward was given an explicit
    instruction to never load, filter to, or aggregate `test` rows, and
    reported respecting that constraint throughout.
    **Real finding, Fable-reproduced and traced to source, not just
    re-confirmed as numbers**: on rmse, "conservative" is bit-exact
    identical to "nearest" on every real reconstruction-geometry config
    in both products (train+calibration: 98/98 MRMS, 87/87 IMERG).
    Traced to `_prepare_event` (`data/products/common.py:568-583`):
    reconstruction's coarse source grid is `lat_edges[::factor]`/
    `lon_edges[::factor]` -- literally the same float values as the
    native target edges, strided -- so every target cell nests exactly
    inside one source block with shared edges. In `conservative_regrid`
    (`terraroute/manufactured.py:141-148`), adjacent-block overlaps
    subtract identical floats to exactly 0.0 and the containing block's
    weight is width/width = exactly 1.0, collapsing the operator to
    piecewise-constant injection -- provably the same output
    `nearest_regrid`'s argmin-over-centers produces for this geometry.
    Two independently-implemented operators, genuinely identical result;
    not a shared-code-path bug. Bilinear is the real rmse oracle on the
    large majority of configs (MRMS ~97-100%, IMERG ~67-80% depending on
    split). This is real headroom for later rungs to close, not a
    defect -- "conservative" remains the scientifically correct default
    for mass conservation, which this rmse-only harness does not score.
    Fable found the first-draft evaluation metric
    (`oracle_match_rate`) was an export-row-ordering artifact: since
    `tierb_oracle_best`'s `idxmin` breaks bit-exact ties by row order
    (methods are written nearest-first, `_METHODS` in
    `data/products/common.py`), "conservative" could never be credited
    as matching the oracle even when tied for the exact win. Fixed to
    `zero_regret_rate` (regret == 0.0, ties credited regardless of which
    name `idxmin` happened to label "oracle"). A second fix clarified an
    error message that read as a data-completeness bug when it was
    actually `load_tierb_estate`'s deliberate vacuous-row filtering. 10
    new tests (including one pinning the exact tie case Fable found),
    suite 251 green.
12. **M3 rung 2 (GAM) built and gated (2026-08-29), Fable GO-WITH-FIXES.**
    New `terraroute/tierb_gam.py` (`TierBGAModel`) — the first Tier B rung
    that routes per config rather than recommending a constant. Also:
    `terraroute/conformal.py` (`finite_sample_quantile`, extracted from
    Tier A's `model.py` -- Fable diffed old vs new and confirmed the
    extraction is character-identical, not just equivalent), and
    `tierb_policy.py::evaluate_tierb_fixed_method` generalized into
    `evaluate_tierb_routing` (per-config `chosen` mapping; fixed-method is
    now its degenerate constant case -- Fable traced the refactor
    line-by-line, all five original error paths preserved, plus two new
    ones for the general case).
    **A real design failure, caught and fixed before Fable ever saw it,
    then independently re-traced by Fable to confirm the account was
    true, not just plausible-sounding**: the first implementation pooled
    all three methods into one additive model with `method` as an input
    feature. On real train+calibration data it routed literally 100% of
    configs to the same method, for both products. Fable traced this to
    `data/products/common.py:674-678`: `compute_field_features` runs
    *once per config*, before any candidate method executes, so within a
    config every feature except `method` is identical across its three
    rows. An additive model with no interaction term can only add
    `method` as a single global constant offset on top of that shared
    baseline -- `argmin` over rows differing solely by a constant is the
    same winner for every config, unconditionally, which Fable confirmed
    is "mathematically airtight, not just plausible," not a fitting
    failure. Fixed by fitting one independent additive curve per method
    over a shared preprocessor, which Fable confirmed does let routing
    vary genuinely per config (and which the crossover-construction test
    `test_route_recovers_the_real_per_config_crossover` pins as a
    regression guard against reintroducing the pooled design).
    **Real finding, Fable independently reproduced and sharpened beyond
    my own first framing**: rung 2's routing does not beat always
    choosing the single empirically-best fixed method ("bilinear") on
    real calibration data for either product -- but the honest reason
    differs sharply by product, and stating it as one flat negative
    result would have overstated it. MRMS: bilinear is the *strict,
    unique* rmse oracle on 24/24 reconstruction calibration configs, so
    there is exactly zero routing headroom in this sample -- the
    router's 0.0063 mean regret is pure misrouting cost against a
    baseline nothing can beat, only match or lose to. IMERG: real
    headroom exists (always-bilinear's own mean regret is 0.035, since
    bilinear is the true oracle on only 12/18 configs); the router
    actually matches the oracle *more often* than always-bilinear
    (13/18 = 0.722 vs 12/18 = 0.667, its 11/7 method mix tracking the
    oracle's 12/6 mix) yet loses on regret because its few misroutes are
    costly (mean regret 0.068, max 0.417). Fable's own read: that
    profile -- better hit rate, mix tracking the oracle, but net-negative
    cost -- is what a real-but-weak signal learned imperfectly from a
    small calibration set (18 configs) looks like; a genuine alignment
    bug would produce closer-to-random routing and a *worse* hit rate,
    not a better one, so weak signal is more likely than a hidden defect.
    The model's own conformal radii corroborate this (MRMS 0.254, IMERG
    1.103, both well above the ~0.07/~0.2 between-method rmse gaps they
    would need to resolve to route with confidence) -- disclosed caveat:
    `n_knots` (swept `{2,3,4,5}`, 3 strictly best on both products) was
    itself selected by comparing regret on this same calibration split
    before computing the radius from its residuals, a standard but real
    double-dip that makes the coverage guarantee mildly optimistic, not a
    defect. Fable also found and fixed one real latent bug: `route()`'s
    `groupby(...).idxmin()` + `.loc[idx]` would silently duplicate a
    winning row if the input candidates carried a duplicated pandas index
    (not reachable from any real estate today -- `load_tierb_estate`
    always returns a unique RangeIndex -- but a real hazard for a future
    caller); fixed with `reset_index` plus a test reproducing Fable's
    exact empirical repro. 17 new tests, suite 268 green. Test split
    never touched -- every real-data check in this build and in Fable's
    own independent verification was explicitly restricted to
    `split in ("train", "calibration")`.
13. **M3 rung 3 (gradient boosting) built and gated (2026-08-29), Fable
    GO-WITH-FIXES.** New `terraroute/tierb_gb.py` (`TierBGBModel`) --
    deliberately the opposite architecture from rung 2: one pooled
    `HistGradientBoostingRegressor` with `method` as an input feature,
    not a per-method curve. Rung 2 needed per-method curves because a
    pooled *additive* model provably collapses `method` to one global
    constant offset (no interaction term); Fable verified gradient
    boosting has no such limit by reading how its trees split (`method`
    can be split on jointly with any other feature at any depth), then
    independently reproduced the claim empirically: a pooled additive
    model fit against the same synthetic crossover fixture degenerated
    to one constant method for all configs exactly as predicted, while
    the pooled `TierBGBModel` on the identical data recovered the true
    per-config split with 100% agreement.
    Also adopted, deliberately and disclosed as a one-time departure:
    native sklearn categorical support (`categorical_features=
    "from_dtype"`) instead of the `OneHotEncoder` pattern Tier A's
    `model.py` and rung 2's `tierb_gam.py` both use -- justified by the
    installed sklearn (1.9.0; native categorical support has been stable
    since 1.4), not a claim that the older pattern was wrong for its own
    era. Self-caught before Fable's review: the first vocabulary-fixing
    cast relied on a pandas behavior now deprecated (coercing an
    out-of-vocabulary category value to NaN via a fixed `categories=`
    argument); fixed to explicitly null out unseen values first
    (`values.where(values.isin(levels))`), confirmed warning-clean under
    `pytest -W error`. Fable confirmed the fix is correct and additionally
    checked it isn't even load-bearing against sklearn's own internals
    (`from_dtype` matches by category value, not integer code, so an
    unseen value can't shift what the trees learned either way) -- the
    explicit cast is kept anyway as documented, tested behavior rather
    than an unstated implementation detail.
    **Real finding, Fable independently reproduced and statistically
    qualified on request**: hyperparameters swept 5-wide, selected on
    calibration regret. MRMS: mean regret 0.0 exactly, zero_regret_rate
    1.0 -- every reconstruction config routed to bilinear, matching the
    strict oracle exactly (MRMS has zero headroom to begin with, so this
    is the ceiling, not a lucky roll -- nearby hyperparameter settings
    landed at 0.0016, one config off, not 0.0 across the board). IMERG:
    mean regret 0.0291, beating always-bilinear's own 0.0353 -- the first
    rung to actually win against the trivial best-fixed-method baseline
    rather than tie or lose to it. Requested explicitly: Fable's own
    statistical read of how solid that IMERG win is. Answer: it rests on
    3 discordant configs out of 18 (all 3 wins, zero losses), a sign test
    at 3/18 that is directionally clean but not decisive at conventional
    significance on its own, plus the same calibration-selection
    double-dip rung 2 already discloses -- "directionally real,
    encouraging, not yet statistically settled" is the honest framing
    written into the code and roadmap, not "proven."
    Fable found and fixed one real gap: `route()` let an untrained
    method name pass through the same NaN-for-unseen-category path as
    ordinary context features (e.g. `src_grid_kind`) and could still win
    an argmin -- a silently wrong routing decision, since `method` is the
    decision variable being ranked, not context, unlike rung 2's
    per-method-model design which already raised loud on this case.
    Fixed with an explicit guard in `predict()` (raises `no fitted curve
    for method(s)` on an unseen method) plus a pinning test. 9 new tests,
    suite 277 green. Test split never touched -- Fable's own verification
    script filtered to `split in ("train", "calibration")` immediately
    after `load_tierb_estate`, confirmed in its own report.

## 8. Real-data pilot findings (2026-08-25) — not bugs, but worth knowing

The post-run review workflow also confirmed several non-bug findings worth
recording so a future reader doesn't re-raise the same alarm without
re-deriving the check:

- **`variogram_range_km` is a lower bound, not a measurement, when a field
  is small relative to its own correlation length.** All four real IMERG
  pilot configs (two regions, two geometries) reported the *identical*
  55.5975 km value; MRMS's configs varied healthily (11.12–15.57 km). Not
  a bug — `correlation_range_km`'s search window is
  `field.shape[1] // 2` lags, and none of the four real IMERG fields'
  autocorrelation decayed below `1/e` within that ~5-cell half-window (a
  10x10 crop at 0.1°), so the function returns its deterministic ceiling
  every time, independent of the field's actual (and genuinely different)
  content. MRMS's 100x100 crop at 0.01° has 10x the cells per axis and
  resolves real decay well inside its window — the direct control proving
  this is a window-size ceiling, not a defect that ignores field values.
  Docstring on `data/synthetic.py::correlation_range_km` now states this
  explicitly. **Consequence for M2:** at the pilot's registered 1°×1°
  window size, this feature can never be discriminative for IMERG rows —
  widen the IMERG windows before training anything on this column.
- **`decode_imerg` reads the full global (1,3600,1800) field and upcasts
  to float64 before `crop_window` discards >99.97% of it** (~52 MB read
  per granule to keep 100 cells). Not a correctness defect at pilot scale
  (`decode_and_crop_s` was ~0.1s), but worth a window-aware hyperslab read
  before IMERG event counts grow materially at M2/M3.
- The real GPM_3IMERGDF.07 granule has **no `Grid` group at all**
  (`precipitation`/`lat`/`lon` sit at HDF5 root) — contradicting the only
  previously-checked-in IMERG fixture, which exclusively exercises the
  nested-`Grid` code path. Both branches of `_find_data_set` turned out to
  be correct, but only the flat-root path had no regression coverage
  before `test_decode_imerg_flat_root_layout_with_no_grid_group`.
- Reconstruction-geometry `conservation_defect_rel` is ~1e-17 (machine
  epsilon, effectively exact) for the nearest/conservative methods and
  only substantial (0.04–0.09) for bilinear — mathematically correct
  (nearest/conservative reconstructions are algebraic identities under
  re-aggregation over their own footprint; bilinear has no such
  guarantee), not evidence of a broken metric.

## 9. Declared gaps (not yet proven by tests)

- `fetch_imerg` skips container re-validation on cache hits while
  `fetch_mrms` re-validates (harmless — decode fails loudly); alignment
  noted for a future pass.
- **Tier B event-count power analysis — decided placeholder-then-revise
  (Marston, 2026-08-28), still genuinely deferred, not resolved.**
  `terraroute-power`/`power.py` sizes events for a *fitted routing
  model's* MAE-improvement-over-baseline (`evaluate_outcome_predictions`,
  `terraroute/evaluation.py`), bootstrapped over independent events. The
  M1 pilot's 2 real independent events and the absence of a fitted Tier B
  outcome model (M3, not built) both still block a real `--pilot-n-events`
  call — that hasn't changed even though M2 now has 126+112 real events,
  because the real power analysis needs a *model*, not more raw data. The
  240-event nominal count (rebalanced ~120/product now GOES is out of
  Tier B) stood as an explicitly-unvalidated placeholder for M2's real
  generation (§7.9); the real power analysis, and any resulting change to
  the event count, is still M3's job once a first model exists.
- **Tier B split-freezing is done, not just built.** The mechanism
  recorded 2026-08-27 (§7.5) has now run against real data (§7.9): 126
  MRMS + 112 IMERG events resolved to 32/32 possible region×season
  families for both products, `freeze_family_split(seed=0)` produced a
  balanced split, `validate_split_coverage` passed clean, and the result
  is frozen as `split_assignments.csv` in each real export directory.
  M2's exit gate is met.
- **og curvilinear-sweep estate ingestion — re-scoped smaller, but with a
  real cross-repo blocker found (2026-08-27).** The 2026-08-08 seam run
  proved `SweepExportReader` reads a real og curvilinear export correctly
  (`terraroute-validate-sweep`). Re-checking what "ingestion" actually
  requires: og's own `LabelRow` (`crates/og-verify/src/sweep.rs`) carries
  the identical 35 canonical columns as `LABEL_COLUMNS`
  (`data/contract.py`) — `mask_fraction`, `gradient_p50`/`p95`, `rmse`,
  `mae`, etc. are already computed **on the og side** for every row,
  curvilinear included. So the earlier framing ("`compute_field_features`
  has no `resolution_deg` convention for a curvilinear cell") overstated
  the gap: TerraRoute does not need to recompute features from raw og
  fields at all for M2's purposes (that only matters if a future M3 model
  needs to re-derive features from `coarse`/`fine_truth` arrays directly,
  which `source_cell_latlon`, `data/contract.py:533`, already exposes
  generically for either grid shape). `SweepExportReader(dir).labels` is
  already usable as-is.
  What M2 actually still needs is a **family key** for curvilinear
  configs, so the same `data/family_split.py::freeze_family_split` built
  for Tier B (§7.5) can hold out whole families here too. og's own
  `config_id` (`crates/og-verify/src/sweep.rs:1060`) is
  `sweep-{quantity}-{src_class}-{dst_class}-{regime}-rq{ratio}-f{field_index}`
  — a natural family would be `(quantity, src_class, dst_class, regime)`,
  analogous to Tier B's `(product, region, season)`. **But this string is
  not safely re-parseable**, for the exact same reason Tier B's
  `config_id` wasn't: `QuantityClass::name()`
  (`crates/og-core/src/selection.rs:163`) returns hyphenated values
  (`"smooth-intensive"`, `"flux-extensive"`) that collide with the
  separator. The honest fix mirrors Tier B's `event_index.json` sidecar —
  but that means **modifying omni-gridder itself** (a structured
  family-identifying sidecar or extra label columns written by og's own
  exporter), not just terraroute. That is a materially different,
  heavier decision than anything else in this milestone: omni-gridder is
  Marston's production system with its own CI budget and PR process, not
  capstone-owned code. **Decided (Marston, 2026-08-28): option (c),
  defer** — curvilinear family-splitting waits until M3 actually needs
  it, since M2's exit gate didn't require a *model* to consume this
  estate, only that Tier A/Tier B validate and their splits are frozen
  (both true as of §7.9). og's exporter itself still has no CLI, only an
  `--ignored` Rust test with env-var-driven scale parameters
  (`crates/og-verify/tests/sweep_gate.rs::export_the_full_scale_sweep`).

## 10. Scientific-review fixes (2026-09-02)

Source: `business/capstone/notes/scientific-review-2026-09-02.md` (four
rejection-class defects, all fixed the same day; the Tier B and Tier A
estates were regenerated and rungs 1-3 re-evaluated on train+calibration
only). Nothing here touched the frozen `test` split.

| Claim | Enforced in | Proven by |
|---|---|---|
| Tier B pre-execution features are computed from the coarse *source* field on the source grid, never from the reference/truth field (reconstruction geometry previously leaked the fine field's texture into `gradient_p95`, `variogram_range_km`, `zero_fraction`, `value_discreteness`) | `data/products/common.py` — `TierBSweepWriter._write_event` calls `compute_field_features(item.coarse, isfinite(coarse), item.source_resolution)`; `_PreparedEvent` docstring | `tests/test_products_common.py` — `test_writer_reconstruction_features_come_from_coarse_not_fine_truth` (checkerboard fine field whose coarse average is flat; asserts exported features equal the coarse-field values and differ from the fine-field values), `test_compute_field_features_handles_a_single_cell_wide_axis` |
| Tier A `feature_scale_km` is measured from the source cell means (min of along-x/along-y FFT autocorrelation e-folding lengths, clamped at n//2 lags), not read from generator parameters; the generator value survives only as `audit_generator_feature_scale_km`, which is in neither `model.NUMERIC_FEATURES` nor `CATEGORICAL_FEATURES` | `terraroute/manufactured.py` — `measured_field_features`, `_autocorrelation_efold_km`, `_field_features` | `tests/test_terraroute_lookup_baseline.py` — wave-frequency monotonicity, affine clamp, `measured_field_features` signature, audit column excluded from model feature lists |
| H1 is scored against the strongest registered baseline (training-only per-method mean **or** hierarchical shrinkage lookup keyed method → family → source size → resolution band, finest key with ≥3 rows), with per-family skill reported; legacy per-method-mean keys retained | `terraroute/evaluation.py` — `lookup_baseline_predictions`, `evaluate_outcome_predictions` (`strongest_baseline`, `mae_skill_vs_strongest`, `improvement_interval_vs_strongest`, `by_family`); `terraroute/mvp.py` gates `claims.outcome_error_estimation` on the strongest-baseline keys | `tests/test_terraroute_lookup_baseline.py` — lookup beats per-method mean on a 120-event split, fallback cascade, by-family keys |
| Tier B outcomes are screened against a support-aware budget vector (normalized accuracy + conservation for extensive fields), not RMSE alone; `accuracy_error = rmse / reference_scale` with the scale computed from each pair's `fine_truth` exactly as Tier A computes it | `terraroute/tierb_budgets.py` — `TierBBudgets`, `add_tierb_accuracy_scale`, `add_tierb_joint_pass`; `terraroute/tierb_policy.py` — `evaluate_tierb_violations`, `evaluate_tierb_fixed_method_violations` | `tests/test_terraroute_tierb_budgets.py` — defaults, scale from a real `TierBSweepWriter` export (pair opened once per config), joint-pass incl. not-applicable, violation rates on a hand-built estate with an avoidable case |
| An applicability estimator exists behind the risk card's "validate-first" label: kNN distance in robustly standardized feature space thresholded at a finite-sample quantile of leave-one-out calibration distances, hard veto on unseen categorical levels, constant calibration features enforced as an exact-value veto rather than divided by a float-jitter IQR | `terraroute/applicability.py` — `ApplicabilityModel.fit/score`, `_robust_scales` | `tests/test_terraroute_applicability.py` (10 tests incl. `test_constant_and_degenerate_iqr_features_do_not_explode_the_threshold`, the real IMERG `dst_res_deg` case that produced a 1e11 threshold before the fix) |

### 10.1 Re-evaluation after the fixes (train + calibration only)

Tier A, 2,500 events, seed 0, `runs/tierA-2500-seed0-measured-features/`
versus the earlier leaky run (`runs/tierA-2500-seed0/`, retained as the
audit record). H1 against the strongest baseline (the shrinkage lookup):

| | leaky features | measured features |
|---|---|---|
| model MAE | 0.00456 | 0.00536 |
| lookup MAE | 0.00799 | 0.00809 |
| pooled skill vs lookup | 0.43 | 0.34 (interval 0.0020–0.0036, excludes zero) |
| affine / front / pulse / wave skill | −0.18 / −0.01 / +0.43 / +0.67 | −0.12 / −0.01 / +0.39 / +0.48 |

The pooled H1 pass survives; the per-family losses on affine and front do
not change, and the wave/pulse wins shrink once the generator scale is no
longer a feature. Report H1 per family, never pooled alone.

Tier B, reconstruction calibration configs (24 MRMS, 18 IMERG), models
refit on train with the rung 2/3 default hyperparameters (which were
themselves selected on the *old* calibration features — a disclosed
carry-over, not a fresh sweep). `runs/tierb-full-2026-09-02-rung-reeval.json`;
the "before" column reproduces the roadmap's recorded M3 numbers exactly.

| rmse regret (mean, zero-regret rate) | before (truth features) | after (source features) |
|---|---|---|
| MRMS always-bilinear | 0.0000, 1.000 | 0.0000, 1.000 |
| MRMS GAM (rung 2) | 0.0063, 0.667 | 0.0050, 0.792 |
| MRMS GB (rung 3) | 0.0000, 1.000 | 0.0016, 0.958 |
| IMERG always-bilinear | 0.0353, 0.667 | 0.0353, 0.667 |
| IMERG GAM (rung 2) | 0.0682, 0.722 | 0.0492, 0.778 |
| IMERG GB (rung 3) | **0.0291**, 0.833 | **0.0350**, 0.778 |

Rung 3's IMERG "first win over always-bilinear" (0.0291 vs 0.0353) does
not survive the feature fix: with honest features it ties always-bilinear
(0.0350 vs 0.0353). The roadmap's M3 entries for rungs 2-3 are superseded
by this table.

Budget violations (conservation ≤ 1%, accuracy budget varied), same
configs, same policies:

| violation rate | acc 0.02 | acc 0.05 | acc 0.10 |
|---|---|---|---|
| MRMS always-conservative | 0.54 | **0.00** | **0.00** |
| MRMS always-bilinear | 1.00 | 1.00 | 1.00 |
| MRMS GB router | 0.96 | 0.96 | 0.96 |
| IMERG always-conservative | 1.00 | 1.00 | **0.11** |
| IMERG always-bilinear | 1.00 | 1.00 | 1.00 |
| IMERG GB router | 1.00 | 1.00 | 0.94 |

Under any support-aware budget, the rung 1 physics rule (always
conservative) is the only policy with a near-zero violation rate, because
bilinear's ~5% mass defect fails the conservation budget on essentially
every reconstruction config. RMSE-optimal routing of an extensive field is
a false economy. The 2% accuracy screening budget is unattainable on
IMERG at factor 2 (minimum normalized error 0.036 across all train+cal
rows) — a budget-calibration decision for Marston before the test open,
recorded in §9, not silently changed.

Applicability (fit on train configs, scored on calibration configs, k=5,
coverage 0.95): MRMS threshold 2.49, 93.8% of own calibration configs
"high", 0% of IMERG configs "high"; IMERG threshold 4.28, 100% own, 0% of
MRMS. `dst_res_deg` and `mask_fraction` are constant in both products and
are enforced as exact-value vetoes.

### 10.2 Added declared gaps (extend §9)

- **Tier B accuracy budget is not yet preregistered for real products.**
  `TierBBudgets.accuracy = 0.02` mirrors Tier A and is unattainable on
  IMERG reconstruction; 0.05 (MRMS) / 0.10 (IMERG) are the smallest
  values in the sensitivity table at which any policy passes. Marston's
  call, to be frozen before M4.
- **Applicability is built but not wired into `policy.select_plan`** or
  any rung's routing; it is evaluated standalone (§10.1). Wiring is an M3
  policy-freeze decision.
- **Shifted geometry carries no decision content** (conservative is the
  reference operator by construction on product self-reference, bilinear
  beats nearest trivially) and is excluded from every rung evaluation; all
  Tier B model results come from the reconstruction (coarsen-then-upsample)
  layer. Report Tier B as a sensitivity layer, not a defect-4-clean primary.
- ~~Rung 2/3 hyperparameters were not re-swept after the feature fix~~
  **Closed 2026-09-02 (later):** re-swept on the honest estate, fit on
  train, selected on calibration reconstruction configs by mean regret
  (ties → lower violation rate → simpler). Rung 2: `n_knots=3` confirmed
  (pooled regret 0.0240 vs 0.0294/0.0249/0.0252). Rung 3: MRMS no longer
  discriminates (0.0016 at every setting); IMERG ties three settings at
  0.03503, broken by simplicity to `(max_iter=60, learning_rate=0.1,
  min_samples_leaf=12)`, replacing `(100, 0.05, 8)`. In both rungs the
  regret-best and violation-best settings disagree; the rule is regret
  first and the disagreement is disclosed in each docstring. Table:
  `runs/tierb-full-2026-09-02-hparam-resweep.json` (untracked).
- **Tier B usable test set is 28 MRMS + 25 IMERG reconstruction configs**
  against a ~300-event power requirement; report as an exploratory pilot.

### 10.3 Owner decisions recorded (2026-09-02, later the same day)

Marston accepted both recommendations from §10.2:

| Decision | Enforced in | Proven by |
|---|---|---|
| Tier B screening budgets are preregistered per product: MRMS accuracy 0.05, IMERG accuracy 0.10, conservation 0.01 for both; frozen before any test open; applied budgets are written as `accuracy_budget`/`conservation_budget` columns in every output | `terraroute/tierb_budgets.py` — `TIERB_REGISTERED_BUDGETS`, `product_from_config_id`, `registered_budgets_for`, `add_tierb_joint_pass(budgets=None)` | `tests/test_terraroute_tierb_budgets.py` — registry values, product parsing incl. rejection, None-budgets path applies 0.05/0.10 and records the columns |
| Applicability is wired into the routing policy on both tiers: a low-applicability case returns `validate_first` before any method is chosen | Tier A: `policy.select_plan` (`APPLICABILITY_LOW_REASON`, checked before the probability threshold), `model.TerraRouteModel.fit/predict` (event-level `ApplicabilityModel` on calibration, budgets and `method` excluded from its features), `evaluation.evaluate_routing` (`applicability_low_events`). Tier B: `tierb_policy.route_with_applicability`, and `evaluate_tierb_routing`/`evaluate_tierb_violations` treat `"validate_first"` as abstention and report `n_routed`, `n_abstained`, `coverage` | `tests/test_terraroute.py` (abstains above threshold; count reported), `tests/test_terraroute_scientific_mvp.py` (predict carries the columns), `tests/test_terraroute_tierb_policy.py`, `tests/test_terraroute_tierb_budgets.py` (abstention excluded, coverage, all-routed unchanged, missing config still raises) |

Calibration-only evaluation under the registered budgets with applicability
wired (`runs/tierb-full-2026-09-02-registered-reeval.json`; models fit on
train, scored on reconstruction calibration configs):

| policy | MRMS violation (coverage 0.917) | IMERG violation (coverage 1.0) |
|---|---|---|
| always-conservative (rung 1) | **0.000** | **0.111** |
| always-bilinear | 1.000 | 1.000 |
| GAM (rung 2) | 0.773 | 0.778 |
| GB (rung 3) | 0.955 | 0.944 |

Applicability marks 2 of 24 MRMS calibration configs low (8.3%) and 0 of
18 IMERG. The Erin scope email is drafted at
`business/capstone/notes/email-erin-scope-2026-09-02.md` (Marston to send).

### 10.4 Rung 4 CNN (2026-09-02, later)

| Claim | Enforced in | Proven by |
|---|---|---|
| A small CNN-plus-metadata predictor exists as the ladder's last rung, reads only the coarse source image and pre-execution metadata, is seeded and CPU-only, outputs non-negative predictions, and carries a split-conformal radius computed on calibration configs | `terraroute/tierb_cnn.py` — `TierBCNNModel.fit/predict/route`, `_ConvEncoder`, `_standardize_image`, `_load_coarse_fields` | `tests/test_terraroute_tierb_cnn.py` (11 tests: shapes/index, determinism, non-negativity, unseen method raises, conformal coverage on calibration residuals, planted-signal beats per-method mean) |
| `make_manufactured_plan_outcomes(return_fields=True)` returns source images without changing outcomes or RNG consumption | `terraroute/manufactured.py` | `test_make_manufactured_plan_outcomes_return_fields_identity` |

Calibration-only result (3 seeds, registered budgets): MRMS RMSE-prediction MAE 0.0350 vs GB 0.0467; IMERG 0.3963 vs GB 0.3830; routing regret MRMS 0.0000, IMERG 0.0332 vs always-bilinear 0.0353; violation rate 1.000 (MRMS) / 0.944 (IMERG). Null decision value, as expected at ~70 training configs; `runs/tierb-full-2026-09-02-rung4-reeval.json`.


## 11. Frozen thresholds and validation partitions (2026-09-02, owner-accepted)

Marston accepted all seven items of
`business/capstone/notes/threshold-freeze-decisions-2026-09-02.md`. The
single source of truth is `terraroute/frozen.py` (`FROZEN`); the
test-open CLI reads it and refuses while `h4_probability_threshold` is
unset or without `--i-am-the-owner`.

| Claim | Enforced in | Proven by |
|---|---|---|
| Tier B has a validation partition carved from the frozen train split by whole family, seeded; calibration and test untouched; the original split is kept beside it | `data/family_split.py` — `subdivide_train_split`, `_VALID_SPLIT_BUCKETS`; CLI `terraroute-freeze-validation` (`cli.py`) writes `split_assignments.frozen-2026-08-28.csv` before overwriting | `tests/test_family_split.py` (calibration/test unchanged, whole families move, minimum train families) |
| Tier A has an event-level validation partition carved from train, seeded; all candidate rows of an event stay together | `terraroute/split.py` — `subdivide_train_events` | `tests/test_terraroute_split.py` |
| Every H1-H4 number, the applicability settings, and both tiers' budgets live in one immutable record | `terraroute/frozen.py` — `FrozenThresholds`, `FROZEN`, `frozen_summary`, `test_open_allowed` | `tests/test_terraroute_frozen.py` |
| The H4 probability threshold is chosen on validation, never on test, by a rule fixed before the run (largest threshold with at least 80% automatic coverage; else the maximum-coverage threshold, flagged) | `terraroute/threshold_selection.py`; CLI `terraroute-select-threshold` (never writes frozen.py) | run record `runs/threshold-selection-2026-09-02/threshold_sensitivity_validation.json` (untracked) |
| The test split opens exactly once, by one script, only with the frozen threshold set, the owner flag, and a fresh output directory; the prior-exposure note is written first | `terraroute/test_open.py` — `check_test_open_allowed`, `run_test_open`; CLI `terraroute-test-open` | `tests/test_terraroute_test_open.py` (refuses on unset threshold, on missing flag, on existing dir, before any data loads) |
| H2's expected calibration error is computed by a tested utility (10 equal-width bins) | `terraroute/evaluation.py` — `expected_calibration_error` | `tests/test_terraroute.py` ECE tests |

### 11.1 Validation partitions as frozen on the real exports

`terraroute-freeze-validation` run 2026-09-02, seed 0, validation fraction 0.25:

| product | train families | validation | calibration | test |
|---|---|---|---|---|
| MRMS | 14 | 5 | 6 | 7 |
| IMERG | 14 | 5 | 6 | 7 |

Tier A (2,500 events, seed 0): 1,125 train / 375 validation / 500 calibration / 500 test.

### 11.2 H4 threshold selection on Tier A validation (model fit on 1,125 train events, calibrated on 500)

| probability threshold | automatic coverage | automatic violation rate |
|---|---|---|
| 0.50 | 0.635 | 0.139 |
| 0.60 | 0.600 | 0.107 |
| 0.70 | 0.533 | 0.060 |
| 0.80 | 0.467 | 0.011 |
| 0.90 | 0.448 | 0.012 |

**Finding:** no threshold reaches the proposal's 80% automatic coverage on
validation; the maximum is 63.5% at 0.50, where the automatic violation
rate (13.9%) is well above the fixed baselines' rates seen in development.
Per the pre-fixed selection rule the frozen value is **0.50, flagged as
below minimum coverage**. Consequence recorded before the test open: H4's
coverage condition is expected to fail on Tier A, so H4 will be reported
as the full coverage-risk curve plus the paired comparison at the frozen
threshold, not as a pass. Applicability abstentions count against
coverage by design.

Validation decision-value gate (Tier A, 375 validation events): proceed;
rank-reversal rate 0.488, oracle joint-pass gap 0.040, mean relative
accuracy gain 0.115. Recorded in `frozen.py` as
`h4_threshold_selection_record`.

## 12. Test open (M4), 2026-09-03: the one-time result

Run by Marston at 05:22 UTC-5 on 2026-09-03 via `terraroute-test-open
--i-am-the-owner` (output directory renamed from the placeholder
`test-open-2026-09-XX` to `runs/test-open-2026-09-03/`; contents
untouched; untracked per the `runs/` convention). Frozen thresholds from
`frozen.py` were written first, then the prior-exposure note, then
`test_open_report.json` in a single pass. Every verdict below applies the
frozen rule as written; no threshold was relaxed.

### 12.1 Tier A (2,500 analytic events; 1,125 train / 375 validation / 500 calibration / 500 test)

Validation decision-value gate: proceed (rank-reversal 0.488, oracle gap 0.040).

**H1 (skill vs strongest baseline, the shrinkage lookup): PASS pooled, FAIL on two of four families.**

| outcome / family | model MAE | strongest baseline MAE | skill | interval |
|---|---|---|---|---|
| accuracy_error, pooled | 0.00534 | 0.00836 | **0.361** | [0.00226, 0.00386] excludes 0 |
| affine | 0.00116 | 0.00110 | −0.054 | |
| front | 0.00664 | 0.00683 | +0.028 (below 0.10) | |
| pulse | 0.00326 | 0.00523 | +0.376 | |
| wave | 0.01065 | 0.02173 | +0.510 | |
| abs_bias | 0.00046 | 0.00054 | 0.139 | excludes 0 |
| conservation_defect_rel | 0.00183 | 0.00174 | −0.052 | includes 0 |
| spectrum_deviation | 0.01821 | 0.02670 | 0.318 | excludes 0 |

**H2 (calibration): PASS overall and on ECE; by-family band FAIL on affine and pulse (over-coverage).**
Overall 90% interval coverage 0.945 (band 0.85–0.95); by family affine
1.000, front 0.928, pulse 1.000, wave 0.847 (band 0.80–0.975); ECE of the
calibrated joint-pass probability 0.020 (max 0.05); Brier 0.079. The single
global conformal radius over-covers the smooth families. Applicability
returned validate-first on 37 of 500 test events (7.4%).

**H4 (routing at the frozen threshold 0.50): FAIL on every condition.**
Automatic coverage 0.63 (floor 0.80). At common coverage the router's
violation rate is 0.156 against 0.114 for single-best (conservative)
(difference −0.041, interval [−0.076, −0.006], McNemar p = 0.035) and
against 0.083 for the deterministic incumbent (difference −0.073, interval
[−0.102, −0.044], p = 1.5e-6). The learned router is significantly worse
than both fixed rules. SBS/VBS gap-closed undefined (oracle coverage 0.664).

**H3 (transfer): Tier A whole-family holdout was not part of this run.**
Running it would reuse the same 500 test events with a different training
subset, a second look at test labels; it is recorded as not tested unless
Marston rules that reuse acceptable. Tier B's test split is a whole-family
holdout (region × season) by construction, so its results below are
transfer results.

### 12.2 Tier B (registered budgets: MRMS accuracy 0.05, IMERG 0.10, conservation 0.01; applicability wired, 0% of test configs flagged low)

MRMS, 28 reconstruction test configs (oracle pass rate 1.00):

| policy | RMSE regret | zero-regret | violation | accuracy viol. | conservation viol. | avoidable |
|---|---|---|---|---|---|---|
| always-conservative (rung 1) | 0.027 | 0.00 | **0.00** | 0.00 | 0.00 | 0.00 |
| always-bilinear | 0.000 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 |
| GAM (rung 2) | 0.004 | 0.61 | 0.61 | 0.00 | 0.61 | 0.61 |
| GB (rung 3) | 0.003 | 0.82 | 0.82 | 0.00 | 0.82 | 0.82 |
| CNN (rung 4) | 0.000 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 |

IMERG, 25 reconstruction test configs (oracle pass rate 0.64):

| policy | RMSE regret | zero-regret | violation | accuracy viol. | conservation viol. | avoidable |
|---|---|---|---|---|---|---|
| always-conservative (rung 1) | 0.138 | 0.08 | **0.36** | 0.36 | 0.00 | 0.00 |
| always-bilinear | 0.002 | 0.92 | 1.00 | 0.24 | 1.00 | 0.64 |
| GAM (rung 2) | 0.051 | 0.36 | 0.60 | 0.32 | 0.28 | 0.24 |
| GB (rung 3) | 0.015 | 0.72 | 0.84 | 0.24 | 0.80 | 0.48 |
| CNN (rung 4) | 0.002 | 0.92 | 1.00 | 0.24 | 1.00 | 0.64 |

90% interval coverage (H2 Tier B, band 0.80–0.975): MRMS GAM 1.000, GB
1.000, CNN 1.000 (over-covered); IMERG GAM 0.968, GB 1.000, CNN 0.944.

**Reading.** On held-out families the physics rule is the only policy with
zero violations on MRMS and the lowest violation rate on IMERG; every
learned router trades conservation for RMSE and violates the budget on
60–100% of configs. Every avoidable violation on IMERG belongs to a learned
router; the physics rule has none. The Tier B H1 statistic (test-set MAE
skill of predicted RMSE vs the strongest baseline) was not written by this
run's script; computing it would require re-predicting on the same test
rows and is recorded as a gap for Marston's ruling, not done.

### 12.3 Verdict table

| Hypothesis | Tier A | Tier B (held-out families) |
|---|---|---|
| H1 predictive skill | PASS pooled (0.36); FAIL affine, front | not computed (gap, see 12.2) |
| H2 calibration | PASS overall (0.945) and ECE (0.020); over-coverage on affine, pulse | intervals cover 0.94–1.00; over-coverage on MRMS |
| H3 transfer | not tested (family holdout would reuse test rows) | this IS the transfer test; see 12.2 |
| H4 routing value | **FAIL** (coverage 0.63; router worse than both fixed rules, p ≤ 0.035) | opportunity gate fails by construction; physics rule wins |

Headline for the report: a calibrated, support-aware pre-execution
estimator adds predictive skill on analytic families with resolvable
feature scale, its intervals are calibrated, and a learned router should
not be deployed: for extensive precipitation the physics rule is the
correct advisor, and on the analytic tier the router is significantly
worse than a fixed rule at the coverage it can reach.

### 12.4 Disclosed second look (2026-09-03, authorized by Marston)

The first pass's script did not produce the Tier A whole-family holdout
(H3) or the Tier B H1 statistic. Marston authorized a second pass over the
same frozen test rows for those two statistics only. Run via
`terraroute-test-open --second-look --i-am-the-owner` into
`runs/test-open-2026-09-03-second-look/` (disclosure written first;
`test_open.py` — `_run_second_look`, `tier_a_family_holdout`,
`tier_b_h1_from_predictions`; refusal paths unchanged and tested). No
threshold, budget, or model changed.

**Tier A H3, whole-family holdout** (model, conformal radius, and
applicability envelope refit with the family removed; scored on that
family's test events):

| held-out family | skill vs strongest | interval excludes 0 | 90% coverage | ECE | applicability low | H3 |
|---|---|---|---|---|---|---|
| affine | 0.162 | yes | 0.418 | 0.614 | 100% | FAIL (coverage) |
| front | 0.571 | yes | 0.942 | 0.203 | 100% | PASS |
| pulse | 0.629 | yes | 0.978 | 0.105 | 100% | FAIL (coverage 0.978 > 0.975) |
| wave | 0.113 | yes | 0.091 | 0.682 | 100% | FAIL (coverage) |

Reading: predictive skill transfers to every unseen family (all four
exceed the 10% bar with intervals excluding zero), but calibration does
not: the conformal radius under-covers badly on affine and wave and the
pass-probability ECE is far above 0.05 on every family. The applicability
envelope returned validate-first on 100% of held-out events in all four
families, so the deployed policy would have abstained on every case where
its intervals fail. Disclosure: the veto fired on the unseen
`source_family` categorical level (a hard veto in `applicability.py`), not
on numeric distance, so this is the categorical guard working, not
evidence about the kNN threshold.

**Tier B H1, predicted RMSE on held-out-family test configs** (rungs fit on
train excluding validation, calibration; strongest of a training-only
per-method mean and a (method, region) lookup):

| product (n) | strongest baseline MAE | GAM MAE / skill | GB MAE / skill | CNN MAE / skill |
|---|---|---|---|---|
| MRMS (28) | 0.1204 (per-method mean) | 0.0241 / 0.80 | 0.0216 / 0.82 | 0.0170 / 0.86 |
| IMERG (25) | 0.9666 (lookup) | 0.4761 / 0.51 | 0.4266 / 0.56 | 0.3505 / 0.64 |

All six pass H1 (bootstrap intervals exclude zero, e.g. CNN MRMS
[0.079, 0.132], CNN IMERG [0.359, 0.863]). Tier B H1 therefore PASSES on
held-out families for every learned rung, with the CNN strongest; this is
predictive skill for the outcome, which section 12.2 shows does not
translate into routing value under the registered budgets.

**Updated verdict table (supersedes 12.3 where it differs):**

| Hypothesis | Tier A | Tier B (held-out families) |
|---|---|---|
| H1 | PASS pooled; FAIL affine, front | **PASS**, all rungs (skill 0.51–0.86) |
| H2 | PASS overall; over-coverage affine/pulse | intervals cover 0.94–1.00 |
| H3 | skill transfers (4/4); calibration does not (1/4 pass); applicability abstains on 100% | H1 passes on held-out families; routing fails |
| H4 | FAIL | gate fails by construction; physics rule wins |

## 13. Corrected evaluation pass (2026-09-03, disclosed third pass) — SUPERSEDES SECTION 12

A Fable code review of the evaluation pipeline (`src/terraroute/{frozen,test_open,threshold_selection}.py`
and the Tier B model ladder), run after section 12 was written, found ten
defects, five of which change reported numbers or verdicts (see the
`fix(evaluation)` commit for the full list). Marston authorized a
disclosed third pass over the same frozen test rows to re-score with the
corrected metrics; no threshold, budget, model, or split was changed.
Run via `terraroute-test-open --corrected-pass --i-am-the-owner`, output
`runs/test-open-2026-09-03-corrected/corrected_report.json` (a persistent
open-once sentinel now enforces that a corrected pass can only follow a
recorded first pass — `test_open.py`'s `_record_sentinel_*` functions).
**This section is the current record. Sections 12.1-12.4 are retained as
the superseded audit trail of the original (partially incorrect) pass;
do not cite their numbers going forward.**

### 13.1 What changed and why

| Defect | Effect |
|---|---|
| H2 coverage scored per row, not per event (the conformal-calibrated unit) | Event-level coverage is materially lower than row-level everywhere (Tier A overall 0.906 vs 0.945; by-family drops as large as wave's 0.847 to 0.743) |
| Tier B H2 included shifted-geometry rows (no decision content) | Restricted to reconstruction geometry; IMERG coverage drops (GAM 0.968 to 0.947 all-geometry vs reconstruction-only, before the event-level correction) |
| Tier B H1 baseline had no `resolution_ratio` key | Baseline changed (MRMS: lookup 0.1356 to training-mean 0.1346; IMERG: lookup 0.9666 to 1.0661); every rung's skill number moved but every rung still passes |
| H3 rule omitted the ECE condition the ATBD's own definition requires | **Front, previously the one family reported as passing H3, now fails on ECE (0.203 vs the 0.05 bound). All four families now fail H3, 0 of 4, not 1 of 4.** |
| Benchmark's `cold_latency_s` is wall-clock, not reproducible from seed | H4's routing numbers were regeneration-dependent; a persisted benchmark frame (`runs/test-open-2026-09-03-corrected/manufactured_benchmark.arrow`) is now reused by every Tier A computation in this pass |

### 13.2 Tier A (splits unchanged: 1,125 train / 375 validation / 500 calibration / 500 test)

**H1 — PASS pooled, FAIL on two of four families (unchanged from section 12.1).**

| family | model MAE | strongest baseline MAE | skill | pass |
|---|---|---|---|---|
| pooled | 0.00534 | 0.00836 (lookup) | 0.361, CI [0.00226, 0.00386] excl. 0 | PASS |
| affine | 0.00116 | 0.00110 | −0.054 | FAIL |
| front | 0.00664 | 0.00683 | +0.028 | FAIL |
| pulse | 0.00326 | 0.00523 | +0.376 | PASS |
| wave | 0.01065 | 0.02173 | +0.510 | PASS |

**H2 — corrected to the event-calibrated unit.**

| | row-level (superseded) | event-level (correct unit) |
|---|---|---|
| overall coverage | 0.945 | **0.906** |
| affine | 1.000 | 1.000 |
| front | 0.928 | 0.871 |
| pulse | 1.000 | 1.000 |
| wave | 0.847 | **0.743** |

Overall coverage passes the 0.85-0.95 band at the event level (0.906). By
family (band 0.80-0.975): affine and pulse over-cover (1.000, above the
band), front passes (0.871), **wave now fails by under-coverage (0.743,
below 0.80) — it was inside the band under the wrong (row-level) unit.**
ECE of the calibrated joint-pass probability is 0.020 (bound 0.05), and
Brier improves from 0.0829 raw to 0.0787 calibrated; all out-of-envelope
events receive validate-first. However, **the full H2 gate fails** because
three of four family coverage bands fail.

**H4 — FAIL on coverage; the significance against single-best weakens
with a reproducible benchmark.**

Automatic coverage 0.63 (floor 0.80) — fail. Automatic violation rate
0.149. Against single-best (violation 0.114): McNemar p = **0.071**
(reproducible-benchmark result; the superseded section 12.1 reported
p = 0.035 from a non-reproducible run — the direction is unchanged, the
router is still worse, but the difference is no longer significant at
the conventional 0.05 level against this specific baseline). Against the
deterministic incumbent (violation 0.083): McNemar p = 5.7e-6, still
decisively significant. SBS/VBS gap-closed remains undefined (oracle
coverage 0.664).

### 13.3 Tier B (test set; violation and regret tables restricted to reconstruction geometry)

MRMS, 28 reconstruction test configs across seven held-out families:

| policy | violation | accuracy viol. | conservation viol. | avoidable | oracle pass |
|---|---|---|---|---|---|
| always-conservative | **0.000** | 0.000 | 0.000 | 0.000 | 1.000 |
| always-bilinear | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 |
| GAM | 0.607 | 0.000 | 0.607 | 0.607 | 1.000 |
| GB | 0.821 | 0.000 | 0.821 | 0.821 | 1.000 |
| CNN | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 |

IMERG, 25 reconstruction test configs across seven held-out families:

| policy | violation | accuracy viol. | conservation viol. | avoidable | oracle pass |
|---|---|---|---|---|---|
| always-conservative | **0.360** | 0.360 | 0.000 | 0.000 | 0.640 |
| always-bilinear | 1.000 | 0.240 | 1.000 | 0.640 | 0.640 |
| GAM | 0.600 | 0.320 | 0.280 | 0.240 | 0.640 |
| GB | 0.840 | 0.240 | 0.800 | 0.480 | 0.640 |
| CNN | 1.000 | 0.240 | 1.000 | 0.640 | 0.640 |

**H2, corrected (reconstruction geometry, event unit):** MRMS GAM/GB/CNN
all 1.000 (over-covers the 0.80-0.975 band on every rung). IMERG: GAM
0.920 (pass), GB 1.000 (over-covers), CNN 0.880 (pass).
`interval_coverage_all_geometry` (both geometries pooled, kept for
reference) is materially different on IMERG (GAM 0.968, CNN 0.944) —
confirming the shifted-geometry rows were inflating the number reported
in section 12.2.

Tier B H1 bootstrap intervals resample configurations, not whole families;
the conformal score unit is likewise config-level. The seven families per
product are the independent holdout blocks relevant to transfer, and their
dependence is not represented in these intervals. Report Tier B skill and
coverage as exploratory configuration-level evidence, not family-clustered
inference.

### 13.4 The second-look computations, corrected (Tier A H3, Tier B H1)

**Tier A H3, whole-family holdout — 0 of 4 families pass, not 1 of 4.**
Every family clears the skill bar with an interval excluding zero;
calibration is the universal failure, on both coverage and ECE:

| family | skill | interval excl. 0 | coverage (event) | within band | ECE | ECE ≤ 0.05 | applicability low | **H3** |
|---|---|---|---|---|---|---|---|---|
| affine | 0.162 | yes | 0.349 | no (under) | 0.614 | no | 100% | **FAIL** |
| front | 0.571 | yes | 0.892 | yes | 0.203 | no | 100% | **FAIL** |
| pulse | 0.629 | yes | 0.967 | yes | 0.105 | no | 100% | **FAIL** |
| wave | 0.113 | yes | **0.000** | no | 0.682 | no | 100% | **FAIL** |

Wave's held-out coverage is exactly zero: not one of its held-out
events had every candidate row inside its 90% interval. Front and pulse
clear the coverage band on their own but still fail H3 overall because
their calibration error is two to fourteen times the frozen bound (pulse 2.1x, front 4.1x, affine 12.3x, wave 13.6x). The
applicability envelope abstains on 100% of every family's held-out
events in all four cases (the unseen `source_family` categorical veto),
so the deployed policy never silently trusts an unseen family — it is
the correct behavior, arrived at by the categorical guard rather than
the distance threshold, exactly as the superseded section 12.4 noted.

**Tier B H1, corrected baseline — every rung still passes.**

| product (n) | strongest baseline | baseline MAE | rung | skill | pass |
|---|---|---|---|---|---|
| MRMS (28) | training mean | 0.1346 | GAM | 0.821 | PASS |
| | | | GB | 0.840 | PASS |
| | | | CNN | 0.874 | PASS |
| IMERG (25) | (method, region, resolution_ratio) lookup | 1.0661 | GAM | 0.553 | PASS |
| | | | GB | 0.600 | PASS |
| | | | CNN | 0.671 | PASS |

The corrected, geometry-keyed baseline changes the exact skill numbers
from section 12.4 but not the verdict: CNN remains strongest on both
products, and every rung clears the 10% bar with an interval that
excludes zero.

### 13.5 Corrected verdict table (the current record)

| Hypothesis | Tier A | Tier B (held-out families) |
|---|---|---|
| H1 | PASS pooled (0.361); FAIL affine, front | Config-level PASS, every rung (skill 0.55-0.87); exploratory |
| H2 | **FAIL full gate**: overall event coverage 0.906; three of four family bands fail | Coverage-only pilot (0.88-1.00); family-cluster uncertainty not estimated |
| H3 | Skill transfers to all four families; **calibration transfers to none (0/4, ECE is the universal blocker)** | H1 passes on held-out families; routing still fails on budgets (13.3) |
| H4 | **FAIL** (coverage 0.63; still worse than both fixed rules, though the difference vs single-best alone is no longer significant, p = 0.071) | opportunity gate fails by construction; physics rule wins |

The corrected analysis supports a narrow negative routing conclusion,
not a general deployment claim. Tier B outcome skill remains exploratory:
configurations are nested within seven held-out product-region-season
families per product; neither its bootstrap intervals nor its conformal
coverage analysis resamples those families. H1's strongest baseline is
also selected on test MAE and held fixed in the bootstrap. The corrected
analysis reused the initially opened test rows, so it is not an independent
confirmation. Report all three limitations alongside the observed results.

Figures and tables were regenerated from `corrected_report.json`:
`capstone/report/figures/fig01`-`fig07` and
`capstone/report/tables/results-2026-09-03.md` (via
`terraroute-report-figures`, which independently derives every PASS/FAIL
phrase from the JSON rather than trusting a typed caption — including a
bug this same review process caught and fixed in that module itself: an
identical ECE omission in `report_figures.py`'s own H3 verdict logic,
found only after regenerating against the corrected numbers and seeing
front and pulse rendered as PASS against the JSON's own `h3_pass: false`).

## 14. Repository completion for the course deliverable (2026-09-03)

The earlier downscaler scaffolding was removed today at the owner's
direction (`models/`, `predictor/`, `train/`, `data/loader.py`,
`data/synthetic.py`, `terraroute/synthetic.py`, `terraroute/demo.py`,
`configs/`, `vertex/`, the `td-*` and `terraroute-demo` commands, and six
legacy test files). Load-bearing helpers those modules still needed moved
to `data/grid_ops.py`; a labels-only reader opt-in
(`require_pairs=False`), a `terraroute-fetch-full-scale` console command,
a `terraroute-course-sample` console command, and six executed, PDF-exported
rubric notebooks were added. This section records what the removal and the
new surface area are verified by.

| Claim | Enforced in | Proven by |
|---|---|---|
| A Tier B export directory with no `pairs/*.nc` store (labels-only) is readable only with an explicit opt-in; the default reader still fails closed on a missing pair store | `SweepExportReader.__init__` / `load_tierb_estate` — `require_pairs=False` parameter | `tests/test_terraroute_tierb_data.py::test_load_tierb_estate_can_open_a_labels_only_copy_when_asked` |
| `terraroute-fetch-full-scale` refuses to touch the network at all if any registered event is not already cached, and reports every cache miss without fetching | `data/products/full_scale.py::run_full_scale_fetch` — `--cache-only` | `tests/test_full_scale_cli.py::test_cache_only_refuses_before_any_fetch_on_a_cold_cache`, `test_check_cache_coverage_reports_misses_for_registered_events_without_fetching`, `test_check_cache_coverage_reports_no_misses_once_cache_is_warm` |
| A missing NASA Earthdata token is caught before any IMERG fetch runs (token pre-flight, inherited from `fetch_imerg`'s typed error) | `data/products/full_scale.py` reuses `EarthdataAuthRequired` | `tests/test_full_scale_cli.py::test_untokened_cold_cache_imerg_run_refuses_at_the_token_preflight` (real registered events, cold cache, no injected opener, token deleted from the environment) and `test_whitespace_only_token_is_treated_as_absent_at_the_preflight` (whitespace-only token) actually reach the pre-flight; `test_run_full_scale_fetch_writes_both_products_and_freezes_split` and its single-product variant only prove the token-present path still works |
| `terraroute-course-sample`'s output matches its own recorded manifest digest for digest, and tampering after the fact is detectable | `terraroute/course_sample.py::build_course_sample`, `MANIFEST.json` (sha256 per file) | `tests/test_course_sample.py::test_manifest_hashes_verify`, `test_manifest_detects_tampering` |
| The course sample stays well under its 15 MB size budget (real Tier B `pairs/*.nc` is never copied) | `terraroute/course_sample.py` copies manifests/labels/splits/results only | `tests/test_course_sample.py::test_build_course_sample_from_tiny_stand_ins` (asserts `total_bytes < 15 * 1024 * 1024`) |
| The removed scaffolding leaves no live reference in source, tests, or the script table, and the test suite shrank by exactly the removed legacy tests' worth, not partially | grep across `src/`, `tests/`, `pyproject.toml` for `models/unet`, `predictor/`, `train/train_unet`, `td-train-unet`, `td-train-predictor`, `td-synth`, `td-eval`, `terraroute-demo`, and the live `SyntheticSweepWriter` class returns no matches; `pyproject.toml`'s `[project.scripts]` carries no `td-*` or `terraroute-demo` entry | `uv run pytest --collect-only -q`: 447 tests collected as of this writing, down from the 464 recorded at the 2026-09-03 corrected-pass entry in `docs/ROADMAP.md`. Not a clean six-file subtraction: the six removed legacy test files held 31 tests; `tests/test_metrics.py` separately lost 2 (`radial_psd`) and `tests/test_terraroute.py` lost 1 (the demo bundle test), for 34 removed; 17 were added — `test_course_sample.py` (8), `test_full_scale_cli.py` (8), and one more in `test_terraroute_tierb_data.py`. 464 − 34 + 17 = 447 |
| The six rubric notebooks run end to end against `data/course_sample/` only, with no network access and no Earthdata token, and are checked in with their outputs and PDF exports | `notebooks/{01..06}_*.ipynb`, run via `uv run jupyter nbconvert --to notebook --execute --inplace` | Executed notebooks are committed with cell outputs; `notebooks/pdf/{01..06}_*.pdf` are the XeLaTeX-rendered exports; `notebooks/README.md` records observed run times, all under five minutes |

## 15. Library operators for the redesigned study (2026-11-08)

`study/operators/geographic.py` (ATBD 1.6, Section 3.2) wraps xESMF and
ESMF on longitude-latitude grids. The estates of Section 16 call it; the
September writer and record stay on the operators of ATBD Section 3.1. The
engine tests run in the Pixi environment (`pixi.toml`, `pixi.lock`;
xesmf 0.9.2, esmpy 8.9.1), which is what CI installs. In the engine-free
`uv` environment they skip (`pytest.importorskip("xesmf")`) and
`tests/test_environment.py` fails, so a green suite there is not possible.
All tests are in `tests/test_study_operators.py`.

| Claim | Enforced in | Proven by |
|---|---|---|
| `GeoGrid` accepts only a longitude-latitude grid (finite, increasing edges; latitude within [-90, 90]; span at most 360 degrees; `periodic` only at a full 360) and converts the September `RectilinearGrid` with x as longitude and y as latitude | `GeoGrid.__post_init__`, `GeoGrid.from_rectilinear` | `test_geogrid_rejects_edges_that_cannot_be_a_lon_lat_grid`, `test_geogrid_keeps_the_september_layout` |
| The cache key follows the edges and the `periodic` flag and nothing else | `GeoGrid.key` | `test_grid_key_follows_edges_and_periodicity` |
| Cell areas tile the sphere and shrink toward the poles | `spherical_cell_areas` | `test_spherical_cell_areas_tile_the_sphere_and_shrink_poleward` (sum within 1e-12 of 4 pi R squared) |
| The two tie rules differ where great-circle distance breaks a per-axis tie and agree on nesting; the per-axis search wraps on a periodic source and not on a bounded one | `nearest_tie_fraction`, `_axis_ties`, `_great_circle` | `test_tie_rules_differ_on_a_half_cell_shift_and_agree_on_nesting` (0.99, 0.90, 0; unknown rule refused), `test_tie_search_wraps_on_a_periodic_source` (1.0 periodic, 0.0 bounded) |
| The registry carries the writer's three names, fails closed with `EngineUnavailable` when xesmf is absent, and refuses values whose shape is not the source grid's | `OPERATORS`, `_engine`, `regrid_timed` | `test_registry_has_the_writer_shape_and_fails_closed_without_the_engine` |
| The engine versions are recorded for provenance | `engine_versions` | `test_engine_versions_are_recorded` |
| Nearest and conservative preserve a constant to 1e-12; bilinear leaves the outer half-cell ring NaN rather than clamping | `_build` (`unmapped_to_nan=True`, `extrap_method=None`, `conservative_normed`) | `test_constant_preserved_and_bilinear_leaves_the_outer_ring` (76 of 400 cells) |
| A NaN source cell propagates through each stencil without `skipna` | `_build`, `regrid_timed` | `test_nan_propagates_through_the_stencil_without_skipna` (7, 25 and 12 target cells) |
| Seam and pole handling follows the source grid's `periodic` flag for nearest and bilinear, conservative is never periodic, and the artificial-pole average is the engine's default | `_build` | `test_seam_and_pole_policy_on_the_global_refinement` (periodic: 0 unmapped, seam below 1e-2, pole rows within 1e-3 on cos(lat) cos(lon) and 0.5 to 0.7 off on cos(lon); bounded: 90 seam, 180 pole, 266 cells) |
| ESMF's conservative weights reproduce a nested factor-2 injection only to a leak that grows with cell size | `conservative_regrid` | `test_conservative_leak_on_a_nested_refinement_is_bounded` (below 1e-4 at 0.01 degree cells, below 1e-2 at one degree; a constant exact to 1e-12) |
| Weights are built once per method and grid pair; a cached pair reports `build_s` of 0 | `_REGRIDDERS`, `_regridder`, `regrid_timed` | `test_weights_are_built_once_per_grid_pair` |
| The sorted per-axis tie search gives the flags of the dense target-by-source search, with a distinct pair of nearest indices, on exact midpoints, exact hits and targets beyond both ends | `_axis_ties` | `test_sorted_axis_tie_search_matches_the_dense_search` (200 random bounded and periodic grids) |
| Periodic tie distances are taken modulo 360, so a 0 to 360 target reads correctly against a -180 to 180 source | `_axis_ties` | `test_periodic_tie_search_is_independent_of_the_longitude_convention` |
| The great-circle tie rule gives the tie fraction of a `k=2` KD-tree on unit vectors | `nearest_tie_fraction`, `_great_circle` | `test_great_circle_rule_matches_a_kd_tree_on_unit_vectors` (four cases, 1e-12) |
| The box-area formula agrees with ESMF's great-circle polygon areas to 1e-8 at 0.01 degrees and diverges by 1e-3 to 1e-2 at 10 degrees | `spherical_cell_areas` | `test_spherical_cell_areas_match_esmf_polygon_areas_at_estate_resolution` |
| Weights written with `to_netcdf` and reloaded with `reuse_weights` reproduce the in-memory result bit for bit | `_REGRIDDERS`, xESMF `Regridder` | `test_weights_round_trip_through_a_file_bit_identically` |
| The environment carries xesmf, esmpy and pyresample at or above the pinned floors, `engine_versions` reports the installed ones, and h5py runs against the HDF5 it was built with | `pixi.toml`, `pixi.lock`, `cloudbuild/ci.yaml` | `tests/test_environment.py` (three tests; they fail, not skip, without the engines) |

## 16. The estates on the library operators (2026-11-08)

`study/estates/` (ATBD 1.7, Section 3.3; `notes/estates-spec-2026-11-08.md`)
builds the Phase 2 estates on the operators of Section 15 and writes export
schema 0.7. 56 tests in seven files; the six that run the engines
(`tests/test_estates_writer.py`, one test of `tests/test_estates_cli.py`)
run in the Pixi environment CI installs and skip in the locked `uv`
environment.

Built on 2026-11-13 and 2026-11-14 from the frozen chain (`data/holdout/`, manifests 1
and 2): Tier A at 20,000 events with seed 0 (60,000 label rows), MRMS on the 16
training windows for 2024 to 2025 (13,450 wet hours, 53,800 cases, 161,400 rows)
and IMERG Final Run on the same windows for 2024-01-01 to 2025-09-30 (10,224
window-days, 30,672 cases, 92,016 rows). Every export validates through the
writer's contract; the manifests and their hashes are committed in
`data/estates/`, the exports and caches are in the project data bucket. The
Harmony decoder's first run on a real subset took 21 s end to end.

| Claim | Enforced in | Proven by |
|---|---|---|
| Schema 0.7 is accepted, keeps the 35 label columns, round-trips both estate provenances and an engine policy in `method_params`, accepts km2 block areas with the `area_model` attribute, reads back through the reader, and 0.6 reads and the typo refusal are unchanged | `contract.SchemaVersion`, `validate_pair_dataset`, `SweepExportReader` | `tests/test_contract_schema_07.py` (6 tests) |
| The spherical overlap average is the area-weighted block mean, matches a hand-computed half-cell shift, propagates a missing source cell to the target cells it touches and refuses a target outside the source | `cases.spherical_overlap_average`, `cases.axis_overlap_weights` | `test_overlap_average_of_a_nested_coarsening_is_the_area_weighted_block_mean`, `test_overlap_average_matches_a_hand_computed_half_cell_shift`, `test_overlap_average_refuses_a_target_outside_the_source_and_propagates_missing_cells` |
| Geometries carry the 0.6 validity rules, labels and grid kinds; unnested edges follow the September rule; one cropped field is trimmed to the least common multiple of the factors and yields one case per geometry with exact coarsenings and references, a UTC config id and the shifted conservative flagged vacuous | `cases.Geometry`, `cases.unnested_edges`, `cases.product_cases` | `test_geometry_rejects_the_shapes_the_september_writer_rejects`, `test_geometry_labels_and_grid_kinds`, `test_unnested_edges_follow_the_september_rule`, `test_product_cases_build_every_geometry_from_one_trimmed_field`, `test_product_cases_refuse_a_field_too_small_for_the_factors` |
| The writer publishes a validating 0.7 export: engine versions in the manifest, ESMF policies in `method_params`, the nested conservative block defect below 1e-4 and the unnested one small and positive, bilinear's unmapped ring, the vacuous flag on shifted conservative only, km2 areas and the area model on the pair, build times and the tie fraction in the sidecar; an analytic case carries analytic provenance and every method reproduces a constant field; a failed step publishes nothing; an existing export, duplicate ids and a missing engine are refused | `writer.EstateWriter`, `writer._block_conservation`, `writer._pair_dataset` | `tests/test_estates_writer.py` (5 tests, engine environment) |
| The spectral generator's cell means match quadrature to the rule's precision for one mode and the full field, the source and target integrals agree with a dry region, the support square covers the stated fraction, parameters validate their domain and expose the held-out view, development ranges stay clear of the held-out ranges, and the generator refuses a guard without Tier A ranges and a held-out draw, draws reproducibly and builds the estate case | `tier_a_spectral.SpectralField`, `SpectralParameters`, `SpectralGenerator`, `DEVELOPMENT_RANGES` | `tests/test_estates_tier_a_spectral.py` (10 tests) |
| MRMS discovery and cases run only after the guard: a held-out window, a span into 2026 and an observation at 23:52 on 2025-12-31 that rounds into 2026 are refused before any fetch; each training window has a station inside it and no held-out window has one; wet observations become sorted unique MRMS hours; the fixture hour builds the geometries and a second call is served from the cache | `mrms_scaleup.discover`, `mrms_scaleup.cases_for_hour`, `SCALEUP_STATIONS` | `tests/test_estates_mrms_scaleup.py` (10 tests) |
| IMERG through Harmony: the CMR and coverage request URLs, the single-granule rule, guard refusals before any request, the token gate after the cache check (a cached subset needs neither token nor request), no caching of a payload that does not decode, and the cases the fixture subset yields | `imerg_harmony.cmr_granule_id`, `imerg_harmony.fetch_imerg_subset`, `imerg_harmony.cases_for_day` | `tests/test_estates_imerg_harmony.py` (7 tests) |
| `terraroute-estates` exits 1 and writes nothing without a frozen chain on every subcommand, `tier-a` refuses a frozen chain without Tier A ranges, and `mrms` runs discovery and the writer from a frozen chain | `study/estates/cli.py`, `cli.terraroute_estates_main` | `tests/test_estates_cli.py` (6 tests, one in the engine environment) |
