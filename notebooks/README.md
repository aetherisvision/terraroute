# TerraRoute course notebooks (AAI-590)

Six executed Jupyter notebooks, one per rubric element, each runnable end
to end in under five minutes on CPU from files committed in this repository.
Their data is `data/course_sample/`, and "What each notebook needs" below
lists the few other committed files a notebook reads. No notebook reaches
into `runs/`, needs network access, or needs a NASA Earthdata token. Executed copies (with all outputs) are checked in;
rendered PDFs are in `pdf/`.

Only `06_analysis_and_discussion.ipynb` reads a `split == "test"` row, and
only indirectly: it reads the already-computed, already-disclosed
`results/corrected_report.json` (the corrected third analysis of the frozen
test rows, following the initial open and an authorized second look by the
project owner on 2026-09-03). These are repeated analyses of the same rows,
not independent test confirmations. No notebook, including notebook 06,
computes anything new from raw test-split rows.

## Map

| Notebook | Rubric element | Main ATBD sections | Run |
|---|---|---|---|
| `01_data_cleaning.ipynb` | Data Cleaning | 3 (operators), 4 (reference construction, incl. the vacuous-row rule), 5 (features); Phase 2 of `docs/STUDY.md` (the cleaning checks on the estates) | `uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_cleaning.ipynb` |
| `02_exploratory_data_analysis.ipynb` | Exploratory Data Analysis | 3 (conservative-equals-nearest property), 4.2 (Tier B geometries), 5 (features), 6 (outcome metrics), 11 (splits); Phase 2 of `docs/STUDY.md` (the exploratory tables and figures on the estates) | `uv run jupyter nbconvert --to notebook --execute --inplace notebooks/02_exploratory_data_analysis.ipynb` |
| `03_pipeline_design.ipynb` | Model/Pipeline Design and Building | 3, 4, 5, 7 (budgets and joint pass), 9 (applicability envelope), 10 (decision policy); Phase 3 of `docs/STUDY.md` (ladder data contract, estimation variance baseline, baseline choice) | `uv run jupyter nbconvert --to notebook --execute --inplace notebooks/03_pipeline_design.ipynb` |
| `04_model_training.ipynb` | Model Training | 8 (estimator ladder), 11 (splits); Phase 3 of `docs/STUDY.md` (rungs 1 to 3 on train and validation rows) | `uv run jupyter nbconvert --to notebook --execute --inplace notebooks/04_model_training.ipynb` |
| `05_model_optimization.ipynb` | Model Optimization | 8 (hyperparameter selection), 9 (conformal calibration, applicability threshold), 10 (H4 threshold), 11 (simulation-based power), 12 (double-dip disclosure); Phase 4 of `docs/STUDY.md` (`data/calibration/phase4-record.json` scores and risk-control margins) | `uv run jupyter nbconvert --to notebook --execute --inplace notebooks/05_model_optimization.ipynb` |
| `06_analysis_and_discussion.ipynb` | Model/Pipeline Analysis and Discussion | 11 and 11.7 (H1-H4 evaluation design, the corrected pass, the current record), 12 (limitations); Phase 5 of `docs/STUDY.md` (December 3 confirmatory results in `../report/tables/confirmatory-results.md`) | `uv run jupyter nbconvert --to notebook --execute --inplace notebooks/06_analysis_and_discussion.ipynb` |

Run all six in order with one command:

```bash
for n in notebooks/0*.ipynb; do
  uv run jupyter nbconvert --to notebook --execute --inplace "$n"
done
```

## PDFs

Each notebook is also rendered to `pdf/<name>.pdf` via XeLaTeX:

```bash
for n in notebooks/0*.ipynb; do
  uv run jupyter nbconvert --to pdf "$n" --output-dir notebooks/pdf
done
```

## What each notebook needs

Every notebook reads its data from `data/course_sample/` (via
`terraroute.course_sample.course_sample_paths`), from
the two checked-in fixture files under `tests/fixtures/` (real container
formats, synthetic values) and from the one real MRMS hour in
`data/walkthrough/` (`01_data_cleaning.ipynb` only). Notebook 02 also reads
the committed dated table and the five estate PNG files under `report/`,
which its last section shows. Notebooks 03 and 04 also build small,
disposable Tier B exports locally (in a temporary directory, torn down at
the end of the process) so the joint-pass and CNN machinery can be
exercised against a real `pairs/*.nc` store, since the course sample's
real MRMS/IMERG directories are labels-only (no `pairs/`, by design, to
keep the sample small; see `data/course_sample/README.md`). Every load
against the sample's `tier_b/{mrms,imerg}/` directories therefore passes
`require_pairs=False` to `SweepExportReader`/`load_tierb_estate`, and
every notebook's first markdown cell says so where relevant.

Notebooks 03 and 04 each end with a section on the redesigned study, which
runs the Phase 3 modules under `terraroute.study`. The loader, the
baseline choice and the rungs run on the same course sample, and the
estimation variance runs on a small grid pair built in notebook 03. Those
sections use train and validation rows only, through `load_ladder_frame`. The course sample is September development data, so
their numbers show the code path, and the results on the redesigned estates
are the dated records in `docs/STUDY.md`. The notebook environment has no
regridding engine, so notebook 03 builds its conservative weights from cell
overlaps, where the study reads them from ESMF. `tests/test_notebooks_phase3.py`
compares the rows per split, notebook 03's estimation variance table and
notebook 04's regret table, as stored, with fresh calls to the modules.

Both notebooks were re-executed on 2026-11-15, which brought notebook 04's
September outputs up to the current code. The conformal radii of rungs 2 and
3 are smaller, and the CNN rung's radius is infinite on its 8 calibration
configs, because the conformal quantile has been the k-th order statistic
since 2026-10-29 and returns infinity when the sample is too small. The Tier
A preview values changed with the model fixes made since the last export.

Notebooks 01 and 02 each end with a section on the redesigned estates, which
runs `terraroute.study.eda` on the course sample's MRMS and IMERG labels
through `eda.load_estate`, so on train and validation rows only. Notebook 01
prints the rows per split, the seven cleaning checks and the range rules.
Notebook 02 prints the geometry mix, RMSE per method, the winners, the strongly
correlated input pairs and the input against RMSE, and draws
`eda_figures.fig_outcomes` and `eda_figures.fig_correlation`. Those numbers are
the course sample's and show the code path. Notebook 02 then shows the estates'
own numbers, which no notebook can compute because the repository carries no
estate. It reads five sections of the committed
`report/tables/data-summary-estates-2026-11-17.md` (rows, geometry, checks,
winners and the Tier A generator settings) and the five committed
`report/figures/fig_ds<n>-estates.png`, by a path relative to the notebook.
These are the only files a notebook reads outside `terraroute/`. The whole
table is too wide for a PDF page, and the winners section is printed as a
frame whose columns wrap for the same reason. The PNG files are written at 120
dots per inch. A log axis cannot show a 0, so `fig_ds1` leaves out the 14,568
IMERG rows and the 847 MRMS rows with RMSE 0, which are the rows of the all-dry
cases, and `fig_ds4` leaves out the 15,254 IMERG rows and the 1,959 MRMS rows
where RMSE or `gradient_p95` is 0. The box medians of `fig_ds1` are therefore
medians of the drawn rows, and they differ from the `outcomes` section of the
dated table, which keeps the zeros. Notebook 02 says so above the figures, and
says what the estate tables show against the course sample. The course sample
has no Tier A export in schema 0.7, so every Tier A number of the redesigned study comes from those dated files.
`tests/test_notebooks_estates.py` compares the stored tables with fresh calls
to `eda.table`, the stored sections with the committed table and the stored
images with the committed PNG files. When `TERRAROUTE_ESTATE_EXPORTS` is set,
`tests/test_study_eda_figures.py` draws the PNG files again from the exports
and compares them with the committed ones byte for byte.

Both notebooks were re-executed on 2026-11-17. Notebook 01 prints the absolute
path of the course sample, so they were executed from a checkout mounted at
`/srv/usd-aa1-capstone`, which keeps a home directory out of the stored output.
Outside the new sections, seven September outputs changed with the code and
the platform. The first code cell of notebook 01 prints the mounted path. Two
figures of notebook 02 carry the unit labels that `data_summary.AXIS_UNITS`
writes. The box plot of the outcomes reads `mm day^-1` on its IMERG axis, where
it read `mm/day`. The plot of the error against the gradient reads `mm cell^-1`
on its MRMS axis and `mm day^-1 cell^-1` on its IMERG axis, where it read
`mm per cell` and `mm/day per cell`. Rows with equal correlation changed places
in three tables of notebook 02, with every value unchanged. The image of the
real MRMS hour in notebook 01 differs slightly in 1.5 percent of its pixels.
The other stored images of the September cells are the same pixel for pixel.
Notebook 02 was executed once more on the same day, after its estates section
changed, and no output outside that section changed in that run.

Notebook 05 ends with a summary of the frozen Phase 4 calibration record (`data/calibration/phase4-record.json`, SHA-256 verified before loading), and Notebook 06 ends with a summary of the December 3, 2026 confirmatory test record read solely from `../report/tables/confirmatory-results.md` (never raw held-out data). All six notebooks carry an explicit `**AI-tool use.**` disclosure in cell 0.

## Observed run times (this build, Apple Silicon CPU)

| Notebook | Wall time (nbconvert --execute) |
|---|---|
| 01_data_cleaning | ~3 s |
| 02_exploratory_data_analysis | ~3 s |
| 03_pipeline_design | ~3 s |
| 04_model_training | ~15 s |
| 05_model_optimization | ~20 s |
| 06_analysis_and_discussion | ~4 s |

On the Linux host of the 2026-11-17 re-execution notebook 01 took 15 s with and
without its new section, and notebook 02 took 20 s, 3 s more than without it.

All six are far inside the five-minute budget.
