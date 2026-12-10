# Saved H1 models

This directory holds the saved H1 rungs of the preregistration (J9 (c)) and `pins.json`:

- one file per (estate, seed) of a rung, written by
  `python -m terraroute.study.baselines.saved fit`;
- `pins.json`, which lists for each file its estate, seed, file name, sha256 and the sha256 of its
  predictions on the validation rows, and the commit the job ran from when `GIT_COMMIT` was set.

Every model here was fitted on train rows only, before the preregistration was frozen. No
calibration, test or held-out row was read to make a file or a pin.

The files arrive by a byte copy of the output of the `h1-models` fit job
(`gs://<runs bucket>/runs/h1-models/<git sha>/<job id>/out/models/`); they are not rebuilt or
re-saved here. A model is loaded only after its file hashes to the pin in the frozen
preregistration (`terraroute-preregistration --models`, `cross_check(models_dir=...)`), and the
confirmatory job runs `--preflight` before it writes its marker. The prediction hash is computed
with the job's image on n2-standard-16, as the draft's J9 row requires.

Each fit job writes its own `pins.json`, so keep each job's output in a folder of its own and name
the files in the preregistration relative to the folder `--models` points at.
