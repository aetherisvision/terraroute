# data/confirmatory

This folder holds only what the confirmatory run reads before it starts:

- `SHA256SUMS`, the sums of the confirmatory exports (180 lines, four per export over the 45 available exports (the Nov 29 note leaves one out), four per export, sorted bytewise;
  made by `python -m terraroute.study.confirmatory PREREGISTRATION --print-sums --rows ROOT`).
  Marston made it after the estate build. A lane committed his bytes under usd-aa1-capstone#183, and he signed them by confirming the file's sha256 b61cf0fb9ac6bec84b8e26de0189db181c66cd983b3b27fa0ab757342b10a98c before the merge.
- `manifests/`, the copies of the exports' manifests committed with the sums the same way.
- this `README.md`.

The run refuses to start if anything else is in this folder. It writes its marker and its record
elsewhere: to `$OUT_DIR/confirmatory` in the job; only when `OUT_DIR` is unset, into this folder. The held-out rows are
not kept in the repository; the job copies them from the confirmatory bucket into scratch space.
