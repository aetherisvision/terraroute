# Preregistration (redesigned study, Phase 4)

This directory receives the frozen preregistration and its hash:

- `preregistration.json`: the hypotheses, alpha, the tolerance grid, the
  metrics, the scores, the decision rule, the ladder, the split rule, the
  held-out draw and the analysis order, the confirmatory tests (the familywise
  level, the Holm family, the coverage and risk margins, `K_min`, `E_min`, the
  H1 minimum effect, the H3 level rule, the H2 unit and the primary H1 rung per
  estate) and the pins of the saved models (file and validation-prediction
  hashes), as canonical JSON;
- `preregistration.json.sha256`: the SHA-256 of that file, in the format
  `sha256sum -c` reads.

The document and the file have one hash. It is the number the confirmatory
flag of `terraroute-estates` takes and the calibration run records.

Neither file exists until the owner signs off on the hash of a proposal. The
values come from a JSON file with the document's fields. To review, then
freeze, then verify, from `terraroute/`:

```bash
uv run terraroute-preregistration --propose values.json                      # print the document and hash
uv run terraroute-preregistration --freeze values.json data/preregistration  # write both files once
uv run terraroute-preregistration --verify data/preregistration              # re-check the hash at any time
(cd data/preregistration && sha256sum -c preregistration.json.sha256)        # the same check with coreutils
```

Proposing and freezing refuse a document that disagrees with the repository.
The hash of `data/estates/SHA256SUMS` and the hashes of the held-out chain must
equal the files on disk, the split rule must equal the loader's, every Tier A
held-out parameter must be a range of the chain, every model's module must be
importable, every score must be one the validation comparison knows, and every
epsilon must be the quantile model's.

The preregistration is frozen once and before the calibration run (standing
rule 4). A second freeze is refused, and a change after the freeze is a new,
disclosed record and never an edit of this one.

The directory also holds the dated clarification note of Nov 23, 2026 (a copy of
`notes/clarifications-2026-11-23.md`) and its `.sha256`. They do not change the
frozen document or its hash. The confirmatory run refuses without them.
