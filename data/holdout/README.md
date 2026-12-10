# Held-out set (redesigned study, Phase 0)

This directory receives the frozen held-out manifest and its hash:

- `holdout-manifest.json`: the regions, year, Tier A parameter ranges and
  external tests the redesigned study holds out;
- `holdout-manifest.json.sha256`: the SHA-256 of the manifest's canonical
  JSON.

Later amendments add to the record without changing it: Phase 2 adds the
Tier A parameter ranges as `holdout-manifest.2.json` (with its own
`.sha256`), carrying the hash of the first manifest; each amendment may only
add, and loading verifies every hash and link.

Neither file exists until the owner signs off. To review, then freeze:

```bash
uv run terraroute-holdout                         # print the proposed manifest and hash
uv run terraroute-holdout --freeze data/holdout   # write both files once
uv run terraroute-holdout --verify data/holdout   # re-check the hash at any time
```

The Phase 2 amendment adds the Tier A ranges of the spectral generator, five
ranges that each start where the development range ends (`spectral_slope_beta`
above 5, `anisotropy` above 2, `wet_fraction` below 0.3, `latitude_center_deg`
above 50, `source_cell_deg` above 0.25), and the disclosures of the Phase 0
review. It links to the frozen first manifest by hash, so it can only be
frozen after the first:

```bash
uv run terraroute-holdout --propose-amendment data/holdout   # print it, linked to the frozen first
uv run terraroute-holdout --freeze-amendment data/holdout    # write holdout-manifest.2.json and its hash once
```

The held-out estates are built once, after the preregistration is frozen,
with the confirmatory flag of `terraroute-estates`. The flag takes the
SHA-256 of the frozen preregistration as 64 lowercase hexadecimal characters.
The guard then admits only held-out windows, the held-out year and Tier A
draws in a held-out range. The export's manifest carries the hash. `--out`
is refused when a directory above it has a development export as an immediate
subdirectory. `tier-a` also needs `--held-out-parameters`, the parameters it
draws from their held-out ranges, and a `--seed` other than the development
estate's 0.

```bash
pixi run terraroute-estates --confirmatory <sha256> verify-stations
pixi run terraroute-estates --confirmatory <sha256> mrms --out <dir> --cache <dir> \
    --windows tennessee --start 2024-01-01 --end 2025-12-31
```

`load_ladder_frame` reads such an export only when `splits` names `test`.

Freezing never overwrites. Sign-off is the commit of both files: the files
could be deleted and rewritten on disk, so git history is the real record.
The hash is of the manifest's canonical JSON, not of the file's bytes, so
check it with `terraroute-holdout --verify`, not `shasum`. See
`docs/STUDY.md` and `src/terraroute/study/holdout.py`.
