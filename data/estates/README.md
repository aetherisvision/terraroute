# Estates built from the frozen chain (redesigned study, Phase 2)

This directory is the record of the training estates `terraroute-estates`
built on 2026-11-13 and 2026-11-14 from the frozen held-out chain in `data/holdout/`. The
exports themselves are not committed; they live in the project's data bucket
with their download caches, and each export's `manifest.json` is copied here
so the record can be reviewed and checked without the bucket:

- `manifests/<export>.manifest.json`: the writer's manifest of each export
  (sweep id, engine versions, schema 0.7, provenance, counts);
- `SHA256SUMS`: the SHA-256 of each copied manifest, checked with
  `sha256sum -c SHA256SUMS` from this directory.

## What was built

| Estate | Range | Cases | Label rows | Where |
|---|---|---|---|---|
| Tier A, spectral generator, seed 0 | 20,000 events, every draw inside the frozen Tier A ranges | 20,000 | 60,000 | `estates/tier-a` |
| MRMS, 16 training windows | 2024-01-01 to 2025-12-31, every wet hour at the window's ASOS station (0.01 in), four geometries | 53,800 | 161,400 | `estates/mrms/<window>` |
| IMERG Final Run through Harmony, 16 training windows | 2024-01-01 to 2025-09-30, every day, three geometries | 30,672 | 92,016 | `estates/imerg/<window>` |

Paths are under `gs://av-terraroute-capstone-data/`. The MRMS cache (one
CONUS hourly file per wet hour, 8,782 files) is under `cache/mrms/` and the
IMERG cache (one Harmony subset per window-day) under `cache/imerg/`; both are
keyed by the hash of the request, so a rebuild from the cache needs no network.

The IMERG range ends on 2025-09-30 because the Final Run daily collection
(`GPM_3IMERGDF.07`, `C2723754864-GES_DISC`) ended there in CMR on 2026-11-13.
The builder fails closed on the first missing day and publishes nothing, so
the shorter range is stated here rather than silently produced. When the
Final Run extends, the windows are rebuilt from the cache with the later end
date, and the record gains a second table.

The held-out windows, the year 2026 and the held-out Tier A ranges were never
requested; the guard refuses them regardless, and the station check of
`verify-stations` ran against the frozen chain first.

## How it was built

From `terraroute/`, with the Pixi environment and the chain in `data/holdout`:

```bash
pixi run terraroute-estates --holdout-dir data/holdout tier-a \
  --out <data>/exports/tier-a --events 20000 --seed 0
pixi run terraroute-estates --holdout-dir data/holdout mrms \
  --out <data>/exports/mrms/<window> --cache <data>/cache/mrms \
  --windows <window> --start 2024-01-01 --end 2025-12-31
pixi run terraroute-estates --holdout-dir data/holdout imerg \
  --out <data>/exports/imerg/<window> --cache <data>/cache/imerg \
  --windows <window> --start 2024-01-01 --end 2025-09-30
```

The MRMS and IMERG commands ran once per window. The IMERG command reads the
NASA Earthdata token from `OG_SOURCE_NASA_EARTHDATA_TOKEN` in its own
environment; the token is never printed, logged or committed, and a cached
subset needs neither the token nor the network.

## Exports

Sizes are bytes on disk divided by 1e6. Eleven IMERG windows were built on
2026-11-13; the five 10 by 10 windows (northern-california, great-basin,
dakotas, ohio-valley, mid-atlantic) on 2026-11-14 from the same cache, once
the square-subset decoder (#51) was on master.

| Export | Configs | Label rows | Size | manifest.json sha256 (first 16) | Bucket path |
|---|---|---|---|---|---|
| `tier-a` | 20000 | 60000 | 2,287 MB | `32393f07b5402b9e` | `gs://av-terraroute-capstone-data/estates/tier-a` |
| `mrms/appalachia` | 5708 | 17124 | 1,996 MB | `7b3ff23d82e35e6f` | `gs://av-terraroute-capstone-data/estates/mrms/appalachia` |
| `mrms/arkansas` | 3600 | 10800 | 1,259 MB | `8c0c0d8acefb3b8a` | `gs://av-terraroute-capstone-data/estates/mrms/arkansas` |
| `mrms/carolina-coast` | 4036 | 12108 | 1,412 MB | `8b8be0f3c93eacb1` | `gs://av-terraroute-capstone-data/estates/mrms/carolina-coast` |
| `mrms/central-florida` | 2388 | 7164 | 835 MB | `6238892ee1db6b19` | `gs://av-terraroute-capstone-data/estates/mrms/central-florida` |
| `mrms/dakotas` | 3144 | 9432 | 1,099 MB | `0e30dd88f0cb4da0` | `gs://av-terraroute-capstone-data/estates/mrms/dakotas` |
| `mrms/great-basin` | 2440 | 7320 | 853 MB | `b71f396265eaf90f` | `gs://av-terraroute-capstone-data/estates/mrms/great-basin` |
| `mrms/kansas` | 2744 | 8232 | 959 MB | `c0c2c1d2fd07d2f4` | `gs://av-terraroute-capstone-data/estates/mrms/kansas` |
| `mrms/michigan` | 5364 | 16092 | 1,876 MB | `aba840f3d334540c` | `gs://av-terraroute-capstone-data/estates/mrms/michigan` |
| `mrms/mid-atlantic` | 4072 | 12216 | 1,424 MB | `5c6bb99156a57d01` | `gs://av-terraroute-capstone-data/estates/mrms/mid-atlantic` |
| `mrms/missouri` | 3592 | 10776 | 1,256 MB | `e27e424b9ea5dd71` | `gs://av-terraroute-capstone-data/estates/mrms/missouri` |
| `mrms/montana-plains` | 3248 | 9744 | 1,136 MB | `1da33cd899f0fe08` | `gs://av-terraroute-capstone-data/estates/mrms/montana-plains` |
| `mrms/nebraska` | 2776 | 8328 | 971 MB | `ce77648f20dbf039` | `gs://av-terraroute-capstone-data/estates/mrms/nebraska` |
| `mrms/northern-california` | 2500 | 7500 | 874 MB | `64e56a6ff7e2b975` | `gs://av-terraroute-capstone-data/estates/mrms/northern-california` |
| `mrms/ohio-valley` | 5128 | 15384 | 1,793 MB | `d16ca15e11d21120` | `gs://av-terraroute-capstone-data/estates/mrms/ohio-valley` |
| `mrms/southern-california` | 1620 | 4860 | 567 MB | `31e5415ad00ae4ec` | `gs://av-terraroute-capstone-data/estates/mrms/southern-california` |
| `mrms/west-texas` | 1440 | 4320 | 504 MB | `54c43fb80d908724` | `gs://av-terraroute-capstone-data/estates/mrms/west-texas` |
| `imerg/appalachia` | 1917 | 5751 | 62 MB | `5efe940cc00c2eed` | `gs://av-terraroute-capstone-data/estates/imerg/appalachia` |
| `imerg/arkansas` | 1917 | 5751 | 62 MB | `21e343723392e85d` | `gs://av-terraroute-capstone-data/estates/imerg/arkansas` |
| `imerg/carolina-coast` | 1917 | 5751 | 62 MB | `f24df7d942c047cc` | `gs://av-terraroute-capstone-data/estates/imerg/carolina-coast` |
| `imerg/central-florida` | 1917 | 5751 | 62 MB | `e84dee65cccdf9bf` | `gs://av-terraroute-capstone-data/estates/imerg/central-florida` |
| `imerg/dakotas` | 1917 | 5751 | 62 MB | `0558cb9cd0b40457` | `gs://av-terraroute-capstone-data/estates/imerg/dakotas` |
| `imerg/great-basin` | 1917 | 5751 | 62 MB | `904db1a044a9479f` | `gs://av-terraroute-capstone-data/estates/imerg/great-basin` |
| `imerg/kansas` | 1917 | 5751 | 62 MB | `b90bd3bb6b4f52b4` | `gs://av-terraroute-capstone-data/estates/imerg/kansas` |
| `imerg/michigan` | 1917 | 5751 | 62 MB | `edaaa66d7ab47c55` | `gs://av-terraroute-capstone-data/estates/imerg/michigan` |
| `imerg/mid-atlantic` | 1917 | 5751 | 62 MB | `e05e2f33ae247d0c` | `gs://av-terraroute-capstone-data/estates/imerg/mid-atlantic` |
| `imerg/missouri` | 1917 | 5751 | 62 MB | `62ab0b8e23a38d7e` | `gs://av-terraroute-capstone-data/estates/imerg/missouri` |
| `imerg/montana-plains` | 1917 | 5751 | 62 MB | `c4d0155be6ba1ca9` | `gs://av-terraroute-capstone-data/estates/imerg/montana-plains` |
| `imerg/nebraska` | 1917 | 5751 | 62 MB | `e1c3c351e1fdb2bc` | `gs://av-terraroute-capstone-data/estates/imerg/nebraska` |
| `imerg/northern-california` | 1917 | 5751 | 62 MB | `34dd8f8a8d235207` | `gs://av-terraroute-capstone-data/estates/imerg/northern-california` |
| `imerg/ohio-valley` | 1917 | 5751 | 62 MB | `c8036e34718fe370` | `gs://av-terraroute-capstone-data/estates/imerg/ohio-valley` |
| `imerg/southern-california` | 1917 | 5751 | 62 MB | `f3ba831a68a0b828` | `gs://av-terraroute-capstone-data/estates/imerg/southern-california` |
| `imerg/west-texas` | 1917 | 5751 | 62 MB | `f20308f64ad33f5c` | `gs://av-terraroute-capstone-data/estates/imerg/west-texas` |

## Object inventory

`inventory.sh` lists the objects of the 33 exports that `SHA256SUMS` records and
writes one line per object: its name inside the export, size, GCS generation,
CRC32C and MD5 (`objects/<export>.tsv`), plus one line per export with its object
count, bytes and the SHA-256 of that listing (`OBJECTS.tsv`). It lists metadata
only, in the data bucket only (the bucket is a constant in the script), and
downloads nothing. Each listing must hold exactly one `manifest.json`, at the top
of the export, whose MD5 equals that of the committed manifest; that tie links the
inventory to the build.

```bash
bash data/estates/inventory.sh write  data/estates/inventory   # done once, Nov 22, 2026
bash data/estates/inventory.sh verify data/estates/inventory
```

`write` ran once, on Nov 22, 2026 at 1:05 PM Central, in Cloud Shell from commit
`09eb619`. Its `OBJECTS.tsv` is committed as `inventory/OBJECTS.tsv` (SHA-256
`02f059ee4353343a152291345c9e8ccf4851d9c23fa16fd2374afdc96e81dd49`, 104,571 objects
in 33 exports). The 33 per-object listings are not committed (about 12 MB); a copy
of the whole output is at `gs://av-terraroute-capstone-data/runs/inventory-2026-11-22/`.
That copy is a convenience and not the record: accounts with write access to the
bucket can replace or delete it. The fourth column of `OBJECTS.tsv` is the SHA-256
of each `objects/<export>.tsv`, so the committed file binds every object line, and a
listing taken from the bucket is checked against that column before it is used.

`verify` lists again and exits 1 on any difference, and 2 if the directory holds no
inventory. A passing `verify` means no object of the 33 recorded exports was added,
removed or rewritten since the inventory was written (not since the build; the
manifest MD5 tie is the link to the build). The inventory detects a change; it does
not prevent one. Until `verify` accepts a directory without `objects/`, run it one
of two ways from `terraroute/`: copy `inventory/OBJECTS.tsv` and the bucket's
`objects/` into a scratch directory, check the listings against the fourth column,
and run `verify` on that directory; or run `write` into a new scratch directory and
`diff` its `OBJECTS.tsv` with the committed one.

The script and the inventory are not in the runner image (`.dockerignore` and
`vertex/.gcloudignore` keep only `manifests`, `SHA256SUMS` and this file), so the
job cannot run `verify`. It is run by hand from a checkout before the fit job and
before the confirmatory run, and its output line goes in the run notes.

