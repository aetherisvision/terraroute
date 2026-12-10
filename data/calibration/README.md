# Phase 4 calibration record

`phase4-record.json` is the one Phase 4 calibration record of the redesigned study. It holds, for
each estate (`imerg`, `mrms`, `tier-a`), the calibrated values per coverage level (the
corrections for each score) and the margins per tolerance level, with the model and file hashes
the run used. Its `schema_version` is `terraroute-phase4-record/1`, its `stamp` is
`calibration rows`, and its `preregistration_sha256` is
`d8d6e088b46587cbe1a4e0c6e71eb9dbbacf6ab6f66467cdb126ac2030b2a6d5`, the hash of the frozen
preregistration.

## Source

- The ledger object `gs://av-terraroute-capstone-data/runs/calibration/phase4-record.json`,
  created by the one real calibration run (capstone #147, a Vertex job on commit `52caf93b`,
  finished Nov 24, 2026; see `calibration/run.py`, `LEDGER`).
- The coordinator copied the object and checked the copy against the object's stored metadata:
  size 16930 bytes, MD5 (base64) `tZ3J6dsSd3TCTZZFlY1Clg==`, object CRC32C (base64) `JkND1w==`.
  The lane then decoded the bytes into this folder and verified the sha256, the size and the MD5
  below.
- Copied into the repository on Nov 26, 2026 (issue #156).
- `phase4-attempts.jsonl` is not part of this record and is not copied here.

## Hash and how to verify

- sha256: `a9c0cf30d363b1f54728eed90eeace8fa92bad6f0f21d6260fbe7930f7d164af`
- Size: 16930 bytes

From this folder:

```bash
sha256sum -c phase4-record.json.sha256
```

It prints `phase4-record.json: OK`.

## Use

The confirmatory run pins this record: it reads the frozen preregistration and this file, and
the hash in `phase4-record.json.sha256` is the one it pins.

## Never change it

Never edit, re-run or replace this record. A calibration run is refused when the record sits
beside the frozen preregistration's folder. Any change to a byte breaks the pinned hash.
