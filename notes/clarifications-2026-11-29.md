# Preregistration clarification, November 29, 2026: one empty held-out export

This note records one fact of data availability. It was written before the confirmatory run and before any held-out, test-split or confirmatory row was read. It does not change the frozen document, its hash, the earlier notes, the models, the tests, the thresholds, the stations or any other export.

| Field | Value |
|---|---|
| Frozen document | `terraroute/data/preregistration/preregistration.json` |
| Frozen document sha256 | `d8d6e088b46587cbe1a4e0c6e71eb9dbbacf6ab6f66467cdb126ac2030b2a6d5` |
| Decided | Marston Ward, November 29, 2026, 5:01 PM CST: "Okay, go with Fable's ruling then" (Owner Desk item `capstone-kbax-decision`, relayed by the orchestrator session). A preference for replacing KBAX with KHYX, stated shortly before 5:01 PM CST, was withdrawn the same evening. |
| Rulings | Fable design rulings of November 29, 2026 on usd-aa1-capstone#177 (option A; option A against option B) |
| Data seen before deciding | Station precipitation reports and wet-hour counts only. No estate row and no outcome. |

## 1. The fact

The held-out station of `lower-michigan-thumb` is KBAX. For 2024-01-01 to 2025-12-31 the Iowa Environmental Mesonet archive returned 17,332 hourly reports for KBAX (response sha256 `2a52e4fe7d2ad76575ef5f90c091813012b9ff4012728a0a24b73b01a7ae69b8`). Every report reads 0.00: no missing value, no trace, and no value at or above 0.01 in. The frozen build found 0 wet hours and wrote no case for that window and span (November 29, 2026, 2:36 PM CST). KBAX was named by hand before the freeze, and the check before the build tested only that each station answered.

## 2. The rule

An export is left out of the confirmatory run only when the frozen build procedure yields no case for it. Every export the procedure yields is kept.

Unavailable export: `mrms/2024-01-01_2025-12-31/lower-michigan-thumb`

The confirmatory run expects the other 45 exports of the frozen draw (180 sums). This export is not expected, so it is not a missing export under section 1 of the November 23 note. The 45 and 180 replace the 46 and 184 of the November 25 engineering note.

## 3. What does not change

The window stays in the test through its IMERG export and its 2026 MRMS export, which KBAX selected with 44 wet hours (176 cases), the fewest of the 24 stations; the report states this. The station only selects the hours to fetch. The fields of every case come from MRMS, so a faulty gauge thins the sample and cannot alter a case.

No station, window, span, threshold, test or other export changes. Replacing KBAX with another station inside the window (KHYX, 934 and 249 wet hours; KCFS, 146 and 213) was considered and declined, because that choice would be made after the freeze.

This was decided from station precipitation reports and wet-hour counts at KBAX and nearby stations, and a later audit of all 24 study stations and their nearest neighbours, before any held-out estate row or outcome was read.

## Status

Binding on the confirmatory run. Any further empty export is stopped and decided in a dated note like this one, before the held-out rows are read.
