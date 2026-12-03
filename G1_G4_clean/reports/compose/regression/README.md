# Fixed-seed G1–G4 regression references

The references are written by `scripts/compose_regression.py --save` and checked by `--compare`, or by `tests/regression/test_g1_g4_regression.py`. The compare requires every array to be bit-identical. The script pins BLAS/OpenMP to one thread, the setting the generation pools use, because a different thread count changes the summation order and gives relative differences of about 1e-15.

## Versions

| Version | Files | Taken | Status |
|---|---|---|---|
| **current** (this directory) | `G1_plain`, `G1_recipe` | 2026-11-29, one BLAS thread (T1.10) | In force. Code state: `reference_manifest_20261129.json`. |
| **current** (this directory) | `G2_legacy`, `G3_tvb`, `G4_jr` | 2026-11-20 | In force. They are unchanged since 11-20 and match at any thread count. |
| `v20261128/` | `G1_plain`, `G1_recipe` | 2026-11-28, default threads (24), G-Compose session at the user's request | Superseded 11-29, for thread dependence only. The new single-thread values differ from these by at most 2.7e-14 relative to each array's maximum; 56 of 65 arrays are identical. Code state: `v20261128/reference_manifest_20261128.json`. |
| `v20261120/` | all five | 2026-11-20 | Superseded for G1 only, by the 11-22 G1 changes. G2–G4 in this directory are the same files. |

## Why each G1 retake was allowed

- **11-20 → 11-28:** the change is the 11-22 G1 work: temporal centering, the active-window tie rule, and the rebuilt recipe cache. `wp1.t110_g1_drift` checked it independently on 11-25, before any reference was replaced. Every changed array equals a gain plus a per-row offset that is constant in time (`reports/wp1/t110_g1_drift.json`). The 11-28 reference shows the same drift against 11-20: all 65 arrays agree with the 11-25 decomposition to within 1e-10.
- **11-28 → 11-29:** the G1 code didn't change between them; only the BLAS thread count did. These are rounding-level differences, quantified above.
- **Checked after the 11-29 retake:**
  - All five generators were compared in fresh processes with the caller's thread count unset, 1, 4 and 24. All are identical.
  - `G1_recipe` was regenerated in the orders 1151, 7, 1, 0 and 7, 7, 1151, 1151, 0, and with single indices, in one process each. All are identical.

## What the superseded versions mean for older reports

Reports are not invalidated wholesale.
- Results produced before 2026-11-22 that contain G1 samples come from the 11-20 G1 code, for example `reports/compose/v20261120/`. They stay valid for that version, and differ from the current G1 by the verified gain and offset.
- Nothing produced after 11-22 depends on the 11-28 → 11-29 change, which only touches rounding.
- G2–G4 results are unaffected.

The archived files are read-only.
