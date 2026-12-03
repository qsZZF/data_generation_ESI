# G-Compose P1 pin (2026-11-28)

**Decision (owner, 2026-11-28):** the whole P1 gate uses the G-Compose version from the P1 progress gate (look 3). The multiscale retarget of 11-27 is held back and enters at the start of P2 (T2.04/T2.05). There its effect is measured on calibration subjects and gated at P2.

## What the retarget changed

From the G-Compose session's note `gcompose_changes_since_20261125.md`, written 11-28:

- **11-27:**
  - `compose.default.yaml`: a new `timecourse_library` block and `slots.library_frequency_balancing`.
  - `timecourses.py`, one call site in `compose.py`, `prepare_compose_timecourses.py`, `run_compose_checks.py` and `figures.py`.
  - The libraries in `compose_cache/timecourses/` were rebuilt, after a copy was saved to `compose_cache/timecourses_v20261120/`.
- **11-28:** the G1 regression references were retaken with the user's go-ahead in that session. The 11-20 references are kept in `reports/compose/regression/v20261120/`.
- **11-29 (T1.10):** the G1 references were retaken again, with BLAS pinned to one thread. The G1 code is unchanged, and the 11-28 files are in `v20261128/`. See `reports/compose/regression/README.md`.

## The pin

- **Config:** `compose.default.yaml` sets `assets.timecourse_cache_dir: …/timecourses_v20261120` and `slots.library_frequency_balancing.enabled: false`. Both lines carry a "P1 pin" comment and are restored at P2.
- **These are the look-3 libraries:**
  - The sha256 of the three archived libraries equals the 2026-11-24 `version_manifest.json`, which was written before look 3 (11-25).
  - G2 6ad5e690…, G3 1b38aa4e…, G4 56b4bdd8…
  - The files are now read-only.
- **The retarget's code stays inert under the pin.**
  - The G-Compose session regenerated the 11-20 dense-validation set with this setting: the 172 composed samples are bit-identical.
  - Independent check, simulated data only (no real data read): 48 look-3 ongoing rows, two parents from each of the 8 families on all three views, regenerated against `stats_cache/p1_ongoing_gate_r3`. Same views; the largest relative difference in any statistic is 7e-14, from thread-order rounding.
- **The evoked path is unaffected either way.** It uses the G-Compose geometry, strata and background process, not the slot libraries.

## Provenance and enforcement

- **Recorded per run:** `wp0.version_manifest.gcompose_provenance()` records the library directory and hashes, the balancing flag, a sha256 digest of the G-Compose code and config, the git HEAD of `data_generation_ESI`, and `p1_pinned`.
  - The G-Compose and WP0/WP1 code are uncommitted, so the digest identifies the version.
- **Where:** `wp1.ongoing_sims.run` and the `wp1.evoked_gate` pools store it. Each refuses to finish if it changed during the run.
- **Gates:** `wp1.p1_gate` refuses a run whose provenance isn't pinned and copies it into the gate report. The evoked look refuses unpinned pools.

## At the start of P2

1. Restore the two config lines.
2. Re-measure the four ongoing core statistics on calibration subjects with the retargeted libraries.
3. Gate them at P2.

The retargeted libraries are in `compose_cache/timecourses/`.

## Ended 2026-11-30 (P2 merge)

The pin ended at next-step 11. The retarget is merged after a calibration check, with the background exponent refit to [0.35, 1.65]. See [p2_gcompose_merge.md](p2_gcompose_merge.md). The look-3 libraries stay archived and read-only in `compose_cache/timecourses_v20261120`.
