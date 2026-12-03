# P2 next-step 11: G-Compose multiscale merge — MERGED after a background refit (2026-11-30)

**Result:**
- The 11-27 retarget is merged: libraries in `compose_cache/timecourses`, library frequency balancing on.
- The ongoing background's exponent range is refit to `temporal_alpha` [0.35, 1.65] (was [0.3, 1.6]).
- The merge passes acceptance-v5 `gates.progress.gcompose_merge` on calibration subjects.
- It took three attempts; all three are reported below.
- Calibration only: no validation look was used.

## Attempt 1: retarget alone — FAILED

`p2_gcompose_merge.json`; candidate run `p2_gcompose_merge_candidate`.
- The setup: same seed, parents and calibration views as the pinned look-4 run; 7 compose families × 1,000; G1 excluded; S from frozen v5.
- The retarget lowers the simulated aperiodic exponent by about 0.07 in every view (1.16 → 1.09). The T1.08 background was fitted against the old libraries.
- Changes in the exponent position: LEMON 0.48 → 0.66 (+0.19) and EEGMMIDB 0.18 → 0.36 (+0.18) both fail; GigaDB 0.13 → 0.06.
- Everything else is within tolerance.

## Attempt 2: refit by the T1.08 objective — FAILED

`p2_background_refit.json`, then `p2_gcompose_merge_refit.json`.
- **Fit:** six `temporal_alpha` ranges on GigaDB + LEMON calibration subjects, by the T1.08 objective. The winner was [0.6, 1.9].
- **Merge check:** GigaDB's exponent position went 0.13 → 0.53 (+0.41, fail), while LEMON's went 0.48 → 0.09.
- **Why it failed:**
  - A uniform shift cannot serve both datasets: their real exponents are 1.11 (GigaDB) and 1.35 (LEMON).
  - The objective summed both datasets, so it was free to favour LEMON.

## Attempt 3: refit with the merge rule in the selection — PASSED

`p2_background_refit2.json`, then `p2_gcompose_merge_refit2.json`. The rules were declared in the script before the runs.
- **Candidates:** [0.35, 1.65], [0.4, 1.7] and [0.45, 1.75]. This is a finer grid around the uniform shift the merge rule allows: +0.03 to +0.11 in exponent.
- **Screen:** 300 per family on all three calibration datasets. A candidate is feasible if every check worsens by at most 0.07 S (0.1 minus a 0.03 margin).

  | Candidate | Feasible | Objective |
  |---|---|---|
  | [0.35, 1.65] | yes | 3.380 |
  | [0.4, 1.7] | yes | 3.370 |
  | [0.45, 1.75] | no (GigaDB +0.16) | — |

- **Pick:** the two feasible candidates tie within 0.02, so the smaller shift wins: **[0.35, 1.65]**.
- **Confirmation:** 1,000 per family, 0 errors:

| Position (calibration) | Pinned | Merged + refit | Change |
|---|---|---|---|
| GigaDB aperiodic exponent | 0.13 | 0.05 | −0.08 |
| LEMON aperiodic exponent | 0.48 | 0.57 | +0.09 |
| EEGMMIDB aperiodic exponent | 0.18 | 0.25 | +0.08 |
| alpha peak (G / L / E) | 0.18 / 0.23 / 0.09 | 0.15 / 0.27 / 0.12 | ≤ +0.04 |
| λ2–5 (G / L / E) | 0.45 / 0.17 / 0.33 | 0.46 / 0.17 / 0.33 | ≤ +0.01 |
| corr 0–40 mm (pooled) | 0.54 | 0.53 | −0.01 |

- Widths and coverage stay in range.
- The per-dataset spatial diagnostics show no opposing moves.

## What to watch

- **The margins are thin:** LEMON +0.09 and EEGMMIDB +0.08 on the exponent.
- **LEMON's position (0.57) is now above the 0.5 tolerance on calibration**; pinned was just under, at 0.48. What the retarget adds is real 10–20 Hz content. The cost is a slightly flatter LEMON spectrum, which the uniform background exponent cannot restore without overshooting GigaDB.
- **A per-montage exponent is not allowed** under the current design rule (`tasks.ongoing` rejects per-montage ranges). Real exponents differ by dataset (1.11 / 1.23 / 1.35), and a single generator cannot match all three exactly.
- **The P2 look will judge it on validation.**

## What changed

- `Simulation_Compose/compose.default.yaml`: `timecourse_cache_dir` → `compose_cache/timecourses`, and `library_frequency_balancing.enabled` → true. These are the two P1-pin lines, restored with a merge comment.
- `Simulation_Common/background_field.yaml`: `temporal_alpha` [0.3, 1.6] → [0.35, 1.65].
- `wp0/version_manifest.py`: `P2_MERGED_LIBRARIES` and `gcompose_provenance()['p2_merged']`.
  - The merged version is recorded in `p2_gcompose_merge_provenance.json`: library hashes, balancing, code and config digest `8925efac…`, git HEAD b44fbb2.
  - **The G-Compose code is uncommitted,** so there is no G-Compose commit to record yet; the digest identifies the version. Committing it would give the manifest a commit hash.
- `tests/test_wp1_evoked_gate.py`: the pin test now checks the merged state.
- The P1 gate tools (`wp1.p1_gate`, the evoked look) still refuse unpinned runs; they belong to P1.
- **New:** `wp1/p2_gcompose_merge.py`, `wp1/p2_background_refit.py`, `wp1/p2_background_refit2.py`.

## Errors

- The first attempt-1 run was killed by a session end at 6,800 of 7,000. It had logged 2 failed samples, whose messages were lost.
- **Corrected 2026-12-01:** this section first said every later run had 0 errors. That was wrong. The attempt-2 confirmation run (`p2_gcompose_merge_candidate_refit`) had 3 failed samples; its log shows overflow in `contract.power`, then NaN.
  - The attempt-1 rerun and the attempt-3 confirmation had 0. Every failure was recorded and left out of scoring, so no position above is affected.
- The same failure recurred in the T2.06 check (5 of 7,000) and did not reproduce with the same seeds. It is pre-existing, intermittent and not explained; see `reports/wp2/t206_sampling.md`.
- All later runs ran as detached processes.
