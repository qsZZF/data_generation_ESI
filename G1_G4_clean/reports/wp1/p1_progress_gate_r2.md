# P1 progress gate, second evaluation after T1.08 round 2 (2026-11-25)

**Superseded by `p1_progress_gate_r3.md` (validation look 3, after the montage-agnostic noise rule and the v2 heterogeneity amendment). Kept as the record of look 2.**

**Verdict: the gate still fails, now on one statistic only: corr 0–40 mm.**
- Exponent, alpha peak and λ2–5 share pass rule 2.
- Rule 1 fails once: EEGMMIDB corr 0–40 mm.

Rules come from `acceptance-v2.json` (still proposed; `gates.progress`). The run is unchanged from evaluation 1 except for the round-2 config: 8,000 ongoing samples (1,000 per family) against the validation subjects (GigaDB 11, LEMON 40, EEGMMIDB 18).

**Number of gate evaluations on validation so far: 2.** No setting was changed between seeing this result and writing this report.

**Commands:**
- `python -m wp1.calibrate_round2 --n 120` (scan)
- `python -m wp1.calibrate_round2 --confirm --n 60` → `reports/wp1/t108_round2.json`
- `python -m wp1.ongoing_sims --n 1000 --out p1_ongoing_gate_r2`
- `python -m wp1.p1_gate --run p1_ongoing_gate_r2 --out reports/wp1/p1_gate_r2.json`

## Round 2 (calibration subjects only)

Fit data: GigaDB and LEMON calibration subjects, as in the sheet's T1.08 input. EEGMMIDB and the validation subjects were not read. The selection rules were written into `t108_round2.json` (`declared_rules`, `declared_utc`) before the first run.

**Method:**
- Each of the 4 alpha options got one run of 120 per family, with the noise level drawn uniformly over −26 … +12 dB.
- Every 2 dB-grid sub-range at least 10 dB wide was scored on the samples whose level fell inside it. That subset is an exact uniform draw on the sub-range.
- Score = Σ over the core statistics of position + width penalty + coverage shortfall.

| Alpha option | Total | GigaDB best range (score) | LEMON best range (score) |
|---|---|---|---|
| p 0.7, 0–10 dB (round 1) | 1.844 | −8 … 4 (0.637) | −26 … 0 (1.207) |
| **p 0.7, 0–16 dB (chosen)** | **1.501** | −8 … 4 (0.643) | −22 … −2 (0.859) |
| p 0.8, 0–20 dB | 1.657 | −8 … 4 (1.067) | −22 … −2 (0.590) |
| p 0.9, 0–24 dB | 2.094 | −8 … 4 (1.483) | −26 … 0 (0.611) |

**Written to config:**

| File | Setting | Round 1 | Round 2 |
|---|---|---|---|
| `Simulation_Common/background_field.yaml` | `background.alpha_peak` | p 0.7, height 0–10 dB | **p 0.7, height 0–16 dB** |
| `Simulation_Common/tasks.yaml` | `ongoing.instrument_noise_rel_db` | −12 … −2 dB for all montages | **per montage:** GigaDB −8 … +4, LEMON −22 … −2, `default` −22 … +4 |

- `default` (used for EEGMMIDB and any other montage) is the hull of the fitted ranges, a rule declared before the fit.
- The noise spectrum (f⁻²) and everything else are unchanged.
- `tasks.ongoing` records which profile was used (`instrument_noise_profile`).
- New unit test: `test_ongoing_per_montage_noise`.

**Confirmation run** (per-montage config path, 60 per family): 0 errors, and every level fell inside its montage's range. The GigaDB exponent position came out at 0.66 here, against 0.40 in the scan subset, so its margin was known to be thin before the gate.

## Gate result (production mix)

| Dataset | Exponent pos / width | Alpha pos / width | λ2–5 pos / width | corr 0–40 mm pos / width | C2ST AUC (report only) |
|---|---|---|---|---|---|
| GigaDB | **pass** 0.32 / 1.46 | **pass** 0.07 / 0.90 | fail: position 0.52 | **pass** 0.17 / 1.58 | 0.924 (eval 1: 0.945) |
| LEMON | **pass** 0.47 / 1.57 | **pass** 0.25 / 0.94 | **pass** 0.15 / 1.43 | fail: width 0.70 [0.67, 0.72] | 0.969 (0.981) |
| EEGMMIDB | **pass** 0.02 / 1.56 | **pass** 0.10 / 0.93 | **pass** 0.12 / 1.26 | fail: position 0.86 | 0.953 (0.969) |

Coverage now passes everywhere: 11/11, 40/40, 17–18/18.

**Rule 2 (each target passes in ≥ 2 of 3 datasets):**

| Statistic | Datasets passing |
|---|---|
| Exponent | 3 of 3 |
| Alpha peak | 3 of 3 (was 0) |
| λ2–5 share | 2 of 3 |
| corr 0–40 mm | 1 of 3: **fails** |

**Rule 1 (no position worsens by more than 0.1 S vs P0):** fails only for EEGMMIDB corr 0–40 mm, 0.34 → 0.86. All other positions are at or better than P0 (corr: GigaDB 0.18 → 0.17, LEMON 1.47 → 0.01).

## Reading

- **Per-montage noise works where it was fitted.** The corr 0–40 mm median is 0.595 vs real 0.569 in GigaDB, and 0.807 vs real 0.809 in LEMON.
  - LEMON now fails only on spread: its real subjects vary more in corr than one noise range of 20 dB produces.
- **The hull default does not fit EEGMMIDB.**
  - The hull −22 … +4 dB puts the median at 0.77 against real 0.64.
  - The real EEGMMIDB value lies between GigaDB and LEMON, but nearer GigaDB.
  - Fixing this needs either an EEGMMIDB fit, which the sheet's T1.08 input excludes, or a different rule for unfitted montages.
  - Any such change now would be chosen after seeing validation results.
- **Alpha:** widening the height range to 0–16 dB closed the alpha spread gap in all three datasets.

## G1 replay

0 of 8,000 samples failed this time, including all G1 second draws. Evaluation 1 had 10 G1 failures, all second draws.

The order-dependent defect did not recur, and its cause is still unknown. G1's stratum stays report-only, with 823 parents.

## Not done in P1

Unchanged: T1.02, T1.05, T1.06, T1.07, T1.09 and T1.10 have not started.
