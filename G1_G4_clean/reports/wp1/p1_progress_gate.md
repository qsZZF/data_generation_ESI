# P1 progress gate after T1.01, T1.03, T1.04, T1.08 (2026-11-25)

**Superseded by `p1_progress_gate_r2.md` (second evaluation, after T1.08 round 2). This file is kept as the record of evaluation 1.**

**Verdict: the gate fails.** Rules come from `acceptance-v2.json` (proposed; `gates.progress`). The evaluation used 8,000 ongoing samples (1,000 per family) against the validation subjects:
- GigaDB 11
- LEMON 40
- EEGMMIDB 18

**Code and outputs:**
- `python -m wp1.ongoing_sims --n 1000 --out p1_ongoing_gate`
- `python -m wp1.p1_gate` → `reports/wp1/p1_gate.json`

**Number of gate evaluations on validation so far: 1.**

## What changed since P0

| Task | Change | Check |
|---|---|---|
| T1.01 roles, schema v2 | `Simulation_Common/roles.py`: every component carries role, domain, provenance, gain, requested/applied; `loss_target` returns only `target_source`; closure checked on assembly; task–role table from the contract. `roles.default.yaml` assigns the G-Compose vertex residual's role per task. The white-noise choice is now a sensor component configured in `tasks.yaml`, not an implicit generator default. | 7 unit tests; every gate sample assembled as SampleV2 (roles seen: `target_source`, `instrument_noise` only) |
| T1.03 event | `Simulation_Common/tasks.event`: brain-nuisance, donor (calibration bank) or none branch; contract SNR (target window within support, cross terms inside); BNR only for the simulated branch; donor/added ratio otherwise | `reports/wp1/t103_event_check.json`: 396 samples from G1/G-Compose × 3 branches × 3 layouts, recomputed SNR error ≤ 7e-15 dB, requested and realized recorded |
| T1.04 ongoing | `Simulation_Common/tasks.ongoing` + `wp1/ongoing_sims.py`: all simulated brain is target; channel-independent instrument noise; no donor (rejected by validation); event content excluded (G2 spike slots; 329 G1 recipes with erp/spike/gaussian_pulse/ERSP); band labels derived on demand (`labels.py`) | unit tests; gate run |
| T1.08 calibration | 31 candidates in 5 stages on **GigaDB + LEMON calibration subjects only**, 40 per family each (`reports/wp1/t108_calibration.json`) | see below |

**T1.08 result** (`Simulation_Common/background_field.yaml`, `tasks.yaml`):

| Setting | Before | After | Why |
|---|---|---|---|
| Background temporal exponent | [0.5, 2.0] | **[0.3, 1.6]** | exponent fit (stage 1) |
| Alpha peak, LBO β, ℓ0 | 0.7, 0–10 dB; [1, 4]; [20, 80] mm | unchanged | no candidate improved them; corr 0–40 mm and λ2–5 did not respond to β/ℓ0 |
| Instrument noise | white, −20 dB (plan default) | **f⁻² spectrum, −12 … −2 dB** | white at any level flattens the slope (T0.12); −20 dB is too weak to decorrelate neighbours as real data do |
| Local contrast (R_bl) | −10 … 10 dB | **3 … 15 dB** (local −15 … −3 dB) | local-dominated samples gave λ1 0.75–0.82 vs real 0.31–0.46; optimum interior (stage 5 checked beyond the edge) |

**Departures from the plan's defaults, for your review:**
- The instrument noise is no longer "white, −20 dB": it is 1/f²-coloured and up to 10× stronger relative to the target.
- The ongoing local contrast range is no longer −10…10 dB.

Both were chosen on calibration subjects only.

## Gate result

| Dataset | Aperiodic exponent (position / width) | Alpha peak | λ2–5 share | corr 0–40 mm | C2ST AUC (report only) |
|---|---|---|---|---|---|
| GigaDB | **pass** 0.03 / 1.59 | fail: width 0.63 [0.61, 0.64] < 0.75 | fail: position 0.65 | fail: position 1.17, coverage 6/11 (needs 9) | 0.945 (P0 0.99+) |
| LEMON | **pass** 0.45 / 1.59 | fail: width 0.62 | **pass** 0.27 / 1.32 | fail: coverage 33/40 (needs 36) | 0.981 |
| EEGMMIDB | **pass** 0.11 / 1.59 | fail: width 0.63 | **pass** 0.08 / 1.32 | fail: position 0.65, coverage 14/18 (needs 15) | 0.969 |

Production mix. Position must be ≤ 0.5 S; width fails only if its 95 % interval lies wholly outside 0.75–3.

**Rule 2 (each target passes position + width in ≥ 2 of 3 datasets):**
- **Aperiodic exponent:** passes in 3 of 3.
- **λ2–5 share:** passes in 2 of 3.
- **Alpha peak:** passes in 0 of 3. Its position is fine everywhere (0.06–0.44), but the simulated spread is too narrow: IQR 4.6 dB against S = 7.3 dB.
- **corr 0–40 mm:** passes in 1 of 3.

**Rule 1 (no core position worsens by more than 0.1 S vs P0):** fails for corr 0–40 mm in two datasets.

| Dataset | P0 position | P1 position |
|---|---|---|
| GigaDB | 0.18 | 1.17 |
| EEGMMIDB | 0.34 | 0.65 |

P0's close corr values came from the white noise that also flattened the slope: corr went from 0.59 to 0.74, while real GigaDB is 0.57. Every other position improved, mostly by large amounts:

| Statistic | Position change, P0 → P1 |
|---|---|
| Exponent | 1.0–1.5 → 0.03–0.45 |
| λ2–5 share | 1.5–2.4 → 0.08–0.65 |
| Alpha | 0.35–0.73 → 0.06–0.44 |

**Reading:**
- The noise-model fix and the calibration closed the slope, 30–45 Hz and eigenvalue gaps that T0.12 attributed to white noise.
- What remains is how widely the alpha height and the near-neighbour correlation vary between subjects and datasets. Real recordings differ in quality: corr 0–40 mm median 0.57 in GigaDB vs 0.81 in LEMON. One noise-level range shared by all layouts cannot cover both.

## Open technical issue (G1 replay)

- **Symptom:** 10 of the 1,000 G1 draws failed inside G1 (`multiscale.generate_residual_patterns`: "zero/nonfinite energy after coarse-mode projection").
- **Pattern:** every failure is the *second* draw of a recipe whose first draw in the same run succeeded. All 10 recipes replay correctly in fresh processes, twice in a row, and after 31 intervening recipes.
- **Interpretation:** the failure depends on worker history, so G1 replay has order-dependent state. The root cause is not yet found.
- **Handling:** the failures are counted, not substituted.
- **Effect on this gate:** G1 has only 823 ongoing-eligible recipes, so its stratum (823 distinct parents) is report-only. The production mix (7,823 parents) is evaluable.

## Not done in P1

These P1 tasks were not in the ordered list (T1.01 → T1.03/T1.04 → T1.08) and have not started:
- T1.02 evoked averages
- T1.05 baseline and covariance
- T1.06 artifact residual
- T1.07 condition-input ablation
- T1.09 storage
- T1.10 regression baseline

The plan's full P1 gate also needs those, and the evoked/average primary metrics.
