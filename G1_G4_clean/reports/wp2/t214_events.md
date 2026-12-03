# #14 event families: T2.02 (transient / motor ERD) and T2.03 (SSVEP) — built and fitted on calibration (2026-12-01, SSVEP centres fixed)

**Summary:**
- **What was built:** three event families outside G1 (`Simulation_Common/event_families.py`; no G1 file edited):
  - `transient_event` (T2.02, sheet text);
  - `motor_erd` (T2.02, acceptance-v5 text: MMIDB);
  - `ssvep` (T2.03).
- **Fitting:** the FITTED quantities are chosen on calibration subjects only, by the frozen acceptance-v5 joint rule (`wp2/t214_event_gate.py`). They are written into `Simulation_Common/tasks.yaml` with their candidate and pool ranges.
- **In-sample results (report-only, calibration):** both MMIDB core statistics lie within 0.08 S, and both SSVEP core statistics within 0.02 S; coverage is 35/35 and 14/14.
- **SSVEP calibration leave-one-out rehearsal:** both core statistics pass, and every fold has at least 1,647 parents.
- **SSVEP centre fix (owner-approved 2026-12-01, calibration only):** the first fit left the topography too broad (`occipital_fraction` 2.5 S off). Primary centres now follow the motor rule: the top decile of the view's occipital gain, with lateral occipital added. The SSVEP pool was rebuilt at 700 sets per view and refitted. The offset is now 0.55 S (section 5).
- **Not a validation look:** no validation subject, view or value was read. The gate is #16.

## 1. What was built

| Family | Content | Sheet acceptance | Evidence |
|---|---|---|---|
| `transient_event` | Restored `gaussian_pulse` (SD 10–80 ms); `spike_wave` (spike plus a following slow wave); `burst` with a true off state (exactly 0 outside); 1–3 patches with propagation lags of 5–50 ms. Lags are exact: analytic waveforms are evaluated at t − lag, and sampled series are shifted by `fractional_delay`, never rounded to the 7.8 ms grid. | Unit tests and an example figure per family; lag error below the integration step | `test_propagation_lag_is_exact`: realized lag error < 0.2 ms (step 7.8 ms); `test_transient_lags_recorded_and_realized`; `test_burst_off_state`; figures `transient_waveforms.png`, `propagation_lags.png` |
| `motor_erd` | Centres drawn in the top decile of the C3/C4 gain (pre/postcentral); mu and beta envelopes; contralateral depth η_c; ipsilateral depth ρ·η_c; onset and ramp after the cue. Interference uses the same three branches as `event`: calibrated G-Compose background via `SensorPath`, donor, or none. | (v5) mu_erd_contra and mu_lateralization on MMIDB | `test_motor_erd_power`; `test_ssvep_and_erd`: the measures equal `stats.real` on a calibration subject (to 1e-9); `motor_erd.png` |
| `ssvep` | Known stimulus frequency, 6–20 Hz; fundamental plus 2 harmonics (2f, 3f); phase τ-locked to the stimulus phase; phase drift; bilateral primary patches (pericalcarine, cuneus, lingual or lateral occipital, centred in the top decile of the view's occipital gain energy); optional secondary patch (lateral occipital / superior parietal) lagged 5–50 ms. Built in `event_families`, not in G1, because G1 generator files are never edited. | Fundamental and harmonic SNR, and the phase–frequency slope, pass the SSVEP Benchmark ruler by the frozen rule | `test_ssvep_phase_and_harmonics`; `test_ssvep_design_matches_benchmark` (40 frequencies, phase k·π/2); `test_ssvep_centres_gain_weighted`; `ssvep.png`; gate statistics `snr_f_db`, `snr_2f_db` and `apparent_latency_ms` (the phase–frequency slope) |

**Integration:**
- **Task mix:** `tasks.yaml family_mix.event.add` adds transient 0.15, motor 0.10 and SSVEP 0.10, and scales the G-Compose part by 0.65 (`task_mix._resolve_family`, recorded as `added` and `base_scaled_by`).
- **Spatial registry:** all three families are registered as `smooth`.
- **Producer:** `event_components(...)` returns targets, nuisances, the event config and metadata for `tasks.event`. It is not yet wired into the T2.01 producer (owner point 5).

## 2. Calibration pools

| Dataset | Views | Sets per view | Rows | Errors | Seconds per set | Drawn on |
|---|---|---|---|---|---|---|
| EEGMMIDB | 35 calibration | 200 | 7,000 | 0 | 1.9 | snr_db [−15, 15], erd_depth [0, 0.9], ipsi_ratio [0, 1]; branch 61 % brain / 29 % donor / 10 % none |
| SSVEP | 14 calibration | 700 | 9,800 | 0 | 13.2 | snr_db [−20, −4], latency_ms [100, 185]; branch 91 % brain / 9 % none. Built after the centre fix (the first pool, 430 per view, is in the scratchpad backup `t214_ssvep_v1/`) |

- **What one set is:** a distinct parent, summarized like one real unit.
  - MMIDB: 22 task and 45 rest windows, i.e. one subject × task × hand.
  - SSVEP: the Benchmark design, with 40 frequencies, 6 blocks and a 0.14–4.14 s span.
- **Why the SSVEP pool was narrowed:** this was done after a calibration-only pilot (42 sets, before any fit).
  - `snr_f_db` ≈ contract SNR + 22–23 dB, so the declared candidate range [−30, 0] spent most rows far from the real 6–16 dB.
  - The narrowing is recorded in `tasks.yaml`.
  - After the centre fix, the pilot offset is +24 dB (IQR 22–25), so the pool still covers the real range and was not changed.

## 3. Fit (joint rule, calibration)

**Score:** Σ over the core statistics of |median_sim − median_real| / IQR_real + coverage shortfall, plus the width terms for property statistics. Candidates within 0.02 of the best score go to the larger normalized area.

| Dataset | Real units | Chosen (production) | Score | Rows inside | Runner-up |
|---|---|---|---|---|---|
| EEGMMIDB | 140 (35 × task × hand) | snr_db [−11, 4], erd_depth [0.3, 0.9], ipsi_ratio [0.5, 1.0] | 0.037 | 1,105 | [−14, 4] / [0.4, 0.9] / [0.5, 1.0], 0.030 (smaller area) |
| SSVEP | 14 subjects | snr_db [−20, −6], latency_ms [104, 168] | 0.018 | 6,376 | [−20, −6] / [118, 154], 0.009 (smaller area). Before the fix: [−15, −4] / [106, 160] |

**In-sample report (calibration subjects; positions and widths in v5 S units; not a gate):**

| Statistic | Class | Sim median | Real median | Position | Width | Coverage |
|---|---|---|---|---|---|---|
| mu_erd_contra | core signal | −0.310 | −0.289 | 0.06 | 0.93 | 35/35 |
| mu_lateralization | core signal | −0.083 | −0.062 | 0.08 | 1.04 | 35/35 |
| mu_erd_ipsi | report | −0.242 | −0.259 | 0.06 | 0.88 | 34/35 |
| beta_erd_contra | report | −0.238 | −0.361 | **0.51** | 1.06 | 35/35 |
| beta_lateralization | report | −0.060 | −0.074 | 0.06 | 0.99 | 35/35 |
| mu_onset_ms | report | 0 | 0 | 0.00 | 0.00 | 33/35 |
| snr_f_db | core signal | 9.96 | 9.91 | 0.02 | 1.95 | 14/14 |
| apparent_latency_ms | core property | 140.7 | 140.7 | 0.00 | 2.88 | 14/14 |
| snr_2f_db | report | 8.76 | 9.40 | 0.21 | 2.02 | 14/14 |
| occipital_fraction | report | 0.464 | 0.534 | 0.55 (was 2.49) | 1.27 | 13/14 |

**Notes:**
- **Unit-level coverage:** mu_erd_contra covers 127 of the 129 needed out of 140 units. The shortfall is in the score.
- **Beta ERD is weaker than real** (report-only). `beta_depth_ratio` [0.5, 1.2] is a design range and was not fitted.
- **mu_onset_ms is 0 for most units** in both real (75 %) and simulated (93 %) data. The statistic saturates at the cue and hardly discriminates.
- **The SSVEP latency width (2.88 S in-sample)** is close to the 3.0 upper bound for a property statistic. In the leave-one-out rehearsal it is 2.10 [2.02, 2.17].

## 4. SSVEP leave-one-out rehearsal (14 calibration subjects; v5 `procedure.tested`)

| Statistic | Class | Position | Width [95 % CI] | Coverage | Pass |
|---|---|---|---|---|---|
| snr_f_db | signal | 0.02 | 1.82 [1.77, 1.87] | 14/14 (need 12) | yes |
| apparent_latency_ms | property | 0.01 | 2.10 [2.02, 2.17] | 14/14 | yes |
| snr_2f_db | report | 0.19 | 1.94 [1.88, 2.00] | 14/14 | — |
| occipital_fraction | report | 0.57 | 1.28 [1.24, 1.32] | 12/14 | — |

- **Fold sizes:** every fold has at least 1,000 parents (minimum 1,647: sub-35, latency [126, 144]).
  - With the first pool (430 per view, before the fix), 4 of 14 folds fell below the minimum (505–927). Narrow latency refits keep about 10 % of the pool area.
- **Effect at #16:** each fold trains on 20 views instead of 13. **The #16 pool keeps 700 per view:**
  - the 14 calibration views are already built (rows are seeded per view and index, so they are reused);
  - the 7 validation views are drawn only at the look, about 0.9 h at 20 jobs.
- **What this rehearsal does not cover:** it uses calibration views and values only. The gating run (21 subjects) is #16.

## 5. Findings and owner points

1. **SSVEP topography: fixed** (owner-approved 2026-12-01; calibration only).
   - **Finding:** with the first generator, `occipital_fraction` was 0.22 against the real 0.53 (2.5 S).
     - The channel sets match: `topography` keys equal the view channels for all 14 subjects.
     - The noise-free topography was already broad (median 0.19), so the cause was source placement, not background.
     - Primary centres were drawn uniformly over medial and ventral V1-area vertices (pericalcarine, cuneus, lingual). Homologous medial dipoles partly cancel, and lingual sources project broadly.
   - **Options compared** on noise-free occipital fraction (14 calibration views × 40 draws; real per subject 0.32–0.66, median 0.53):

     | Option | Median | IQR |
     |---|---|---|
     | Uniform V1-area (old) | 0.23 | 0.15–0.32 |
     | Gain-weighted V1-area | 0.38 | 0.26–0.54 |
     | Focus-weighted V1-area | 0.39 | 0.26–0.54 |
     | Uniform V1-area + lateral occipital | 0.26 | 0.15–0.43 |
     | **Gain-weighted V1-area + lateral occipital (chosen)** | **0.52** | **0.41–0.58** |

   - **Change:** `event_families.visual_centres` uses the motor rule, the top decile of the view's gain energy at the SSVEP statistics' occipital channels. The regions and channels are set in `tasks.yaml` (`primary_labels`, `gain_channels`, `gain_quantile`).
   - **Result:** pilot 0.49; pool in-sample 0.46 (position 0.55 S, coverage 13/14); rehearsal 0.57 S.
   - **Latency recovery also improved:** pilot median |apparent − set| went from 10.0 ms to 4.7 ms.
   - **Remaining gap:** `occipital_fraction` is still 0.55 S below real (report-only). `snr_2f_db` moved from 0.06 to 0.21 S (report-only).
   - **Selection caveat:** the option was chosen while looking at this calibration statistic. It is report-only and calibration-only.
2. **The SSVEP SNR fit ends at a pool bound.** After the fix it ends at the lower bound (−20 dB) in the production fit and in 11 of 14 folds; before the fix it ended at the upper bound (−4 dB). The bound comes from the area tie-break; the best-scoring candidates all have [−20, −6]. It is not shown to constrain the core statistics (coverage 14/14, positions ≤ 0.02 S), but it is a boundary.
3. **#16 pool size:** 700 per view (section 4); the calibration part is built.
4. **Event family weights** (0.15 / 0.10 / 0.10, added to the event mix) are a proposal.
5. **Background inconsistency:** the existing event families still use the default (uncalibrated) G-Compose background, while the new ones use the calibrated background. `event_components` is not yet called by the T2.01 producer.
6. **Two versions of T2.02:** the sheet's T2.02 (transient families) and v5's T2.02 (MMIDB ERD) are both implemented.
7. **G4 natural harmonics:** the G4 natural-harmonics check was not done.

## 6. Files

- **Code:** `Simulation_Common/event_families.py`, `stats/event.py` (`erd_measures`, `ssvep_measures`), `wp2/t214_event_gate.py` (pilot, pool, fit, folds), `wp2/t214_figures.py`, `wp2/t214_ssvep_placement.py` (centre options).
- **Config:** `Simulation_Common/tasks.yaml` (`event_families`, `family_mix.event.add`, spatial registry); `Simulation_Common/task_mix.py`.
- **Tests:** `tests/test_t214_event_families.py` (13).
- **Outputs:** `reports/wp2/t214_event/` — `pool_*.json`, `pilot_*.json`, `fit_eegmmidb.json`, `fit_ssvep.json`, `folds_ssvep.json` and `figures/*.png`.
- **Reproduce** (from G1_G4_clean, `PYTHONPATH=.`, `OMP_NUM_THREADS=1`): `python -m wp2.t214_event_gate pool|fit|folds --dataset eegmmidb|ssvep`.
