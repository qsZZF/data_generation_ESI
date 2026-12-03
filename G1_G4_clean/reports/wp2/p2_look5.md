# Next-step 16: the acceptance-v5 P2 validation look (look 5)

Status: look 5 done 2026-12-03 — **P2 gate FAIL** (section 3). Calibration prerequisites in sections 1–2.

## 1. Why a background refit came first

After #11, #13 and #15, the production version on calibration was **+0.12 S** worse than pinned look 4 on the LEMON and EEGMMIDB aperiodic exponent. The simulated exponent was 1.114 in every view, against real values of 1.111 (GigaDB), 1.348 (LEMON) and 1.228 (EEGMMIDB). EEGMMIDB alpha_peak_db was **+0.10 S** worse (sim 6.35 dB, real 7.71).

The v5 P2 gate fails any core statistic more than 0.1 S worse than `p1_reference` (the look-4 positions). So the owner decided on 2026-12-02 ("Refit exponent first") to refit the ongoing background on calibration before the look.

Both rounds below are calibration only and not looks. Their rules were declared in the code before any run (`wp1/p2_background_refit3.py`, `wp1/p2_background_refit4.py`).

**Rules (both rounds):**
- **Feasible:** every change against pinned look 4, and every change against the #13 merge reference, is ≤ 0.1 − 0.03 S.
- **Winner:** the smallest worst change against look 4.
- **Confirmation:** 1,000 per family, scored by `wp1.p2_gcompose_merge`. The refit is applied only if the merge gate passes and every change against look 4 is ≤ 0.1 S.

### Round 3 (d = 0.05–0.10, H = 16–19): none feasible

Round 3 ran 5 of 9 candidates before its process ended with the session. None was feasible. The binding check is **gigadb/aperiodic_exponent against #13**: GigaDB was at 0.03 S in #13, and was already +0.11 to +0.17 S at d = 0.05. The exponent moves about 1.05 × d.

| d | H | worst vs look 4 | worst vs #13 (gigadb exponent) | exponent giga / lemon / mmidb |
|---|---|---|---|---|
| 0.05 | 16 | eegmmidb alpha +0.121 | +0.113 | 1.166 / 1.167 / 1.172 |
| 0.05 | 17.5 | eegmmidb alpha +0.084 | +0.128 | 1.171 / 1.174 / 1.182 |
| 0.05 | 19 | eegmmidb alpha +0.055 | +0.146 | 1.178 / 1.178 / 1.188 |
| 0.075 | 16 | eegmmidb alpha +0.121 | +0.165 | 1.186 / 1.185 / 1.191 |
| 0.075 | 17.5 | eegmmidb alpha +0.080 | +0.172 | 1.189 / 1.193 / 1.201 |

The remaining 4 candidates are dominated and were not run.

### Round 4 (d = 0.01–0.03, H = 19–22): winner d = 0.01, H = 19

Round 4 screened 8 of 9 candidates. The process outlived its session and ended before the 9th (d 0.03 / H 22), which is infeasible by dominance. Only one candidate is feasible.

| d | H | feasible | worst vs look 4 | gigadb exponent vs #13 | exponent giga / lemon / mmidb |
|---|---|---|---|---|---|
| **0.01** | **19** | **yes** | eegmmidb alpha +0.055 | +0.065 | 1.147 / 1.155 / 1.158 |
| 0.01 | 20.5 | no | +0.031 | +0.086 | 1.155 / 1.159 / 1.169 |
| 0.01 | 22 | no | +0.029 | +0.104 | 1.162 / 1.170 / 1.173 |
| 0.02 | 19 | no | +0.058 | +0.083 | 1.154 / 1.158 / 1.164 |
| 0.02 | 20.5 | no | +0.032 | +0.104 | 1.162 / 1.166 / 1.178 |
| 0.02 | 22 | no | +0.031 | +0.120 | 1.168 / 1.179 / 1.181 |
| 0.03 | 19 | no | +0.058 | +0.104 | 1.162 / 1.165 / 1.172 |
| 0.03 | 20.5 | no | +0.033 | +0.121 | 1.169 / 1.173 / 1.184 |

The c0 screen had 8 MemoryErrors out of 2,100 samples; the confirmation had 0.

**Confirmation** (`p2_refit4_confirm`, 1,000 per family, 16 jobs, resumable per family; `reports/wp1/p2_gcompose_merge_refit4.json`): the merge gate passed and the refit was applied.

| check | vs #13 reference | vs look 4 |
|---|---|---|
| gigadb/aperiodic_exponent | +0.049 | −0.049 |
| gigadb/alpha_peak_db | +0.032 | −0.011 |
| gigadb/eig_2to5_share | −0.015 | −0.012 |
| lemon/aperiodic_exponent | −0.054 | +0.043 |
| lemon/alpha_peak_db | −0.030 | +0.029 |
| lemon/eig_2to5_share | +0.015 | −0.015 |
| eegmmidb/aperiodic_exponent | −0.045 | **+0.053** |
| eegmmidb/alpha_peak_db | −0.026 | +0.037 |
| eegmmidb/eig_2to5_share | −0.014 | −0.005 |
| pooled/corr_0_40mm | +0.002 | −0.001 |

**Applied** to `Simulation_Common/background_field.yaml`: temporal_alpha [0.35, 1.65] → [0.36, 1.66], and alpha_peak.height_db [0, 16] → [0, 19] (probability 0.7). This is the production background for the look. Calibration margin before the validation look: worst +0.053 S against look 4.

## 2. Event and evoked calibration pools rebuilt and refit

G-Compose (#13, #15) and the background changed, so the old event and evoked pools were archived:
- event: `reports/wp2/t214_event/pre_t216/`;
- evoked: `reports/wp1/evoked_gate/p1_pools/`.

All pools record their G-Compose version. The event pools also record a hash of the generating task configuration (`_tasks_sha`, fitted production keys excluded) and the calibrated background. Fits and folds refuse pools that contain validation views.

### MMIDB (eegmmidb)

- **Pool:** 7,000 rows, 0 errors (`reports/wp2/t216_pool_eegmmidb.log`).
- **Fit:** `t214_event_gate fit`, under the declared joint rule (largest-area candidate within TIE of the best score). It chose snr_db **[-14, 5]** (was [-11, 4]), erd_depth **[0.4, 0.9]** (was [0.3, 0.9]), ipsi_ratio [0.5, 1.0] (unchanged). Score 0.041; best in the grid 0.032.
- **tasks.yaml FITTED updated 2026-12-03** (backup in the scratchpad).

In-sample (report-only, 35 calibration subjects):

| statistic | position (S) | coverage | before (12-01 fit, pre-t216 pool) |
|---|---|---|---|
| mu_erd_contra | 0.058 | 35/35 | 0.064 |
| mu_lateralization | 0.076 | 35/35 | 0.079 |

### SSVEP

- **Pool:** 9,800 rows (14 calibration views × 700), 0 errors (`reports/wp2/t216_pool_ssvep.log`).
- **Fit:** snr_db **[-18, -8]** (was [-20, -6]), latency_ms **[108, 164]** (was [104, 168]). Score 0.029, with 4,007 rows in range.
- **tasks.yaml FITTED updated 2026-12-03.** Production keeps the calibration fit; the v5 gate refits per LOSO fold.

In-sample (report-only, 14 subjects):

| statistic | position | width | coverage | sim / real median |
|---|---|---|---|---|
| snr_f_db | 0.018 | 1.56 | 14/14 | 9.86 / 9.91 dB |
| apparent_latency_ms | 0.011 | 2.49 | 14/14 | 140.6 / 140.7 ms |
| snr_2f_db (report) | 0.106 | 1.79 | 14/14 | 9.07 / 9.40 dB |
| occipital_fraction (report) | 0.530 | 1.27 | 13/14 | 0.47 / 0.53 |

**LOSO rehearsal on calibration** (14 folds, per-fold refit; `reports/wp2/t216_folds_ssvep.log`): no core failures.
- snr_f_db: position 0.01, width 1.71, coverage 14/14 (need 12).
- apparent_latency_ms: position 0.01, width 2.06, coverage 14/14.
- Per-fold ranges stay within snr [-20, -5] and latency [104, 168]. Rows per fold: 1,941–5,043.

### Evoked

- **Pool:** 14,000 rows (7 calibration views × 2,000), 0 errors (`reports/wp1/t216_pool_evoked.log`). It ran on 8 jobs to 1,200 per view while the SSVEP pool ran, then on 16 jobs; rows are seeded by (view, index).
- **Fit (report only):** chose SNR [-10, 5] and rel [0.4, 1.1], score 0.239, 2,465 rows. Production stays SNR [-10, 5] and rel [0.3, 1.1] (the 2026-11-30 P3-watch cap; the owner decides).

**v5 rehearsal folds on calibration** (7 LOSO folds, per-fold refit; `reports/wp1/folds_calibration_v5.json`, `reports/wp1/t216_folds_evoked.log`):

| statistic | class | position | width [95 % CI] | coverage | pass |
|---|---|---|---|---|---|
| rms_vs_n_slope | residual | 0.36 | 1.02 [0.97, 1.07] | 6/7 | yes |
| baseline_ratio_avg_over_single | residual | 0.19 | 2.53 [2.33, 2.79] | 7/7 | yes |
| pm_residual_exponent | residual | 0.22 | 1.48 [1.42, 1.54] | 7/7 | yes |
| pm_residual_over_evoked | signal | 0.06 | 3.90 [3.70, 4.05] | 7/7 | yes |
| gfp_peak_over_baseline | signal | 0.23 | 2.41 [2.28, 2.57] | 7/7 | yes |
| **topo_top2_share** | topography | **0.72** | 1.55 [1.45, 1.63] | 7/7 | **no** (position > 0.5) |

**topo_top2_share fails on calibration.** The simulated condition averages have median about 0.974; the real calibration subjects have about 0.946 (S = 0.031, so the tolerance is about ±0.015). On 2026-11-30 the baseline was 0.91 S (v5 `notes_for_p2`); it is now 0.72 S.

Diagnosis (calibration pool, rows inside the production ranges):
- The statistic falls with noise. Simulated median by single-trial SNR: −15 dB 0.918, −10 dB 0.961, −5 dB 0.981, 0 dB 0.991, +5 dB 0.994. By residual route: donor 0.978, simulated trials 0.975, sensor-coloured 0.965.
- The clean simulated response is therefore close to two spatial components. `erp_source` draws 1–4 Gaussian patches with one to three ERP components each, so many samples have one or two patches.
- The SNR range is pinned by the five other core statistics, so the remaining lever is the spatial complexity of the evoked source (number of patches, their extent and timing).

### Evoked topography refit (owner 2026-12-03: "Refit topography first")

The rules were declared in `wp1/p2_topography_refit.py` before any run (calibration only):
- **What changes:** only `evoked_avg.erp_source.n_patches` × `sigma_mm`, in 8 candidates.
- **Screen:**
  - 100 rows per calibration view (700 per candidate);
  - SNR and rel drawn inside the production ranges;
  - the same per-index seeds for every candidate;
  - scored in-sample against the 7 calibration subjects.
- **Feasible:** the five P1 evoked core statistics are all ≤ 0.4 S.
- **Winner:** the smallest topo_top2_share position (ties within 0.05 S go to the smaller move). The screen stops if the winner is above 0.35 S.
- **Confirmation:** a rebuilt 2,000-per-view pool and the v5 rehearsal folds.

| c | n_patches | sigma_mm | topo position | sim median (real 0.9505) | worst other (statistic) |
|---|---|---|---|---|---|
| 0 (current) | [1, 4] | [5, 30] | 0.85 | 0.9764 | 0.35 (rms_vs_n_slope) |
| 1 | [1, 4] | [5, 20] | 0.74 | 0.9730 | 0.35 |
| 2 | [2, 6] | [5, 30] | 0.27 | 0.9587 | 0.37 |
| **3** | **[2, 6]** | **[5, 20]** | **0.03** | **0.9496** | **0.37** |
| 4 | [3, 8] | [5, 30] | 0.39 | 0.9386 | 0.32 |
| 5 | [3, 8] | [5, 20] | 0.65 | 0.9307 | 0.30 |
| 6 | [4, 10] | [5, 30] | 0.74 | 0.9279 | 0.39 |
| 7 | [4, 10] | [5, 20] | 1.17 | 0.9147 | 0.45 (baseline ratio; infeasible) |

All 5,600 screen rows had 0 errors. The share falls steadily as patches are added or narrowed, and c3 crosses the real median.

**Applied** to `tasks.yaml`: n_patches [1, 4] → [2, 6] and sigma_mm [5, 30] → [5, 20]. Through `pre_event`, this also covers the preceding-event source.

**Guards added the same day:**
- **Evoked pools** now record `evoked_sha256`, a hash of the generating `evoked_avg` config (fitted SNR/rel excluded, background included). Under v5, fit, folds and look refuse a pool that doesn't match.
- **The event-pool hash** (`wp2.t214_event_gate._tasks_sha`) now leaves out `evoked_avg`, which event generation never reads. The MMIDB and SSVEP pools were migrated after checking their stored hash against the old definition.
- Tests: `tests/test_p2_look.py` `PoolHashTest`.

The old evoked pool, fit and folds were archived in `reports/wp1/evoked_gate/pre_topo/`.

**Confirmation:** the pool was rebuilt at 2,000 per view: 14,000 rows, 0 errors, `evoked_sha256` matches (`reports/wp1/t216_pool_evoked_topo.log`).
- **Fit (report only):** chose SNR [-8, 2] and rel [0.4, 0.8], score 0.245. Production keeps [-10, 5] / [0.3, 1.1] (owner decision). The gate refits these per fold, so they don't affect the look.
- **v5 rehearsal folds** (`reports/wp1/t216_folds_evoked_topo.log`): **all six core statistics pass.**

| statistic | position | width [95 % CI] | coverage | pass |
|---|---|---|---|---|
| rms_vs_n_slope | 0.34 | 1.06 [0.99, 1.12] | 7/7 | yes |
| baseline_ratio_avg_over_single | 0.00 | 2.55 [2.30, 2.81] | 7/7 | yes |
| pm_residual_exponent | 0.25 | 1.39 [1.31, 1.46] | 7/7 | yes |
| pm_residual_over_evoked | 0.00 | 2.39 [2.25, 2.51] | 7/7 | yes |
| gfp_peak_over_baseline | 0.36 | 2.09 [1.97, 2.23] | 7/7 | yes |
| **topo_top2_share** | **0.12** | 2.02 [1.92, 2.13] | 7/7 | **yes** (was 0.72) |

Two rehearsal folds are below the 1,000-row minimum: sub-10 (762) and sub-11 (573). Under v5 `evoked.procedure.sample_size` they are report-only and flagged.
- The joint rule now picks narrower ranges, so fewer rows fall inside them.
- In the look each fold trains on 10 views instead of 6, so fold sizes rise by about 10/6.
- The frozen pool size (2,000 per view) is kept.
- `wp2.p2_look verdict` lists flagged evoked folds as report-only.

## 3. The look (look 5): P2 gate FAIL

- **Plan:** `reports/wp2/p2_look/look5_plan.json`, written 2026-12-03 07:52 UTC before any validation read.
  - acceptance-v5 rules_sha256 97e13020…;
  - 12 files hashed;
  - ongoing run `p2_refit4_confirm`: 7 families × 1,000, without G1, 0 errors.
- **Validation pools** (built inside the look, 0 errors):
  - evoked: 4 views × 2,000 = 8,000 rows;
  - SSVEP: 7 views × 700 = 4,900 rows (pool total 14,700).
- **Verdict:** `reports/wp2/p2_look/look5_verdict.json`. It is the single v5 P2 look and is counted.

### Rule 1: no worsening against p1_reference (look 4)

**Ongoing** (validation subjects; `reports/wp2/p2_look/look5_ongoing.json`): **FAILED**.

| dataset | statistic | P1 look 4 | look 5 | change | v5 verdict (report) |
|---|---|---|---|---|---|
| gigadb | aperiodic_exponent | 0.099 | 0.040 | −0.060 | pass |
| gigadb | alpha_peak_db | 0.016 | 0.039 | +0.023 | pass |
| gigadb | eig_2to5_share | 0.717 | 0.787 | +0.070 | fail |
| lemon | **aperiodic_exponent** | 0.337 | 0.457 | **+0.120** | pass |
| lemon | alpha_peak_db | 0.291 | 0.332 | +0.041 | pass |
| lemon | eig_2to5_share | 0.215 | 0.112 | −0.103 | pass |
| eegmmidb | **aperiodic_exponent** | 0.009 | 0.132 | **+0.123** | pass |
| eegmmidb | alpha_peak_db | 0.090 | 0.039 | −0.050 | pass |
| eegmmidb | eig_2to5_share | 0.140 | 0.217 | +0.077 | pass |
| pooled | corr_0_40mm | 0.334 | 0.387 | +0.054 | pass |

**Evoked** (LOSO, 11 subjects): passed. rms_vs_n_slope +0.025, baseline ratio −0.017, pm_residual_exponent −0.029, pm_residual_over_evoked −0.003, gfp_peak_over_baseline −0.052.

**Diagnosis of the exponent failure** (report only; nothing is tuned on these values):
- **Shared exponent.** The simulated exponent is the same in every dataset (median 1.138–1.144), because one background distribution is shared. The real validation medians are GigaDB 1.156, LEMON 1.3225 and EEGMMIDB 1.1895.
- **Why calibration didn't catch it.** Round 4 was chosen on calibration, where the change against look 4 was +0.043 (LEMON) and +0.053 (EEGMMIDB). Look 4's own LEMON position was 0.478 on calibration but 0.337 on validation, so the validation baseline was stronger. The same simulated shift therefore cost about 0.07 S more there.
- **The constraint.** The exponent window was squeezed by the #13 GigaDB constraint: GigaDB at 0.03 S on the #13 reference, binding at about ≤ 1.14. On validation, GigaDB improved by 0.06 S.
- **What a fix needs.** One shared exponent can't sit closer to LEMON without moving away from GigaDB. A real fix needs the per-dataset (montage / population) aperiodic spread, not another global shift.
- **v5 position verdicts:** every exponent still passes (LEMON 0.457 < 0.5). Only the no-worsening rule fails.

### Rule 2: P2 targets

**topo_top2_share** (evoked core, LOSO over 11 subjects): **pass**. Position 0.05, width 2.09 [1.99, 2.18], coverage 11/11.

All six evoked core statistics pass:

| statistic | position | width [CI] | coverage |
|---|---|---|---|
| rms_vs_n_slope | 0.35 | 1.02 [0.97, 1.07] | 10/11 |
| baseline_ratio_avg_over_single | 0.10 | 2.97 [2.76, 3.20] | 11/11 |
| pm_residual_exponent | 0.12 | 1.41 [1.35, 1.46] | 11/11 |
| pm_residual_over_evoked | 0.00 | 2.33 [2.22, 2.41] | 11/11 |
| gfp_peak_over_baseline | 0.10 | 1.89 [1.81, 1.97] | 11/11 |
| topo_top2_share | 0.05 | 2.09 [1.99, 2.18] | 11/11 |

Fold sub-10 has 934 rows (< 1,000), so it is report-only and flagged under v5 `evoked.procedure.sample_size`. The other 10 folds have 1,292–3,682 rows.

**Event core** (v5: all four pass, or exactly one fails with a written diagnosis): **fail** as scored.

- **SSVEP** (LOSO over 21 subjects, per-fold refit; no fold below the minimum, 3,055–9,104 rows): both core statistics **pass**.
  - snr_f_db: position 0.05, width 1.58 [1.54, 1.62], coverage 20/21;
  - apparent_latency_ms: position 0.02, width 3.04 [2.98, 3.11], coverage 21/21. The width passes because its CI lower bound is below 3.0.
  - Report-only: snr_2f_db 0.19 S, occipital_fraction 0.38 S.
  - Report-only production fit on the 7 validation subjects: snr_f_db 0.53 S, 6/7; latency 0.09 S, 7/7.
- **MMIDB** (production fit, 1,176 rows; 18 validation subjects): mu_erd_contra and mu_lateralization are scored with position **NaN**, so both fail.
  - Coverage is 15/18 and 16/18 (need 15); width is 0.99 and 1.04.
  - Cause: two validation subjects, **sub-081 and sub-097, have no real ERD values**. In the real-data cache `Dataset/RealEEG/stats_cache/eegmmidb_subjects.json`, `erd.exec` and `erd.imag` are null for both.
  - The fixed-fit scorer `wp2.t214_event_gate.score_fixed` takes the median over subject values without dropping NaN, so the whole position becomes NaN. Those two subjects also count as not covered.
  - This is a tooling defect. The subject list (18, need 15) was fixed without checking that every subject could be evaluated.
  - The report-only 10-fold over 53 subjects has the same defect: position NaN, coverage 51/53.
  - As recorded, the event target fails on 2 statistics. A corrected score that drops non-evaluable subjects would mean re-scoring validation values after the plan, which the look policy counts as a look. **Owner decision 2026-12-03: left as scored** (no re-score; no extra look). The scorer defect stays open and must be fixed, on calibration or synthetic data only, before any future MMIDB look.

### Verdict

**P2 gate: FAIL.**
- **Rule 1 (no worsening):** fails on the ongoing aperiodic exponent, LEMON +0.120 S and EEGMMIDB +0.123 S.
- **Event target:** fails as scored, because of the MMIDB NaN defect.
- **topo_top2_share target:** passes.
- **Evoked no-worsening and SSVEP:** pass.

Even if the MMIDB scoring is corrected, rule 1 still fails.

## 4. After the look: event scorer fix (2026-12-03, owner: "Yes, fix it")

Look 5 stays **as scored**. This fix applies to future looks only, and no validation value was read or re-scored.

**What changed** in `wp2/t214_event_gate.py`:
- A new `subject_value(units)` gives the median of a subject's finite unit values, or NaN if it has none.
- A subject without a finite value for a statistic is non-evaluable for it. It is left out of `n`, `need`, position and coverage for that statistic, and listed under `excluded_non_evaluable`.
- This applies to `score_fixed` (the MMIDB gate), `kfold` (report only), `loso` (the SSVEP gate) and `in_sample` (report only).
- Before the fix, `loso` used a plain median over units, so one NaN unit made the whole subject NaN. `in_sample` dropped NaN subjects from the median but still counted them in `n`.

**Checks:**
- **Calibration, unchanged:**
  - the MMIDB fit was re-run and matches exactly;
  - SSVEP LOSO and in-sample, run on calibration rows and subjects only, match exactly;
  - no calibration subject is excluded.
- **Synthetic tests** (`tests/test_p2_look.py`): `test_non_evaluable_subjects_are_excluded` and `test_loso_excludes_non_evaluable_subjects`. Scoring with two empty subjects gives the same results as scoring without them.

The look-5 plan hashes `wp2/t214_event_gate.py`, so `wp2.p2_look` now refuses to re-run any look-5 part.

**Open for the next look:**
- The rules should say what happens to non-evaluable gate subjects. The tooling now drops them; for MMIDB validation, 16 of 18 would remain, with need = binom.ppf(0.05, 16, 0.95).
- Before the plan, check that every gate subject can be evaluated, without reading values.
