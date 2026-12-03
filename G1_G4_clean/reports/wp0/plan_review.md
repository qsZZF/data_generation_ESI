# Review of the 2026-11-24 generation plan (md + task sheet)

Reviewed against the code and data on disk on 2026-11-24. Ordered by how much each point changes what an agent
would do. "Applied" means WP0 follows the stated default and the report names it; nothing in the plan was edited.

## A. Points that need your decision

| # | Issue | Where | Default applied in WP0 |
|---|---|---|---|
| A1 | **Test subjects were already seen by preprocessing.** QC limits (bridge cut 0.01, the 25 % coverage rule, the EEGMMIDB per-class rule, the within-dataset outlier z) were set from distributions over *all* subjects, and some subjects were inspected one by one (LEMON 032301/032385/032474, SSVEP 06/09/19, EEGMMIDB 002/022/077, ds000117 01/02/07/16). Principle 7 forbids calling reviewed data untouched. Preprocessing QC is not generator tuning, so the damage is small, but the rule is literal. | §1.7, T0.04, Agent rule 5 | Split is drawn at random with a fixed seed over all processed subjects; every individually inspected subject is listed in `split_manifest.json` (`touched_in_preprocessing`), and the gate report says how many landed in test. Options: (a) accept; (b) force touched subjects into calibration (non-random). **Decided 2026-11-25: (a), kept in test.** |
| A2 | **Which split gates?** Rules are "frozen at P0B" and calibration subjects are used for donors, G4 fitting and threshold setting; the plan never says whether the realism gates are judged on calibration (in-sample) or validation subjects. | §4 acceptance, sheet 阈值 row 1 | Calibration for fitting and real-vs-real baselines; **validation** for every gate. Test is not read before P4. |
| A3 | **Coverage rule at small n.** "≥ 90 % of real subjects inside the simulated 2.5–97.5 %" becomes "all subjects" for ds000117 (validation ≈ 3–4, calibration ≈ 7) and is noisy for SSVEP (≈ 7). | sheet 阈值 row 1 | Rule kept; acceptance.json adds the exact binomial lower bound and flags strata with n < 10 as "report only". Needs your OK before freezing. |
| A4 | **Freeze needs a human.** "Frozen, no later change" is irreversible by design, so the agent cannot freeze it alone. | T0.10, Agent rule 4 | `acceptance.json` is written as `status: proposed`; it becomes frozen only after your sign-off. |
| A5 | **Two leadfields for BioSemi-64.** Generators use Brainstorm `Gain_20k_FS`; the WP0.2 library (MNE, 0.3/0.006/0.3 S/m) has the same column pattern (median r 0.98) but is **7.4× larger** (brain conductivity 1 vs 0.3 S/m explains ~3.3×). Irrelevant for today's relative-unit baseline, decisive for WP4 µV calibration and for what "A_true" means in WP5. | WP4, WP5, §3.1 `forward` | Baseline projects sources through the library leadfield of each dataset (scale-free statistics only). Decide before P3 which model is the template A_true. |
| A6 | **LEMON assets.** The plan relies on LEMON digitized positions (T0.07 note) and LEMON T1 MRI (holdout head, T4.01). On disk: localizer files for 145 of 215 subjects (Brainstorm channel files, 0.6 MB); no LEMON MRI. | T0.07, T4.01, decision table | T0.07 builds the LEMON leadfield from the digitized positions (median over subjects after fsaverage fit, as for ds000117). MRI download is not started; needs your approval before P4. |
| A7 | **No generator produces trial averages.** The current-version baseline (T0.11) cannot be compared with the evoked_avg yardstick; G1 ERP/spike draws are single events. | T0.11 | evoked_avg rows are reported as "no current generator", not as a failure. Families are mapped to tasks: G1 ongoing families, G2–G4, compose → ongoing; G1 ERP/spike/ERSP and G2 spikes → event. |

## B. Corrections to facts or config in the plan

| # | Plan says | On disk | Effect |
|---|---|---|---|
| B1 | `forward.montages: [64, 32, lemon_62, mmidb_64, wakeman_70]` | Six layouts: BioSemi-64 (GigaDB, generators), LEMON 62, EEGMMIDB 64 (10-10 labels, different from BioSemi), **SSVEP 64 (Neuroscan, with M1/M2, CB1/CB2)**, ds000117 70 | Add `ssvep_64`; name `64` → `biosemi_64` |
| B2 | LEMON "约 215 人" | 215 raw, 212 processed, 3 unusable, 160 selected | — |
| B3 | 41/1152 G1 rejections | Measured on the 11-20 recipe set. Since 11-22 the G1 centering change and tie fix rebuilt the set; the 11-20 set and its code snapshot are kept (`G1_recipes.pre_tie_fix_20261122`) | T0.02 replays **both** sets, each with its own code snapshot |
| B4 | "失败样本不用下一个样本静默替换" | `Simulation_Compose/compose.py::_generate_g1` retries the next random recipe on a G1 QC failure (records `g1_rejected_recipes`, so not silent, but it is a replacement) | WP0 freezes, does not modify; fix belongs to T1.10/R.02. Recorded in the replay report |
| B5 | Localize-MI "现有" | `Dataset/DBSData` (Brainstorm export: 7 subjects, 61 sessions, 256 channels) | Registered by path and README only; data not opened (rule 5) |
| B6 | T0.07 "映射的面积与方向一致" | All current heads are fsaverage, so fsaverage5→native is the identity | Test runs (trivially) on fsaverage; the real test arrives with a second head. Only other local head: Brainstorm ICBM152 FEM (`Dataset/BrainModel`, 5k/10k/75k, not fsaverage5) |
| B7 | Second template head for the small forward loop (P0B) | None downloadable without your approval; ICBM152 needs a cortex→fsaverage5 map | P0B loop = fsaverage with conductivity, electrode-jitter and coregistration variants (no second head) |

## C. Smaller points

- **Window counts are not subjects.** Already stated in §6; the stats cache stores per-subject summaries so every comparison uses subjects as units (sims: independent ancestors).
- **W1 denominator floors.** The plan asks for absolute floors but gives none. Proposed floors are written per statistic in `acceptance.json` (e.g. 0.05 for aperiodic exponent, 0.25 dB for alpha peak height).
- **Filtering and slope.** The aperiodic fit (1–45 Hz minus 7–14 Hz) sits against the 1 Hz and 45 Hz filter edges; the fit range is 2–40 Hz in both real and simulated data, which go through the same filters.
- **SSVEP spectral resolution.** Correctly noted (0.2 Hz spacing); the stats use the 5 s epochs (0.2 Hz bins) and known-frequency regression, never 2 s FFTs.
- **ds000117 power.** 16 subjects (14 selected) → ~7 calibration, ~3–4 validation. Gates on evoked statistics will have wide intervals; flagged in acceptance.json.
- **Task sheet vs md.** Consistent except: md WP5 says "P0B 小规模闭环", sheet puts it under T0.07 (P0B) — same thing; sheet T0.06 output `preprocess.py` already exists as `RealEEG/pipeline.py`.
- **Gate order.** Agent rule 3 asks for a stop after P0A; you asked for WP0 then a stop. WP0 is run through (P0A and the WP0 tasks of P0B) with a P0A gate report written on the way; T0.12/T0.13 (WP1/WP2 diagnostics that belong to the P0B gate) are left for after sign-off.
