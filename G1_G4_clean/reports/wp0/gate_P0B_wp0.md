# Gate report P0B, WP0 tasks (T0.05–T0.11), 2026-11-24

The P0B gate (sheet 关卡) also contains T0.12 (WP1 slope decomposition) and T0.13 (WP2 frequency diagnosis). Per your instruction, those were left for after sign-off. The gate as a whole is therefore **not yet complete**.

| Task | Output | Acceptance criterion | Measured | Status |
|---|---|---|---|---|
| T0.05 load data, manifest | `RealEEG/loaders.py`; `reports/wp0/data_inventory.md` | one loader reads all; event counts match the official descriptions | See below | 待验收 |
| T0.06 per-task profiles | `profiles.yaml`; `RealEEG/pipeline.py` (real); `wp0/sim_preprocess.py` (simulated) | real and simulated share reference, filter, channels and metrics; no target-removing ICA on simulated data | See below | 待验收 |
| T0.07 leadfields and small forward loop | `Dataset/RealEEG/leadfields/`, `leadfield_bank/`; `reports/wp0/forward_loop.md` | analytic and interchange tests; map area and normals; legal electrodes | See below | 待验收 |
| T0.08 statistics | `stats/`; `Dataset/RealEEG/stats_cache/` | unit tests pass; real statistics cached | See below | 待验收 |
| T0.09 divergence measures | `divergence/` | direction correct on known cases; C2ST ≈ 0.5 for one distribution | See below | 待验收 |
| T0.10 real-vs-real baseline and rules | `baseline_real_vs_real.json`; `acceptance.json` | threshold table finalized and frozen | See below | 待验收 (frozen 2026-11-24) |
| T0.11 current-version baseline | `reports/baseline_P0.md` | frozen rules give results with intervals; production mix and equal weight reported separately | See below | 待验收 |

**T0.05 load data, manifest.**
- Five datasets read through the same loader and pipeline.
- Window and trial counts match the published designs, with 3 LEMON and 7 EEGMMIDB exceptions. All exceptions are short or irregular distributed recordings.

**T0.06 per-task profiles.**
- Same view, reference and filter on both sides; simulated data get no ICA.
- The Localize-MI profile is defined, but its data were not opened.

**T0.07 leadfields and small forward loop.**
- Analytic sphere check: RDM ≤ 0.019 and MAG 0.95–0.98.
- MNE vs OpenMEEG (`Gain_20k_FS`) column r = 0.98.
- 7 variants (conductivity, jitter, coregistration) all legal: on the scalp, none inside the skull, displacement ≤ 10 mm.
- The map is the identity (only fsaverage heads).
- Not done:
  - Helmholtz reciprocity (OpenMEEG not installed).
  - A second template head (none local without a download).
  - LEMON digitized positions are not used (see the report).

**T0.08 statistics.**
- 10/10 new unit tests pass.
- Cache built for calibration + validation subjects: GigaDB 33, LEMON 120, EEGMMIDB 53, SSVEP 21, ds000117 11.
- Test subjects are refused by code.
- SSVEP apparent latency is 135–153 ms, consistent with the benchmark paper.

**T0.09 divergence measures.**
- Tests pass: W1/MMD/energy/SPD increase with shift, and C2ST AUC is 0.5 ± 0.08 on one distribution.
- Not implemented: the embedding distance (no pretrained encoder; auxiliary in the plan).

**T0.10 real-vs-real baseline and rules.**
- Real-vs-real within datasets, calibration halves × 20: W1 0.06–0.28 IQR units; C2ST AUC 0.42–0.52.
- Between datasets (spectral statistics only): up to 1.17.
- `acceptance.json` is **frozen** (2026-11-24, signed off as proposed; `rules_sha256` d639af12…): validation gates; coverage ≥ 90 % plus a binomial bound; gap ≤ 3 × max(real-vs-real, 0.1) on 4 core statistics per ongoing dataset plus event/evoked cores; small-n strata report only.

**T0.11 current-version baseline.**
- 800 simulated samples (G1 + 7 G-Compose families × 100), 0 failures. Production mix and equal weight are reported separately.
- Coverage passes 17–18 of 19 statistics.
- The core gap fails everywhere for the aperiodic exponent (sim 0.3–0.9 vs real 1.2–1.3).
- C2ST AUC 0.97–1.00.

## Gate checks (agent's view)

- **Measures reliable, denominators complete:**
  - Every subject that was processed and assigned to calibration or validation is in the cache (0 errors).
  - Every simulated failure is counted (0 of 800).
  - The G1 replay counts all 1,152 recipes per set.
- **Thresholds and test lists frozen: yes.** `acceptance.json` frozen 2026-11-24; test-list and split-manifest hashes are inside it.
- **Causes of the flat slope and the low frequency located: not yet.** These are T0.12 and T0.13. The baseline establishes the size of the slope gap per dataset and confirms the low NMM dominant frequencies (G2 2.0 Hz, G3 2.25 Hz).

## Decisions requested at this gate

1. ~~Freeze `acceptance.json` as proposed, or amend it.~~ **Decided 2026-11-24: frozen as proposed.** Points that were weighed:
   - the core statistics chosen;
   - the gap floor 0.1;
   - "report only" below n = 10, which applies to ds000117 (4 validation subjects) and SSVEP (9).
2. ~~Test subjects touched in preprocessing~~ **Decided 2026-11-25: the 6 subjects stay in test** (reasons in `gate_P0A.md`).
3. **Whether to proceed to T0.12/T0.13** and then P1.
4. **Optional installs or downloads that WP0 skipped:**
   - OpenMEEG, for the reciprocity test and BEM cross-check;
   - a second template head or the LEMON MRIs (WP5);
   - a pretrained EEG encoder (embedding distance).
