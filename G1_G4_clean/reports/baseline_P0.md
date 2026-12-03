# Current-version baseline against the real yardstick (T0.11, 2026-11-24)

How it was produced:
- **Code:** `python -m wp0.baseline_sims --n 100` → `python -m wp0.baseline_report`. Numbers are in [wp0/baseline_P0.json](wp0/baseline_P0.json).
- **Version:** [version_manifest.json](../version_manifest.json). Generators are unchanged since T0.01.
- **Rules:** [acceptance.json](../acceptance.json), status **frozen** (signed off 2026-11-24, as proposed).
  - Gates use **validation** subjects: GigaDB 11, LEMON 40, EEGMMIDB baseline 18.
  - Real-vs-real baselines use calibration subjects: [baseline_real_vs_real.json](../baseline_real_vs_real.json).

## What was compared

- **Families:** G1 (100 recipes drawn from the current 1,152-recipe set) and the 7 G-Compose families (100 samples each, seed 2026). 800 samples, 0 failures.
- **Production mix:** G-Compose `families` shares. **Equal weight:** the 8 families weighted equally. The two are reported separately.
- **Observation view:**
  - Each sample's own sources are projected through the view of a random calibration subject of each ongoing dataset: kept channels, bridged groups averaged, average reference.
  - Noise follows the generator's own production rule on that view: iid white, active_rms, its requested SNR.
  - Then the 1–45 Hz filter is applied, with no ICA.
- **Statistics:** 19 ongoing statistics per 2 s window (`stats/ongoing.py`). Amplitude (`rms_uv`) is excluded because these generators are in relative units.
- **Not compared, with reasons:**
  - **evoked_avg:** no current generator produces trial averages (plan_review A7).
  - **event statistics:** ERD and SSVEP need task structure (rest vs task trials, a known stimulus frequency) that no current family has.
  - **G2, G3, G4 as standalone generators:** they enter only through G-Compose slots (see Limits).

## Results

Core statistics (plan: gap gate on a few statistics, 3 × the real-vs-real median, at least 0.3). Each cell gives the W1 gap in real-IQR units, then the tolerance. The production mix is shown; the other families are in the JSON.

| Dataset | Aperiodic exponent | Alpha peak (dB) | λ1 share | Correlation at 40–80 mm | Grouped C2ST AUC (95 % CI) |
|---|---|---|---|---|---|
| GigaDB | **1.26** / 0.57 | 0.47 / 0.63 | **0.75** / 0.36 | **0.57** / 0.47 | 0.991 (0.974–1.000) |
| LEMON | **1.30** / 0.35 | **0.68** / 0.30 | **1.16** / 0.30 | **3.27** / 0.41 | 0.996 (0.995–0.998) |
| EEGMMIDB | **1.51** / 0.58 | **0.41** / 0.31 | **0.62** / 0.52 | **0.68** / 0.63 | 0.994 (0.987–0.998) |

Bold marks a failed gate. Coverage (≥ 90 % of validation subjects inside the simulated 2.5–97.5 % range) passes 17–18 of 19 statistics for the production mix in every dataset. Only the higher eigenvalue shares (λ3–λ10) and, in LEMON, the alpha band fraction fail coverage.

By family (aperiodic exponent, simulated vs real median):

| Family | GigaDB | LEMON | EEGMMIDB | Core gaps passed (of 4 × 3) | AUC range |
|---|---|---|---|---|---|
| G1 | 0.28 vs 1.16 | 0.30 vs 1.32 | 0.30 vs 1.19 | 1 | 0.999–1.000 |
| compose_full | 0.87 | 0.84 | 0.88 | 2 | 0.971–0.994 |
| compose_indep | 0.85 | 0.86 | 0.85 | 1 | 0.972–0.992 |
| background_only | 0.73 | 0.76 | 0.74 | 4 | 0.998–0.999 |
| local_only | 0.80 | 0.83 | 0.81 | 1 | 0.995–1.000 |
| sharp_background | 0.85 | 0.90 | 0.90 | 1 | 0.992–0.997 |
| irregular_local | 0.92 | 0.92 | 0.92 | 2 | 0.965–0.982 |
| inverted_scale | 0.83 | 0.84 | 0.81 | 2 | 0.983–0.997 |

**Reading.**
1. **Coverage is easy and uninformative here.** The simulated distributions are wide, so almost every real subject falls inside them. That is the outcome the plan anticipated when it said "仿真更宽可以接受". The gap gate and the C2ST carry the information.
2. **Every family fails the aperiodic-exponent gate in every dataset.** Simulated sensor spectra are flatter:
   - G1: exponent 0.3, white-noise dominated;
   - G-Compose: 0.73–0.92;
   - real data: 1.16–1.32.

   This reproduces the G-Compose 5.4 finding on GigaDB (0.41–0.96 vs 1.27) on two more datasets, through each dataset's own layout and preprocessing. It is gap #2 of the plan, and T0.12 is the step that locates its source.
3. **Spatial structure is off too.** λ1 is too large for `local_only` and `sharp_background`. LEMON's 40–80 mm correlation is far above the simulated range; LEMON's real-vs-real spread is narrow, so the gap in IQR units is large.
4. **The few passes are the alpha peak in GigaDB (every family) and λ1 or alpha in EEGMMIDB for some G-Compose families.** No family passes any core gate in LEMON.
5. **A classifier separates every family from real windows almost perfectly** (AUC 0.97–1.00). It leans mostly on eigenvalue shares and distance-binned correlations.

## Design-review numbers re-checked

| Claim (G1–G4 review, 11-22) | Re-measured | Comment |
|---|---|---|
| G1: ~72 % of draws stationary | Current 1,152 recipes: 60.9 % stationary only; 24.6 % contain an event family (`erp`, `spike`, `gaussian_pulse`); 4.0 % ERSP; 10.6 % random bursts | The review counted per patch draw; this counts per recipe, where one event patch makes the recipe eventful. Both say most G1 samples carry no event. |
| G4 peak ≈ 14,000 × the median spectrum | G-Compose G4 library (16 draws × 78 regions): peak/median 6,235 (median), 48,271 (p90) | Same order of magnitude: limit cycles. |
| G2/G3 dominant frequency ~2 Hz | G2 2.0 Hz (centroid 4.2), G3 2.25 Hz (centroid 8.4), G4 8.75 Hz | Confirmed. The centroid differs from the peak, so T0.13 keeps both descriptors. |

## Limits of this baseline

- **G2, G3 and G4 standalone are not run.**
  - G2's production clips are 1 s at 500 Hz, which does not fit the 2 s window.
  - No G3/G4 ESI bank is on disk: the G4 library is 16 draws, G3 is 6 TVB runs.
  - All three enter here through G-Compose slots, with G-Compose's spatial model rather than their own region views.
- **Filtering:** simulated windows are 2 s and filtered with reflect padding; real windows were filtered on the long record (profiles.yaml). The 2–40 Hz aperiodic fit is insensitive to this.
- **Units:** relative only, so no µV comparison yet (WP4).
- **Rules:** `acceptance.json` was frozen on 2026-11-24 without amendment, so the verdicts above stand as the P0 baseline.
