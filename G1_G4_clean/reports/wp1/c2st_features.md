# C2ST features re-reported (next-step 10, 2026-11-30)

**Calibration subjects only.** The simulated rows are the P1 look-4 run (`p1_ongoing_gate_r4`, projected through calibration views). The real rows are calibration windows (30 per subject). No validation value was read. Script: `python -m wp1.c2st_features`; output: `c2st_features.json`.

The C2ST is report-only (v4 and the v5 proposal). This re-report says what it separates on, to steer P2.

## AUC, and what each feature group carries

| Dataset (calibration n) | AUC, production mix [95 %] | without G1 | without spectral | without eigen | without correlation |
|---|---|---|---|---|---|
| GigaDB (22) | 0.979 [0.967, 0.988] | 0.970 | 0.968 | 0.936 | 0.945 |
| LEMON (80) | 0.973 [0.963, 0.983] | 0.972 | 0.956 | 0.946 | 0.947 |
| EEGMMIDB (35) | 0.957 [0.941, 0.970] | 0.965 | 0.933 | 0.916 | 0.911 |

The look-4 validation AUCs were 0.93, 0.97 and 0.95, so calibration tells the same story.

**Reading:**
- **Spatial features carry the separation.** Removing the spectral group costs only 0.01–0.02 AUC. Removing the eigen or the correlation group costs 0.03–0.05 each.
- **The two spatial groups are redundant.** With either one removed the AUC stays ≥ 0.91, because both describe the same spatial covariance.
- **G1 is not the cause.** Removing it from the mix changes the AUC by at most 0.01.

## Which features, and in which direction

Logistic weights are on features standardized by the calibration windows. A positive weight means a higher value looks simulated. These are the largest weights:

| GigaDB | LEMON | EEGMMIDB |
|---|---|---|
| eig_1 +6.7 | corr_80_120mm −3.8 | corr_40_80mm +5.7 |
| corr_80_120mm −5.1 | corr_40_80mm +3.7 | eig_1 +5.3 |
| corr_40_80mm +4.0 | eig_1 +2.8 | corr_80_120mm −4.3 |
| corr_0_40mm −2.4 | eig_3 −1.9 | corr_0_40mm −3.0 |

The same three features lead in every dataset. **The consistent signature: given the other features, simulated correlation falls more steeply between 40–80 mm and 80–120 mm than real correlation does, and λ1 takes a larger share.** This is the shape of the spatial covariance, not its level.

The per-feature level differences, (median_sim − median_real) / IQR_real, are what a single statistic would see. Their direction depends on the dataset (layout and channel count):
- **GigaDB:** corr_0_40mm +1.25, corr_40_80mm +1.16, corr_120_1000mm −0.99, eig_8–10 −0.8 to −0.96. Simulation is too smooth: too much short-range correlation and too little high-rank tail.
- **EEGMMIDB:** the same pattern, weaker: corr_0_40mm +0.71, eig_10 −0.59.
- **LEMON:** the opposite at short range. corr_0_40mm −0.86, corr_80_120mm −1.21, corr_120_1000mm +1.04, eig_4–7 +0.9. Simulation is less smooth than LEMON's dense, digitized montage.

## For P2

- The spatial-content tasks (T2.01, T2.06, T2.07–T2.09) and the multiscale G-Compose merge (T2.04/T2.05) target the right thing. The thing to fix is the distance profile of correlation and the eigen spectrum, not the spectra.
- **The no-worsening rule alone won't catch this.** A change can improve one dataset's correlation level and worsen another's, because the level errors have opposite signs (GigaDB/EEGMMIDB vs LEMON). The multivariate weights above are the cross-dataset check worth tracking at each calibration step.
