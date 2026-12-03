# Slope diagnosis: where the flat aperiodic slope comes from (T0.12, 2026-11-25)

**Question (plan gap #2).** Simulated sensor spectra are flatter than real ones. In T0.11, simulated exponents were 0.3–0.9 against real 1.16–1.32.

**Design.** The T0.11 baseline was re-run with only the sensor-side nuisance changed:
- same 8 families (100 samples each, seed 2026);
- same observation views (a random calibration subject per dataset, kept channels, average reference, 1–45 Hz, no ICA);
- same validation subjects as the yardstick (GigaDB 11, LEMON 40, EEGMMIDB 18).

**Separate check.** A component decomposition gives the exponent of each part on its own: 30 samples per family, same views.

**Code and outputs:**
- `wp0/t012_noise.py` → `Dataset/RealEEG/stats_cache/t012/samples.json`, `filter_check.json`
- `wp0/t012_components.py` → `components.json`
- `wp0/t012_report.py` → `reports/wp0/t012_noise.json`

**Seeds.** T0.11 seeded its view and noise draws with Python's per-process `hash(family)`, so they cannot be replayed. This run uses a stable CRC32 of the family name. A1 is therefore a statistically equivalent re-draw of T0.11, not a bit-identical one. Its numbers match T0.11 (exponent 0.83–0.85 vs 0.81–0.88 for the production mix).

| Condition | Sensor-side nuisance |
|---|---|
| A1 production | iid white at the requested SNR (active_rms, legacy window) |
| A2 clean | none |
| A3 | simulated brain background (G-Compose `background` ranges, LBO field) through the view's leadfield at the requested SNR, + instrument white at −20 dB |
| A4 | measured donor: a good 2 s window of the view subject's own cleaned recording (calibration split) at the requested SNR |
| A5 | A3 with the background exponent range +0.4 (sensitivity only) |
| A6 | A3 with alpha 5–15 dB, probability 0.9 (sensitivity only) |

## 1. Component by component: the clean signal is too steep, the white noise makes it flat

Medians over 30 samples × 3 views. The exponent is identical across the three layouts to ±0.03.

| Family | Background | Local slots | Vertex residual | Clean total | White noise (power share) | Noisy total (A1) |
|---|---|---|---|---|---|---|
| G1 | 1.25 (G1 bg, 1 % of power) | foreground 1.57 | — | 1.39 | 0.00 (18 %) | **0.41** |
| compose_full | 1.37 | 2.78 | 0.0 (≈ 0 % at sensors) | 1.64 | 0.00 (14 %) | **0.92** |
| background_only | 1.36 | — | 0.0 | 1.36 | 0.00 (11 %) | **0.74** |
| local_only | — | 2.95 | 0.0 | 2.81 | 0.00 (27 %) | **0.95** |
| sharp_background | 1.13 | 2.70 | 0.0 | 1.74 | 0.00 (16 %) | **0.83** |

The other three G-Compose families sit within these ranges.

- **The source side is not flat.** Every clean signal is at or above the real range:
  - background 1.13–1.37;
  - local slots 2.3–2.95, made steep by spike transients (T0.13);
  - clean totals 1.36–2.81.
- **The white sensor noise causes the flat slope.** Its exponent is 0. At the drawn SNRs it carries a median 11–27 % of the sensor power, and at high frequencies it dominates. That pulls the 2–40 Hz fit down to 0.4–0.95.
- **The vertex residual plays no role.** It is −20 dB at the source and white over vertices, so it largely cancels at the sensors.

## 2. Noise conditions (production mix, validation subjects)

Each cell gives the simulated median, then the distance from the real median in real-IQR units; ✓ marks a distance ≤ 0.5 IQR, a descriptive mark only. Real median / IQR: exponent 1.16 / 0.33 (GigaDB), 1.32 / 0.40 (LEMON), 1.19 / 0.29 (EEGMMIDB).

| Condition | Aperiodic exponent (G / L / E) | Alpha peak dB (G / L / E) | λ2–5 share (G / L / E) | corr 0–40 mm (G / L / E) | 30–45 Hz share (G / L / E) | C2ST AUC (G / L / E) |
|---|---|---|---|---|---|---|
| A1 production | 0.83: 1.00 / 1.22 / 1.18 | 3.6: 0.57 / 0.76 / 0.46✓ | 0.22: 1.72 / 2.19 / 2.06 | 0.58–0.63: 0.22✓ / 4.18 / 0.05✓ | 0.12: 1.79 / 3.08 / 2.11 | 0.995 / 0.996 / 0.996 |
| A2 clean | 1.62: 1.40 / 0.78 / 1.41 | 7.0–7.4: ✓ ✓ ✓ | 0.32: 0.52 / 1.08 / 0.94 | 0.85: 1.13 / 0.80 / 1.03 | 0.026: 0.81 / 0.18✓ / 0.79 | 0.996 / 0.997 / 0.999 |
| **A3 brain background** | **1.33: 0.51 / 0.05✓ / 0.52** | 5.9: ✓ ✓ ✓ | **0.39–0.40: ✓ ✓ ✓** | 0.84: 1.08 / 0.55 / 0.98 | **0.044: ✓ ✓ ✓** | 0.998 / 0.994 / 0.998 |
| A4 measured donor | 1.29–1.42: 0.39✓ / 0.22✓ / 0.78 | 5.9–7.7: ✓ ✓ ✓ | 0.39–0.41: ✓ ✓ ✓ | 0.78–0.84: 0.84 / 0.58 / 0.84 | 0.03–0.04: ✓ ✓ 0.59 | **0.78 / 0.86 / 0.92** |
| A5 (A3, exponent +0.4) | 1.47–1.52: 1.10 / 0.38✓ / 1.05 | ✓ ✓ ✓ | ✓ ✓ ✓ (G 0.41) | 0.84: 1.07 / 0.53 / 0.98 | 0.03: 0.73 / ✓ / 0.64 | 0.996 / 0.996 / 0.999 |
| A6 (A3, alpha up) | 1.35–1.38: 0.59 / 0.15✓ / 0.57 | 7.7–8.0: ✓ ✓ ✓ | 0.39–0.41: 0.60 / ✓ / ✓ | 0.84: 1.08 / 0.56 / 0.98 | ✓ ✓ ✓ | 0.996 / 0.996 / 1.000 |

G = GigaDB, L = LEMON, E = EEGMMIDB. Per-family values, λ1–λ10 and all correlation bins are in the JSON.

**Which gaps close under which condition:**
1. **Aperiodic exponent.**
   - Closes or nearly closes once the white noise is replaced by brain background (A3: 1.33, within 0.05–0.52 IQR) or by a measured donor (A4).
   - Without any nuisance it overshoots to 1.62, because local slots are steep.
   - Raising the background exponent (A5) moves it *away* from real data.

   This is the plan's warning confirmed: making the source 1/f steeper to compensate for a wrong noise model would be the wrong fix.
2. **30–45 Hz share** (0.12 vs real 0.03–0.055). Same cause, white noise; it closes in A3 and A4.
3. **λ2–5 share** (0.22 vs real 0.36–0.43). White noise spreads power over all eigenvalues. It closes under A3 and A4 in all three datasets.
4. **Alpha peak.** White noise lowers it (A1 3.6 dB vs real 6.5–9.3 dB). It is within half an IQR in every other condition, and the real IQR is wide (6–7 dB). A6 brings the median to 7.7–8.0 dB.
5. **corr 0–40 mm: not closed by any noise condition.**
   - The simulated value is 0.84–0.85 against real 0.57 (GigaDB), 0.81 (LEMON) and 0.64 (EEGMMIDB). White noise only lowers it by adding uncorrelated power.
   - It is the classifier's top feature in A2, A3, A5 and A6.
   - The remaining gap is spatial. The clean signal already has it (A2 0.85), and no noise condition removes it, so the evidence points to the source field rather than the noise. A likely contributor is the smooth LBO background (β 1–4, ℓ0 20–80 mm), which gives near-uniform local correlation, while real data vary widely across subjects and datasets. This was not isolated by a separate run.
   - Candidates: the background spatial spectrum (T1.08 range), local spatial structure (WP3), and residual instrument or artifact noise that real data carry (T1.06).
6. **Grouped C2ST.** Only the measured donor lowers the AUC (0.78–0.92), because it injects real data. Every fully simulated condition stays at 0.99–1.00, carried by distance-binned correlations.

## 3. Filtering check (10 s vs 2 s windows)

Method: 20 samples per G-Compose family generated at 10 s, conditions A1 and A3, all three views. Each sample was filtered two ways:
- **"long":** filter the 10 s record, then crop the middle 2 s (as the real data);
- **"short":** crop the middle 2 s, then filter with reflect padding (as T0.11).

Median short − long differences:
- aperiodic exponent −0.0002 (90th percentile |Δ| 0.004);
- delta fraction +0.001 (0.015);
- alpha peak +0.001 dB (0.02).

Short-window filtering does not contribute to any gap.

## 4. Conclusion

- **The flat slope comes from the production sensor noise model**, iid white at the drawn SNR. The source spectra are not too flat; the clean signal is if anything too steep (local slots 2.3–2.95).
- **Replacing the white noise with a structured brain-like nuisance closes the exponent, 30–45 Hz and λ2–5 gaps.** Under T1.04 this is a role change: the background becomes part of the target, and the noise becomes instrument noise at −20 dB.
- **corr 0–40 mm is the gap that remains.** Its source is spatial (field smoothness), not the noise.

## 5. What WP1 does with this

- **T1.04 (ongoing):**
  - all simulated brain is target;
  - the only sensor noise is instrument white at −20 dB (power share about 1 % instead of 11–27 %);
  - no measured donor.

  Removing the white-noise floor alone takes ongoing samples toward A2 (exponent about 1.6, too steep). The balance between background and local slots then decides the exponent.
- **T1.03 (event):** the interference becomes brain background or a measured donor plus instrument noise. White noise is never the only nuisance except in the 10 % "none" branch.
- **T1.08 (calibration, calibration subjects only):** adjust within the G-Compose `background` block:
  - temporal exponent range;
  - alpha height and probability;
  - LBO spatial range, for corr 0–40 mm.

  The target is the ongoing-path statistics. Not to do: steepen the source exponent to counter the noise (A5 shows that goes the wrong way).

Nothing in the generators was changed for this diagnosis.
