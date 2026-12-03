# Frequency diagnosis of the slot time courses (T0.13, 2026-11-25)

**Question (plan gap #4):** why the G2/G3 dominant frequency is about 2 Hz. The T0.11 values were G2 2.0 Hz, G3 2.25 Hz and G4 8.75 Hz.

**How it was measured:**
- **Code and output:** `python -m wp0.t013_freq` writes `reports/wp0/freq_diagnosis.json`.
- **What was measured:** the three G-Compose libraries as stored (`compose_cache/timecourses/*.npz`, 128 Hz), plus 300 slot time courses re-drawn with `Composer._slot_timecourse`, which is exactly what production uses.
- **Descriptors, kept side by side** (the plan says not to replace one with another):
  - Welch peak before and after removing the mean;
  - the peak above the aperiodic fit, with its height in dB;
  - spectral centroid;
  - band fractions;
  - aperiodic exponent;
  - FWHM of the largest deflection;
  - envelope duty cycle (the fraction of time the envelope is above half its maximum).

## Result: three separate causes, none of them a DC offset

| Stratum | n | Peak (Hz) | Peak above aperiodic (Hz, dB) | Centroid (Hz) | δ fraction | Exponent | Duty | Peak < 3 Hz |
|---|---|---|---|---|---|---|---|---|
| G2 clip (1 s) | 256 | 2.0 | 16, +9 | 4.2 | 0.53 | 3.7 | 0.12 | 69 % |
| G2 as used (embedded in 2 s) | 256 | 2.0 | 15, +9 | 4.4 | 0.49 | 3.7 | 0.06 | 52 % |
| G3 `spike_jr`, active region | 2 | 2.1 | 16, +8 | 4.8 | 0.50 | 3.3 | 0.06 | 100 % |
| G3 `alpha_jr`, active region | 2 | 2.6 | 12.6, +7 | 4.9 | 0.52 | 2.8 | 0.20 | 100 % |
| G3 `alpha_jr`, other 77 regions | 154 | 1.75 | 11.9, +7 | 4.6 | 0.61 | 2.6 | 0.15 | 94 % |
| G3 `resting_jr` / `spike_jr`, other regions | 308 | 2.5–2.75 | 15, +6 | 8.6 | 0.32 | 1.65 | 0.17 | ~60 % |
| G4, all regions | 1,248 | 8.75 | 10, **+28** | 9.5 | 0.01 | 1.9 | 0.38 | 19 % |
| **Slots as drawn by G-Compose** | | | | | | | | |
| G2 (35 % of slots) | 104 | 2.0 | 15, +9 | 4.4 | 0.50 | 3.7 | 0.06 | 59 % |
| G3 (32 %) | 96 | 3.0 | 14, +6 | 7.9 | 0.34 | 1.7 | 0.24 | 45 % |
| G4 (33 %) | 100 | 9.0 | 10, +23 | 9.7 | 0.01 | 1.7 | 0.50 | 13 % |

G3 values are medians over the 10 s recordings (0.25 Hz resolution); the 2 s windows give the same picture (JSON).

1. **G2 is transients, not rhythm.** Every G2 clip is a single spike and slow wave:
   - FWHM 47 ms, envelope above half its maximum only 6–12 % of the time;
   - spectral exponent 3.7, so the spectrum is low-pass.

   The Welch argmax of an isolated transient falls in the lowest resolvable bin. `dominant_frequency` uses 1 s segments, so 2 Hz is simply the lowest bin. "2 Hz" is therefore not a slow oscillation but a frequency that is undefined for this content. The cause is the measure applied to the wrong sub-task: the plan restricts frequency descriptors to oscillatory sub-tasks and gives spikes their own width and envelope metrics (WP2).

2. **G3's `alpha_candidate` preset makes no alpha.** Its own registry entry says "candidate; actual frequency and waveform require measurement". Measured:
   - the active region peaks at 2.6 Hz, with 52 % of power in delta;
   - the alpha bump is only +7 dB, at 12.6 Hz;
   - through coupling 0.8, the delta spreads to the other 77 regions (61 % delta, peak 1.75 Hz).

   This is a parameter-regime error in one preset, not a property of JR.

3. **G3 slots are mostly aperiodic noise read by an argmax.**
   - G-Compose draws a region uniformly from 78, so 77/78 of G3 slots are a non-active region.
   - In the `resting_jr` and `spike_jr` recordings those regions are noise-driven: exponent 1.6–1.7, centroid 8.6 Hz, nearly equal θ/α/β fractions (~0.17–0.18), and only a +6 dB bump.
   - On a 1/f spectrum the Welch argmax lands at 1–3 Hz while the power is spread to 8–9 Hz on average.

   So the low "dominant frequency" here comes from the descriptor (argmax on an aperiodic spectrum at 1 Hz resolution) plus the uniform region draw. The dynamics are not slow.

**Not a cause:**
- **DC offset.** The JR outputs carry large offsets (mean/SD ≈ 3), and without de-meaning the 2 s windows peak at 1 Hz. But G-Compose's `dominant_frequency` uses `detrend='constant'` and `unit_power` removes the mean, so production is unaffected.
- **Resampling.** The libraries were resampled once from 500 Hz (G2, G3) or 256 Hz (G4) with `resample_poly` before any window was cut.

**G4 is the opposite problem.**
- **Too periodic:** the peak sits 23–28 dB above the aperiodic fit of the single region. For comparison, the real sensor-level alpha peak (median channel spectrum) has validation medians of 6.5 dB (EEGMMIDB), 7.2 dB (GigaDB) and 9.3 dB (LEMON), from `baseline_P0.json`. Sensor mixing lowers prominence, so the two are not directly equal, but a 15–20 dB excess is far outside that.
- **Mixed draws:** 4 of the 16 draws are slow (per-draw medians 1.0–1.25 Hz), and the rest are 6–12.5 Hz limit cycles. This is gap #4's limit-cycle finding, now quantified per draw.

## What it means for the next phases

| Cause | Where it is fixed | Not to do |
|---|---|---|
| G2 transients measured with a rhythm descriptor | WP2: frequency descriptors only for oscillatory sub-tasks; spikes get width/envelope metrics | Do not "speed up" spikes to raise a meaningless peak frequency |
| `alpha_candidate` produces delta | WP2/WP7: re-tune or drop the preset; measure every preset before it enters a library | Do not keep a preset whose measured band contradicts its name |
| Uniform region draw from G3 recordings | WP2: draw from the regions that carry the intended state, and record it | — |
| Argmax on aperiodic spectra | Keep peak, periodic peak and centroid side by side (as here); gate on the periodic peak | Do not replace the dominant frequency with the centroid |
| G4 limit cycles (+28 dB) and slow draws | WP2/WP7: prominence ≤ 2 × real 99th percentile (sheet threshold T2.05/T2.11) | Do not forbid limit cycles outright |

Nothing was changed in the generators or the libraries for this diagnosis.
