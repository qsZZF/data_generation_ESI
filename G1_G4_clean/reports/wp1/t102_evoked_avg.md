# T1.02 Trial-averaged (evoked_avg) path (2026-11-27, revised 2026-11-28)

**Status: 进行中, ready for the gate.**
- The generator is built, its fitted ranges come from the 7 Wakeman–Henson calibration subjects, and the gate procedure is written and tested on calibration-only folds.
- The evoked rules are acceptance-v4: approved by the owner on 11-28 with four changes, and frozen before the look.
- Acceptance is decided in the single full-P1 validation look. No validation or test subject was read.

## Generator (`Simulation_Common/evoked.py`)

| Part | Implementation |
|---|---|
| Target | The realized average of N trials, each with its own latency jitter and amplitude, formed exactly in the frequency domain. Jitter widens the target and isn't counted again as interference. N is log-uniform on 20–300, jitter SD 0–20 ms, amplitude CV 0–0.3. |
| ERP source | 1–4 cortical patches (G-Compose footprints, σ 5–30 mm), each with 1–3 Gaussian or Gabor components 50–600 ms after a 0.5 s onset. |
| **Pre-event overlap** (new 11-28) | A second ERP source, the response to a preceding event at lead L 0.3–1.2 s. Its lead is jittered per trial, uniformly over a width of 0.05–0.4 s. Its amplitude relative to the target is a fitted range, and it is averaged exactly (long shifts zero-padded, nothing wraps around). Role `simulated_brain_nuisance`: brain activity in the average, but not the response to this stimulus, so it stays out of the loss. |
| Residual routes | donor_epoch_mean 0.6: real calibration single-trial residuals with balanced ± signs. simulated_trials 0.3: LBO background. sensor_colored 0.1. |
| Instrument noise | Per-trial white noise, 10–30 dB below the residual, on the two simulated routes only. **None on the donor route** (new 11-28), since measured residuals already contain sensor noise. |
| Sensor-coloured exponent | **Uniform 1.24–1.70** (new 11-28; was the point 1.0): the calibration median ± IQR of the real ± residual exponent. |
| Level | Single-trial SNR in the contract peak window. Cov(mean) is the general N⁻² ΣΣ form, beside the iid value. |

The donor-residual fix of 11-27 (balanced ± signs against the 1 − N/M deflation) is unchanged.

## Which mechanism drives the baseline ratio (`wp1.t102_baseline_diag`, calibration only)

The real baseline ratio was 0.077, against 1/√285 = 0.059. On the 21 calibration averages, using the same windows, band and baseline correction as the statistics:

- **The random-sign ± average falls with slope −0.498** (range −0.514 to −0.485) and alternating signs equal random signs (median ratio 1.02). There's no sign of correlated or non-exchangeable residuals.
- **The plain average flattens:**
  - its slope is −0.42 (range −0.52 to −0.31);
  - a floor model a/N + c² fits better than a power law in 14 of 21 averages;
  - the median phase-locked share of the averaged baseline power is 0.47.
- **The pre-onset pattern is locked to a preceding event.**
  - Trials whose preceding interval is longer by 117–133 ms show the pattern earlier by 39–148 ms; the median shift is 0.8 of the interval difference.
  - A component locked to the current onset would not shift at all.
  - In this paradigm the preceding interval (SOA 3.0–3.4 s) contains the fixation-cross onset 400–600 ms before the face.

Conclusion: overlap from a preceding event, smeared by its jittered interval, which is the owner's preferred mechanism. It is implemented with ranges, not a point, so that the baseline ratio's width can open up.

## Fitting (calibration subjects only; `wp1.evoked_gate fit`)

**Method:**
- One pool of 14,000 samples, 2,000 per calibration view, generated with the P1-pinned G-Compose version (`reports/wp1/gcompose_pin.md`).
- In the pool, SNR is uniform on −25…+15 dB, pre-event amplitude uniform on 0…1.5, and N uniform on the real per-condition trial counts (254–295).
- The joint rule was fixed before the pool was scored; it is in the module docstring.
- It chose **SNR −10…+5 dB** and **pre-event amplitude 0.3–1.3**, now in `tasks.yaml`. The SNR range of 11-27 (−19…+15) had been fitted with no pre-event overlap.

**Leave-one-subject-out on the 7 calibration subjects** (`wp1.evoked_gate folds`; the procedure test, not a look):

| Statistic | Class | Position (S) | Width [95 % CI] | Coverage | Result |
|---|---|---|---|---|---|
| RMS–N slope | residual | 0.36 | 1.04 [0.99, 1.09] | 6/7 (need 6) | pass, coverage at its minimum |
| Baseline ratio | residual | 0.20 | 2.59 [2.39, 2.84] | 7/7 | pass (was 0.82 S, width 0.48) |
| ± residual exponent | residual | 0.21 | 1.47 [1.41, 1.53] | 7/7 | pass (was 0.73 S) |
| ± residual / evoked | signal | 0.05 | 3.77 (lower bound only) | 7/7 | pass |
| GFP peak / baseline | signal | 0.22 | 2.39 | 7/7 | pass |
| GFP peak latency | report-only | 0.29 | 1.86 | 7/7 | — |
| Topographic components | report-only | 0.00 | 1.00 | 7/7 | — |

**Folds:**
- Each fold kept 1,362–3,811 rows, all above the 1,000 minimum.
- The chosen SNR ranges vary between −15…+12 and −11…+6 dB, and the amplitude ranges between 0.3–0.6 and 0.2–1.2. With 6 training subjects the fit is loose.
- The donor route's ± residual exponent is now 1.50, against the real 1.47. Before, with added white noise, it was 1.36.

**Expect at the gate:**
- The RMS–N slope is the fragile statistic; "one failure with a written diagnosis" covers it.
- The baseline-ratio width CI reaches 2.84 against the residual class's upper bound of 3.0.

## Not done

- Wiring into the production task mix (T2.01).
- The averaged baseline via T1.05.
- The ERSP separation.
