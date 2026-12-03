# T1.02 Evoked gate rules: draft for review (2026-11-28)

> **Superseded the same day.** The owner approved the draft with four changes. The final rules are in `acceptance-v4.json`, the results in `t102_evoked_avg.md`, and the dry run below is the pre-fix state.

**Status: draft, not frozen.**
- `acceptance-v4.json` is a proposal (`frozen: false`, hash e734aab0…), built by `python -m wp0.acceptance_v4`. Change log: `reports/wp0/acceptance_v4_changelog.json`.
- v3 stays frozen and unchanged (hash re-checked, 82abbcf5…). v4 copies everything from v3, fills in the evoked part of `pending.event_and_evoked`, and leaves SSVEP pending (T2.03).
- The evoked scale S comes from the 7 calibration subjects only. No validation or test value was read.

## Proposed rules (recommended answer to each open decision)

### 1. Statistics and classes (decision 1)

| Class | Statistics | Rules |
|---|---|---|
| Core, residual | RMS–N slope, baseline ratio (average / single trial), ± residual spectral exponent | v3 position (≤ 0.5 S), width (95 % bootstrap interval not entirely below 0.75 or above 3.0) and coverage |
| Core, signal | ± residual / evoked, GFP peak / baseline | v3 position and coverage. Width fails only if it lies entirely below 0.75; the 3.0 upper bound is report-only |
| Report-only | GFP peak latency (a design prior of 50–600 ms, not fitted to faces), topographic components (discrete: 2 or 3), RMS curve, ± exchangeability and common-drift checks (plan section 3.1), the production config judged on the 4 validation subjects directly, per-fold SNR stability | Reported, never counted |
| Pending (WP4) | GFP peak (µV) | Never counted as passed |

The three residual statistics and RMS–N are the ones the sheet's acceptance criterion names.

**Why the signal class has no upper width bound:** these statistics follow the single-trial SNR and N. The reference is one face paradigm in 11 subjects, while the training prior must also cover weaker and stronger responses. **Alternative:** keep the 3.0 bound. Then both signal statistics fail now (widths 5.0 and 6.7), and the SNR prior would have to shrink to the face paradigm.

**Unit and S:**
- One simulated sample is one average, so S is the IQR of single real averages: 21 calibration condition values (7 subjects × 3 conditions).
- A subject's value is the median of its 3 conditions, as for ongoing data.
- An IQR of 7 subject medians would be unstable. For latency it is 11.7 ms against 54.7 ms over the 21 condition values.
- Simulated samples use the real per-condition trial counts (N), because several statistics depend on N.

### 2–3. Folds and fitting (decisions 2 and 3)

- **Folds:** leave-one-subject-out over the 11 usable non-test subjects (k = 11). sub-04 stays excluded by QC.
- **Refitting:** each fold re-chooses the SNR range on its 10 training subjects with the scan rule already fixed in `wp1.evoked_snr_scan`. The SNR range is the only fitted quantity.
- **Cost:**
  - One shared simulated pool: 200 samples per view, 2,200 in all, with SNR on −25…+15 dB.
  - A fold keeps the rows from its training views that fall inside its chosen range, which is an exact uniform draw on that range.
  - Each fold needs at least 1,000 distinct parents, or it is report-only.
- **No self-leakage:** donor residuals come only from the view subject, so a held-out subject's EEG never enters its own fold.
- **Donor banks for the 4 validation subjects** are built at the look, by the same code, and count as part of the look.
- **Aggregation:**
  - Position = |median over subjects of (subject value − its fold's simulated median)| / S.
  - Coverage: at least 9 of 11 subjects inside their fold's simulated 2.5–97.5 %.
  - Width on the folds' pooled rows.
- **Production** keeps the calibration fit (−19…+15 dB). Validation subjects never tune it.
- **T1.02 acceptance:** all 5 core statistics pass, or exactly one fails with a written diagnosis, as in `gates.final_realism`.
- **Alternative:** no refit, judging only the 4 validation subjects. That is simpler, but coverage would rest on 3 of 4 subjects.

### 4. Pre-stimulus activity (decision 4)

Recommended: keep the baseline ratio core and give the target pre-stimulus phase-locked activity, tuned on calibration subjects before the look. The dry run below shows why this matters.

## Dry run on calibration subjects (in-sample, diagnostic, not a look)

This uses the existing scan run, restricted to the chosen −19…+15 dB range (1,359 samples). The real values are the 7 calibration subjects. The numbers are optimistic, because the SNR was fitted on the same subjects.

| Statistic | Class | Position (S) | Width [95 % CI] | Coverage | Draft verdict |
|---|---|---|---|---|---|
| RMS–N slope | residual | 0.33 | 1.08 [0.98, 1.17] | 6/7 (need 6) | pass, thin coverage |
| Baseline ratio | residual | **0.82** | **0.48 [0.45, 0.52]** | 7/7 | **fail** (position, width too narrow) |
| ± residual exponent | residual | **0.73** | 2.08 [1.95, 2.20] | 7/7 | **fail** (position) |
| ± residual / evoked | signal | 0.08 | 6.66 (lower bound only) | 7/7 | pass |
| GFP peak / baseline | signal | 0.44 | 4.95 (lower bound only) | 7/7 | pass, thin position |
| GFP peak latency | report-only | 0.29 | 1.71 | 7/7 | — |

With two core failures, the generator as it stands would fail T1.02 under these rules. Both failures trace to the generator, and both can be fixed on calibration subjects before the look.

- **Baseline ratio:**
  - The simulated value is 0.059, which equals 1/√285, in all three residual routes.
  - The real value is 0.077, and its spread between conditions is twice the simulated spread.
  - Real averages carry phase-locked activity before onset that varies between conditions. The simulated target is exactly zero there, and the ± donor signs remove any shared component from the residual.
  - Proposed fix: a pre-stimulus phase-locked target component, with its amplitude prior fitted to the calibration baseline ratio.
- **± residual exponent:**
  - The real value is 1.47. The simulated values per route are 1.36 for donor residuals, 1.25 for simulated trials and 1.00 for sensor noise.
  - Even the donor route, which is real EEG, falls short. The likely cause is the white instrument noise added to every trial, 10–30 dB below the residual: it flattens the spectrum above about 30 Hz, and measured residuals already contain sensor noise.
  - Proposed fixes, tuned on calibration subjects:
    - no added instrument noise on the donor route;
    - a sensor-noise exponent of 1.5 instead of 1.0;
    - a check of the simulated-trial background.

## What you need to decide

1. Accept the classes, especially the signal class without the 3.0 upper width bound, or keep the bound.
2. Accept leave-one-subject-out with a per-fold SNR refit, or judge the 4 validation subjects only.
3. Accept T1.02 passing with all 5 core statistics, or one failure with a written diagnosis.
4. Approve the two calibration-side fixes: a pre-stimulus target component, and residual noise without double-counted instrument noise. Or demote the baseline ratio to report-only.

## After approval

1. Edit the builder if needed.
2. Make the calibration-side fixes on calibration subjects.
3. Write `wp1.evoked_gate` and test it on calibration-only folds.
4. Freeze v4.
5. Run the single full P1 gate look: the v3 ongoing rules plus the v4 evoked rules.
