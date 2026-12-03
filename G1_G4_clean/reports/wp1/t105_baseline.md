# T1.05 Baseline and covariance: wired into the task paths (2026-11-29)

**Status: 待验收.**

The three acceptance criteria hold on real generator output from calibration subjects:
- event baselines contain no target event;
- evoked_avg baselines are averaged over the same N trials;
- covariance roles are correct.

No stored 2 s window changed. Every baseline uses its own random stream, and the check confirms bit-identical windows in all 588 samples.

## How each task gets its baseline

Plan section 4 allows "an independent event-free segment or an explicit interference-only paired simulation". Each sample records the pairing it used.

| Generator / task | Pairing | What the baseline is |
|---|---|---|
| G-Compose (all families, all tasks) | `sibling_realization` | The same seed and index generated for 4.5 s; the baseline is its first 2 s. Its 0.5 s guard and its own window are discarded. `adapters.compose_sibling_check` requires every drawn parameter to match the window's. With scale–frequency coupling, a slot's σ, its footprint and its lobe centres follow the dominant frequency of its own time-course segment; they are treated as realized, while σ0, κ, the jitter, the centre and the shape kind must match. |
| G1, ongoing | `fresh_realization` | A fresh realization of the same recipe (owner, 2026-11-29). See below. |
| G1, event | `g1_joint_background` | G1's own 2 s baseline background, generated jointly with and immediately before the window background (same field, same gain). It is obtained by asking G1 for its source components; the G1 outputs are bit-identical (checked, no G1 file edited). It has no guard; the waiver is recorded. |
| evoked_avg | `averaged_trials` | N fresh trials of every window mechanism, with the same gains, averaged: donor epochs not used in the window (0 shared), the same LBO process and α topography, or the same coloured-noise exponent. The preceding-event overlap is left out and recorded (`event_locked_excluded`); see the protocol assumption below. |
| Sensor mechanisms (all tasks) | — | Fresh draws of the same process with the same gain: instrument noise, a different donor window and a different artifact window of the same subject. |

`attach_baseline` enforces the contract on every baseline:
- 2 s, never looped;
- a guard, or a waiver allowed only for the G1 joint background; no time axis only for an independent realization;
- no target in event and evoked_avg baselines;
- the same set of mechanisms with the same gains;
- the target present in ongoing baselines;
- for evoked_avg, the same N.

C is optional (`covariance='oas'` etc.). It is derived from the baseline with `covariance_role` set to data for ongoing and noise for event and evoked_avg. The oracle covariance stays `oracle_diagnostic` and is not model-usable.

## G1 in the ongoing task: a fresh realization of the same recipe

G1 generates no foreground (its ongoing rhythm patches) in its own baseline segment, so that segment can't serve as an ongoing baseline. With it, the baseline had 0.34 of the window power and differed from the window by 1.6 IQR in λ2–5 share.

G1's ongoing content is stationary, so an independent 2 s draw of the same recipe is a valid baseline, provided only the random streams change.

**How it works without editing G1:** each G1 recipe carries separate seeds for the spatial, gain, waveform, background and sensor streams. `adapters.g1_fresh_realization`:
- replays the recipe with new waveform, background and sensor seeds, derived from the recipe's own seeds, so the result is reproducible;
- changes the rhythm phases, envelopes and burst timing, the background field and the sensor noise;
- keeps the support, the patch gains (explicit in the recipe), the waveform parameters (bands, frequencies, amplitudes, exponents), the SNR settings and every other recipe field.

**Parameter-identity check, like G-Compose's:**
- G1's manifest for the fresh draw must equal the window's, except for an explicit list of seeds and realized quantities: realized powers and SNRs, the background gain G1 solves for its fixed SNR, and QC metrics.
- The foreground support must be identical.
- Anything else refuses the baseline.
- On 25 ongoing-eligible recipes, every difference fell in that list.

**Refused:** G1 recipes with no background stay refused (owner rule), so they carry no ongoing baseline. In the check, 2 of the 10 parents were refused this way; across the 25 recipes above it was 3.

**Result** (8 parents × 3 views):

| | Before (G1 joint background) | Now (fresh realization) |
|---|---|---|
| Baseline / window sensor power | 0.34 [0.04, 1.07] | 0.97 [0.49, 1.89] |
| Aperiodic exponent, median (absolute) difference / window IQR | +0.16 (0.55) | +0.14 (0.30) |
| Alpha peak (dB) | −0.24 (0.48) | −0.17 (0.22) |
| λ2–5 share | +1.57 (1.64) | +0.15 (0.37) |
| corr 0–40 mm | −1.00 (1.00) | +0.03 (0.12) |

G1 therefore stays in the ongoing task, and the declared-partial-baseline option was removed from the code.

**For T2.01 (owner rule):** the production mix must not let G1's ongoing share fall silently to other families. There are two ways it could:
- the refused no-background recipes;
- G1 ongoing samples being report-only under T1.11.

Either way, the ongoing family weights are renormalized explicitly. This is recorded in the T2.01 row of the task sheet.

## Protocol assumption: the evoked_avg baseline is a rest or inter-block segment

Leaving the stimulus-locked preceding-event overlap out of the 2 s evoked baseline is right only if the baseline stands for a rest or inter-block segment. It is not right if it stands for the trials' own pre-stimulus intervals.
- **Why rest-like:** Wakeman–Henson's interstimulus interval (SOA 3.0–3.4 s, fixation cross 400–600 ms before the face) is too short for a 2 s pre-stimulus segment per trial, so rest-like is the realistic assumption.
- **What a deployed model needs:** N 2 s segments of the same subject recorded at rest or between blocks, without stimuli, averaged like the trials.
- **What it must not get:** the trials' pre-stimulus intervals. They contain the preceding-event response and don't match what the model was trained with.

This is recorded in `Simulation_Common/baseline.py` and `evoked.generate`.

## Check on real output (`python -m wp1.t105_baseline_check --n 10`, calibration subjects; `t105_baseline_check.json`)

| | ongoing | event | evoked_avg |
|---|---|---|---|
| Samples (parents) | 234 (80) | 324 (40) | 30 (30) |
| Window identical with and without the baseline | all | all | all |
| Target in the baseline | yes (required) | none | none |
| Covariance role / model-usable / oracle diagnostic | data / yes / yes | noise / yes / yes | noise / yes / yes |
| C effective rank / (n_ch − 1) | 1.00 | 1.00 | 1.00 |
| Refused | 2 G1 recipes without a background | 0 | 0 |

**Same mechanism, same level**

Each figure is the baseline's power divided by the window's matching power: the median, then the 5–95 % range.
- **Ongoing, G-Compose (7 families):** 0.98 [0.77, 1.33] of the window sensor power. For the four core ongoing statistics, the median paired difference (baseline − window) in units of the window IQR, with the median absolute difference in brackets:
  - aperiodic exponent +0.09 (0.19);
  - alpha peak −0.04 (0.35);
  - λ2–5 share −0.02 (0.54);
  - corr 0–40 mm −0.02 (0.07).

  The absolute spread is the variation between two 2 s draws of the same process. G1 is given in the table above.
- **Event** (against the window interference):
  - simulated brain: 1.01 [0.80, 1.26];
  - measured donor: 1.03 [0.51, 2.42], because real windows of one subject differ in power;
  - none: 1.00 [0.96, 1.05];
  - G1 parents: 1.01 [0.67, 1.39].
- **evoked_avg** (against the window's averaged non-target power):
  - donor: 0.93 [0.72, 1.31];
  - simulated trials: 0.93 [0.76, 1.27];
  - coloured noise: 0.99 [0.90, 1.05].

  Mean single-trial power / baseline power / N = 1.07 [0.89, 1.35], so the baseline carries the 1/N of an N-trial average, not a single trial's power.

## Files

- **Changed:**
  - `Simulation_Common/baseline.py`: pairings (including `fresh_realization`), guard waiver, event-locked exclusion, the protocol assumption, `attach_covariance`.
  - `Simulation_Common/tasks.py`: `ongoing` / `event` baseline arguments, fresh sensor-mechanism draws.
  - `Simulation_Common/evoked.py`: `generate(..., baseline_rng=, covariance=)`, `EpochBank.draw(exclude=)`, same-process LBO trials.
  - `Simulation_Common/adapters.py`: sibling check and components, the G1 replay with its baseline, the G1 fresh realization and its identity check.
- **New:** `wp1/t105_baseline_check.py`; `tests/test_wp1_baseline_paths.py` (8 tests).
- **Not changed:** G1 and G-Compose code and config; the P1 pin. The gate runners (`ongoing_sims`, `evoked_gate`) don't request baselines, so their outputs are unchanged.
- **Not done here:** using baselines in the production task mix (T2.01).
