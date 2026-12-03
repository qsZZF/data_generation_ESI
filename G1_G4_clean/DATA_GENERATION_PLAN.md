# Training data generation plan (2026-11-17)

This file is the current plan for ESI training data across the generator families G1–G5. It replaces the
G1 production settings in [QUALITY_AND_TRAINING_POLICY.md](QUALITY_AND_TRAINING_POLICY.md) (256 Hz, patch
recipes only). Each family's own guide still describes its full interface:
[G1](Simulation_G1/G1_usage_guide.md), [G1 network presets](G1_NETWORK_PRESETS.md),
[G2 banks and periods](Simulation_G2/NMM_bank_usage.md), [unified NMM](NMM_USAGE.md),
[G3](Simulation_G3/README.md), [G4](Simulation_G4/README.md).

**Status.** Configurations and a 128 Hz pilot exist (Section 8). The full recipe sets have not been generated
and no model has been trained on them. The G1 patch source SNR now uses `summed_active` with the whole-cortex
ranges and no second global field (decided 2026-11-17, Section 2.3).

## 1. Settings shared by all families

| Setting | Value | Notes |
|---|---|---|
| Saved sampling rate | **128 Hz** | Nyquist 64 Hz. Halves storage relative to 256 Hz. Generators may integrate or store their native banks at a higher rate; training data is a 128 Hz view |
| Resampling | Whole recording, `resample_poly` with anti-aliasing, before any window is cut | Never resample a cropped window; never upsample a 128 Hz view |
| Event window | 2 s (256 samples) | Recipes generate exactly the saved window, so labels refer to the saved data. Do not crop afterwards; if training needs shorter windows, recompute the SNR on the crop |
| Baseline | 2 s (256 samples), separate random stream, same gains as the event | Contains no target activity |
| Noise covariance | `oas`, estimated from the baseline | 256 baseline samples for 64 channels: the empirical estimate is too noisy at 128 Hz |
| Head model | fsaverage5 `Cortex_FS_20k` (20,484 vertices), `Gain_20k_FS` (64-channel EEG), average reference | Asset paths: [EXTERNAL_ASSETS.md](EXTERNAL_ASSETS.md) |
| Temporal centering (G1, from 2026-11-22) | Event foregrounds (`erp`, `gaussian_pulse`, `spike`; spectral and network ERP; ERSP deltas) are **not** demeaned and are exactly 0 outside their events. Ongoing patch families are demeaned per vertex. Backgrounds are demeaned per segment (baseline, event). Sensor data are not demeaned | Before, every vertex was demeaned over the 2 s window, so an ERP patch sat at −mean (about −12% of its peak) between events, 4× the background RMS in the pilot figure. Values below 1e-9 of the peak are stored as 0 (float32 subnormals) |
| Measurement noise | `iid_white` | Real-noise augmentation stays opt-in ([OPTIMIZATION_RESULTS.md](OPTIMIZATION_RESULTS.md)) |
| Splits | 80/10/10 by parent group (spatial support, realization group or simulation group), never by window | All variants, codecs and crops of a parent stay in one split |
| Storage | Recipes and indexes, not arrays | Rules: [NMM_bank_usage.md](Simulation_G2/NMM_bank_usage.md#256-hz-training-views-and-fixed-k-background-storage-2026-10-24), [PRODUCTION_SAMPLE_INTERFACE.md](PRODUCTION_SAMPLE_INTERFACE.md) |

What 128 Hz removes: content above 64 Hz. G1 waveforms stay below that (gamma 30–45 Hz, beta 14–26 Hz), G4
analysis uses 1–40 Hz, and NMM spikes lose some peak sharpness (the bank conversion reports the change in
peak amplitude and time).

Size of one 2 s sample at 128 Hz:

| Array | Shape | float32 | At 256 Hz |
|---|---|---:|---:|
| Source (vertex) | 20,484 × 256 | 21.0 MB (10.5 MB as float16) | 42.0 MB |
| Sensor, baseline | 64 × 256 each | 64 KB each | 128 KB each |
| Noise covariance | 64 × 64 | 16 KB | 16 KB |
| NMM region trajectory, per second | 994 × 128 (legacy) / 78 × 128 (AAL) | 509 KB / 40 KB | 1.0 MB / 80 KB |

Storing vertex sources for all ~960,000 G1 recipes would take ~20 TB even at 128 Hz, so G1 stays recipe-only
and samples are generated when read (`RecipeDataset`, about 0.1–1 s per sample on one CPU, Section 8).

## 2. SNR definitions

### 2.1 The quantities

Every sample records all of these; only the first is set by the recipe.

| Quantity | Definition | Manifest field |
|---|---|---|
| Requested sensor SNR | Reference power of the **true activity** (foreground sensor projection; the projected source background is not signal) / whole-window measurement-noise power. The reference depends on `sensor_snr_mode` (below). G1 legacy `sensor_snr_reference='total'` uses the total clean signal; G2/NMM still use the total | `sensor_snr_db`, `sensor_snr_mode`, `sensor_snr_reference` |
| Realized measurement SNR | Mean clean power / mean noise power over the saved window | `realized_sensor_snr_db` |
| Effective target SNR | Foreground sensor power / (projected source background + measurement noise) | `effective_target_snr_db` (whole window), `effective_target_active_window_snr_db` (foreground GFP ≥ its 95th percentile) |
| Source-level contrast | Foreground vs source background power, before projection | `source_snr_db` (patch), `erp_roi_power_ratio` (ERP); none for rest |

`sensor_snr_mode` options:

- `global_rms`: mean power of the whole window.
- `active_rms`: mean power over the time points where the reference signal's global field power is at or above its 95th percentile.
- `robust_global_rms`: whole-window power after clipping at the 95th amplitude percentile (G2 default).

**Use the effective target SNR to stratify evaluation and to describe difficulty.** It is what the inverse
model faces. The requested label is a calibration setting.

### 2.2 Mode by data type

| Data type | Target (`source_foreground`) | `sensor_snr_mode` | Source-level contrast |
|---|---|---|---|
| G1 rest (`rest_calibrated`, `rest_lbo`) | The whole resting field | **`global_rms`** (new) | None |
| G1 ERP (`erp_network`) | ERP components | `active_rms` | `erp_roi_power_ratio` 2–32 (+3 to +15 dB) on the main ROI |
| G1 patches | Patch activity | `active_rms` | `source_snr_mode` **`summed_active`**, 30–45 (easy) → 5–17 dB (extreme); no second global field (2.3) |
| G2/G3 NMM (unified API) | Selected or protected regions | `active_rms` | `source_snr_db` with `vertex_mean` metric |
| G2 legacy spikes | Spike patches | set `active_rms` explicitly (default is `robust_global_rms`) | None |
| G4 | Regional PSP | Whole window, before filtering | None |

Why rest uses `global_rms`: its target is the whole stationary field, so there is no event window. Measured at
128 Hz with a requested 10 dB:

- `active_rms`: the saved window had 5.5 dB (10th–90th percentile 4.8–6.1).
- `global_rms`: the label equalled the realized SNR exactly.

### 2.3 G1 patch SNR: decided 2026-11-17, `summed_active`

**Decision.** `training_recipe.production.json` now uses `source_snr_mode: summed_active` and
`global_background_modes: 0`:

- Source SNR = area-summed active-window foreground power on the patch supports / area-summed active-window
  background power over the whole cortex. The active window is the same as before (50 ms smoothed patch power
  ≥ 10% of its maximum).
- The ranges (`SUMMED_ACTIVE_SNR`) are easy 30–45, medium 20–35, hard 13–25, extreme 5–17 dB: 5 dB below the
  whole-cortex ones (`WHOLE_CORTEX_SNR`, kept for the legacy `global` mode), lowered on 2026-11-17 so the
  background stays visible next to the patches. Extreme sits on the 5 dB floor. The verification below used
  the earlier 35–50 / 25–40 / 18–30 / 10–22 dB ranges.
- The bound 16-mode global field is off. The main background already uses the summed definition, so the field
  would only double the background.
- The patch-support ratio is recorded as `local_source_snr_region.local_contrast_db` (diagnostic only).

The rest of this section records why `local_active` was replaced and the test that led to this choice.
Verification on a newly built pilot is at the end of the section.

With the earlier production setting (`source_snr_mode: local_active`), patch samples that have a source
background (5 of 6) are dominated by it at the sensors:

- `local_active` fixes the patch-to-background contrast only on the patch support.
- The background on the rest of the cortex ends up 16–22 dB stronger than the patches in source power, and 6–35 dB stronger at the sensors.
- The requested sensor SNR is then calibrated on this background-dominated total.

Effective target SNR in the active window, 128 Hz pilot (patch samples with a background; median and
10th–90th percentile):

| Tier | Requested sensor SNR | `local_active` (current) | `global` |
|---|---|---|---|
| easy | 15–30 dB | −13.8 (−22.2 to −11.6) | +25.7 (20.7 to 28.8) |
| medium | 5–20 dB | −5.8 (−15.3 to −0.6) | +10.2 (5.9 to 15.3) |
| hard | −5–10 dB | −19.4 (−25.1 to −7.3) | +4.6 (−3.1 to 8.8) |
| extreme | −10–5 dB | −17.8 (−19.6 to −15.9), 2 samples | −2.1 (−5.1 to 0.9), 2 samples |

Under `local_active` the tiers lose their order (easy is harder than medium) and every tier is below 0 dB.

Why this happens (144-recipe pilot, 121 samples with a background):

- The background is spatially uniform on average. Its power on the patch support equals the cortex mean
  (−0.1 dB, 10th–90th percentile −0.8 to 0.5). So fixing it on the support fixes it everywhere, and the
  whole-cortex ratio becomes `local SNR − 10·log10(A_cortex / A_patches)`, with A_cortex = 1,394 cm²
  (median deviation from this formula −1.1 dB).
- The sensors see the whole cortex. The active-window sensor foreground/background ratio is close to that
  whole-cortex source ratio (median +1 dB).
- The requested sensor SNR only scales the measurement noise against the total, which the background dominates,
  so it cannot raise the patch above the background. The effective target SNR correlates 0.81 with
  `local SNR + 10·log10(patch area)` and 0.28 with the requested SNR. Samples without a background hit the
  request exactly.
- The tiers trade lower local SNR for more and larger patches. Medium samples (median 4 sources, 11.4 cm²) end up
  with the largest `local SNR + 10·log10(area)`, ahead of easy samples (1 source, 0.9 cm²).
Under `global` the tiers follow the requested ranges, but the contrast then depends on patch area, which is
why `local_active` was introduced.

The options:

1. **Switch now:** `source_snr_mode: global` in `training_recipe.production.json`. Works with the current code.
2. **Foreground-referenced calibration (code change):** calibrate measurement noise on the foreground's
   active-window sensor power, and set the background level by a sensor-level foreground/background ratio. This
   keeps the area independence and makes the requested label equal the effective target SNR. The same change
   would also fix the ERP preset, whose effective target SNR currently varies widely around the label
   (−16 to 0 dB from it in the active window).
3. **Summed-power calibration (code change, tested below):** set the main spectral_rest background with the
   definition already used for the second global field (Nov 13 design): area-summed active-window foreground
   power / area-summed whole-cortex background power = `source_snr_db`, keeping the 5 dB floor. Because the
   sensors see roughly this whole-cortex ratio, the patch stays above the background at the scalp.

#### Test of option 3 (2026-11-17, all 121 pilot samples with a background)

Same recipes and seeds, three replays. Only the background gain changed (the code change was made in a
scratch process, not in the repository). Production code and config are unchanged.

| Effective target SNR, active window (median, 10th–90th pct.) | easy | medium | hard | extreme |
|---|---|---|---|---|
| Requested sensor SNR (median) | 24.2 | 12.0 | 3.6 | −0.7 |
| `local_active` (current) | −18.2 (−22.8 to −10.6) | −7.0 (−15.5 to −0.8) | −16.3 (−25.4 to −8.3) | −18.0 (−22.4 to −15.3) |
| summed, bound global field kept | 10.2 (2.2 to 14.5) | 6.3 (0.9 to 13.2) | −2.3 (−9.3 to 2.1) | −4.7 (−10.5 to −2.0) |
| summed, global field off | 14.8 (7.0 to 19.3) | 8.9 (4.2 to 14.4) | 0.6 (−5.4 to 5.3) | −3.2 (−8.7 to 1.3) |

| All tiers | `local_active` | summed + global field | summed, no global field |
|---|---|---|---|
| target − requested, median (10th–90th) | −20.1 (−38.2 to −12.8) | −4.9 (−15.7 to −1.9) | −2.4 (−10.2 to −0.6) |
| corr(target, requested SNR) | 0.28 | 0.78 | 0.87 |
| whole-cortex source fg/bg − `source_snr_db` | −20.8 | −3.0 | 0.0 |
| local contrast on the patch support, median by tier | 20 / 14 / 9 / 7 dB | 50 / 33 / 27 / 25 dB | 53 / 36 / 30 / 28 dB |
| QC passed / warning / failed | 103 / 18 / 0 | 103 / 18 / 0 | 103 / 18 / 0 |

Findings:

- The summed definition restores the tier order and puts the effective target near the request: median
  2.4 dB below it, against 20 dB below under `local_active`.
- The remaining shortfall is honest. The background is still part of the sensor signal, and in the hard and
  extreme tiers it is only 8–9 dB below the patch at the sensors. The low tail comes from deep patches, which
  are weaker at the sensors than in source power.
- With the main background summed, the bound second global field is no longer small: it carries the same total
  power as the main field and costs 3 dB. Under this definition it should be turned off
  (`global_background_modes 0`) or bound at `source_snr_db + 10`.
- The cost is local contrast. Next to the patch the background is now 25–53 dB weaker, so the samples look like
  patches on a faint brain-wide rhythm rather than patches inside a strong local background. This was the Nov 13
  goal for patch data, but the local contrast is no longer controlled and should be logged as a diagnostic.

#### Verification of the decision (2026-11-17, newly built 144-recipe pilot, all replayed)

Built with the updated production config (`summed_active`, whole-cortex ranges, field off) on the real assets.

| Tier (samples with a background) | n | Source SNR drawn | Local contrast (diagnostic) | Requested sensor SNR | Effective target, active window | Target − request |
|---|---|---|---|---|---|---|
| easy | 18 | 42.7 (38.6–46.3) | 76.0 (67.6–81.5) | 24.2 | 22.5 (17.8–28.5) | −0.1 (−2.3 to 0.0) |
| medium | 45 | 31.3 (26.5–39.0) | 52.7 (46.8–62.2) | 12.0 | 12.0 (6.8–18.2) | −0.1 (−0.5 to 0.2) |
| hard | 45 | 22.9 (18.4–27.9) | 43.8 (38.7–48.7) | 3.6 | 3.8 (−3.2 to 8.3) | −0.2 (−1.0 to 0.2) |
| extreme | 13 | 14.4 (14.3–21.8) | 35.0 (32.8–40.4) | −0.7 | −1.6 (−7.5 to 3.4) | −0.3 (−0.9 to 0.1) |

Median with 10th–90th percentile, dB.

- The effective target SNR now follows the requested sensor SNR (within 0.3 dB at the median), and the tiers keep
  their order. Samples without a background were already exact and are unchanged.
- The realized summed source SNR equals the drawn value to within 1e-14 dB.
- Full QC: 122 passed, 22 warnings, 0 failed. All warnings are the "sensor SNR below 0 dB" notice for
  difficult samples.
- At the sensors, the background is 18 dB below the patches over the whole window (median; 10th–90th
  percentile 8–34 dB). It is still a visible brain rhythm, but it no longer decides the difficulty; the
  measurement noise does.
- Trade-off: on the patch support the background is now 33–82 dB weaker than the patch, so the samples carry no
  strong local background. If that is wanted later, lower the `SUMMED_ACTIVE_SNR` ranges further (done by 5 dB on 2026-11-17); the summed
  definition keeps the sensor-level meaning.

## 3. G1 plan

Two recipe sets, both metadata-only and replayed by `RecipeDataset`.

### 3.1 Patch recipes: `Simulation_G1/training_recipe.production.json`

| Setting | Value |
|---|---|
| Supports | 25,000 geodesic multi-patch supports, split 80/10/10 by support |
| Variants | 32 per training support, 16 per validation/test support → **720,000 recipes** (640,000 / 40,000 / 40,000) |
| Tiers (share of supports) | easy 20%, medium 35%, hard 35%, extreme 10% |
| Per tier (easy → extreme) | sources 1–2 → 4–8; area per source 0.5–4 → 0.25–20 cm²; requested sensor SNR 15–30 → −10–5 dB; summed source SNR (`summed_active`) 30–45 / 20–35 / 13–25 / 5–17 dB |
| Waveforms | 14 families; independent, correlated or causal coupling; five spatial profiles (uniform, decay, diffuse, contract, pulse) |
| Source background | LBO spectral rest (`realistic_background.example.json`) in 5 of 6 samples, plus a multiscale residual (fraction 0.1, 8 components, 10 mm); no second smooth global field (`global_background_modes: 0`) |
| Sampling | **128 Hz**, 2 s + 2 s baseline, `active_rms`, OAS, noise peak limit off |
| Schema | `g1-recipes-v4` |

### 3.2 Network recipes (new): `Simulation_G1/network_recipe.production.json`

| Setting | Value |
|---|---|
| Presets | `rest_calibrated`, `rest_lbo`, `erp_network` |
| Groups | 10,000 realization groups, split 80/10/10 by group; all presets and variants of a group share the split and the spatial draw |
| Variants | 8 per group and preset → **240,000 recipes** (192,000 / 24,000 / 24,000) |
| Sensor SNR | Cycled over the 8 variants: −5, 0, 5, 10, 15, 20, 25, 30 dB |
| SNR modes | rest presets `global_rms`, ERP `active_rms` (`preset_overrides`) |
| Diversity | `broad`: per group 1–4 networks, `network_fraction` 0.1–0.6, spatial length 12–48 mm, lateralization (p 0.5), separate rhythm maps (p 0.6), ERP local width 20–50 mm; per sample 1/f exponent 1–2, alpha 8–12.5 Hz, beta (p 0.5), ERP latency 60–300 ms, ROI power ratio 2–32, random polarity |
| Map library | `class200` (200 CLASS maps, ~45 effective directions). Hold `neuro_motifs` out as a cross-library test set |
| Sampling | **128 Hz**, 2 s + 2 s baseline, OAS (preset default) |

Together: 960,000 recipes, 75% patch and 25% network. Network maps are broad (half the energy covers about
180 cm²), so this set teaches distributed activity; focal activity comes from the patch set and G2–G5. The
group split holds out realizations, not cortical regions or maps.

Cross-library test set (not built yet): the same presets with `network_library='neuro_motifs'`,
`split_fractions=(0, 0, 1)`, a different `seed`, through `build_network_recipes` in Python.

### 3.3 Commands

Run from `G1_G4_clean`. Both refuse to overwrite an existing output folder. Pass `--cortex`/`--leadfield`
(and `--basis-path` for network recipes) when the assets are not under `G1_G4_clean`.

```powershell
python -m Simulation_G1.training_recipes --config Simulation_G1/training_recipe.production.json
python -m Simulation_G1.network_recipes --config Simulation_G1/network_recipe.production.json
```

Audit a fixed sample before training, as for the earlier pilot:

```powershell
python scripts/audit_training_recipes.py generated_simulation_dataset/G1_production_recipes --output-dir generated_simulation_dataset/G1_production_recipes_audit --samples 240 --seed 42
```

## 4. G2: NMM bank replay and legacy spike library

| Setting | Current default | Plan |
|---|---|---|
| Entry | `G2SourceSimulator` (legacy `FS_994nmm_to_20k` spike library, native 500 Hz) and the unified bank replay | Unchanged |
| `srate` | 500 Hz | **128 Hz** (trajectories are resampled in physical time) |
| Window | 1 s + 2 s baseline | 2 s + 2 s baseline |
| Patches | 2 active regions, Gaussian decay 12 mm, 14 excluded regions | 1–3 regions, decay 8–16 mm |
| Sensor SNR | 5 dB, `robust_global_rms` | `active_rms`; report the effective target SNR |
| Covariance | `empirical` | `oas` (the TCIM audit found the empirical covariance underestimates G2 noise by up to 1.7×) |
| Noise | `iid_white` | Unchanged |

Training views of existing banks (regional, codec-compressed) are now available at 128 Hz:

```powershell
python -m Simulation_G2.prepare_training_bank --input-bank <bank> --output-dir <new dir> --rate 128 --codecs int16 lowrank --ranks 16 32
```

Periods are then indexed at the bank's rate (`Simulation_G2.period_index`, 2 s windows, 1 s stride). All banks
in one index must share atlas, projection and rate.

## 5. G3: TVB neural-mass generation

| Setting | Value |
|---|---|
| Model | TVB Jansen–Rit (single branch), `jr_coupling_mode: sparse`; also `resting_jr`, `alpha_jr`, oscillator, Wilson–Cowan, Epileptor |
| Atlases | `legacy998` (994-region export), `full998` (all 998 regions, map from `prepare_full998.py`), `aal78`, `aal78_membership` |
| Integration | dt 0.5 ms, warm-up 1 s (discarded), native output 500 Hz |
| Banks | Generated once from a JSON plan (`generate_nmm_bank`); `random_seed` defines the noise stream, so independent recordings need distinct seeds |
| Training view | Convert with `prepare_training_bank --rate 128`; protected rows float32, background `int16` or `lowrank` k = 16/32 |
| Unified API defaults | `NMMSimulationConfig`: 2 s + 2 s baseline, sensor SNR 10 dB `active_rms`, `source_snr_metric: vertex_mean`. Plan: `srate=128`, `covariance_estimator='oas'` |

The legacy spike bank has 994 columns and cannot be replayed under `full998`.

## 6. G4: data-guided neural mass

| Setting | Value |
|---|---|
| Model | Dual-timescale Jansen–Rit (NeuroDyn-EEG), compiled Heun integrator; not interchangeable with G3 parameters |
| Atlas | AAL78 cortical, fsaverage5 membership projection |
| Bank | 2,048 independent parameter draws, 10 s each after 1 s warm-up, independent regional drive, **256 Hz** |
| Inverse training | 10 dB IID sensor noise (whole window, before filtering), 2 s baseline, OAS, 1–40 Hz |
| Plan | Keep the G4 bank and inverse at 256 Hz (the trained models and measured-data fits use it). Export to the unified bank, then make the ESI training view with `prepare_training_bank --rate 128` |

Regional parameter recovery is not validated ([G4_REFRESH_RESULTS.md](G4_REFRESH_RESULTS.md)), so G4
recordings are model-conditioned simulations, not fitted physiology. The G4-to-128 Hz conversion has not been
run yet.

## 7. G5: planned, not implemented

There is no G5 generator code in this repository. What the TCIM plan ([TCIM_plan.md](../../TCIM_plan.md))
assumes about it:

- A dictionary of geodesic Gaussian atoms at 5, 10 and 20 mm, about 642 centres each, for focal and multifocal activity.
- A conditional mode that samples sources given data with a fixed prior covariance (Matheron's rule), and an SBL closed loop.
- Coverage of what the TCIM training-data requirements list:
  - twin scenarios (a deep focal source vs a superficial extended patch);
  - distant correlated pairs and close pairs;
  - temporally separable and non-separable sources;
  - an SNR range;
  - varied forward models.

When it is built, it should follow Sections 1–2: 128 Hz, 2 s + 2 s, OAS, the effective target SNR recorded,
and a split by parent group.

## 8. Pilot check at 128 Hz (2026-11-17)

Real `Cortex_FS_20k` / `Gain_20k_FS` assets and a 256-mode LBO basis computed for that mesh.

| Set | Built | Replayed | Shapes | Time per sample | Full QC |
|---|---|---|---|---|---|
| Network (production config, 10 groups) | 240 recipes | 60 | sensor 64×256, baseline 64×256, source 20,484×256 | 0.1–1.0 s | 51 passed, 9 warnings, 0 failed |
| Patch (production config, 20 supports) | 144 recipes | 60 | same | 0.1–1.9 s | 50 passed, 10 warnings, 0 failed |
| Patch, `summed_active` (updated config, 20 supports) | 144 recipes | 144 | same | 0.2–1.4 s | 122 passed, 22 warnings, 0 failed |

Rest samples with `global_rms` matched the requested SNR to 0.0 dB. The patch and ERP SNR results are in
Section 2.

## 9. Code changes behind this plan

- `Simulation_G1/network_recipes.py`:
  - `--config` JSON, `--srate`, `--duration-s`, `--baseline-duration-s`, `--cortex`, `--leadfield`, `--basis-path`;
  - `preset_overrides` (per-preset settings, recorded in `dataset.json`).
  - Defaults are unchanged.
- `Simulation_G1/network_recipe.production.json`: new.
- `Simulation_G1/training_recipe.production.json`: `srate` 256 → 128; `source_snr_mode` `local_active` →
  `summed_active`; `global_background_modes` 16 → 0.
- `Simulation_G1/g1_simulation_core.py`: new `source_snr_mode='summed_active'` (patch foregrounds only,
  5 dB floor, no bound global field unless one is given explicitly); `local_contrast_db` recorded in
  `local_source_snr_region` for both active-window modes. `local_active` and `global` are unchanged.
- `Simulation_G1/training_recipes.py`: `summed_active` draws from `SUMMED_ACTIVE_SNR` (5 dB below `WHOLE_CORTEX_SNR`); builder and CLI defaults are
  now `summed_active` with `global_background_modes=0`. Pass `--source-snr-mode local_active
  --global-background-modes 16` for the previous behaviour.
- `Simulation_G1/quality.py`: treats `summed_active` like the other area-based metrics.
- 2026-11-22, zero baseline for event foregrounds (`g1_simulation_core.py`, `spectral.py`, `network_erp.py`):
  - event patches keep their zero baseline; ongoing patches and backgrounds are demeaned as before (Section 1);
  - `clean = L @ source` without a temporal demean; `temporal_centering` is recorded in the manifest;
  - correlated mode scales all-event rows by RMS without a shift;
  - `quality.py`: the CAR check judges near-zero samples against 1e-6 of the largest sample;
  - pilot (36 recipes): QC 25 passed / 11 warning (sensor SNR < 0 dB, by design) / 0 failed; effective target −0.05 dB from the request (median);
  - `compose_cache/G1_recipes` rebuilt; the previous set is kept as `G1_recipes.pre_zero_baseline_20261122`.
- Changing these G1 files changes `generator_identity`, so recipe sets built before this change must be rebuilt.
- `Simulation_G2/prepare_training_bank.py`: accepts `--rate 128` (was 200 or 256).
