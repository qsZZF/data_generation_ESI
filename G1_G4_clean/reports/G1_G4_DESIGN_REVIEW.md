# G1–G4 design review: plausibility and sim-to-real gap (2026-11-22)

Purpose: summarize what each generator produces today, where it departs from real EEG, and which changes
to decide on. Numbers come from the code, the 128 Hz pilots, the G-Compose report
([reports/compose/REPORT.md](compose/REPORT.md)) and the checks run on 2026-11-22.

## 1. Current design

All four generators share one forward model and one output format:

- **Head model:** fsaverage5 `Cortex_FS_20k` (20,484 vertices) with `Gain_20k_FS`, a 64 × 20,484 fixed-orientation EEG leadfield.
- **Output:** 128 Hz, 2 s event window plus a 2 s baseline, average reference, OAS noise covariance.
- **SNR control:** sensor SNR is set by a mode such as `active_rms`; amplitudes are relative, not physical.

| | G1 parametric patches | G2 legacy spike library | G3 TVB neural mass | G4 data-guided neural mass |
|---|---|---|---|---|
| Source unit | Vertex patches, 1–8 per sample | 994 regions, Gaussian decay around active regions | AAL78 / 998 regions | AAL78 regions |
| Spatial form | Geodesic patches 0.25–20 cm² grown by area; 5 spatial profiles (uniform, decay, diffuse, contract, pulse); disjoint supports. Network recipes: broad LBO maps (half the energy over ~180 cm²) | Region centres, decay 12 mm (plan 8–16 mm) | Bank views through `Simulation_G2.period_index`: `selected` and `partition` modes take the same 5 profiles as G1 (Gaussian decay from the parcel centroid, `project_regions`); `network` mode requires a uniform projection | Same as G3. G4 for ESI has so far used `network` mode: uniform membership, one weight per region, hard parcel edges (17,780 of 20,484 vertices covered) |
| Time course | 14 waveform families, uniform round-robin; coupling independent, correlated, causal or synchronous | NMM spike clips (1 s at 500 Hz; plan 2 s) | Jansen–Rit single branch; presets spike, alpha, rest | Dual-timescale Jansen–Rit, NeuroDyn-EEG priors, drive 220 ± 22 s⁻¹ |
| Event or ongoing | **2 of 14 families have a true off state** (ERP, spike: ~14% of draws); ERSP adds an event-locked amplitude change on an ongoing carrier (~6%); the other 11 are ongoing rhythms or 1/f processes. See 1.1 | Events (spikes) | Mostly ongoing; dominant frequency median ~2 Hz | Ongoing; self-sustained in 5 of 6 rerun draws |
| Source background | LBO spectral rest in 5 of 6 samples, summed source SNR 5–45 dB by tier | None | Independent `rest_control` recording at a set source SNR | None: the whole network is the signal |
| Sensor noise (code) | `iid_white`, `white` (low-rank shared + independent), `pink`, `powerlaw`, `specparam_resting` (1/f with knee + 8–12 Hz alpha peak), `eegsourcesim_resting` (1/f + alpha), `mixed`, `real` | Same set | Same set (`--sensor-noise-types`) | Same set; real noise tested |
| Sensor noise (production) | `iid_white` hard-coded in `training_recipes.py`; `real` only with a noise registry | `iid_white` | `iid_white` unless a plan lists others | `iid_white` for the inverse |
| Scale | Recipe-only: 720k patch + 240k network recipes planned | Existing bank | Banks from JSON plans | 2,048 draws at 256 Hz; 16 draws in the compose cache |

G-Compose ([Simulation_Compose/](../Simulation_Compose/)) already mixes G2–G4 time courses onto new
geometries with eight families, including sharp, irregular and inverted-scale backgrounds.

### Changed today (G1 temporal centering)

Before today, every G1 vertex was demeaned over the 2 s window. An ERP patch therefore sat at about −12% of
its peak between events, which was 4× the background RMS in the pilot figure.

Now:
- Event foregrounds (`erp`, `gaussian_pulse`, `spike`, spectral and network ERPs, ERSP deltas) are exactly zero outside their events.
- Ongoing families and backgrounds stay zero-mean.
- The sensors are `L @ source` with no temporal demean.

Pilot (36 recipes): QC 25 passed, 11 warnings (sensor SNR below 0 dB, by design), 0 failed. The effective
target SNR is 0.05 dB below the request (median). All 693 tests pass. Details: plan Section 9.

### 1.1 Why most G1 samples are not events

No decision chose an ongoing-heavy mix; it follows from how families are picked.

- **The family list is a catalogue.** `G1ScenarioSampler.waveforms` lists every generator the time-series
  module offers, grouped in `G1_usage_guide.md` Section 3 as event-like, oscillatory and aperiodic/resting.
  The event-like group has 3 entries, and `gaussian_pulse` is left out as a debug control, so 2 events
  sit among 14 families.
- **Families are drawn round-robin, with equal weight.** `training_recipes._variant` takes
  `families[(support_index + group) % 14]`, so every family gets 1/14 of the draws. Nothing weights families by
  target task. The plan records only "14 families".
- **The likely intent is temporal diversity:** the inverse should not tie localisation to one waveform shape.
  That is reasonable for a spatial prior, but it makes the training set mostly resting-like.

Per draw:
- ERP and spike: ~14%, exactly zero outside the event.
- ERSP: ~7%. 85% of ERSP draws carry an event-locked burst or suppression. The carrier never stops; its
  floor is 5–40% of the peak.
- `burst_oscillation`: ~7%. It switches on and off (duty cycle 25–70%), but at random times, not locked to
  an event.
- The remaining ~72%: stationary rhythms or 1/f noise. These patches differ from the background mainly by
  gain and spatial extent.

For evoked or epileptic ESI, this under-trains the case that matters. Option D3 sets the mix per task.

## 2. Where the simulations depart from real EEG

Ranked by expected effect on how a trained inverse transfers to real recordings.

| # | Gap | Evidence | Affects |
|---|---|---|---|
| 1 | **One forward model ("inverse crime").** Training and evaluation use the same template head, montage, conductivities and fixed orientations. The code has no electrode, conductivity or coregistration perturbation | Single `Gain_20k_FS`; no perturbation code found | All |
| 2 | **Noise is mostly white in the production data.** The code offers pink, power-law and 1/f + alpha sensor noise, but the production recipes hard-code `iid_white`. Real EEG "noise" is ongoing brain activity: spatially correlated and 1/f. In G1 the brain background is far below the patch (summed source SNR 13–45 dB; sensor foreground/background median 18 dB), so in hard tiers the white noise dominates | G-Compose 5.4 against GigaDB resting EEG (52 subjects): simulated aperiodic slope median 0.41–0.96 vs real 1.27; G1 puts the real value at its 93rd percentile. Real-noise training helped real-domain fits but cost IID accuracy ([OPTIMIZATION_RESULTS.md](../OPTIMIZATION_RESULTS.md)) | G1–G4 |
| 3 | **Source dynamics.** G1 foregrounds are mostly stationary noise processes, so a "patch" differs from the background only by gain and shape. G4 is a limit cycle; G2/G3 dominant frequencies are low | G1: ~72% of draws stationary (Section 1.1). G4: peak power about 14,000× the median spectrum; envelope CV 0.30 (narrowband noise about 0.5); rhythm unchanged with the input noise removed (5 of 6 draws). G2 and G3 dominant frequency median about 2 Hz (compose report) | G1, G3, G4 |
| 4 | **Spatial form.** In `network` mode G3/G4 light up whole AAL parcels uniformly, with hard edges. `selected`/`partition` views can use G1's decay and dynamic profiles, but the Gaussian is cut off at the parcel boundary. G1 patches have one time course per patch, scaled by weights | Membership weights: one distinct value per region; `project_regions` weights only the parcel's own vertices | G3, G4 (G1 partly) |
| 5 | **Amplitude.** Samples are scale-normalized and SNR-set, so absolute amplitude carries no information. Physical mode exists but is off | `normalize_source`; `amplitude_mode='physical'` opt-in | All |
| 6 | **No real ground truth.** The only real-data check is prior-predictive on resting data. G4 regional parameter recovery is not validated | [G4_REFRESH_RESULTS.md](../G4_REFRESH_RESULTS.md); 5.4 | Validation |

## 3. Options to decide

| ID | Change | Addresses | Cost | Decision needed |
|---|---|---|---|---|
| D1 | **Forward-model diversity:** several heads (templates and/or individual MRIs), skull conductivity ratio sampled (e.g. 1/20–1/80), electrode jitter (~5 mm), coregistration error, montage subsets. Hold one head out for testing | Gap 1 | Medium–high: new BEM/leadfield assets (MNE or OpenMEEG); every generator must take a leadfield per sample | Which heads and how many; perturbation ranges; whether labels stay on fsaverage5 or move to each head |
| D2 | **Realistic noise:** (a) draw the sensor-noise type per recipe from the existing set (`iid_white`, `pink`, `powerlaw`, `specparam_resting`, `eegsourcesim_resting`, `mixed`, `real`) instead of hard-coding `iid_white`; (b) raise the brain background so it dominates the sensors, as in real EEG; (c) adopt the 5.4 statistics (eigen spectrum, aperiodic slope, alpha peak, channel correlation by angle) as acceptance tests for every generator | Gap 2 | Low: (a) is a recipe change, (c) runs on GigaDB already; (b) needs an SNR range | Type mix and ratios; whether sensor-level 1/f noise (low-rank random mixing, not leadfield-shaped) or source background should carry the brain noise; which real datasets serve as noise donors vs test data. A recipe change also invalidates frozen recipe sets |
| D3 | **Event content in G1:** weight families by target task instead of round-robin (Section 1.1); add `gaussian_pulse` back; add IED-like spikes with an after-going slow wave, bursts with true off states, and inter-patch latencies (propagation) | Gap 3 | Low | Target task mix (evoked, epileptic, resting) |
| D4 | **Neural-mass regime:** add an ESI mode to G4 (and check G3) that runs below the onset of self-sustained oscillation, or with a slowly varying drive, so rhythms wax and wane over a 1/f floor and baselines exist. The inversion bank stays unchanged | Gap 3 | Medium: needs a drive/noise sweep of the dual-timescale model | Whether G4 should serve ESI at all, or only inversion |
| D5 | **G1-style spatial attenuation for G3/G4 by default:** (a) build ESI views in `selected`/`partition` mode with the decay, diffuse, contract and pulse profiles that already exist; (b) new code: let the Gaussian extend past the parcel edge, or place a G1 patch inside the parcel, so edges are smooth; (c) new code: per-region decay in `network` mode, which today must be uniform. Keep parcel labels for evaluation | Gap 4 | (a) none; (b, c) low | Decay range (8–16 mm as in G2?); whether `network` mode should stay uniform |
| D6 | **Real-data benchmarks:** datasets with known sources, for example intracranial stimulation with HD-EEG (Localize-MI), evoked responses with established generators (e.g. somatosensory N20), and epilepsy cases with resection outcomes | Gap 6; measures gaps 1–5 | Medium; needs per-subject forward models (ties to D1) | Which benchmarks define success |
| D7 | **Physical amplitude:** turn on physical units with a dipole-density prior, so amplitude statistics match real EEG | Gap 5 | Low | Whether the network should see absolute scale |

### Suggested order

1. **D6 and D2(c) first.** Fix the sim-to-real yardstick before tuning generators. D2(c) already runs on GigaDB.
2. **D2(a), D5(a) and D3.** These turn on options that already exist or reweight a list, and they target the
   largest measured spectral mismatch and the event share.
3. **D2(b) and D5(b/c).**
4. **D1.** Probably the largest effect for ESI, but it needs new assets.
5. **D4.** Only if G4 is meant to train ESI.

## 4. Open items noted today

- The G-Compose regression references for G1 (`reports/compose/regression/G1_*.npz`) predate today's centering change and the tie fix. A G1 compare now reports differences by design. The references are written once; decide whether to rewrite them.
- `generated_simulation_dataset/compose_cache/G1_recipes` was rebuilt. The previous set is kept as `G1_recipes.pre_zero_baseline_20261122`.
- The G1 sample figure ([generator_samples/G1_sample.png](generator_samples/G1_sample.png)) now shows both axes with a shared zero.
