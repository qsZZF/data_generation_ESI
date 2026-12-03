# G4 sensitivity and predictive matching (T2.10)

Date: 2026-12-02. Calibration subjects only; no validation subject, view or value was read.
Code: `wp2/t210_g4.py` (latent map in `Simulation_G4/esi_mode.py`). Outputs: `reports/wp2/t210/` (morris.json, table.json, table_6000.json).
The calibration that uses this screen (T2.11) is in `reports/wp2/t215_t211.md`.

## Result

**Kept, 8 latents:**

| Latent | What it sets |
|---|---|
| tau_e1_ms | branch-1 excitatory time-constant mean |
| tau_e2_ms | branch-2 excitatory time-constant mean |
| tau_i2_ratio | branch-2 inhibitory/excitatory ratio |
| rmax | firing-rate maximum |
| C1–C4 | the four connectivity gains |

**Not calibrated, 4 latents:** tau_i1_ratio, theta, beta and delay_ms. They stay uniform on [0, 1] (marginalized in the NPE, uniform in `g4_prior_v1`); their regional values follow the G4 prior's second level like every latent.

**Which latents move which statistics:**
- **Spatial statistics** (eig_1, participation ratio, correlation by distance) move with rmax and C3 only, plus C4 a little.
- **Spectral statistics** move with most of the kept latents.
- **eig_2to5_share and band_gamma_low** respond to no latent above noise. G4 cannot be tuned to them.

## Method

**Latents.** u ∈ [0, 1]^12, independent and uniform:
- u sets each parameter's global mean; the regional spread is the G4 prior's second level;
- tau_i comes from a ratio ρ = 1 + 1.4u within the joint bound tau_e ≤ tau_i ≤ 2.4 tau_e;
- delay = 10u ms.

**Observation:**
- 20 s (+1 s warm-up) at 256 Hz, resampled to 128 Hz;
- projected through the G4 ESI smooth view (AAL78 membership diffused 10 mm) and a random calibration subject's view;
- ongoing instrument noise (−22 to 4 dB, f⁻²);
- ten 2 s windows, median of `stats.ongoing.window_measures`, plus the T2.05 prominence. That gives 18 statistics in pooled-scale units S.

**Morris screening:**

| Setting | Value |
|---|---|
| Trajectories (r) | 40 |
| Levels | 4 |
| Step Δ | 2/3 |
| Random numbers | common within a trajectory |
| Extra run per trajectory | a replicate at the start point with a new seed, to measure run noise |
| Runs | 560, 0 errors, 2.3 s per run |

**Noise-corrected effect:** sqrt(max(μ² + σ² − 2·sd_run²/Δ², 0)), in S.

**Rule:** keep a latent if its corrected effect is ≥ 1 S on ≥ 5 of the 18 statistics.

Counts per latent:

| Latent | Statistics with effect ≥ 1 S | Decision |
|---|---|---|
| rmax | 16 | keep |
| C3 | 15 | keep |
| tau_e1 | 9 | keep |
| tau_e2 | 7 | keep |
| C1 | 6 | keep |
| C2 | 6 | keep |
| C4 | 6 | keep |
| tau_i2_ratio | 5 | keep |
| tau_i1_ratio | 3 | not calibrated (uniform) |
| theta | 2 | not calibrated (uniform) |
| beta | 2 | not calibrated (uniform) |
| delay | 2 | not calibrated (uniform) |

Corrected effects (S; bold ≥ 1):

| Statistic | noise sd (S) | τe1 | ρi1 | τe2 | ρi2 | θ | β | rmax | C1 | C2 | C3 | C4 | delay |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| aperiodic_exponent | 0.58 | **1.3** | 0.0 | **2.1** | 0.7 | 0.0 | 0.0 | **1.8** | **1.1** | 0.3 | **1.0** | 0.6 | 0.0 |
| alpha_peak_hz | 1.08 | **1.8** | **1.7** | **3.4** | **1.5** | 0.0 | 0.0 | **2.4** | **1.4** | **2.0** | **2.0** | **1.3** | **1.0** |
| alpha_peak_db | 0.46 | **1.2** | 0.0 | **1.1** | 0.5 | 0.0 | 0.0 | **2.5** | 0.0 | **1.6** | **2.2** | 0.8 | 0.3 |
| alpha_width_hz | 0.49 | **1.5** | 0.3 | **4.0** | **2.2** | 0.0 | 0.7 | **3.3** | **1.8** | **1.2** | **2.3** | **1.4** | 0.0 |
| band_delta | 0.80 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | **3.1** | 0.0 | 0.0 | **2.3** | 0.3 | 0.0 |
| band_theta | 1.57 | **6.6** | **3.2** | **4.4** | **3.1** | 0.0 | 0.0 | **7.6** | **5.2** | **2.1** | **6.4** | **3.8** | 0.0 |
| band_alpha | 0.63 | **1.5** | 0.7 | **2.4** | **1.1** | 0.0 | **1.8** | **3.6** | **1.3** | **1.8** | **2.5** | 0.8 | 0.0 |
| band_beta | 0.48 | **2.1** | **1.5** | **3.4** | **1.6** | **1.2** | **2.4** | **2.4** | **1.4** | **2.3** | **2.9** | **1.7** | **1.0** |
| band_gamma_low | 0.19 | 0.5 | 0.1 | 0.5 | 0.0 | 0.0 | 0.0 | 0.5 | 0.0 | 0.0 | 0.1 | 0.5 | 0.0 |
| eig_1 | 1.26 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | **2.0** | 0.0 | 0.0 | **1.1** | 0.0 | 0.0 |
| eig_2to5_share | 0.97 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| participation_ratio | 1.05 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | **2.5** | 0.0 | 0.0 | **1.4** | 0.0 | 0.0 |
| corr_0_40mm | 1.03 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | **3.0** | 0.0 | 0.0 | **2.3** | 0.3 | 0.0 |
| corr_40_80mm | 0.89 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | **2.6** | 0.0 | 0.0 | **2.1** | 0.6 | 0.0 |
| corr_80_120mm | 0.88 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | **2.1** | 0.0 | 0.0 | **2.3** | **1.0** | 0.0 |
| corr_120_1000mm | 0.79 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | **2.2** | 0.0 | 0.0 | **1.9** | 0.5 | 0.0 |
| log10_prominence | 0.65 | **2.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | **2.8** | 0.0 | 0.0 | **2.1** | **1.1** | 0.0 |
| peak_hz | 3.83 | **3.7** | 0.0 | 0.0 | 0.0 | **4.8** | 0.0 | **4.8** | 0.0 | 0.0 | 0.0 | 0.0 | 0.5 |

The theta and delay effects are on noisy statistics only (peak_hz, whose run noise is 3.8 S; band_beta; alpha_peak_hz). Leaving them uncalibrated loses little.

## Predictive matching (prior reference table)

20,000 runs from the uniform latent prior: table.json (6,000) and table_6000.json (14,000), 0 errors. They are compared with the calibration subjects (gigadb 22, lemon 80, eegmmidb 35).

**Marginal coverage.** Every real calibration value lies inside the simulated range for every statistic except band_gamma_low. There only 11 % of real subjects are covered: G4 has too little 30–45 Hz power, and no latent moves it (table above).

**Joint fit.** The nearest-neighbour distance from each real subject to the table, in standardized statistics, is about 3.2–3.6. Between simulated rows it is about 1.65. So real subjects lie off the simulated manifold jointly even where each marginal is covered. This is model mismatch, not a sampling gap. The T2.11 predictive check shows where it comes from: aperiodic exponent, correlation by distance and low gamma.

## Parameter names

As in `Simulation_G4.simulator.PARAMETER_BOUNDS`: tau_e1_ms, tau_i1_ms, tau_e2_ms, tau_i2_ms, theta, beta, rmax, C1, C2, C3, C4, plus delay_ms. The ratio latents tau_i1_ratio and tau_i2_ratio map to tau_i1_ms and tau_i2_ms.
