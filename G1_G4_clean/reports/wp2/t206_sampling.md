# T2.06 Explicit bounded sampling and applied coupling in G-Compose (2026-12-01)

**Result:**
- **No more pile-up at the bounds:** σ now has an explicit bounded joint with frequency, and M an explicit categorical.
- **Coupling effects are recorded:** ERD is requested and applied per band, and PAC records both its requested and realized depth.
- **The calibration check passes,** though LEMON's aperiodic exponent is now 0.002 S inside the 0.1 S tolerance.
- Calibration only; not a validation look.
- **Outputs:**
  - `t206_sampling.json`: the draw and coupling checks;
  - `t206_merge_check.json`: the calibration check;
  - `t206_provenance.json`: the new G-Compose digest, `c7553fb4…`.

## Changes (`Simulation_Compose/`)

| Item | Before | Now |
|---|---|---|
| σ–frequency | σ = σ0·(f/10)^−κ·exp(N(0, 0.2)), clipped to [3, 40] mm | Gaussian copula (`slots.copula_sigma`): the σ score correlates with the frequency score at ρ. The σ marginal stays log-uniform on [3, 40] for every ρ, with no clipping and no redraw. ρ ∈ [−0.9, −0.3]; `inverted_scale` uses [0.3, 0.9]. |
| Frequency score | — | Randomized probability-integral transform against the empirical slot-frequency distribution (4,000 library draws, fixed seed; `FrequencyReference`). |
| Slot count M | Poisson(μ), μ ~ U(0.5, 3), clipped at 6; `local_only` used max(M, 1) | Explicit categorical on 0–6: that mixture's own probabilities, renormalized. `local_only` draws from M given M ≥ 1. `Composer.generate(min_slots=1)` asks for the same conditional; event requests use it. |
| ERD | Flagged with probability 0.3; acted on alpha only if present, so it was often flagged but had no effect | One request per band (alpha, beta). It is applied only if that band's peak is in the background at ≥ 3 dB. Requested, applied, the reason when not applied, and the realized alpha suppression are recorded. |
| PAC | Requested depth μ only | Also the realized modulation depth, the same measure before modulation (null), and phase reliability (the share of the phase signal's power in 2–8 Hz). |

**Also changed:**
- `Simulation_Common/adapters.py`: the sibling-baseline check uses the new drawn slot fields, and ignores realized values inside the coupling record.
- `Simulation_Compose/runner.py`: reads ρ instead of κ.
- **Tests:** `tests/test_t206_sampling.py` (9 tests), plus updates in `test_compose.py` and `test_wp1_baseline_paths.py`.

## Results

**σ at the bounds** (40,000 coupled slot draws each; share within 1 % of a bound in log σ; log-uniform gives 0.38 % per side):

| Composer | Old (low / high) | New (low / high) | Spearman(f, σ), old → new | Kolmogorov–Smirnov distance of new σ from log-uniform |
|---|---|---|---|---|
| Event (default config) | 3.1 % / 20.7 % | 0.36 % / 0.38 % | −0.54 → −0.59 | 0.003 |
| Ongoing | 4.8 % / 14.0 % | 0.40 % / 0.40 % | −0.52 → −0.59 | 0.006 |

- **By band** (old upper-bound mass → new mass at the nearer bound; event / ongoing):

  | Band | Old upper | New |
  |---|---|---|
  | 1–4 Hz | 40 % / 46 % | 0.9 % / 1.7 % (upper) |
  | 4–8 Hz | 19 % / 16 % | ≤ 0.2 % |
  | 8–13 Hz | 4 % / 4 % | ≤ 0.2 % |
  | 13–30 Hz | 0.4 % / 0.4 % | 1.6 % / 1.3 % (lower) |
  | above 30 Hz (n = 25 / 31) | 0 | 28 % / 26 % (lower) |

  Above 30 Hz the new rule puts high-frequency slots close to 3 mm. That is the dense tail of the copula at the top frequency score, not an atom at the bound; it covers under 0.1 % of slots.
- **No redraws:** the acceptance rate is 1 in every band and scale.

**M:**

| | P(M = 6) | `local_only`: P(M = 1) |
|---|---|---|
| Old | 0.022 (clip lump) | 0.51 (floor) |
| New | 0.013 | 0.37 |

- The other probabilities are unchanged within ±0.007.
- `local_only` now has more slots on average.

**Coupling** (600 samples of `compose_full`, `inverted_scale` and `irregular_local`, default config; 468 eligible, 0 errors):
- **Alpha ERD:** requested in 35 %, applied in 16 %, i.e. 46 % of requests.
  - Not applied: 51 had no alpha rhythm; 36 had a peak under 3 dB.
  - Applied: requested η median 0.51; realized alpha-power suppression over the ERD footprint median 0.12 (10–90 %: 0.03–0.21); Spearman(η, suppression) 0.66.
  - The footprint average is lower than η because the ERD weight decays from the slot centre and follows the slot envelope.
- **Beta ERD:** requested in 26 %, applied in 0 %. The G-Compose background has no beta rhythm (see open points).
- **PAC:**
  - Requested in 24 %; μ median 0.39.
  - Realized depth median 0.39 against a null median of 0.19; realized above null in 83 %; slope of realized on μ 0.48.
  - Phase reliability (power share in 2–8 Hz) median 0.24.

**Calibration check** (7 compose families × 1,000, calibration views, same seed as the merge check). Positions are in S:

| Statistic | Pinned look-4 | T2.06 | Change vs pinned (gate 0.1) | Change vs current merged |
|---|---|---|---|---|
| GigaDB exponent | 0.13 | 0.04 | −0.08 | −0.004 |
| LEMON exponent | 0.48 | 0.58 | **+0.098** | +0.010 |
| EEGMMIDB exponent | 0.18 | 0.26 | +0.09 | +0.009 |
| Alpha peak (G / L / E) | 0.18 / 0.23 / 0.09 | 0.14 / 0.28 / 0.15 | ≤ +0.06 | ≤ +0.02 |
| λ2–5 (G / L / E) | 0.45 / 0.18 / 0.33 | 0.47 / 0.14 / 0.36 | ≤ +0.03 | ≤ +0.03 |
| corr 0–40 mm (pooled) | 0.54 | 0.53 | −0.01 | +0.002 |

- **Passed.** Against the current merged version, T2.06 moves every core statistic by at most 0.03 S.
- **Spatial diagnostics:** every per-dataset correlation bin and eigenvalue moves by at most 0.02 IQR, with no opposing moves.
- **LEMON's exponent has 0.002 S of margin left** against the pinned reference. That is within sampling noise of the merged version, but any further change that flattens LEMON will fail. The cause is the #11 merge, not T2.06.

## Intermittent NaN samples (pre-existing; not explained)

- **The failures:** 5 of 7,000 samples failed. The log shows overflow in `contract.power`, then NaN; all were in `inverted_scale` and `irregular_local`.
- **Not reproduced:**
  - The same seeds pass when rerun in a fresh process.
  - A 3,000-sample pool run of those families plus `compose_full`, with a finiteness check at every stage, found none.
- **Not caused by T2.06:** the same signature appeared before any T2.06 change, in the #11 attempt-2 confirmation run (3 failures). I had reported that run as clean; that is corrected in `reports/wp1/p2_gcompose_merge.md`.
- **Pattern so far:** values far too large to be numerical edge cases, which vary between runs of the same seeds. They appeared in runs made while other heavy jobs ran on the machine. This suggests uninitialized memory or a race, not a modelling bug.
- **Every failure was recorded and left out of scoring.**
- **Guard gap fixed:**
  - With NaN, a closure check written `err > rtol` is false, so it passes.
  - `roles.check_closure` (called by `SampleV2.assemble`) now refuses non-finite data.
  - The store refuses non-finite samples (`StorageError`; the producer records them with `fail`) and treats a NaN rebuild error as a failure.
  - So such a sample cannot be stored silently.

## Open points for the owner

- **Beta ERD:** it is wired but cannot fire, because the background has only an alpha rhythm. Adding a background beta peak would change the ongoing spectra, so it needs its own calibration check. With LEMON's margin at 0.002 S, it would probably need a refit too.
- **ERD threshold:** 3 dB is my choice for "carrier present with enough power".
- **Copula ρ ranges:** mine. They keep the old rank correlation (−0.59 vs −0.54).
- **The NaN failures:** a production run would lose about 0.05 % of samples, recorded. Finding the cause would need a run that keeps the failing arrays.
