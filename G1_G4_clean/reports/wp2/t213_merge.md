# #13 calibration check: heat-method footprints (T2.08) and stratified slots (T2.09) — PASSED (2026-12-01)

**Result:**
- **What was checked:** the two production changes of #13 together, by the same rule as every P2 G-Compose change (acceptance-v5 `gates.progress.gcompose_merge`):
  - footprint geodesics by the heat method;
  - slots planned per block over gain stratum × extent bin.
- **Setup:** calibration subjects only; 7 compose families × 1,000; G1 excluded; same seed and views as the merge check.
- **Passed. Errors: 0 of 7,000** (the run's error count and its error log were both checked).
- **Not a validation look.**
- **Outputs:**
  - `t213_merge_check.json`;
  - candidate run `p2_t213_candidate`;
  - new G-Compose digest `10e20868…` in `t213_provenance.json` (previous `c7553fb4…`, T2.06).

**Positions (S):**

| Statistic | Pinned look-4 | #13 | Change vs pinned (gate 0.1) | Change vs T2.06 |
|---|---|---|---|---|
| GigaDB exponent | 0.13 | 0.03 | −0.097 | −0.017 |
| LEMON exponent | 0.48 | 0.57 | **+0.097** | −0.001 |
| EEGMMIDB exponent | 0.18 | 0.28 | **+0.098** | +0.012 |
| Alpha peak (G / L / E) | 0.18 / 0.23 / 0.09 | 0.14 / 0.29 / 0.15 | ≤ +0.064 | ≤ +0.009 |
| λ2–5 (G / L / E) | 0.45 / 0.17 / 0.33 | 0.46 / 0.15 / 0.34 | ≤ +0.010 | ≤ +0.009 |
| corr 0–40 mm (pooled) | 0.54 | 0.54 | −0.003 | +0.003 |

- **Against T2.06,** every core statistic moves by at most 0.017 S.
- **Per-dataset spatial diagnostics:** at most 0.035 IQR against pinned and 0.023 against T2.06, with no opposing moves.
- **The tolerance is used up.** Two exponents are now within 0.003 S of the 0.1 S gate: LEMON +0.097 and EEGMMIDB +0.098. Their moves against T2.06 (−0.001 and +0.012) are within sampling noise.
  - The margin was spent by the #11 merge, not by #13.
  - Any later P2 change that flattens these spectra, even within noise, will fail this gate.
  - Options for the owner: accept the merged version as the new reference for later P2 steps, or plan a background refit before T2.02/T2.03/T2.05.

**What #13 changed in production** (beyond the guard and the reports):
- `Simulation_Compose/compose.default.yaml`:
  - `geometry.distance: heat`, `geometry.heat_time_factor: 1.0`;
  - `slots.stratify` (gain_strata 3, extent_bins 4, block_size 100), replacing `slots.depth_strata`.
- `Simulation_Compose/geometry.py`: `Geometry.set_distance`, and `geodesic()` dispatches to the configured solver.
- `Simulation_Compose/compose.py`:
  - `plan_slots`;
  - `generate(slot_cells=…)`;
  - the slot count from its own `n_slots` stream;
  - slot records `gain_stratum`, `gain`, `depth_sulc`, `extent_bin_planned`, `extent_bin`; params `slots_stratified`.
- **Every sample changes:** the slot count stream is new, and footprints are about 7 % wider at half maximum. Older runs are not reproducible with this code; their digests record their version.
- **Evoked ERP patches** use the same footprints, so they are also wider. The evoked statistics were not re-checked here; the P2 look covers them.
- **New/changed tools:**
  - `wp1/ongoing_sims.py` plans slots per family block (`slot_cells`);
  - `wp2/t213_merge.py`.

**Run note:** the first two launches of this run died. One was killed when the previous session ended; the other was launched through WMI and killed about a minute in, with no output. The third, a tracked background job, completed. Nothing from the dead launches was used.
