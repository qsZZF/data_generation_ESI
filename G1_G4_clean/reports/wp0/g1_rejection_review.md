# G1 rejection review: the 41/1,152 recipes (T0.02, 2026-11-24)

## What was replayed

`python -m wp0.g1_replay --set <recipe set>`:
- Every recipe of each frozen set is replayed with that set's own `generator_snapshot` code.
- G1's quality gate is disabled during generation and applied afterwards, so failures are diagnosed, not replaced.
- `requested_index == resolved_index` for every row (no substitution); every failure is kept in the denominator.

| Recipe set (built) | Code | Passed | Rejected | Generation errors | Output |
|---|---|---:|---:|---:|---|
| `G1_recipes.pre_tie_fix_20261122` (11-20; the set the G-Compose report used) | its snapshot | 1,111 | **41** | 0 | `g1_replay_G1_recipes.pre_tie_fix_20261122.json` |
| `G1_recipes.pre_zero_baseline_20261122` (11-22, after the tie fix) | its snapshot | 1,152 | 0 | 0 | `g1_replay_G1_recipes.pre_zero_baseline_20261122.json` |
| `G1_recipes` (current; tie fix + zero baseline) | its snapshot (= current code) | 1,152 | 0 | 0 | `g1_replay_G1_recipes.json` |

The 41 are the same recipe indices that G-Compose skipped. All 41 fail the same two checks: `recorded_sensor_snr` and `selected_sensor_snr`. The recorded selected SNR differs from the one QC recomputes from the exported arrays by 0.01–7.1 dB.

## Cause, per recipe

`g1_replay_pre_tie_fix_rejected_diagnosis.json` recomputes the selected (active_rms, foreground-referenced) SNR from the exported arrays. It uses growing tie tolerances on the GFP window.

| Group | n | Waveform family | Mechanism | Category (plan list) |
|---|---:|---|---|---|
| Event inside the zero floor | 27 | all `spike` (duration ~46 ms) | The event occupies < 5 % of the 2 s window (< 13 of 256 samples), so the 95 % GFP quantile falls in the near-zero floor. 244–251 of 256 GFP values lie within float32 resolution of the threshold. Window membership is therefore decided by rounding: float64 GFP in the generator, float32-exported GFP in QC. Recorded and QC windows differ by up to 243 samples. | power window × numerical precision |
| Exact plateau ties | 14 | `burst_oscillation` (11), `ersp` (3) | 2–13 GFP values tie exactly at the quantile (plateaus from off-states or gated carriers). The float32 export breaks ties that float64 kept. In 10 cases the 2026-11-22 tie rule (1e-7·max) reproduces the recorded value exactly; in 4 cases the generator's float64 tie set is only partly visible after export. | power window × numerical precision |

Ruled out:
- **Reference:** the foreground reference is applied identically in generator and QC.
- **Centering:** the failures occur in the 11-20 code, before the centering change, and none occur after it.
- **Cross terms:** the selected SNR has no interference sum.
- **Export of component values:** closure is < 1e-7 on every sample.
- **float32 as such:** float32 is not the cause by itself. It matters only where window membership sits on a tie or floor; elsewhere the same export passes at 0.002 dB.

The threshold was not relaxed. The 0.002 dB gate stands, and the same gate passes all 2,304 later recipes.

## Status of the fix and what it leaves open

1. **The fix.** The 2026-11-22 fix adds `ACTIVE_WINDOW_TIE_RTOL = 1e-6` (relative to max GFP), used in both generator and QC. It makes window membership deterministic, and both later sets replay with 0 rejections.
2. **What remains: definition drift for short events.** For a target active in fewer than 5 % of samples, the tie rule puts the whole zero floor into the window. The "active" SNR of every spike then silently becomes a full-window SNR, which is much lower in power per active sample. `docs/contracts.md` §3 now intersects W with the target's support (GFP > 1e-6·max). G1 still uses the old rule; aligning it is T1.03.
3. **Substitution in G-Compose.** `Simulation_Compose/compose.py::_generate_g1` still retries the next random recipe after a QC failure. It records `g1_rejected_recipes`, but the request is still replaced, which the contract forbids (§7). The effect is nil with the current set (0 failures). The code path remains, and its fix is T1.10/R.02.
4. **Regression references.** `reports/compose/regression/G1_*.npz` predate both changes (open item from the 11-22 design review). They are not rewritten here.
