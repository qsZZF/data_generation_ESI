# Contracts: roles, units, SNR, baseline and covariance, time processing, splits (T0.03, 2026-11-24)

Executable form: [`wp0/contract.py`](../wp0/contract.py). Check on fixed samples:
`python -m wp0.contract_check` → [`reports/wp0/contract_check.json`](../reports/wp0/contract_check.json).
Draft sample schema: [`docs/sample_schema_v2.yaml`](sample_schema_v2.yaml). Covariance semantics are defined here
and implemented in P1 (T1.05).

## 1. Roles

Every component of a sample has exactly one role. Only `target_source` enters the loss.

| Role | Domain | Has source truth | Enters through | Allowed in |
|---|---|---|---|---|
| `target_source` | source | yes | A_true (leadfield of the observation view) | all tasks |
| `simulated_brain_nuisance` | source | yes (diagnostic only) | A_true | evoked_avg, event |
| `measured_sensor_nuisance` | sensor | no | added after layout matching; never through a leadfield | evoked_avg (residual), event (interference) |
| `instrument_noise` | sensor | no | added at the sensors | all tasks |
| `artifact_residual` | sensor | no | ICA-rejected components of calibration subjects, scaled −20…−6 dB | all tasks (prob. 0.3) |

The task decides the role of brain activity:

| Task | Target | Interference |
|---|---|---|
| `evoked_avg` | the evoked source actually realized by averaging N trials (latency jitter widens it; jitter is not counted again as interference) | average residual (donor epoch mean, simulated trials, or sensor-coloured noise) + instrument noise |
| `event` | event sources (spike + slow wave, SSVEP, single-trial ERP/ERD) | simulated brain field **or** measured donor + instrument noise |
| `ongoing` | all simulated brain activity (random-field background and local rhythms) | instrument noise and artifact residual only; **no measured donor** |

Per-component record (all required): `component_id`, `role`, `domain` (`source`/`sensor`), `generator_version`,
`parent_record_id` (ancestor, see §6), `seed`, `units`, `projection_id` (observation view, or `none` for sensor
components), `gain` (linear factor applied after generation), `preprocessing_id`.

## 2. Units

- **Relative mode:** source values are dimensionless per-vertex activity; sensors are `projected_relative_model_units`. Only scale-free statistics are compared with real data.
- **Physical mode:** per-vertex dipole moment q [A·m] = vertex area [m²] × density [A·m/m²], oriented along the vertex normal (the leadfield's fixed orientation). 1 nA·m/mm² = 1e-3 A·m/m². Leadfields are V/(A·m); sensors are reported in µV (×1e6). `contract.dipole_moment`, `contract.sensor_uv`.
- Every array carries its unit in `array_units`; mixed units in one sum are an error.

## 3. SNR

Notation: all sensor arrays share one reference (average over the kept channels). GFP(t) = RMS over channels.

- **Power window W** is set by the clean target only: W = {t : GFP_target(t) ≥ Q_q(GFP_target) − 1e-6 · max GFP_target} ∩ {t : GFP_target(t) > 1e-6 · max GFP_target}, q = 0.95 by default.
  - The tie tolerance is the G1 rule of 2026-11-22.
  - The support condition is new. When a target is active in fewer than (1 − q)·T samples, Q_q lies in the zero floor, and the G1 rule then puts the whole window in W. The SNR silently becomes a full-window SNR. This is the mechanism behind 27 of the 41 rejections of 11-20 (see [g1_rejection_review.md](../reports/wp0/g1_rejection_review.md)).
  - G1 keeps its rule until P1 aligns it (T1.03).
- **Main SNR** = 10 log10 [P_W(target) / P_W(Σ interference)], with P_W(x) = mean over channels and t ∈ W of x². The interference is summed **before** squaring, so cross terms between components count.
- **Also reported:** full-window SNR; P_W of each component; the cross term P_W(Σ) − Σ P_W(i); W size.
- **BNR** = P(simulated brain nuisance) / P(instrument noise). It is defined only when both are simulated. With a measured donor, report only donor/added-noise power.
- **Ongoing tasks** use local contrast (local rhythm vs. the rest of the simulated brain) in place of a target SNR.
- **Legacy G1 definition** (`realized_sensor_snr_reference_db`): window from the foreground (or clean) GFP, foreground power in W over measurement-noise power over the **whole** window, and the background is not in the denominator. It is reproduced exactly on recipes 0–7 (|Δ| < 1e-4 dB). The contract SNR differs from it by 0.03–1.7 dB on the same samples, mostly because the source background now counts as interference. The ~6 dB gap between the drawn and realized values in G-Compose is the active-window vs full-window definition, not a fault.
- Tolerance for any recomputation: 0.002 dB (not relaxed).

## 4. Baseline and covariance

- **Baseline:** every sample carries a 2 s baseline.
  - Event tasks: the baseline contains no target event, and its non-target mechanisms, reference and gains match the event window.
  - evoked_avg: the baseline goes through the same N-trial averaging.
  - Short segments are never looped to make up length.
  - The baseline is separated from the event window by an edge guard of at least the filter's settling time, so a non-causal filter cannot carry the event into it.
- **Covariance C:** optional, derived from the baseline. Recorded with it:
  - `covariance_role` ∈ {`noise`, `reference`, `data`, `oracle_diagnostic`};
  - `estimation_source`, `estimator` (empirical / OAS / shrinkage), `regularization`, `effective_rank` (`contract.effective_rank`), `dtype` float64.
- **Ongoing:** the reference segment contains target activity, so its C is a **data** covariance, never a noise covariance.
- **Oracle:** the simulator's known pure-noise covariance is `oracle_diagnostic`. It is not an input a deployed model can have.
- **Average of N trials:** Cov(mean) = N⁻² Σᵢ Σⱼ Cov(nᵢ, nⱼ) (`contract.evoked_residual_covariance`). It equals C/N only for independent, identically distributed trials. Overlapping or repeated donor epochs must be checked.

## 5. Time processing operators

Applied in this order, identically to real and simulated data. They are linear, so they act on each component and on the sum alike.

1. **Generation:** internal step finer than 128 Hz (G2/G3 500 Hz, G4 256 Hz natively). Fractional delays are applied on the fine grid.
2. **Anti-alias and resample to 128 Hz:** once, on the whole record (`resample_poly`).
3. **Channel selection:** drop the subject's bad and bridge-merged channels. The same rows are dropped from the leadfield, and a bridged group's row is the mean of its members' rows.
4. **Average reference** over the kept channels: P = I − 11ᵀ/n on data and leadfield rows.
5. **Band filter** per task profile ([`profiles.yaml`](../profiles.yaml)):
   - ongoing and event: 1–45 Hz;
   - evoked_avg: 0.1–45 Hz plus baseline correction;
   - SSVEP: phase and harmonics kept;
   - Localize-MI: native band.

   Filtering runs on the long record, with edge guards, before cropping.
6. **Windows:** 2 s.
7. **ICA:** real data only. The unmixing is fitted once on the long 1 Hz high-passed copy, and its projection and effective rank are stored. ICA that would remove the target is never applied to simulated data; where a real profile projects out components, the same projection is applied to the forward model (A_eff = P_spatial · L).

## 6. Splits

See [`split_manifest.json`](../split_manifest.json) (`python -m wp0.splits`).

- **Ancestors** (real subject and session, donor record, NMM parent trajectory, spike segment) are assigned before anything is windowed or combined.
- **Real subjects:** 50/25/25, stratified by selection status, seed 20261124.
- **Synthetic ancestors:** keyed hash, so future ids have fixed splits.
- **Use of each split:**
  - calibration: fitting, donors, G4 calibration and real-vs-real baselines;
  - validation: gates;
  - test: not read before P4.
- **Localize-MI** is test only.
- A sample whose ancestors span splits is an error, not a warning.

## 7. Failures

- A failed sample is recorded with its requested index, resolved index (equal; no substitution), reason and parameters.
- The denominator counts failures.
- `Simulation_Compose/compose.py::_generate_g1` currently retries the next recipe after a G1 QC failure. It lists `g1_rejected_recipes`, but it substitutes, which this contract forbids. The fix is scheduled with T1.10/R.02; WP0 does not change generators.
