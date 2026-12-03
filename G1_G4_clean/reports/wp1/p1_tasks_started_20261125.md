# P1 tasks started on 2026-11-25: T1.05, T1.07, T1.09, T1.10, plus the new T1.11

These are the P1 tasks that do not touch the gated ongoing statistics, started at the owner's instruction. T1.06 (artifact residual) is held until the P1 gate passes, because it changes spatial correlation.

None of these tasks is complete. Each section says what exists, what was checked, and what is left.

## T1.05 Baseline and covariance: module done; not wired into the generators

**Code:** `Simulation_Common/baseline.py`. Tests: `tests/test_wp1_baseline.py` (7).

| Contract rule (docs/contracts.md §4) | How it is enforced |
|---|---|
| 2 s baseline, never looped | `attach_baseline` requires exactly 2 s and rejects a baseline that repeats a shorter block |
| Edge guard before the window | `split_continuous` cuts one continuous realization into [baseline \| guard 0.5 s \| window]; a baseline ending less than the guard before the window is rejected |
| Event: no target in the baseline; same non-target mechanisms and gains | target_source in the baseline is rejected; the set of (role, component) must equal the window's, and gains must match |
| evoked_avg: same N-trial averaging | N must equal the window's `log_n_trials` |
| Ongoing: same process, contains target activity | a baseline without target activity is rejected |
| C optional, derived from the baseline, with its metadata | `derive_covariance`: empirical, OAS or fixed shrinkage, estimated inside the average-reference subspace (rank n_ch − 1 kept structural); records covariance_role, estimation_source, estimator, regularization, effective_rank and dtype |
| Ongoing C is a data covariance | role is `data` for ongoing, `noise` for event and evoked_avg |
| Simulator's known noise covariance is diagnostic only | `oracle_covariance` → `oracle_diagnostic`, `model_usable: false` |

**Left:**
- The generators must produce continuous [baseline | guard | window] realizations.
  - G-Compose can do this through its `sampling.duration_s` override.
  - G1 has its own baseline arrays, and its generator files are frozen-recipe code.
- Then `tasks.event` / `tasks.ongoing` must call `attach_baseline`.
- Averaging of the evoked baseline waits for T1.02.

## T1.07 Condition inputs: fields and tool done; ablation needs a trained model

**Already in place since T1.01:** `task_type`, `log_n_trials` and `montage` are written into every SampleV2. `SampleV2.validate` rejects missing fields and a task_type that disagrees with the sample.

**New:**
- `eval/shuffle_condition.py`:
  - `encode` (one-hot task, log N, one-hot montage; an unseen montage gets a zero block);
  - `shuffle` (permutes model-input copies within a batch, one permutation per field; marginals kept, stored samples untouched);
  - `ablation` (change of a per-sample metric, with a bootstrap 95% interval).
- Tests: `tests/test_wp1_conditions.py` (4). They check that a metric that uses the condition shows a negative change, and one that ignores it shows exactly 0.

**Left:** the ablation report itself. It needs a trained model, so it runs at training time.

## T1.09 Storage: audit done, label-free writer option added

**Audit:** `python -m wp1.t109_storage --n 40` → `reports/wp1/t109_storage_audit.json`. Data: the 200-record `compose_dense_validation`, whose config hash equals the current compose config.

| Field group | MB per sample |
|---|---|
| Dense labels (fs4, fs3 × 3, fs2, ERD-modulated fs3) | **9.67** |
| Background factors (LBO coefficients, alpha coefficients) | 1.27 |
| Sensors (clean + noisy, 64 × 256 float32) | 0.13 |
| Slot factors | 0.03 |
| Metadata | 0.01 |
| **Total** | **11.10** |
| **Without rebuildable labels** | **1.43** (target ≤ 2.5) |

**Rebuild check (40 records):**
- Every label is rebuilt from the float32 factors by `Composer.reconstruct` and the averaging operators.
- Max relative error against the stored float32 labels is ≤ 6e-8 for non-G1 records, i.e. float32 rounding.
- The 3 G1 records reach up to 7e-6, because the G1 recipe cache changed after the dataset was written (T1.10).
- `labels/background_fs3_modulated` is a byte-identical duplicate of `labels/background_fs3` in every checked record.

**Code:**
- `Simulation_Compose/storage.py`: `store_labels: false` drops all dense labels. `ComposeDataset.labels(i)` returns stored labels or rebuilds them.
- The option defaults to on and is not in `compose.default.yaml`, so the written format and the config hash (`e2035990…`) are unchanged.
- Test: `test_storage_without_labels`.

**Left:**
- An end-to-end write/read test of the label-free format on real geometry.
- Shared geometry and forward across shards.
- Sharding by access pattern.
- The separate error reports (quantization, low-rank, closure, sensor, spectral).
- Then the float16 trial per module.

## T1.10 Regression baseline: drift verified independently; references not rewritten

**Compare against the 11-20 references** (`scripts/compose_regression.py --compare` → `reports/wp1/t110_regression_compare.json`):
- G2_legacy, G3_tvb and G4_jr are bit-identical.
- G1_plain and G1_recipe differ.

**Independent check of the G1 differences** (`python -m wp1.t110_g1_drift` → `reports/wp1/t110_g1_drift.json`). Each mismatched array was compared with two explanations: a pure gain, and the 11-22 temporal-centering change, which is a per-row offset constant in time.

| Array | Explained by | Residual |
|---|---|---|
| Foreground source and sensor (plain, recipes 0 and 1) | gain + per-row constant (centering, C1) | 0 |
| Background source and sensor | pure gain (1.05–1.07) | 0 |
| Sensor noise | pure gain (1.01–1.11); covariances by its square | 0 |
| Sums (sensor, source_total, clean_sensor, baseline_sensor, noise covariances) | parts with different gains | 1–3% |
| Recipes 7 and 1151 | unchanged | relative difference < 1e-4 |

No difference is left unexplained by the documented 11-22 changes.

**Not done, on purpose:** the references in `reports/compose/regression/` were **not** rewritten. Writing new G1 references waits for:
1. the T1.11 fix, so a reference does not record a G1 state with a known open replay defect;
2. your approval to rewrite references (a standing item).

The old references stay frozen as the 11-20 record.

**Also fixed under T1.10:** G-Compose silently substituted a G1 recipe that failed G1's quality gate, against contracts §7. It now raises `G1RecipeRejected` with the requested index and recipe.
- `g1.max_recipe_attempts` is no longer read. It stays in `compose.default.yaml` until the next config version, to keep the hash.
- Test: `test_g1_rejection_is_not_substituted`.

## T1.11 (new, blocking) G1 order-dependent replay defect

Added to the task sheet with status 未开始. It is a correctness bug, not a realism issue:
- It must be reproduced under fixed seeds and a fixed draw order, then fixed, before training data is generated (P3 final gate).
- G1 stays report-only until then.

Evidence so far: 10 failures in validation look 1, all second draws of a recipe in one worker. Not reproduced in fresh processes, nor in looks 2 and 3.
