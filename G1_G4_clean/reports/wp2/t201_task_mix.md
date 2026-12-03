# T2.01 Task mix by quota (2026-12-01)

**Result: passes on calibration views.**
- Every planned block, and every training epoch drawn from the store, holds each task within 2 points of `task_mix`; in practice the deviation is 0–1 point.
- Calibration only; not a validation look.
- Outputs: `t201_task_mix.json`, and `t201_task_mix_run1_before_t206.json` for the first run.

## What was built

- **`Simulation_Common/task_mix.py`** is the sampler.
  - Each sample gets a task, then a generator family within the task, by quota per block. Counts use largest remainder, and the order within the block is shuffled.
  - This replaces per-index family rotation and independent draws.
  - Each block is planned from its own seed, so it can be re-planned alone.
  - Blocks hold at least 50 samples, because with largest remainder each share is within 1/n of target. A short tail joins the previous block.
- **`Simulation_Common/tasks.yaml`** gains three keys:
  - `task_mix`: evoked_avg 0.30, event 0.25, ongoing 0.45 (plan section 7 default);
  - `quota_tolerance`: 0.02;
  - `family_mix`, below.
- **`family_mix`** sets the families within each task. Exclusions are listed and renormalized explicitly (owner rule from T1.05):

  | Task | Families | Excluded | Renormalized by |
  |---|---|---|---|
  | evoked_avg | `erp_source` (the evoked generator) | — | 1 |
  | event | the G-Compose shares, G1 included | `background_only` (0.05): it has no local slot, so no event target | 1/0.95 |
  | ongoing | the G-Compose shares | G1 (0.10): event-only under acceptance-v5 | 1/0.9 |

  `resolve_mix` refuses three configurations: G1 in ongoing; `background_only` in event; and an exclusion without `renormalize: true`.
- **`storage/store.py`:**
  - `SampleStore.epoch_ids(split, n, rng)` picks one epoch with task counts by quota, drawing each task's samples without replacement.
  - If a task lacks samples, it raises `QuotaError`; its share is never moved to the other tasks.
  - `batches(..., epoch=ids)` reads only those ids, still shard by shard. Shards hold one task, so the quota holds per epoch, not per batch.
- **`wp2/t201_task_mix.py`:** the batch report.
- **`tests/test_t201_task_mix.py`:** 9 tests.

## Results

**Planning only** (100,000 samples; worst block):

| Block size | Worst task deviation (quota) | Blocks over 2 points with independent draws | Worst family-share deviation within a task |
|---|---|---|---|
| 50 | 1.0 point | 96 % | 4.9 points |
| 100 | 0 | 89 % | 2.5 points |
| 1,000 | 0 | 35 % | 0.3 points |

Family shares within a task are not under the 2-point rule; at small blocks they are coarse because each task holds only 12–45 samples.

**Real store** (calibration views):
- **Setup:** 2 blocks × 100 samples, written as 10 parts of 20 by the production task paths.
  - The event interference branch and the evoked residual route are drawn from `tasks.yaml`.
  - Baselines and covariances are not attached; they do not change task counts.
- **Blocks:** both match the target exactly (evoked 30, event 25, ongoing 45 per 100), with 0 failures.
- **Epochs:** 20 epochs of 100 from `epoch_ids` all meet the quota exactly. One epoch read back through `batches(epoch=...)` returned exactly its ids.
- **Refusal:** an epoch of 800 from a store of 200 raises `QuotaError` (e.g. event wanted 200, has 50).

## A defect found on the way

- **First run** (before T2.06): 9 of 50 event requests failed. The G-Compose sample drew M = 0 local slots, so there was no event target.
- **Effect:** failures are recorded, not replaced, so the realized event share fell to 21–22 % (block deviation 3.9 points). The block check failed.
- **Earlier checks missed it:** the T1.03 and T1.09 checks skipped such samples silently.
- **Fix (part of T2.06):** event requests ask G-Compose for M | M ≥ 1 (`Composer.generate(min_slots=1)`), the conditional distribution and not `max(M, 1)`. The rerun had 0 failures.

## Open points for the owner

- **Event family weights:** I used the G-Compose shares without `background_only`, renormalized. That gives G1 10.5 % of events, and `sharp_background` and `inverted_scale` 10.5 % each.
- **Event sub-tasks:** T2.02 and T2.03 add spike-wave, burst and SSVEP families. The event mix will then need sub-task weights.
- **`sharp_background`:** plan section 7 says the sharp counterexample family is for evaluation only by default, but the production mix and the v5 ongoing rows include it at 10 %. I have not changed that.
