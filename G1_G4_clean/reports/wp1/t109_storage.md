# T1.09 Storage: shared assets, factored sources, on-the-fly pooling (2026-11-29)

**Status: 待验收.**

Production samples (SampleV2) now have a store:
- geometry and forward are stored once per dataset;
- source components are stored as generator factors;
- dense multilevel labels are never stored, and pooling runs on the fly;
- float32 is the default.

Every error the acceptance criterion names is reported separately below. On real calibration output:
- the per-sample target is met: median 0.41 MB, max 1.94 MB, against 2.5 MB;
- the float32 format is exact to float32 rounding;
- float16 fails the closure contract in every module, so float32 stays.

No generator file changed. The G-Compose code digest and the P1 pin are untouched.

## Format (`storage/`)

| | What is stored | Where |
|---|---|---|
| Forward A of each observation view | once per dataset, float64, content-addressed and hash-checked on read | `assets/forward/` |
| Geometry for labels | valid mask + fs4/fs3/fs2 parent maps, digest-checked | `assets/pooling/` |
| Generator config | the G-Compose config, so a reader can rebuild a Composer without the producer | `assets/config/` |
| Sensor, baseline sensor, sensor-domain components | float32 | shard |
| Covariance | float64 (schema) | shard |
| Source components | a codec, see below, plus a fingerprint (energy + fixed ±1 projection) checked on rebuild | shard |
| Metadata, extra (SNR, baseline record, task parameters) | JSON | shard |

**Source codecs**, in order of preference:
- `compose`: the G-Compose factored record (LBO coefficients, slots, residual seed). It is stored once per shard and shared by every view and component of that parent. Rebuilt with `Composer.reconstruct`.
- `g1`: the G1 recipe index; the recipe set's SHA-256 is recorded. Rebuilt by recipe replay, which is first in the plan's storage order.
- `lowrank`: support rows at the block's exact numerical rank; ERP patches are rank ≤ number of patches. Rows where U·V would lose float32 precision relative to the row itself (overlapping patches that cancel) are stored explicitly, so every row is exact to float32.
- `sparse_rows`, then `dense` as a counted fallback.
- `sensor_projection`, only for a diagnostic-only role (`simulated_brain_nuisance`) with no cheaper form. Today that is the evoked `simulated_trials` residual, an N-trial average of the LBO process that is full rank. A·x on the sample's view is stored, and the component records `source_truth: not_stored`. Closure and the sensor sum are unaffected; `nuisance_source` is unavailable for these samples, and `SampleStore.sample()` refuses them.
  - **Owner decision:** the alternative is a 21 MB dense array per such sample. `diagnostic_without_factors: dense` switches to it.

**Writer and reader contract** (`SampleStoreWriter` / `SampleStore`):
- Every factor-coded component is rebuilt at write time and compared with the generator's dense array (`verify: all`). On read, the fingerprint is checked.
- Atomic shard and manifest writes. Parts are written independently (one per worker) and share the content-addressed assets.
- A failed sample is recorded with its requested index and reason (`fail`) and never replaced. Duplicate ids are refused.
- **Sharding by access pattern:** one shard holds one (split, task_type), and the views of one parent stay in one shard so they share its factors. `batches()` draws shard-locally: shards in random order, samples shuffled within a shard.

**Pooling** (`storage/pooling.py`, `PoolingOperator`):
- Intensive units (relative, current density) use the unweighted mean over valid children. A·m uses the sum. Unknown units are refused.
- A parent without a valid child has an empty row and is False in `valid_mask(level)`.
- The operator equals `Composer.averaging` exactly at all three levels.
- Model code imports it and checks `digest()` against the manifest; `coo()` hands it to any framework.

## Check on real output (`python -m wp1.t109_storage_check --n 3`; `t109_storage_check.json`)

The check covers 45 parents and 171 samples, all on calibration views, each with its T1.05 baseline and OAS covariance:
- ongoing: 8 families;
- event: 4 families × 3 branches;
- evoked_avg: 3 routes.

It produced 0 errors and 0 failures. A repeat write is bit-identical. Codecs used: compose 252, g1 51, lowrank 18, sensor_projection 3.

**Errors of the float32 format, by category.** Each figure is the max over samples of max|Δ| / max|reference| against the in-memory float64 sample.

| Category | Quantity | Max |
|---|---|---|
| Quantization | sensor / baseline sensor / sensor components | 5.6e-8 / 5.6e-8 / 5.8e-8 |
| | covariance (float64) | 0 |
| | low-rank and sensor-projection factors | 9.2e-8 / 4.5e-8 |
| Low-rank | codec rank (exact, not truncated) | median 3, max 4 |
| | rows stored explicitly | median 0, max 1415 of 5651 |
| Closure (factors) | compose and g1 rebuilds vs the generator's dense arrays | 0 (bit-identical) |
| | fingerprints | 0 |
| Sensor | Σ stored components through the stored A vs the stored sensor (contract 1e-6) | 8.0e-8 |
| Spectral | band power of the pooled fs3 target, (ROI, band) within 60 dB of the strongest | 4.4e-5 dB (evoked); 0 ongoing / event |
| | sensor band power | 2.1e-6 dB |
| Event shape | GFP peak latency / amplitude, event and evoked | 0 samples / 4.5e-8 |
| Labels | pooled fs3 target vs `averaging @ reference` | 5.7e-8 |

**Low-rank as a lossy option** (a trial; the format doesn't use it): truncating the dense target to rank r gives the relative Frobenius errors below.

| r | median | max | MB |
|---|---|---|---|
| 16 | ≈ 0 | 0.77 | 1.3 |
| 64 | ≈ 0 | 0.48 | 5.3 |
| 128 | ≈ 0 | 0.31 | 10.6 |

The near-zero medians are patch targets, which are low-rank anyway; the maxima are the G-Compose ongoing fields. Truncation is no use for ongoing targets, and the factor codecs are smaller and exact.

**Size.**

| | median | max |
|---|---|---|
| All samples | 0.41 MB | 1.94 MB |
| Ongoing | 0.93 MB | 1.05 MB |
| Event | 0.31 MB | 0.60 MB |
| evoked_avg | 0.41 MB | 1.94 MB |
| Disk (compressed) | 0.45 MB per sample | |

The views of a parent share its factors, which is how the store writes them.
- **Single-view bound:** an ongoing parent written with one view would cost 2.52 MB, 0.6 % over the target. The 3 views used here bring it to 1.05.
- **Assets:** 533 MB for 51 views, about 10.5 MB per view, stored once per dataset.

**Float16 trial, per module** (scaled float16, one scale per row). Candidate only if the max error < 1e-3, the band error < 0.1 dB, and closure ≤ 1e-6. The plan says correctness checks are not relaxed.

| Module | Max error | Band error | Closure | MB saved (median) | Candidate |
|---|---|---|---|---|---|
| Sensor arrays | 2.4e-4 | 0.016 dB | 4.4e-4 | 0.13 | no (closure) |
| G-Compose coefficients | 4.3e-4 (target) | 0.0095 dB | 2.7e-4 | 0.06 | no (closure) |
| Low-rank / sparse factors | 4.8e-4 | 0.13 dB | 3.7e-4 | 0.02 | no (closure, band) |

Float16 meets the 1e-3 budget, but the stored components no longer sum to the stored sensor within the contract. The savings are also small, since the format is already under target. **float32 stays** (plan: "otherwise keep float32").

**Throughput and memory** (one process; Composers built from the stored configs):

| | Seconds per sample |
|---|---|
| Ongoing (G-Compose rebuild of the fs5 field) | 0.69 median |
| Event | 0.20 median |
| G1 replay | 0.99 median, max 3.1 |
| evoked_avg | 0.05 |

- Random access gives 1.75 samples/s; shard-local batches give 5.7 samples/s.
- Peak RSS is 1.44 GB, mostly the Composers and the G1 simulator.
- Write time is 0.57 s per sample, including the rebuild check.

**Open for T2:** at a few samples per second per core, training needs either several loader workers or a training-time cache of pooled labels (fs3 is 1.3 MB). The dense labels are rebuildable, so such a cache can be dropped at any time.

## Files

- **New:**
  - `storage/__init__.py`, `storage/pooling.py`, `storage/codecs.py`, `storage/store.py`;
  - `wp1/t109_storage_check.py`;
  - `tests/test_t109_storage.py` (13 tests; 2 need the G-Compose geometry).
- **Unchanged:** `Simulation_Compose/` (including its `storage.py`, used read-only for the record format), `Simulation_Common/`, G1. The pin's code digest covers `Simulation_Compose/*.py` only.
- **Earlier step, still valid:** the 11-25 audit `t109_storage_audit.json` (dense labels 9.67 of 11.10 MB in the G-Compose validation format) and `store_labels: false` in `Simulation_Compose/storage.py`.
- **Test suite:** 780 OK, 11 skipped (`test_suite_t109.log`).
- **Not done:** long-record slicing (a later option in WP6; no long records exist yet); a production writer for G2/G3/G4 sample types beyond what the task paths emit.
