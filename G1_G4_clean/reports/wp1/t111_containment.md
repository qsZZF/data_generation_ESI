# T1.11 G1 replay defect: containment implemented (2026-11-29; thread pin 2026-11-30)

**Status: containment accepted by the owner (2026-11-30); T1.11 itself 进行中.** The root cause of the look-1 failures is still not found, so the T1.11 decision stays open and blocks the P3 final gate. Any incident blocks. The owner made the thread pin below part of the acceptance before the first production batch.

Background, the attempts to reproduce and what was ruled out: [t111_g1_defect.md](t111_g1_defect.md).

## The owner's rules and where each is enforced

| Rule | Implementation |
|---|---|
| Guard always on | Every G1 simulator used for data goes through `g1_guard.install`: `Composer.g1_simulator`, `wp0.baseline_sims`, and now also `scripts/compose_regression.py`. Consumers refuse an unguarded simulator (`assert_guarded`): the store's `Rebuilder.g1`, the recheck and the order check. There is no switch to turn it off. |
| Cache as a read-only private copy | `VerifiedOperatorCache` stores its own copy of each operator, with q and √mass read-only. A write through any reference raises; changes to the caller's arrays don't reach the cache. The SuperLU factor can't be copied and is covered by the probe solve. |
| (tightened) | The first-build fingerprint of a key is its reference for the life of the process. Every reuse, re-insert and rebuild after eviction must match it. Before, a re-insert re-fingerprinted whatever it was given. Re-inserting the object the last verified read returned is now free, so the guard costs less than before. |
| Content hash | Every G1 component in the store carries `content_sha256`, the SHA-256 of its float64 array. The writer replays each G1 draw in the same process and requires a bitwise match. On read, the replay is checked bitwise again. A mismatch writes an incident and refuses the sample. |
| 1 % recheck in a new process | `python -m wp1.t111_recheck <store>` replays a random 1 % of the store's G1 draws (at least one). Each chunk runs in a newly spawned process that is used once, with the generation thread count, and the hashes are compared bitwise. |
| First production batch rechecked fully | The first recheck of a dataset root replays every G1 draw (mode `full`); later ones use 1 %. `--full` forces it. |
| Any incident blocks | An incident raises in the drawing process and writes `reports/wp1/t111_incidents/incident_*.json`. While any record exists, `check_clear` refuses. This covers finalizing a store part with G1 replays (the part stays invisible), the recheck verdict, and `t111_recheck.status`. Only the owner removes records. |
| Thread count pinned (2026-11-30) | Every draw of a guarded G1 simulator (`generate_sample`, `generate_source`, `generate_sensor`) runs inside `g1_guard.pinned()`: one thread for every BLAS/OpenMP pool, whatever the caller or the environment set. If the limit does not take effect the draw is refused (`G1ThreadPinError`, an environment error, no incident). `install` turns the simulator into `GuardedG1SourceSimulator`, a subclass defined in `g1_guard` (no G1 file changes; it still pickles). Each store part with G1 replays records `g1_guard.environment`: the pin and the identity of every loaded BLAS pool (library, version, kernel architecture, threading layer). The recheck replays a draw only if its own environment matches every part that holds the draw; otherwise the verdict is `environment_mismatch`: no replay, no incident, not accepted. A part without the record (written before the pin) is refused the same way. |
| Still blocks before P3 | A dataset is accepted (`t111_recheck.status(root)`) only if the latest recheck passed, every part with G1 draws was covered, and no incident record exists. The P3 gate must require this and the open T1.11 decision. |

## Checks

**Order check** (the sheet's acceptance: same-worker replay in any order equals a new process, bitwise; `python -m wp1.t111_order_check --n 200 --jobs 10`; `t111_order_check.json`):
- 200 recipes, 150 of them sharing the residual operator.
- 10 persistent workers each replayed their recipes twice, in shuffled positions and interleaved: 400 draws.
- 20 fresh one-use processes made the references.
- 0 errors, 0 differences from the fresh replays, 0 second draws that differ from the first, 0 incidents.
- 10 operator builds (one per worker) and 290 verified reuses.

**Recheck on a real store** (the T1.09 check store; 171 samples, 51 G1 components from 6 G1 draws):
- First recheck: mode `full`, 6 of 6 draws replayed in 6 new processes, 0 mismatches, pass.
- Second recheck: mode `fraction`, 1 draw, pass.
- `status`: accepted; all 6 parts with G1 covered; 0 incidents.

**Thread pin:**
- Inside a caller's `threadpool_limits(4)`, a guarded draw equals the plain single-thread draw bitwise (`test_t111_g1_guard`). Without the pin, this machine's OpenBLAS defaults to 24 threads.
- Generation already drew G1 at one thread (`reproducibility.blas_threads: 1` in G-Compose; the T1.10 references are single-thread), so stored data and references are unchanged.
- The pin costs about 1 ms per draw; a G1 draw takes about 1 s.
- `test_recheck_uses_recorded_thread_pin`: a part whose record says 24 threads, or that has no record, gives `environment_mismatch` with no incident and is not accepted; with the true record restored the recheck passes.

**Output identity:** guarded output equals unguarded output bitwise. The guard test and the G1–G4 regression compare both pass.

**Tests:**
- `tests/test_t111_g1_guard.py` (9 tests). They cover:
  - the read-only private copy, detached from the caller;
  - corruption below numpy's write protection, which is caught and blocks;
  - a swapped factor;
  - a rebuild that differs from the first build;
  - content hashes, including a one-ulp change;
  - `assert_guarded` (now also requires the pinned class);
  - the thread pin and the environment record.
- `tests/regression/test_t111_g1_containment.py` (4 tests, real recipes). They cover:
  - the write-time replay check, and a one-ulp drift at read time (incident, refused, next G1 part blocked);
  - a mismatching hint refused at write;
  - the recheck in new processes: full, then 1 %, then a planted mismatch, which fails, writes an incident and is not accepted.

## What this does not settle

- The look-1 mechanism is still unexplained.
- If the cause lies upstream of the operator cache, the cache checks won't see it. Those checks are the fingerprints and the read-only copy, which act at the next use; the upstream causes would be in the bundle, the mask or the RNG.
- The content hash and the new-process recheck do catch such a cause in the stored data, at 100 % for a first batch and 1 % after that. The draw-time finite-energy check in G1 still fails loudly.
- The pin fixes the thread count, and the record names the BLAS build and kernel. A recheck on a CPU where OpenBLAS picks another kernel is refused as an environment mismatch rather than compared, so production generation and its rechecks should run on the same machine type.

## Files

- **Changed:**
  - `Simulation_Common/g1_guard.py`: private read-only copy, first-build reference, `content_hash`, `record_incident`, `incidents`, `check_clear`, `assert_guarded`; thread pin (`pinned`, `GuardedG1SourceSimulator`, `blas_environment`, `environment_differences`);
  - `storage/store.py`: G1 content hash, bitwise replay checks at write and read, the guarded and thread-pinned `Rebuilder.g1`, finalize refused while incidents exist, `g1_guard.environment` recorded per part;
  - `scripts/compose_regression.py`: guard installed;
  - `tests/test_t111_g1_guard.py`.
- **New:**
  - `wp1/t111_recheck.py` (2026-11-30: replays only at the recorded environment, verdict `environment_mismatch`), `wp1/t111_order_check.py`;
  - `tests/regression/test_t111_g1_containment.py` (2026-11-30: `test_recheck_uses_recorded_thread_pin`).
- **Not changed:** G1 files (frozen-recipe identity) and `Simulation_Compose/` (pin digest).
