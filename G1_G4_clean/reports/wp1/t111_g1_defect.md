# T1.11 G1 order-dependent replay defect (2026-11-25)

**Update 2026-11-29:** the owner's containment rules are implemented; see [t111_containment.md](t111_containment.md). T1.11 still blocks P3.

**Status: not reproduced; root cause not found. A guard is in place that makes any recurrence fail loudly with a diagnostic record. T1.11 stays open and blocking for the P3 final gate.**

## What happened (validation look 1, 2026-11-24 17:51–18:20 UTC)

**Run:**
- `wp1.ongoing_sims --n 1000 --jobs 20`, with `OMP/OPENBLAS/MKL_NUM_THREADS=1`.
- The work list puts the 1,000 G1 jobs first; pool.map has chunksize 2.
- Job i uses recipe `eligible[perm[i mod 823]]`, so jobs 823–999 are second draws.

**Failures:** 10 of 1,000 G1 jobs, all with `multiscale.generate_residual_patterns: Residual draw has zero/nonfinite energy after coarse-mode projection`. Nine `RuntimeWarning`s at `transformed -= q @ (q.T @ transformed)` appear in the log between progress 800 and 1,000. The projection itself produced non-finite values.

| Observation | Evidence |
|---|---|
| Not random over jobs | All 10 failures are among the 177 second draws, and all lie in jobs 954–999 (the last ~13 s of the G1 phase). Chance probability ≈ 1e-13. |
| Per worker and persistent | Each failing chunk (954/955, 958/959, 982/983, 994/995) failed on both of its jobs. The chunk partners of the two single failures, 964 and 998, are recipes without the residual step, and they passed. |
| Several workers at once | At least 6 of the 20 workers went bad within seconds of each other. |
| The only persistent object on that path | All 684 residual-using recipes share one operator key (fraction 0.1, length 10 mm, 8 components, 256 modes). Each worker therefore builds the residual operator (SuperLU factor of M + l²K, projection basis q, √mass) once and reuses it for every later draw. |
| Not seen again | Looks 2 and 3 (same recipes, seeds and order; 16 and 14 workers) had 0 failures and 0 warnings. |

## Reproduction attempts (fixed seeds and draw order)

| Attempt | Draws | Failures |
|---|---|---|
| Earlier: each failing recipe in a fresh process, twice in a row, and after 31 other recipes | ~30 | 0 |
| Sequential replay of all 1,000 gate draws in one process, in order (`scratchpad t111/seq_replay.py`) | 1,000 | 0; all 177 second draws equal their first draw |
| Worker emulation: first draw, then the jobs one of 20 workers would see (stride 40), then the second draw, for each of the 10 failures | 10 × 43 | 0, no warnings |
| Heap poisoning (freed NaN and 1e308 blocks of many sizes) before each failing recipe, solve instrumented | 50 | 0; the solve was never non-finite |
| NaN in recycled matmul output buffers (OpenBLAS beta = 0 handling) | 600 products | 0 |
| Look-1 conditions rerun: 20 workers, G1 block then compose_full, full ongoing path (stress run a) | 2,000 | 0 |
| Same, guard installed (soak runs b and c) | 2 × 2,000 | 0; no incident; G1 job median 6.2–6.3 s vs 7.0 s unguarded (no measurable cost) |

**Ruled out:**
- Libraries changed: numpy 2.4.4 and scipy 1.17.1 have been installed since 11-06.
- Inputs changed: the G1 assets were last written on 11-20 and 11-22.
- Another process wrote files: only a report changed during the run.
- BLAS threading: pinned to 1 thread.
- Threads in the worker: none on the path.
- Shared nested config dicts: copies are made before mutation.
- Support-cache mutation: not used by these recipes.
- Our layer writing G1 arrays in place: float64 copies.

## What was changed (no G1 file edited; frozen-recipe identity intact)

`Simulation_Common/g1_guard.py`:
- `VerifiedOperatorCache` replaces the plain dict that G1 would create for `simulator._multiscale_operator_cache`. G1's function accepts any mapping.
- On insert, it fingerprints the operator: SHA-256 of q and √mass, and a fixed-seed probe solve through the factor.
- On every reuse, it re-checks all three.
- A difference raises `G1OperatorCacheCorrupted` and writes `reports/wp1/t111_incidents/incident_*.json` with what changed, the pid, build and reuse counts, process and system memory, and the probe difference.

**Installed in:** `Composer.g1_simulator` (all G-Compose and P1-runner G1 use) and `wp0.baseline_sims._g1`.

**Effect on outputs:** none.
- `tests/test_t111_g1_guard.py`: guarded output is bitwise equal to unguarded output.
- A recipe replayed after two others in the same process equals its first draw.
- Synthetic tests: a 1e-12 change in q is caught and recorded; a swapped factor is caught.

## What this does and does not settle

- **Does:** a recurrence of the observed mechanism can no longer pass silently or as an unexplained failure. A corrupted cached operator is detected at its next use, the sample fails loudly (no substitution), and the incident record gives the data needed for a root cause. It also covers the worse case of a corruption that gives finite but wrong values.
- **Does not:** explain why several workers' operators (or their inputs) went bad at the same moment in look 1. If the cause lies upstream of the cache (for example the bundle or the mask), the guard will not see it; the existing finite-energy check still fails loudly there.
- **Proposed before training-data generation (P3):**
  1. Keep the guard on in every generation run.
  2. Write G1's per-sample content hash into the training manifest, and re-verify a random 1% of samples in fresh processes.
  3. Treat any incident as blocking.

  T1.11 stays open until either a recurrence is diagnosed or the owner accepts this containment.

**Total since look 1:** about 4,500 G1 draws under fixed seeds and order, 3,000 of them under look-1 conditions (20 workers, each run being 1,000 G1 jobs plus 1,000 compose jobs). There were 0 failures. Looks 2 and 3 add 2,000 more G1 draws, also with 0 failures.
