# P1 progress gate, validation look 3 (2026-11-25)

**Verdict: the progress gate passes.**
- Rule 1 holds.
- All four P1 targets pass in at least 2 of 3 datasets.

Rules: `acceptance-v2.json`, **frozen** 2026-11-25 10:31 UTC, rules hash `77260a90…`.

**Later (2026-11-25 14:47 UTC):** `acceptance-v3.json` was frozen (hash `82abbcf5…`, supersedes v2). It weights each dataset 1/3 in the pooled reference and allows one validation look per phase gate. v3 governs every look from the full P1 gate onward. This look-3 result stays under v2 and was not re-scored.
- The amendment and the heterogeneity classification were written into the proposal before this run.
- The proposal had the same hash. v2 was frozen after the run with no rule change.

**Number of looks at validation: 3** (`reports/wp0/acceptance_v2_changelog.json` → `validation_looks`). The test split stays unread until P4.

**Commands:**
- `python -m wp1.ongoing_sims --n 1000 --out p1_ongoing_gate_r3`
- `python -m wp1.p1_gate --run p1_ongoing_gate_r3 --look 3 --out reports/wp1/p1_gate_r3.json`

## What changed since look 2, and why

The owner decided on two design changes after the EEGMMIDB result of look 2. **Nothing was fitted to EEGMMIDB.**

**1. One instrument-noise range for every montage: −22 … +4 dB.**
- This is the hull already used as the fallback range.
- Per-montage ranges made the generator depend on the recording system. They fit GigaDB and LEMON and failed on EEGMMIDB.
- Fitting EEGMMIDB would repeat that for every later dataset.
- `tasks.ongoing` now rejects per-montage ranges. Everything else is the round-2 setting (alpha height 0–16 dB).

**2. Heterogeneity amendment to v2.**
- Classification uses calibration subjects only. A core statistic whose per-dataset calibration medians span more than 1 S is "heterogeneous".
- For a heterogeneous statistic:
  - position is judged once, against the pooled validation subjects of all three datasets;
  - the simulated median pools the three views, each weighted by its share of validation subjects;
  - width and coverage stay per dataset.
- P0 is re-evaluated the same way for rule 1.

| Statistic | Calibration medians (GigaDB / LEMON / EEGMMIDB) | Spread / S | Class |
|---|---|---|---|
| Aperiodic exponent | 1.111 / 1.348 / 1.228 | 0.61 | per dataset |
| Alpha peak (dB) | 5.61 / 8.80 / 7.71 | 0.43 | per dataset |
| λ2–5 share | 0.387 / 0.435 / 0.392 | 0.61 | per dataset |
| corr 0–40 mm | 0.581 / 0.813 / 0.647 | **1.57** | **heterogeneous** |

## Result (production mix, 8,000 samples, 0 errors)

| Dataset | Exponent pos / width | Alpha pos / width | λ2–5 pos / width | corr 0–40 mm: pooled pos / width / coverage | C2ST AUC (report only) |
|---|---|---|---|---|---|
| GigaDB | **pass** 0.10 / 1.54 | **pass** 0.00 / 0.94 | fail: position 0.68 | **pass** 0.12 / 1.49 / 10 of 11 | 0.928 |
| LEMON | **pass** 0.33 / 1.55 | **pass** 0.28 / 0.92 | **pass** 0.23 / 1.26 | **pass** 0.12 / 1.49 / 40 of 40 | 0.973 |
| EEGMMIDB | **pass** 0.02 / 1.56 | **pass** 0.10 / 0.93 | **pass** 0.12 / 1.26 | **pass** 0.12 / 1.50 / 17 of 18 | 0.953 |

Coverage for every other cell is 11/11, 40/40 and 18/18.

**Rule 2:** exponent 3/3, alpha 3/3, λ2–5 share 2/3, corr 0–40 mm 3/3.

**Rule 1 (position change vs P0 ≤ 0.1 S):** holds for every statistic and dataset.

| Statistic | P0 → look 3 positions |
|---|---|
| Exponent | 1.02–1.46 → 0.02–0.33 |
| Alpha | 0.35–0.73 → 0.00–0.28 |
| λ2–5 share | 1.48–2.37 → 0.12–0.68 |
| corr 0–40 mm, pooled | 1.31 → 0.12 |

## Reported, not tuned

- **GigaDB λ2–5 share:** position 0.68 fails in GigaDB (0.52 at look 2). The statistic passes overall on LEMON and EEGMMIDB.
- **corr 0–40 mm per dataset** (report only under the amendment): positions 1.38 / 0.28 / 0.86 for GigaDB / LEMON / EEGMMIDB.
  - The simulator gives about 0.77 everywhere. The real medians are 0.57 / 0.81 / 0.64.
  - The pooled real median (0.787) is weighted by validation subjects, 40 of the 69 being LEMON.
  - Per-dataset coverage still requires each dataset's subjects to lie inside the simulated range, and it passes.
- **C2ST AUC:** 0.93–0.97, against 0.99+ at P0. The classifier still separates real from simulated almost perfectly.
- **G1:** 0 replay failures in this run. T1.11 stays open and blocking, because the look-1 failures are unexplained.

## Status

- T1.08 meets its acceptance criterion: the ongoing core statistics pass the progress gate under the frozen rules. Set to 待验收.
- The plan's full P1 gate also needs the evoked/average primary metrics (T1.02) and the remaining P1 tasks.
- T1.06 (artifact residual) can now start; it was held until this gate passed.
