# Gate report P0A: contracts and review (T0.01–T0.04), 2026-11-24

Gate criteria (sheet 关卡): all definitions executable; every known failure has a conclusion; no silent substitution; no sample crosses ancestor splits.

| Task | Output | Acceptance criterion | Measured | Status |
|---|---|---|---|---|
| T0.01 version freeze | `version_manifest.json` (`python -m wp0.version_manifest`, `--verify`) | a baseline run reproduces from the registered versions and entry points | See below | 待验收 |
| T0.02 G1 rejection replay | `reports/wp0/g1_rejection_review.md`; `reports/wp0/g1_replay_*.json` (requested/resolved index per recipe) | every failure has a conclusion; 0.002 dB not relaxed; no silent substitution | See below | 待验收 |
| T0.03 contracts | `docs/contracts.md`, `docs/sample_schema_v2.yaml`, `wp0/contract.py`, `reports/wp0/contract_check.json` | SNR, units and component sums recompute on fixed samples | See below | 待验收 |
| T0.04 registry and ancestor split | `datasets.yaml`, `split_manifest.json` (`python -m wp0.splits`) | no ancestor crosses splits; test-list hashes registered | See below | 待验收 |

**T0.01 version freeze**
- 257 code files, code digest `61d37100a9978e4a…`. The digest was taken before the WP0 code was added; `--verify` lists the additions.
- 12 asset trees hashed, plus the 5 derivative trees (~13 GB).
- 10 production entry points recorded.
- Reproduction: the T0.02 replay regenerated all 1,152 recipes of each set from the recorded code and assets, and the pre-tie-fix set reproduced exactly its known 41 rejections. `stats/real.py` and `wp0/baseline_sims.py` run from the same entry points with fixed seeds.

**T0.02 G1 rejection replay**
- 11-20 set: **41/1,152 rejected**, the same recipes as before. The two 11-22 sets: 0/1,152 each.
- Cause, all 41: active-window membership decided by float64-vs-float32 rounding.
  - 27 short `spike` events whose 95 % GFP quantile falls in the zero floor;
  - 14 exact plateau ties (`burst_oscillation`, `ersp`).
- Not the cause: reference, centering, cross terms, export of component values (closure < 1e-7).
- `requested_index == resolved_index` for all rows.

**T0.03 contracts**
- G1 recipes 0–7:
  - component closure ≤ 8.5e-8;
  - projection ≤ 4.5e-8;
  - recorded selected SNR recomputed within 1e-4 dB.
- 7 G-Compose families:
  - closure ≤ 1.6e-15;
  - full-window SNR equal to 4 decimals.
- Units: q = area × density and µV conversion are exact.

**T0.04 registry and ancestor split**

| Dataset | Calibration | Validation | Test |
|---|---|---|---|
| GigaDB | 26 | 13 | 13 |
| LEMON | 108 | 54 | 53 |
| EEGMMIDB | 55 | 27 | 27 |
| SSVEP | 18 | 9 | 8 |
| ds000117 | 8 | 4 | 4 |

- Splits are stratified by selection status.
- Synthetic ancestors (G2 clips, G3 runs, G4 draws) are split by keyed hash.
- Localize-MI is all test.
- Test-list SHA-256 values are in `split_manifest.json` and `acceptance.json`.
- `stats.real` refuses test subjects.

## Gate verdict (agent's view, for your decision)

- **Definitions executable:** yes (contract checks pass).
- **Known failures concluded:** yes (41/41).
- **No silent substitution:** not fully.
  - The WP0 tools never substitute.
  - `Simulation_Compose/compose.py::_generate_g1` still retries on G1 QC failure. That code path is unused with the current set (0 failures). Its fix is scheduled for T1.10/R.02; WP0 does not change generators.
- **No sample crosses splits:** yes for the real-subject split.
  - G1 recipes carry their own support-based split, which is not an anatomical or subject split.
  - G-Compose samples draw time courses from G2–G4 libraries without split filtering. That is fine today (no training set exists yet) but must use `split_of` before P1 generates data.

## Open points needing your decision

1. **Test subjects touched in preprocessing.** LEMON 032427; EEGMMIDB 001 and 022; SSVEP 06 and 25; ds000117 07. **Decided 2026-11-25: kept in test (option a).** Reason: three (022, 06, 07) failed QC and add no test windows; the other three (032427 ICA convergence, 001 bridge smoke test, 25 SSVEP ICA loss) were looked at only for preprocessing, never for generator or rule fitting; moving them would make the split non-random and change the test-list hashes locked in the frozen `acceptance.json`. They stay listed in `split_manifest.json` (`touched_in_preprocessing`).
2. **Which split gates.** Proposed: validation gates; calibration is for fitting and baselines.
3. **Freezing.** `acceptance.json` was frozen on 2026-11-24 after sign-off, as proposed (`rules_sha256` d639af12…).
