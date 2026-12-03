# Full P1 gate: validation look 4 (2026-11-28)

**Result: PASSED.** Both the ongoing progress rules and the evoked rules pass under frozen acceptance-v4 (769e70b5…, frozen 09:27 UTC). T1.02 is accepted at the gate with no core failure.

| | |
|---|---|
| Look | 4, the single full-P1-gate look of the v3/v4 look policy. Looks 1–3 were the progress-gate looks under acceptance-v2. |
| Reason | The full P1 gate after T1.06 and T1.02, as the owner set out on 11-25. |
| Rules | acceptance-v4: ongoing rules copied from v3 (equal dataset weights for the heterogeneous corr 0–40 mm); evoked rules new. |
| Generator | wp1-ongoing-v2 (artifact residual on); evoked_avg as of 11-28. G-Compose pinned to the look-3 libraries (`p1_pinned: true` in both runs; `gcompose_pin.md`). |
| Validation data read | The 69 ongoing validation subjects' cached statistics; the 4 ds000117 validation subjects' cached evoked statistics and their epochs (donor bank `ds000117_validation.npz`, built inside this look). Test subjects: not read. |
| Tuning after the look | None. |

## Ongoing (`python -m wp1.p1_gate --run p1_ongoing_gate_r4 --look 4` → `p1_gate_r4.json`)

The run has 8,000 samples (8 families × 1,000), 0 errors, and no T1.11 cache incident.

- **Rule 1** (no core position worsens by more than 0.1 S against P0): **passes**. All 12 positions improved.
- **Rule 2** (each target passes position and width in ≥ 2 of 3 datasets): **passes**.

| Statistic | GigaDB | LEMON | EEGMMIDB | Look 3 (v2) |
|---|---|---|---|---|
| Aperiodic exponent | 0.10 pass | 0.34 pass | 0.01 pass | 0.10 / 0.33 / 0.02 |
| Alpha peak (dB) | 0.02 pass | 0.29 pass | 0.09 pass | 0.00 / 0.28 / 0.10 |
| λ2–5 share | **0.72 fail** | 0.21 pass | 0.14 pass | 0.68 / 0.23 / 0.12 |
| corr 0–40 mm (pooled position) | 0.33 pass | 0.33 pass | 0.33 pass | 0.12 (subject-weighted pool) |

Values are positions in S units. Coverage is complete except corr 0–40 mm: 10/11 in GigaDB and 17/18 in EEGMMIDB.

**Reading:**
- corr 0–40 mm moved from 0.12 to 0.33, mostly because v3/v4 weight the three datasets equally instead of by subject count. On calibration subjects it had been 0.497, so the validation margin is wider than the calibration margin.
- GigaDB λ2–5 still fails, as at look 3. It is reported, not tuned.
- The C2ST AUCs (report-only) are 0.93, 0.97 and 0.95.

## Evoked (`python -m wp1.evoked_gate look --look 4` → `evoked_gate/look4.json`)

Leave one subject out over 11 subjects (7 calibration + 4 validation). Each fold refits the SNR and pre-event ranges by the frozen joint rule. The pool has 22,000 rows; the folds kept 3,072–5,925 rows, all ≥ 1,000.

| Statistic | Class | Position (S) | Width [95 % CI] | Coverage (need 9 of 11) | Result |
|---|---|---|---|---|---|
| RMS–N slope | residual | 0.33 | 1.05 [1.01, 1.08] | 10/11 (sub-11 out) | pass |
| Baseline ratio | residual | 0.12 | 3.08 [2.84, 3.27] | 11/11 | pass (see below) |
| ± residual exponent | residual | 0.15 | 1.40 [1.36, 1.45] | 11/11 | pass |
| ± residual / evoked | signal | 0.01 | 2.64 (lower bound only) | 11/11 | pass |
| GFP peak / baseline | signal | 0.15 | 2.13 (lower bound only) | 11/11 | pass |
| GFP peak latency | report-only | 0.43 | 1.86 | 11/11 | — |
| Topographic components | report-only | 1.00 | 0.00 | 10/11 | — |

**Notes:**
- **Baseline-ratio width:** its point value (3.08) is above the residual class's 3.0 bound, but its 95 % interval [2.84, 3.27] is not entirely above it. Under the frozen rule it passes; the margin is thin. The pre-event amplitude range (0.3–1.3) is what opened this width from 0.48.
- **Report-only:**
  - Fold stability: no fold's ranges differ from production by more than 3 dB or 0.3.
  - The shipped calibration fit, scored directly on the 4 validation subjects: positions 0.00–0.51; coverage 4/4 on all core statistics.
  - Topographic components: the simulated median is 2 against a held-out median of 3; this statistic is discrete.

## Not changed by this look

Nothing was tuned after reading these results. Production ranges are still the calibration fits. v4 stays frozen.
