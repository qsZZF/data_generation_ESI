# Gate report P0B, complete (2026-11-25)

This supersedes `gate_P0B_wp0.md`, which covered T0.05–T0.11 only. P0B now also has T0.12 and T0.13, plus Steps B and C of the 2026-11-25 instructions.

| Item | Output | Status |
|---|---|---|
| T0.05–T0.11 | see `gate_P0B_wp0.md` | 待验收 |
| T0.12 slope diagnosis | `reports/slope_diagnosis.md` | 待验收 |
| T0.13 frequency diagnosis | `reports/freq_diagnosis.md` | 待验收 |
| Step B: baseline fields | `reports/wp0/baseline_P0_v2.json` → `fields` | done |
| Step C: acceptance-v2 | `acceptance-v2.json` (**proposed, not frozen**); change log `reports/wp0/acceptance_v2_changelog.json` | needs your decision |

## Gate checks (agent's view)

**Measures reliable, denominators complete.**
- 8,000 of 8,000 P0 samples ran with no errors.
- T0.12: 800 of 800 samples and 140 of 140 filter checks ran with no errors.
- The P0 run at 1,000 per family reproduces T0.12's A1 condition exactly (max difference 0).

**Rules and test lists frozen.**
- v1 is frozen.
- v2 is written but not frozen (see below).
- The test-list hashes are unchanged in both.

**Causes located.**
- **Flat slope:** the production iid white sensor noise. The source spectra are not too flat; the clean signal is too steep.
- **Low frequency:** three separate causes:
  - G2 spikes measured with a rhythm descriptor;
  - the G3 `alpha_candidate` preset produces delta;
  - uniform G3 region draws read by an argmax.

## Step B: fields added to the baseline

For every ongoing statistic and dataset, the baseline now records:
- real IQR for validation and for calibration;
- pooled S;
- simulated IQR for the production mix and per family;
- the number of distinct simulated parents (8,000 for the mix, 1,000 per family);
- the new statistic `eig_2to5_share`.

These come from the P0 run at 1,000 per family: `stats_cache/baseline_P0_v2` (production noise, stable seeds).

The T0.11 file `baseline_P0.json` is kept unchanged as the v1 record. Two points about it:
- T0.11's original draws cannot be replayed, because their seed used Python's per-process string hash.
- `baseline_report.py` now refuses to re-score them against the extended real cache.

## Step C: acceptance-v2 and the P0 recompute

**Pooled S (median calibration IQR of GigaDB, LEMON, EEGMMIDB):**

| Statistic | S |
|---|---|
| Aperiodic exponent | 0.391 |
| Alpha peak | 7.34 dB |
| λ2–5 share | 0.0788 |
| corr 0–40 mm | 0.148 |

**Coverage thresholds:** 9 of 11 (GigaDB), 36 of 40 (LEMON), 15 of 18 (EEGMMIDB).

**P0 under v2, production mix:**

| Dataset | Exponent pos / width | Alpha pos / width | λ2–5 pos / width | corr 0–40 pos / width | Verdict |
|---|---|---|---|---|---|
| GigaDB | 1.02 / 2.30 | 0.43 / 0.73 (pass) | 1.48 / 2.16 | 0.18 / **3.74** | 1 of 4 pass |
| LEMON | 1.46 / 2.30 | 0.73 / 0.72 | 2.37 / 2.14 | 1.47 / **3.74** | 0 of 4 |
| EEGMMIDB | 1.13 / 2.32 | 0.35 / 0.72 | 1.97 / 2.12 | 0.34 / **3.73** | 0 of 4 |

- Position passes at ≤ 0.5. Width fails only if its interval lies entirely outside 0.75–3.
- Coverage passes everywhere.
- The three alpha width intervals end at 0.75. GigaDB passes and EEGMMIDB fails on rounding at that bound.

**Two requested statements are not supported by the record, so I have not written them.**
1. "The v2 rationale was written before the T0.11 results were seen." The T0.11 results were reported in chat on 2026-11-24. The v2 request came at 16:10 UTC on 2026-11-24 (00:10 on the 25th, local time).
2. "No v1 failure becomes a v2 pass." True at gate level and for the production mix. **False for single families:** EEGMMIDB `alpha_peak_db` flips from fail to pass for 6 families (5 on the original T0.11 draws). v2 scales the alpha position by the pooled S (7.34 dB) instead of EEGMMIDB's own W1 tolerance.

The change log states both as they are. Because two conditions of the freeze instruction do not hold, v2 is left **proposed** for your decision. The rules hash of the proposed file is `63113e24…`.
