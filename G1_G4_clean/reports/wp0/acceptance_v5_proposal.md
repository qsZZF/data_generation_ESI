# acceptance-v5: frozen 2026-11-30 06:52 UTC (rules_sha256 97e13020…)

`acceptance-v5.json` was built by `python -m wp0.acceptance_v5 --changelog reports/wp0/acceptance_v5_changelog.json --freeze`. A frozen v5 is never rewritten. It supersedes frozen v4 (769e70b5…); every v4 section not named below is copied verbatim.

Approved by the owner on 2026-11-30, with the decisions recorded in the changelog. Nothing read for the build came from validation or test data:
- event and topography scales come from calibration subjects;
- the P1 reference positions are copied from the recorded look-4 reports.

## Event rules (P2 targets: T2.02 MMIDB, T2.03 SSVEP)

| Dataset | Core statistic | Class | S (calibration) |
|---|---|---|---|
| EEGMMIDB | mu_erd_contra | signal | 0.327 (IQR of 140 subject × task × hand values) |
| EEGMMIDB | mu_lateralization | signal | 0.268 |
| SSVEP | snr_f_db | signal | 3.00 dB (14 subjects) |
| SSVEP | apparent_latency_ms | property | 11.5 ms |

**Gate procedure by dataset:**

| Dataset | Gate | Coverage need | Reported beside the gate |
|---|---|---|---|
| EEGMMIDB | 18 validation subjects; generator fitted on the calibration subjects (v3 style) | 15 of 18 | 10-fold over all 53 subjects (need 48) |
| SSVEP | leave-one-out over 21 subjects, refit per fold | 18 of 21 | production fit on the 7 validation subjects (need 6) |

The MMIDB choice is the owner's: k-fold protects against parameter fitting but not against design decisions made while looking at calibration subjects. SSVEP has only 7 validation subjects, too few to gate on.

**Rule classes:**
- *Signal:* position ≤ 0.5 and coverage; the width fails only if its interval lies entirely below 0.75.
- *Property:* both width bounds apply.

**Pass:** all 4 core statistics pass, or exactly one fails with a written diagnosis.

**G1:** G1 rows are scored and reported separately and never counted.

## Evoked

- **New core statistic: `topo_top2_share`.** It is the share of the 0–600 ms evoked variance in the top two spatial components, with S = 0.031; the calibration median is 0.952. Class: position, both width bounds, coverage.
  - Validation values are computed only inside the P2 look. The cache extension first checks that every cached value is reproduced exactly.
- **The integer count is report-only.**
- **Pre-event amplitude:** production range [0.3, 1.1]; the fold rule's candidates are capped at 1.1 (P3 watch item).
- **Calibration baseline today** (rough, 128 rows): simulated 0.978 vs real 0.951, position 0.91. It fails, as expected. On calibration the integer count shows no gap (2 vs 2), while the continuous statistic does.

## Gates

- **Ongoing rows:** G-Compose mix without G1.
- **No worsening:** no core position may be more than 0.1 S worse than the recorded P1 look-4 value. The reference is accepted as recorded, even though that run had G1 at 10 % of the mix. `topo_top2_share` has no P1 value; it is a P2 target.
- **G-Compose merge check:** calibration only, at most 0.1 S worse on the four ongoing core statistics; the manifest records both versions.
- **Spatial diagnostics** (report-only, at the merge check and every P2 calibration step):
  - per dataset: correlation by distance (4 bins) and eigenvalues 1–10, as (sim − real) / IQR on calibration;
  - each step flags any statistic that improves in one dataset while worsening in another;
  - tool: `wp1.spatial_diagnostics`; P1 baseline: `reports/wp1/spatial_diagnostics/p1_ongoing_gate_r4.json`.
- **Final realism:** additionally needs T1.11 closed and `t111_recheck.status` accepted for every production store.
- **Looks:** one P2 look, after T2.01–T2.11.

## Notes for P2 (changelog `notes_for_p2`, not rules)

These are candidate causes of the spatial gap, for T2.07–T2.09:
- **Too little long-range coherent structure.** The fix would be a generic smoothness or symmetry prior, not a network template:
  - a longer correlation length;
  - more weight on the smoothest LBO modes;
  - a bilateral (left–right homologous) coupled component.
- **Template electrode positions** for GigaDB and EEGMMIDB, against digitized positions for LEMON. This matches the opposite signs. Electrode jitter (WP5 D1a) addresses it; part of D1a could be pulled into P2.
