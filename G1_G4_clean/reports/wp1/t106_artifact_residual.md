# T1.06 Artifact residual (2026-11-26)

**Status: done; 待验收.** Both acceptance conditions in the sheet hold:
- only calibration subjects' components are used;
- the leakage check passes.

Its effect on the ongoing core statistics, checked on calibration subjects only, is small. No validation data were read; this is not a validation look.

## Bank: `Dataset/RealEEG/artifact_bank/` (built by `RealEEG.artifact_bank`)

**Method:**
- For each selected calibration subject, the final stage of `RealEEG.pipeline` is rebuilt exactly.
- The subject's saved ICA is applied with and without each removed component, giving that component's contribution in µV.
- The rebuild matches the saved cleaned recordings to at most 2.4e-4 µV in all 137 subjects.

**Leakage rule**, fixed before the build (plan WP1: ICA-removed components are not pure artifact truth): a component is kept only if
- its ICLabel brain probability is ≤ 0.2, and
- its contribution has no alpha peak more than 3 dB above a 2–40 Hz power-law fit.

| Dataset | Calibration subjects (all in bank) | Components kept / removed | Excluded: alpha peak / brain prob. | Kept: eye / muscle | Residual alpha excess (median) |
|---|---|---|---|---|---|
| GigaDB | 22 | 109 / 121 | 9 / 3 | 50 / 59 | −1.3 dB |
| LEMON | 80 | 753 / 792 | 34 / 5 | 212 / 541 | −2.3 dB |
| EEGMMIDB (runs 1–2) | 35 | 224 / 235 | 10 / 1 | 95 / 129 | −1.1 dB |

Per-component metrics, including the reason for each exclusion, are in `<dataset>.json`. `ArtifactBank` re-checks the rule on load and refuses a bank that holds a non-calibration subject.

## Generator: `Simulation_Common/artifact_residual.py` and `tasks.yaml → artifact_residual`

**Settings** (plan section 3.1): probability 0.3, level −20 … −6 dB, role `artifact_residual` (sensor domain, never in the loss).

**Ongoing samples:**
- The level is set relative to the target's sensor power.
- The window comes from the view subject's own bank entry, since channel sets differ per subject.
- A subject with no leak-free component gets no artifact; this is recorded, not replaced by another subject.

**Event samples:**
- The artifact joins the interference before the common SNR gain, so the contract SNR includes it.
- Test: the SNR recomputes within the closure tolerance.

**Streams:** the artifact draw has its own random stream (`artifact_rng`), so runs with and without it are paired. Test: the "on" sample minus its artifact equals the "off" sample to 1e-12.

**Runner:** `wp1/ongoing_sims.py` is now version `wp1-ongoing-v2`. It loads the banks, records the outcome per row, and has a `--no-artifact` switch for comparisons.

**Tests:**
- `tests/test_wp1_artifact.py` (6): level, not in the target, pairing, missing subject, channel mismatch, event SNR, bank guards.

## Effect on calibration subjects (`python -m wp1.t106_effect --n 150` → `reports/wp1/t106_effect.json`)

Two paired runs, artifact off and on: 1,200 samples per run on calibration views, 0 errors. The artifact was applied in 29–32% of samples.

| Statistic | Median paired change when applied (GigaDB / LEMON / EEGMMIDB) | 10–90 % range |
|---|---|---|
| Aperiodic exponent | +0.003 / −0.018 / −0.014 | about −0.15 … +0.08 |
| Alpha peak (dB) | −0.22 / −0.21 / −0.27 | about −1.1 … +0.3 |
| λ2–5 share | +0.008 / +0.005 / +0.004 | about −0.01 … +0.05 |
| corr 0–40 mm | +0.002 / 0.000 / 0.000 | about −0.01 … +0.03 |

**Positions against the calibration subjects** (off → on, in S units): every change is ≤ 0.06. Coverage is unchanged.

**corr 0–40 mm does not move:**
- The kept components are spatially structured: frontal eye, temporal muscle.
- At −20 … −6 dB relative to the target, they add too little power to change near-neighbour correlation.
- The plan's concern that T1.06 changes spatial correlation does not materialize at the configured level.

**Noted for the full P1 gate, not tuned:**
- Under acceptance-v3's equal-weight pooling, corr 0–40 mm on calibration subjects sits at position **0.497 S**, both with and without the artifact.
- Simulated median 0.772 against a pooled calibration median of 0.699.
- The margin to the 0.5 limit is essentially zero on calibration data. Any change to address this must be tuned on calibration subjects before the full-gate look.
