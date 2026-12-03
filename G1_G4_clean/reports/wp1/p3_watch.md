# P3 watch items (next-steps 7 and 8, 2026-11-30)

Both items use calibration subjects only. No validation statistic, pool or QC record was opened, and no look was used.

## 7. GigaDB λ2–5 share: bridged-channel averaging ruled out

`python -m wp1.p3_watch_gigadb_eig` → `p3_watch_gigadb_eig.json`.

**The pattern.**
- On the 22 GigaDB calibration subjects λ2–5 fits: position 0.10 (T1.08 confirmation; simulated median 0.395, real 0.387).
- It fails only on validation: 0.68 at look 3 and 0.72 at look 4.
- So the question is what differs between calibration and validation that the simulation does not follow.

**Bridged-channel averaging, checked first:**
- In the data, a bridged group keeps its first channel. In the simulation, that channel's leadfield row is the mean of the group's rows.
- *Paired test.* The same 120 G-Compose ongoing sources were projected through each of the 9 bridged calibration views twice: with the group-mean rows, and with the kept channel's own row. The median paired difference in λ2–5 was 3e-7. The largest per subject was 0.001, i.e. 0.013 S, against a 0.72 S validation gap.
- *Across subjects.* The simulation-minus-real gap per subject does not depend on bridging: ρ = −0.20 (p = 0.38) against the number of bridged groups. The median gap is 0.010 for bridged subjects and 0.017 for unbridged ones.

**The channel set doesn't explain it either:**
- Real λ2–5 per calibration subject spans 0.33–0.44.
- Simulation through each subject's own channel set (the look-4 run, about 360 rows per view) spans only 0.39–0.42. It does not track the subject (ρ = −0.31, p = 0.16), and neither real nor simulated values track the number of kept channels (ρ = −0.30 and −0.14, n.s.).
- So the between-subject spread of real λ2–5 comes from the recordings, not the layout.
- The simulation reproduces the window-level spread (T1.08 width ratio 1.05) but not this between-subject component.

**What is left:**
- The validation subjects' median λ2–5 must differ from the calibration median by about 0.057 (0.72 S).
- Bridging and layout are excluded on calibration.
- Two explanations remain:
  - a validation subgroup that differs systematically, such as recording session, cap or impedance;
  - a between-subject spatial-spread component that the generator lacks. This one would also widen the coverage.
- Telling them apart needs the validation subjects' QC metadata: channels kept, bridged groups, bad channels, recording dates. Those are not statistics. Whether reading them counts as a look is the owner's call; I have not opened them.
- Nothing was tuned.

## 8. Evoked baseline-ratio width: lowering the pre-event amplitude cap

`python -m wp1.p3_watch_baseline_ratio` → `evoked_gate/p3_watch_baseline_ratio.json`. It uses the calibration pool (7 calibration views, 14,000 rows) and the 7 calibration subjects.

**Background.** At the P1 look the baseline-ratio width was 3.08 [2.84, 3.27]. That passed under the frozen rule, because the interval was not entirely above 3, but the margin is thin. The target is a 95 % CI upper below 3, reached on calibration only.

**Shipped range with the upper end lowered.** The SNR stays at −10…5 dB. The figures are scored on the 7 calibration subjects, with widths in S units and 2000 bootstrap resamples:

| rel range | rows | baseline-ratio width [95 %] | its position | coverage | other evoked statistics |
|---|---|---|---|---|---|
| [0.3, 1.3] (shipped until now) | 3,496 | 2.99 [2.74, 3.27] | 0.18 | 7/7 | — |
| [0.3, 1.2] | 3,170 | 2.83 [2.57, 3.09] | 0.19 | 7/7 | unchanged |
| **[0.3, 1.1] (new)** | 2,809 | **2.63 [2.41, 2.92]** | 0.22 | 7/7 | positions within 0.06 S of before; coverage unchanged; ± residual/evoked width 2.87 [2.73, 3.03] (signal class, upper bound report-only) |
| [0.4, 1.1] (the capped rule's own choice) | 2,465 | 2.95 [2.65, 3.28] | 0.16 | 7/7 | — |

**Lower caps** (same scan, `p3_watch_baseline_ratio.json`): 1.0 gives 2.33 [2.12, 2.55] at position 0.26, 0.8 gives 2.08 [1.81, 2.28] at 0.29, and 0.6 gives 1.66 [1.34, 1.94] at 0.33. The width keeps shrinking, but the position drifts away. 1.1 is the least change that meets the target. Its interval upper end is 2.92 or 2.93 depending on the bootstrap draw.

**Folds.** The look's width comes from the folds, which refit the range by the joint rule over candidates up to 1.5.
- Calibration LOSO with the candidates capped at 1.1: 2.56 [2.31, 2.82], with no core failure.
- Uncapped it was 2.59 [2.39, 2.84]. The calibration folds already chose ≤ 1.2.
- The look's validation folds went wider, so the cap is what keeps them inside.

**Changed:**
- `Simulation_Common/tasks.yaml`: `evoked_avg.pre_event.rel_amplitude` [0.3, 1.3] → [0.3, 1.1].
- `wp1/evoked_gate.py`: new `FIT_REL = (0, 1.1)`, the joint rule's candidate range. The pool stays at 0–1.5, so the existing pools remain valid.
- The 2026-11-28 fit record `evoked_gate/fit_calibration.json` is kept. The capped refit is in `fit_calibration_cap11.json`.

**Why 1.1 and not the rule's choice:**
- 1.1 is the largest cap on the 0.1 grid that meets the target.
- The capped joint rule on its own picks [0.4, 1.1], which misses the target: raising the lower end widens the ratio's distribution again.
- So production keeps the lower end at 0.3 and lowers only the upper end, as you asked.
- This means production is no longer exactly the rule's calibration fit; the v5 proposal states this (`evoked.procedure.pre_event_cap`).
- **Your call:** keep it this way, or add the CI target to the joint rule's width term so the rule itself lands on a compliant range.

**Not changed:** the pool, the SNR range and the other evoked settings. Nothing was evaluated on validation.
