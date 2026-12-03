# RealEEG: WP0 real datasets (download, unified preprocessing, quality selection)

Code: `download.py`, `loaders.py`, `pipeline.py`, `select_subjects.py`, `leadfield.py`, `run_all.ps1`.
Data root: `ESI/Dataset/RealEEG/<dataset>/` (GigaDB sources stay in `ESI/Dataset/GigaDB/`).

```powershell
python -m RealEEG.download --datasets lemon eegmmidb ssvep ds000117      # resumable, size-checked
python -m RealEEG.pipeline --dataset lemon --jobs 10                      # skips subjects already done
python -m RealEEG.select_subjects --datasets lemon
python -m RealEEG.leadfield                                               # needs ~/mne_data/MNE-fsaverage-data
```

## Datasets (WP0.1)

| Folder | Source | Downloaded | Used for |
|---|---|---|---|
| `GigaDB` | Cho et al. 2017, 52 subjects, Biosemi 64, 512 Hz (already local) | `.mat` | rest (66 s, eyes open) output; imagery and eye-movement runs used only for bad channels and ICA |
| `LEMON` | MPI LEMON, fcp-indi S3 `EEG_Raw_BIDS_ID` (215 subjects, 52 GB) + `EEG_Localizer_BIDS_ID` (digitized positions, Brainstorm channel files) | `.tar.gz` kept, read per subject | 16 min rest, 61 EEG + VEOG, 2500 Hz, FCz reference |
| `EEGMMIDB` | PhysioNet `eegmmidb-1.0.0.zip` (109 subjects) | zip + extracted EDF | runs 1-2 baselines (eyes open, closed); runs 3-14 tasks |
| `SSVEP_Benchmark` | Tsinghua `upload/yijun` S1-S35 (Wang et al. 2017) | `.7z` + extracted `.mat` | 40 targets x 6 blocks, epoched -0.5..5.5 s, 250 Hz |
| `ds000117` | OpenNeuro S3, MEG/EEG FIF runs, events, channels, T1w (16 subjects, 84 GB) | as distributed | 6 runs, 70 EEG, 1100 Hz, nose reference |

Not downloaded: LEMON MRI (WP5), ds000117 fMRI/empty-room, Localize-MI (P4 only).

## Pipeline (WP0.2), per subject

All recordings of a subject share one channel set and one ICA.

1. **Line-noise index** on native, median-referenced data: median over channels of the line bin's power over its 2–5 Hz flanks (dB).
2. **Broad copy** (detection and ICA only): resampled to min(256 Hz, native), 1–100 Hz (0.45 fs at most), line notch.
3. **Bad channels** on the median-referenced broad copy, low-passed to 45 Hz at 128 Hz:
   - flat: robust SD < 0.1 µV;
   - deviation: robust amplitude |z| > 5;
   - low correlation: max |r| with any channel < 0.4 in more than 5% of 1 s windows;
   - high-frequency noise: 55–100 Hz / 1–45 Hz power with robust z > 5 **and** ratio > 0.5.

   Bad channels are dropped, not interpolated. The leadfield must drop the same rows. A restored recording reference (LEMON FCz, SSVEP Cz) is exempt.

   3b. **Gel bridges** among the remaining channels, on the same detection copy:
   - Electrical distance: median over 1 s windows of var(xi − xj). It does not depend on the reference.
   - A pair is bridged when its electrical distance is below 0.01 × the subject's median over all pairs.
   - Bridged pairs are joined into groups. Each group keeps its first channel in recording order and drops the others; the restored reference is not tested.
   - `qc.json` records `bridged.groups`, `bridged.pairs` (with ratios) and `bridged.n_dropped`. The leadfield row of a kept channel is the mean of its group's rows (see Leadfield library).
4. **Average reference, then ICA.** Picard (extended, equivalent to extended Infomax) with rank-many components, fitted on the 1 Hz high-passed broad copy; 1 s segments above 500 µV are left out of the fit. ICLabel then classifies the components. A component is removed when its top class is eye or muscle with p ≥ 0.7. SSVEP exception: removal may cost at most 10% of the stimulus-locked occipital SSVEP; see the SSVEP finding below.
5. **Final data.** Native → 128 Hz → band filter:
   - 1–45 Hz for ongoing and single-trial data (GigaDB, LEMON, EEGMMIDB, SSVEP);
   - 0.1–45 Hz for event-averaged data (ds000117), whose drift is handled by baseline correction.

   Then bad and bridge-merged channels are dropped, the average reference is applied, and the step-4 unmixing is applied. Data are saved as float32 µV.
6. **2 s windows**, flagged rather than deleted: peak-to-peak > 500 µV, a channel above 4× its typical window SD, or a channel below 0.05 µV SD. ds000117 windows run −0.5..1.5 s around stimulus onset and are baseline-corrected (−0.2..0 s) for this check only; the saved data are not baseline-corrected.

Output per subject, in `derivatives/wp0_128hz/<subject>/`:
- `<recording>.npz`:
  - `data` (channels × samples, or epochs × channels × samples for SSVEP) and `ch_names`;
  - `ch_pos` (head frame, m): standard_1005, the SSVEP `.loc` file, or the FIF digitization for ds000117;
  - `window_start`, `window_label`, `window_good`, `window_reason`;
  - annotations (EEGMMIDB T0/T1/T2).
- `qc.json`, including the full ICLabel probability matrix.
- `ica.fif`.

## Quality selection

`select_subjects.py` writes `qc_summary.csv` and `selection.json` per dataset. A subject passes when all of these hold:
- bad channels ≤ 10%;
- bad plus bridge-merged channels ≤ 25%. Bridged channels do not count toward the 10% limit, because their signal is intact, but too many of them leave too few independent channels;
- removed components ≤ 30%;
- good windows ≥ 75%;
- the dataset's content minimum:
  - LEMON: ≥ 120 good windows (4 min) per eyes-open and eyes-closed state;
  - GigaDB: ≥ 25 good rest windows;
  - EEGMMIDB: ≥ 40 good baseline windows, and ≥ 75% good in each task class;
  - ds000117: ≥ 75% good in each of famous, unfamiliar and scrambled;
- no within-dataset outlier (robust z > 3.5) in:
  - line noise (if also > 6 dB);
  - residual 30–45 Hz power fraction (muscle left after ICA);
  - log median channel SD (abnormal amplitude);
  - number of removed components.

EEGMMIDB subjects 88, 89, 92 and 100 are excluded before processing.

## Results (2026-11-24, with gel-bridge handling)

Selected subjects are listed in `<dataset>/derivatives/wp0_128hz/selection.json`, and the per-subject metrics in `qc_summary.csv`.

| Dataset | Selected | Good data in selected | Excluded |
|---|---|---|---|
| GigaDB | 44 / 52 | 0.8 h | 12 15 16 19 25 27 31 45 |
| LEMON | 160 / 215 | 42.0 h | 52 failed rules; 3 unusable (032419, 032474, 032492) |
| EEGMMIDB | 70 / 105 (+4 excluded a priori) | 15.8 h | 002 003 005 006 007 009 013 017 022 024 027 028 031 032 035 043 048 053 054 058 060 063 065 066 067 069 076 077 085 086 091 095 104 105 109 |
| SSVEP | 27 / 35 | 7.0 h | 01 06 07 11 13 17 23 29 |
| ds000117 | 14 / 16 | 6.6 h | 04 07 |

In total, 315 subjects and 72.2 h. Before bridge handling (2026-11-23) the total was 322 subjects and 73.8 h.

Main reasons for exclusion:
- **GigaDB:** bad channels (4), line noise (2), residual muscle (2), removed-component outlier (1).
- **LEMON:** removed components > 30% (27), bad channels (23), residual muscle (5), bad + bridged > 25% (3), good windows (3).
- **EEGMMIDB:** line noise (11), bad channels (10), a task class < 75% good (mostly executed feet, from a movement artefact on O2), residual muscle (6), bad + bridged > 25% (5), baseline (3).
- **SSVEP:** removed components (4), bad + bridged > 25% (2), residual muscle (2), bad channels (1).
- **ds000117:** removed components (2), good windows (1).

What bridge handling changed:
- **Lost (8 subjects):**
  - SSVEP sub-01 and sub-07, and EEGMMIDB sub-076: bad + bridged > 25%. In sub-07, 22 of 64 channels are merged into other channels; in sub-076, 19.
  - LEMON sub-032378, sub-032442 and sub-032497, and SSVEP sub-23: removed components > 30%. With fewer channels there are fewer components, so the same number of removed components is a larger fraction.
  - GigaDB sub-12: removed-component outlier.
  - SSVEP sub-29: residual muscle outlier.
- **Gained (2 subjects):** EEGMMIDB sub-107 and LEMON sub-032425. Their ICA, refitted on the smaller channel set, now puts them inside the limits.

The other metrics of subjects selected both times are unchanged (medians: good windows, channel SD, residual 30–45 Hz fraction, removed components).

## Leadfield library (WP0.2)

`leadfield.py` builds one leadfield per dataset layout in `ESI/Dataset/RealEEG/leadfields/`. Real and simulated data of a dataset are compared on its own layout, without interpolation.

- **Sources:** the 20,484 vertices of `Anatomy/Cortex_FS_20k.mat`, fixed orientation along its vertex normals. These are the same sources, order and orientations the G1–G4 generators use with `Gain_20k_FS`. The Brainstorm cortex is the fsaverage5 pial surface, rotated and in m (rigid fit residual < 1e-15 m), so it sits exactly in MNE's fsaverage MRI frame.
- **Head model:** MNE fsaverage three-layer BEM, 5120 triangles per layer, conductivities 0.3 / 0.006 / 0.3 S/m. It was downloaded once (osf.io archive 7ve8g, 231 MB, MD5-checked) to `~/mne_data/MNE-fsaverage-data`.
- **Electrodes:** fsaverage head frame; MNE projects them onto the BEM scalp (median 2–3 mm).
  - GigaDB, LEMON, EEGMMIDB: `standard_1005` by label, as in the loaders.
  - LEMON's digitized positions are not used, for these reasons (checked 2026-11-24, `lemon_positions`, `reports/wp0/forward_loop.md`):
    - The `EEG_Localizer` files hold positions for 145 of 215 subjects, but only NA/LPA/RPA and electrodes, no head shape.
    - A fiducial-only fit to fsaverage leaves electrodes 17–23 mm off the scalp.
    - ICP on the electrodes lets the cap slide 10–19 mm posterior. The median channel then lies 17 mm from its 10-05 position, and frontal channels lie 35–38 mm away.
    - The positions are kept for individual-head models (WP5).
  - Perturbed variants (conductivity, electrode jitter, coregistration) for the WP5 loop are in `Dataset/RealEEG/leadfield_bank/` (`python -m wp0.forward_loop`).
  - SSVEP: `standard_1005` by label. CB1/CB2 are placed at I1/I2 (see findings).
  - ds000117: the subject digitization, fitted to the fsaverage scalp (fiducials, then ICP with uniform scale 0.90–1.04, head-shape residual 2.4–4.8 mm). Each channel takes the median over the 16 subjects; positions vary by 7.4 mm across subjects (median, max 11 mm).

| File | Content |
|---|---|
| `<dataset>.npz` | `leadfield` (channels × 20484, V/(A·m), not re-referenced), `ch_names`, `ch_pos_head`, `ch_pos_scalp`, `ch_spread_mm`, `meta` (JSON) |
| `<dataset>_gain.h5` | the same matrix as `Gain`, readable by `load_brainstorm_leadfield(path, 20484)` (`--leadfield` of the generators) |
| `index.json` | metadata per dataset and the comparison with `Gain_20k_FS` |

Rows for one subject: `leadfield.subject_leadfield(dataset, ch_names, subject=...)`.
- It takes the kept channels in the order of the subject's `.npz`.
- For a channel that represents a bridged group, it uses the mean of the group's rows. A bridge shorts the electrodes, so they record about their average potential.
- It then average-references the rows over the kept channels, as the data were.

Average reference after dropping channels is exact, so channels can also be dropped later from both data and leadfield. `subject_channels(dataset)` returns the kept and dropped (bad or merged) channels of every subject.

Checks (2026-11-24):
- **Channels:** for every processed subject, kept plus dropped channels equal the layout, with no overlap. Every bridged group is represented by one kept channel.
- **Ranks:** every processed subject's referenced rows, bridged groups included, have rank n_kept − 1.
- **Shared labels:** rows for a label shared across GigaDB, LEMON, EEGMMIDB and SSVEP are identical.
- **ds000117:** each digitized channel lies 8 mm (median, max 13 mm) from the nearest 10-05 position.
- **Amplitude:** a 10 nA·m source gives a median peak of 1.4 µV after average reference (5–95%: 0.8–3.0 µV), in every dataset.
- **Against `Gain_20k_FS` (Brainstorm OpenMEEG, same BioSemi 64 labels):** median column correlation 0.98 (5th percentile 0.92; 3% of sources below 0.9). The scale differs: the new columns are 7.4× larger (5–95%: 5.7–8.8×). Brainstorm's default brain conductivity (1 S/m against 0.3) explains a factor of about 3.3; the rest is probably its head surfaces and electrode positions, which are not available here to check. Physical amplitudes calibrated in WP4 therefore depend on which leadfield is used; the new library uses MNE's standard conductivities.

## Decisions and findings (2026-11-23)

- **GigaDB units.** The `.mat` values are BioSemi ADC counts, not µV. Blinks at Fp1 peak at 5,000–9,000 units and resting channels have SD 140–310 units; at 31.25 nV per unit these become 150–280 µV blinks and 4–10 µV rest. The loader scales by 31.25 nV. This is inferred; the dataset does not document it. The G-Compose 5.4 comparison was unaffected because it is scale-free.
- **LEMON markers.** `S210` = eyes closed and `S200` = eyes open: occipital 8–12 Hz power is 7× higher in `S210` blocks (sub-032301). The first window of each 1 min block is labelled `*_blockstart` (eye opening or closing transition).
- **LEMON exceptions.**
  - sub-032385 codes eyes closed as `S208`. That is `S210` with bit 1 missing; the blocks alternate in the same order (closed first), and occipital alpha is higher than in the `S200` blocks (4.42 vs 3.64).
  - sub-032419 has an empty marker file, and sub-032492 has 80 s with no state markers. Both are unusable.
  - In sub-032474, 61 of 62 channels are uncorrelated noise, so it is unusable. Recordings with more than half their channels bad now stop with that reason.
- **ICA iterations.** Picard's default of 500 iterations stopped 3 LEMON fits short (sub-032371, sub-032427, sub-032449), so the limit is now 2000. The seed is fixed, so fits that converged earlier are unchanged; in every dataset, all other fits converged within 500.
- **LEMON headers.** Each `.vhdr` names another subject's files (`sub-010002`); the loader rewrites `DataFile`/`MarkerFile`.
- **Median reference for detection.** On the recording reference, channels next to it (SSVEP Cz/CPz, LEMON FC1/FC2) look flat and uncorrelated, and unreferenced Biosemi data carry common-mode 60 Hz. Line noise, bad-channel tests and the high-frequency ratio therefore use a median reference.
- **High-frequency rule.** PREP's z > 5 alone dropped 7 temporal channels in a muscle-heavy LEMON subject. The added ratio > 0.5 keeps muscle for ICA and drops only channels dominated by broadband noise.
- **Window peak-to-peak.** 200 µV rejected ordinary eyes-closed windows in EEGMMIDB (channel SD ~19 µV), so the absolute limit is 500 µV. Local bursts are caught by the relative 4× SD rule.
- **EEGMMIDB executed feet.** In several subjects (e.g. sub-002, sub-022, sub-077) one occipital electrode (O2) reaches 700–780 µV only during executed feet movement, consistent with electrode movement. These windows are rejected, and the per-class rule (≥ 75% good in each task class) then excludes the subject. The rule is kept as is (decided 2026-11-23); relaxing it would retain about 10 more subjects.
- **SSVEP components labelled muscle.** ICLabel gives the strongest SSVEP components the muscle label (p up to 0.94), probably because of their narrow peaks at the stimulus frequency and its harmonics. In the first run, removing them cut the phase-locked occipital SSVEP amplitude to 0.38× in sub-19 and 0.46× in sub-06, and to about 0.7× in sub-09, sub-11, sub-17 and sub-25. The first fix, which kept any component whose stimulus-locked SNR was ≥ 2, also kept blink components (eye p = 1.0) that carry under 3% of the SSVEP. It was replaced with a loss budget:
  - The stimulus-locked SSVEP is measured as the complex Fourier coefficients at f and 2f of the target-averaged response, over 0.14–4.14 s, at the benchmark's nine occipital channels (Pz, PO3–6, POz, O1, Oz, O2).
  - Removing the eye and muscle components may reduce its norm by at most 10%.
  - If it would reduce it more, components are taken back one at a time, always the one whose return reduces the loss most.

  `qc.json` records `ica.protected_locked` and `ica.locked_ssvep` (loss if all were removed, final loss).
- **SSVEP positions.** The `.npz` `ch_pos` (from `64-channels.loc`) is descriptive only; the leadfield positions are authoritative.
  - The `.loc` places M1 on the right and M2 on the left. In the data, M1 correlates with TP7 (median r 0.57, against 0.12 with TP8), so the 10-05 convention holds and the leadfield uses standard M1 (left) and M2 (right). ICLabel saw the swapped positions; the effect is limited to two low channels.
  - CB1/CB2 are not 10-05 labels. The `.loc` display angles (±135°) would put them 5 cm lateral of O1. In the data they sit near the midline below O1/O2: without bridging, CB1's most correlated channels are O1 (0.86), Oz (0.80) and CB2 (0.78), and P7 only 0.56. They are placed at I1/I2, one 10% step below O1/O2.
- **Gel bridges (handled from 2026-11-24, pipeline step 3b).** Some neighbouring pairs record one shared signal (r > 0.99, where neighbours are typically 0.8–0.9). Such a pair lowers the data rank and breaks the leadfield's assumption of two separate electrodes, and the bad-channel rules do not catch it.
  - **Threshold.** For pairs closer than 40 mm, the electrical distance relative to the subject's median shows two groups:
    - bridged pairs form a separate mode at 0.002–0.005;
    - ordinary neighbours lie at 0.1–0.3.

    The trough between them is at 0.01–0.02 in GigaDB, EEGMMIDB and SSVEP. LEMON has no clear gap. The cut is 0.01, the conservative edge of the trough.
  - **Handling.** Merging rather than dropping keeps the signal of a bridged group in one channel, and the leadfield models that channel as the mean of the group (above).
  - **Results**, among selected subjects:

    | Dataset | Subjects with ≥ 1 bridge | Merged channels per subject (median, max) | Most frequent pairs |
    |---|---|---|---|
    | GigaDB | 19 / 44 | 0, 10 | P5–P7, Iz–Oz, P6–P8 |
    | LEMON | 98 / 160 | 1, 13 | F4–F6, F3–F5, P3–P5 |
    | EEGMMIDB | 53 / 70 | 3, 16 | F2–F4, F1–F3, F3–F5 |
    | SSVEP | 24 / 27 | 5, 15 | PO6–PO8, PO5–PO7, CB1–O1 |
    | ds000117 | 0 / 14 | 0, 0 | — (one pair in one excluded subject) |

  - **Re-run scope.** Only subjects that showed a candidate pair on their cleaned data at 3× the threshold (0.03) were re-run (`bridge_rerun_subjects.json`: GigaDB 24, LEMON 195, EEGMMIDB 88, SSVEP 33, ds000117 10). The remaining subjects' `qc.json` has no `bridged` entry, and they count as unbridged. A full re-run would detect on the uncleaned copy and could in principle differ for them.
- **SSVEP benchmark.** It is distributed epoched and already notched at 50 Hz, so filtering is per epoch. The analysis windows (0.14–2.14 s and 2.14–4.14 s after onset) are far from the epoch edges.
- **ds000117.** Stimulus onsets are used as in `events.tsv`, without correcting the ~34.5 ms projector delay. Button presses are not windowed. A check on sub-01: the across-condition GFP peaks at 172 ms (N170).
- **ds000117 evoked response after ICA.** Same filtering, bad channels and reference, evoked GFP at the 130–200 ms peak, after ICA ÷ before:
  - selected subjects: 0.86–1.05 for faces and 0.83–1.02 for scrambled, topography r ≥ 0.94; the face − scrambled RMS (100–250 ms) is 0.83–1.11;
  - lowest among selected: sub-02 (faces 0.86, difference 0.83) and sub-16 (scrambled 0.83);
  - sub-07 (25 components removed, excluded) keeps only 0.55×.

  No safeguard was added here. Unlike SSVEP, a stimulus-locked loss budget would also restore eye components whenever blinks follow the stimulus.
