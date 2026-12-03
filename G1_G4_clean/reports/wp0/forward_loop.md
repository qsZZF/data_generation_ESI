# Leadfield library and small forward loop (T0.07, 2026-11-24)

Run with `python -m wp0.forward_loop`. Numbers are in `forward_loop.json`, and the variants are in
`Dataset/RealEEG/leadfield_bank/` (`index.json` holds SHA-256, parameters and checks).

## Library (one leadfield per dataset layout)

From WP0.2, unchanged: GigaDB/BioSemi 64, LEMON 62, EEGMMIDB 64, SSVEP 64 and ds000117 70.
- Sources: fsaverage5, 20,484 vertices, fixed normal orientation.
- Head model: MNE fsaverage 3-layer BEM, 0.3/0.006/0.3 S/m.
- Bridged groups are averaged per subject (`subject_leadfield`).
- Rank = n_kept − 1 for every processed subject.

## Checks

| Check | Result | Proposed limit |
|---|---|---|
| **Analytic.** BEM on three concentric ico-4 spheres vs MNE's exact multi-shell sphere model; radial and tangential dipoles at eccentricity 0.3–0.85 | RDM ≤ 0.004 (0.3) to ≤ 0.019 (0.85); MAG 0.95–0.98 | RDM < 0.05, \|MAG − 1\| < 0.06 |
| **Solver interchange.** MNE BEM vs Brainstorm OpenMEEG `Gain_20k_FS` on the shared BioSemi labels | column r median 0.979 (5th percentile 0.917); norm ratio 7.36× (brain conductivity 0.3 vs 1 S/m explains ~3.3×) | report; scale decision A5 in plan_review |
| **Helmholtz reciprocity** | not run: needs a second solver, and OpenMEEG is not installed (installing it needs your approval) | — |
| **fsaverage5 → native map** | identity, since every available head is fsaverage; unit normals; normals equal the leadfield orientation (checked in WP0.2) | becomes a real test with the second head |
| **Legality** (all variants) | every electrode on the scalp (≤ 0.013 mm after projection); none inside the outer skull; minimum separation 15–29 mm; jitter displacement ≤ 10.0 mm | on scalp ≤ 1 mm; 0 inside skull; separation ≥ 10 mm; displacement ≤ 10 mm |

## Variants of the BioSemi-64 view, against the base leadfield

| Variant | Column r median (p05) | RDM median | MAG median |
|---|---|---|---|
| skull/brain 1/80 (BEM re-solved) | 0.998 (0.997) | 0.062 | 0.82 |
| skull/brain 1/20 (BEM re-solved) | 0.992 (0.985) | 0.131 | 1.33 |
| electrode jitter, sd 5 mm, max 10 mm, 3 draws | 0.996 (0.989) | 0.086–0.091 | 1.00 |
| coregistration, ≤ 3°, ≤ 5 mm, 2 draws | 0.998–1.000 (0.993–0.999) | 0.024–0.069 | 1.00 |

Within the plan's ranges, conductivity mainly changes amplitude (−18 % to +33 %). Electrode and coregistration errors mainly change topography (RDM up to 0.09). Both are larger than the BEM discretization error (RDM ≤ 0.02).

## LEMON digitized positions (plan T0.07 note): not used for the template leadfield

The `EEG_Localizer_BIDS_ID` files hold Brainstorm channel files for 145 subjects. They contain only NA/LPA/RPA and the 62 electrodes, with no head shape. Fitted to fsaverage the same way as ds000117 (`RealEEG.leadfield.lemon_positions`):

| Fit | Electrode–scalp distance | Distance to the 10-05 positions |
|---|---|---|
| Fiducials only | 17–23 mm | 30–55 mm |
| + ICP on electrodes (uniform scale 0.92–1.07) | 2–7 mm | median 17 mm; frontal 35–38 mm; systematic posterior shift 10–19 mm |

Why:
- LEMON's landmarks do not match fsaverage's.
- Without face or head-shape points, the cap's rotation about the left–right axis is unconstrained on a near-spherical scalp.
- One subject fits at scale 5.5, a unit or labelling error.

The digitizations are kept for individual-head models (WP5), where fiducials and MRI belong to the same head. The template LEMON leadfield stays on standard_1005. The across-subject spread of the fitted positions is 9.3 mm (median). It mixes placement variability with misregistration, so it bounds the electrode-jitter prior from above.
