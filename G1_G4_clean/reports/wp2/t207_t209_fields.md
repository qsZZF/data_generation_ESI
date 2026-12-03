# T2.07 smooth spatial modes and cross-atlas continuity; T2.09 stratified slots and composed-field check (2026-12-01)

**Result:**
- **T2.07:**
  - Every training family has a registered spatial mode (`tasks.yaml` `spatial`).
  - The training mix refuses hard partitions and uniform network maps.
  - Every smooth family is continuous across all eight held-out atlases.
  - G4 has a smooth ESI view.
  - **One exception is in use:** `sharp_background`, a uniform hard partition, stays in training, as production and acceptance-v5 have it. That is the owner decision already open (plan section 7 makes it evaluation-only).
- **T2.09:**
  - Slots are planned per block over gain stratum × extent bin, with exact quotas.
  - The normalized boundary-jump test passes for every smooth family.
  - The composed-field report is recorded.
- **Scope:** generator-side, in source space. No subject data; the calibration check of the production change is `t213_merge.md`.
- **Outputs:**
  - `t207_t209_fields.json` (controls, family summaries, strata, verdict);
  - `t207_t209_family_rows.json` (per sample);
  - code: `wp2/t207_t209_fields.py`, `Simulation_Compose/field_checks.py`, `Simulation_Compose/strata.py`.

## The test (declared in the script before the runs)

- **Jump:** on each mesh edge e = (i, j), j_e = rms over time of (x_i − x_j), divided by the edge length.
- **Contrast** of a boundary set B: the mean of j_e over B, divided by the mean over the adjacent edges that do not cross B. This normalizes by the local gradient, edge length and amplitude. A field smooth across B gives about 1; a step gives far more (∞ for a pure step).
- **Pass:** a family's median contrast ≤ 1.5, for each boundary set.
- **Boundary sets:**
  - T2.07: the eight held-out atlases. No generator builds its field from them: Desikan-Killiany, Destrieux, Schaefer-200-7, Schaefer-400-17, Yeo-7, Yeo-17 (all embedded in `Cortex_FS_20k.mat`), AAL78 (G4's atlas) and the 994-region G2 map.
  - T2.09: each sample's own construction edges: the slot supports (3σ truncation), ERD supports, and Voronoi edges.
- **Absolute jumps** above 30 % of the field peak: reported only.

## Controls (`controls` in the JSON)

| Field | Contrast on its own boundaries (median) | On the other atlases |
|---|---|---|
| Smooth LBO background (40 fields) | — | 1.00 on all eight |
| Uniform inside each parcel, independent per parcel | 35 (AAL78) to ∞ | 0.84–1.21 (Yeo-7 steps on Yeo-17: 1.56) |
| One Yeo-7 network uniformly on (`network_uniform`) | ∞ | 0.92–1.14 (Yeo-17: 1.64) |
| The same network, diffused 10 mm | 1.18 | 0.99–1.14 |
| G4 AAL78 membership view | **35.5** | 0.90–1.08 |
| G4 AAL78 smooth view (membership diffused 10 mm) | **1.09** | 0.96–1.04 |

**What the controls show:**
- **The test catches steps only where it looks.** A partition aligned with one atlas is invisible on unrelated atlases (about 1 there).
- **Coverage therefore needs both kinds of boundary set:**
  - held-out atlases, for atlas- or network-aligned priors;
  - each sample's own construction edges, for any other partition.
- **G2's 994-region projection (also used by G3) is a pure binary membership:** one region per vertex, one value. Standalone G2/G3 ESI views are therefore hard partitions. Production uses G2–G4 only as slot time courses on smooth footprints.

## T2.07: spatial modes and the training guard

- **Spatial-mode registry:** `tasks.yaml` `spatial.families` lists the mode of every family:
  - **smooth:** the G-Compose LBO and Gaussian families, `erp_source`, and G1 (its class200 network maps enter only through the 256-mode LBO basis);
  - **hard partition:** `sharp_background`, plus the standalone G2/G3 projections and the G4 membership and area-unit-sum views.
- **The guard:** `task_mix.check_spatial`, called by `resolve_mix`, refuses:
  - a family with a positive share and no registered mode;
  - a refused mode (`hard_partition`, `network_uniform`), unless the family is listed under `training_exceptions` with a reason.
- **Exceptions in use** are returned in the mix (`mix['spatial']['exceptions_in_use']`); currently only `sharp_background`.
- **G4 smooth view:** `Simulation_G4.atlas.derive_projection_view(..., projection_mode='smooth', smoothing=dict(vertices, faces, mask, sigma_mm))`. It diffuses the membership over the cortex (heat diffusion, t = σ²/2, 4 implicit steps). Rows sum to 1 inside the atlas and fall off over unlabelled cortex (AAL78 covers 16,949 of 18,426 cortex vertices).
- **No G4 bundle was written.** The view is built on demand; the 10 mm width is my choice.

**Cross-atlas continuity, production families** (100 samples each, total field, median contrast):

| Family | Mode | Worst atlas (median) | Passed |
|---|---|---|---|
| compose_full | smooth | 1.02 (Desikan-Killiany) | yes |
| compose_indep | smooth | 1.02 | yes |
| background_only | smooth | 1.02 | yes |
| local_only | smooth | 1.04 | yes |
| irregular_local | smooth | 1.02 | yes |
| inverted_scale | smooth | 1.02 | yes |
| G1 | smooth | 1.00 (AAL78) | yes |
| sharp_background | hard partition | 1.05 | (its steps are random Voronoi edges, not atlas edges) |

- **Acceptance check:** no training family is a uniform network map, and cross-atlas continuity passes.
- **The one hard partition in training is the listed exception.**

## T2.09: stratified slots

**Sampler** (`Simulation_Compose.strata`, `Composer.plan_slots`; config `slots.stratify`):
- **Cells:** gain stratum (3) × extent bin (4).
  - **Gain strata:** equal-count strata of the EEG gain (column norm of the average-referenced leadfield) of the selected forward. This is the proxy formerly called `depth_strata`, previously drawn freely per slot.
  - **Extent bins:** equal bins of log σ on [3, 40] mm.
- **Block quotas:** each block of 100 samples deals its slots to cells by largest-remainder quotas, shuffled. Counts differ by at most one.
- **Slot count:** now drawn from its own random stream (`n_slots`), so a plan can be made before generation.
- **Recorded per slot:** `gain_stratum`, `gain`, anatomical depth (`depth_sulc`) separately, the planned and realized extent bin, and `slots_stratified`.
- **How the extent bin is applied:** to the slot's innovation, so the uncoupled draw σ0 is log-uniform inside the bin.
  - Uncoupled slots: σ = σ0, so the bin is exact.
  - Slots coupled to frequency (T2.06 copula): this keeps the copula exact, but the realized σ can leave the bin. Making the realized bin exact would distort the σ–frequency joint.
- **Bands are not quota'd:** the slot band follows library frequency balancing.
- **Calls without a plan draw freely,** as before (recorded as `slots_stratified: false`).
- **Callers that plan:** `wp1.ongoing_sims` (the calibration runs, per family block) and the task-mix producer.

**Counts:**

| Check | Result |
|---|---|
| Per-family runs (6 slot families, 100 samples, 177–228 slots) | Planned cell counts equal the quotas exactly (15/14 or 19 per cell) |
| Task-mix production plan, 1,000 samples, 10 blocks (event requests need ≥ 1 slot) | Every block exact; spread at most 1 |
| Uncoupled slots in their planned extent bin | 100 % |
| Realized extent bins, coupled families (177 slots) | 34–51 per bin (planned 44–45) |

## T2.09: boundary jumps on the samples' own construction edges

| Family | Slot supports | ERD supports | Voronoi edges |
|---|---|---|---|
| compose_full | 0.99 | 0.97 | — |
| compose_indep | 0.99 | — | — |
| local_only | 1.06 | — | — |
| irregular_local | 0.99 | 0.98 | — |
| inverted_scale | 0.99 | 0.98 | — |
| sharp_background | 1.00 | — | **6.5** (hard partition, as designed) |

- Every smooth family passes.
- The 3σ truncation step (1.1 % of the peak) is invisible in the composed field.
- Absolute jumps above 30 % of the peak occur on at most 0.8 % of atlas-boundary edges in any family (median per sample). Report-only.

## T2.09: composed-field report (medians, 100 samples per family)

| Family | Constant-mode share | Effective rank | Hemisphere-mean corr | Homologous-vertex corr | Alpha: modes 1–10 / 10–50 / 50–500 / beyond |
|---|---|---|---|---|---|
| compose_full | 0.007 | 7.3 | 0.03 | 0.00 | 0.14 / 0.26 / 0.54 / 0.03 |
| background_only | 0.005 | 22.8 | 0.00 | 0.00 | 0.10 / 0.27 / 0.60 / 0.03 |
| local_only | 0.029 | 1.4 | 0.01 | 0.00 | 0.42 / 0.31 / 0.14 / 0.01 |
| sharp_background | 0.080 | 3.5 | 0.02 | 0.00 | 0.63 / 0.20 / 0.09 / 0.03 |
| irregular_local | 0.011 | 8.4 | 0.00 | 0.00 | 0.18 / 0.27 / 0.47 / 0.03 |
| inverted_scale | 0.008 | 7.4 | 0.01 | 0.00 | 0.15 / 0.26 / 0.50 / 0.02 |
| G1 | 0.003 | 1.9 | 0.13 | 0.00 | 0.05 / 0.14 / 0.51 / 0.26 |

- **Homologous vertices:** mirrored fsaverage sphere, nearest neighbour. This is approximate; fsaverage is not a symmetric template.
- **Multi-source separation** (pairs in one sample; half-max supports and centre distance):
  - 94–99 % of pairs have disjoint half-max supports;
  - same-hemisphere centres are a median 3.4–4.5 times the sum of the two half-max radii apart.
- **For the open spatial gap** (acceptance-v5 notes for P2):
  - every G-Compose family has essentially no interhemispheric or homologous correlation, because the background hemispheres are independent (open question 8);
  - the constant mode is small.
  - This is consistent with "too little long-range coherent structure". A bilateral component (WP3 candidate) would show up here.
- **G1 puts 26 % of alpha power beyond 500 LBO modes** (fine scale), against about 3 % for G-Compose.

## Notes

- **Shared plans across families:** compose_full, compose_indep and sharp_background share slot draws for the same seed and index. Per-family calibration runs therefore reuse the same plans across those families. That is how G-Compose streams already worked; production indices are unique.
- **No errors** in the 800 field samples.
