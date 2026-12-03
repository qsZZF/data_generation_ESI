# G-Compose: multiscale composition layer

Training samples `x(t) = x_b(t) + sum_m d_m s_m(t) + r(t)` on the fsaverage5 surface of the
repository leadfield, with per-component and per-scale labels. G1–G4 are called unchanged.
Results and the full check list: [reports/compose/REPORT.md](../reports/compose/REPORT.md).

## Prepare (once)

Run from `G1_G4_clean`:

```powershell
python scripts/prepare_g1_lbo.py --cortex ../../Dataset/Anatomy/Cortex_FS_20k.mat --output generated_simulation_dataset/G1_spectral_validation/fsaverage5_lbo256.npz --modes 256
python -m Simulation_G1.training_recipes --config Simulation_G1/training_recipe.production.json --output-dir generated_simulation_dataset/compose_cache/G1_recipes --n-supports 40 --cortex ../../Dataset/Anatomy/Cortex_FS_20k.mat --leadfield ../../Dataset/Anatomy/Gain_20k_FS.mat
python scripts/prepare_compose_geometry.py
python scripts/prepare_compose_timecourses.py
```

The first two build the G1 production background basis and a small G1 recipe set (G1 family).
The geometry cache holds the per-hemisphere LBO (K = 500, medial wall zero), the edge graph for
geodesics, the fs5→fs4→fs3→fs2 parent maps, sulc and the leadfield depth proxy.

## Use

```python
from Simulation_Compose.config import load_config
from Simulation_Compose.compose import Composer
from Simulation_Compose.storage import ComposeWriter, ComposeDataset

cfg = load_config()                                  # Simulation_Compose/compose.default.yaml
composer = Composer(cfg)
result = composer.generate(seed=42, index=0)         # family drawn from the YAML shares
record = result['record']                            # factored: what is stored
writer = ComposeWriter('generated_simulation_dataset/my_set', cfg, seed=42)
writer.add(record); writer.finalize()
dense = ComposeDataset('generated_simulation_dataset/my_set', composer).dense(0)   # fs5 total + components
```

Every parameter range is in the YAML. Each sample depends only on `(seed, index)`.
`scripts/run_compose_checks.py` runs the section 5 checks and writes `reports/compose/metrics.json`.
`scripts/compose_regression.py --compare` checks G1–G4 against the saved pre-change reference.

## Record fields

| Field | Content |
|---|---|
| `background` | `lbo`: `coeff` [2K, T] (√P included), optional `alpha_coeff` [2K, T] and `alpha_topography_coeff` [2K]; `voronoi`: `region_timecourses` [n, T] (seeds in `params`); `gain` |
| `slots` | per slot: sparse `indices`/`weights` (sign included), `timecourse` [T], centre, σ, σ0, κ, depth stratum and proxy, generator source, dominant frequency; ERD weights and envelope when ERD is on |
| `residual` | `seed`, `std` (white noise on cortex vertices, regenerated) |
| `labels` | `fs4`, `fs3`, `fs2` of the total source; `background_fs3`, `local_fs3`; `background_fs3_modulated` with ERD |
| `sensors` | `eeg`: `clean`, `noisy` [64, T] (average reference) |
| `params` | family, all drawn parameters, R_bl (requested, realized sensor, source), coupling, SNRs, seed, index |
| `observability` | row-space energy fraction of background, local and total |

Dense background: `x_b = gain · s(t) · (Φ coeff + A(v) ⊙ E(v,t) ⊙ Φ alpha_coeff)`, with
`A = |Φ a| / rms`, `E` the ERD factor and `s(t)` the slow modulation. G1 samples store a recipe
index and are rebuilt by replay.
