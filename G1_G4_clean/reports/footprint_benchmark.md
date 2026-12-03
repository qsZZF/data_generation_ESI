# T2.08 Footprint benchmark: three-layer validation (2026-12-01)

**Result:**
- **The distance solver was the main error.** Mesh-edge Dijkstra overestimates surface distance by about 8 %, so the footprints were too narrow. The half-max radius was 6.5 % short (ratio 0.93), outside [0.95, 1.05] for σ ≥ 10 mm.
- **Switched to the heat method,** as the declared rule required. Footprints now sit at 0.99–1.00 at every σ.
- **The old "≈ 0.92 area-equivalent ratio" was all solver.** The reference geodesic disk itself has a ratio of about 1.00, so curvature, mask truncation and discretization cancel at the median.
- **Production change:** `compose.default.yaml` `geometry.distance: heat`. It applies to slot, ERD and evoked-patch footprints. The calibration check is in `reports/wp2/t213_merge.md`.
- **Outputs:**
  - `reports/wp2/t208_footprint.json`;
  - code: `wp2/t208_footprint.py`, `Simulation_Compose/geodesic.py`.

## Rules (declared in the script before the run)

- **Pass:** the median half-max radius ratio is in [0.95, 1.05] at every σ.
- **Near the mesh resolution** the tolerance widens to 0.05 + (h/σ)²/8, the linear-interpolation error of a Gaussian across one edge. With h = 3.09 mm (mean cortex edge) that gives 0.18 at σ = 3 mm and 0.10 at σ = 5 mm.
- **Switch the solver only if** Dijkstra fails layer 2, the heat method passes it, and the layer-1 bias of Dijkstra explains the layer-2 shortfall (within ±0.03).

## Solvers

| Solver | How | Cost per query (20,484 vertices) |
|---|---|---|
| Dijkstra (old) | Shortest path along mesh edges | 1.4 ms |
| Heat method (new) | Crane et al. 2013: diffuse for t = h², normalize the gradient, solve a Poisson problem. Both systems are factorized once. The near-source offset is fixed on the source's 1-ring of neighbours, where the geodesic is the edge itself. | 14 ms (generation: +0.12 s on 1.3 s per sample) |

## Layer 1: distance on known geometry (fsaverage5 sphere, R = 100 mm, exact great-circle reference)

50 sources; relative error over 0–120 mm:

| Mesh | Dijkstra bias | Heat bias (t = h²) | Heat mean abs. error |
|---|---|---|---|
| fs5 sphere (h = 3.8 mm) | **+8.3 %** | −0.1 % | 0.4 % |
| Subdivided sphere (h = 1.9 mm) | **+8.3 %** | −0.3 % | 0.4 % |

- **Dijkstra's bias does not shrink with refinement.** Edge paths zig-zag at every resolution.
- **By distance:** Dijkstra is +9 to +10 % from 5 to 80 mm. The heat method is within ±2 % in every distance bin; its worst bin is 5–10 mm at +2 %.
- **Heat time:** t = 0.5–4 h² all stay within ±0.5 % mean bias; t = h² was kept.

## Layer 2: geodesic half-max radius on the cortex

- **Reference distance:** the heat method on the midpoint-subdivided cortex. This is the same piecewise-linear surface at half the edge length (75,482 vertices).
- **Measurement:** where the footprint crosses 1/2, linearly interpolated along mesh edges, divided by the nominal σ√(2 ln 2).
- **Sample:** 60 random cortex centres.

| σ (mm) | Tolerance | Dijkstra median (p10–p90) | Heat median (p10–p90) |
|---|---|---|---|
| 3 | 0.18 (resolution) | 0.98 (0.95–1.01) pass | 1.00 (0.97–1.02) pass |
| 5 | 0.10 (resolution) | 0.96 (0.92–0.98) pass | 1.00 (0.99–1.01) pass |
| 10 | 0.06 | **0.93** (0.91–0.96) fail | 1.00 (0.99–1.01) pass |
| 20 | 0.05 | **0.93** (0.91–0.95) fail | 0.99 (0.98–1.00) pass |
| 40 | 0.05 | **0.93** (0.90–0.95) fail | 0.99 (0.98–1.00) pass |

- **Reference convergence on the cortex** (fs5 distance vs the subdivided reference, 2 h to 120 mm):
  - heat at fs5 is +2.2 % (p10–p90 0.8–3.4 %);
  - Dijkstra is +8.8 %, and the same +8.8 % on the subdivided mesh.
- **Decision:** the sphere bias of +8.3 % predicts a radius shortfall of 1 − 1/1.083 = 7.7 %. The measured shortfall is 6.5 % (σ ≥ 10 mm), so the bias explains it. **Switch.**

## Layer 3: half-max area

| σ (mm) | Dijkstra: area of {w ≥ ½} / reference disk | Heat: same | Old area-equivalent width ratio (Dijkstra → heat) | Reference disk's own area-equivalent ratio |
|---|---|---|---|---|
| 3 | 0.90 | 1.00 | 0.95 → 0.98 | 1.01 |
| 5 | 0.85 | 1.00 | 0.91 → 0.98 | 0.99 |
| 10 | 0.85 | 1.00 | 0.91 → 0.99 | 1.00 |
| 20 | 0.84 | 0.99 | 0.92 → 0.99 | 1.01 |
| 40 | 0.86 | 0.99 | 0.93 → 0.99 | 1.00 |

- The **reference disk** is the area within the nominal half-max radius by the reference distance, on the fs5 vertex areas.
- Its own ratio (last column) holds curvature, mask truncation and discretization; it is about 1.00 at the median.
- So the old 0.92 (`reports/compose/REPORT.md` item 7) was the solver, not geometry.
- Single centres still vary: p10–p90 of the heat ratio is about ±2 %.

## Limits

- **The cortex reference is itself a heat solution** (on a finer mesh), not an exact polyhedral geodesic. Its accuracy rests on layer 1, which is exact on the sphere, and on convergence under subdivision.
- **The medial-wall mask cuts some footprints.** Centres near it lose area by design (sources live on cortex only). They count in the medians above.
