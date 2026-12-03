"""T2.08 footprint benchmark: three layers of validation for the geodesic Gaussian footprint.

1. Distance solver on known geometry: the fsaverage5 sphere (same connectivity as the cortex), against exact
   great-circle distances; plus a refined sphere (midpoint subdivision projected back onto the sphere).
2. Geodesic half-maximum radius on the cortex: where the footprint crosses 1/2, measured with a reference distance
   (heat method on the midpoint-subdivided cortex: the same piecewise-linear surface at half the edge length).
3. Half-maximum area: area of {w >= 1/2} against the area of the reference geodesic disk of the nominal half-max
   radius, both on the fs5 vertex areas; this separates the solver from curvature, mask truncation and discretization.

Rules declared before the run (sheet T2.08):
- pass: median half-max radius ratio in [0.95, 1.05] for every sigma;
- near the mesh resolution the tolerance widens to 0.05 + (h / sigma)^2 / 8 (h = mean edge length), the linear-
  interpolation error of a Gaussian across one edge;
- switch the production solver only if the benchmark shows the distance algorithm is the main error: Dijkstra fails
  layer 2, the heat method passes it, and the layer-1 bias of Dijkstra accounts for the layer-2 shortfall.

    python -m wp2.t208_footprint
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra

from Simulation_Compose.geodesic import HeatGeodesic, mean_edge_length, midpoint_subdivide

ROOT = Path(__file__).resolve().parents[1]
GEOMETRY = ROOT / 'generated_simulation_dataset/compose_cache/geometry_K500.npz'
OUT = ROOT / 'reports/wp2/t208_footprint.json'
SIGMAS = (3.0, 5.0, 10.0, 20.0, 40.0)
TRUNCATE = 3.0
TIME_FACTORS = (0.5, 1.0, 2.0, 4.0)
BINS = (0.0, 5.0, 10.0, 20.0, 40.0, 80.0, 150.0)
N_SPHERE_SOURCES = 50
N_CENTRES = 60
SEED = 20261201
HALF = np.sqrt(2 * np.log(2))


def edge_graph(vertices, faces):
    e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    w = np.linalg.norm(vertices[e[:, 0]] - vertices[e[:, 1]], axis=1)
    n = len(vertices)
    return sparse.coo_matrix((w, (e[:, 0], e[:, 1])), shape=(n, n)).tocsr(), e


def tolerance(sigma, h):
    return 0.05 + (h / sigma) ** 2 / 8


def binned(errors, exact):
    out = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        sel = (exact > lo) & (exact <= hi)
        rel = errors[sel] / exact[sel]
        out.append(dict(bin_mm=[lo, hi], n=int(sel.sum()), rel_bias=float(rel.mean()), rel_abs=float(np.abs(rel).mean()),
                        abs_bias_mm=float(errors[sel].mean())))
    return out


def layer1_sphere(sphere, faces, rng):
    n = 10242
    s = sphere[:n]
    f = faces[(faces < n).all(axis=1)]
    radius = float(np.linalg.norm(s, axis=1).mean())
    unit = s / np.linalg.norm(s, axis=1, keepdims=True)
    sources = rng.choice(n, N_SPHERE_SOURCES, replace=False)
    out = dict(radius_mm=radius, n_sources=int(N_SPHERE_SOURCES))

    def run(vertices, fcs, label, idx_unit, srcs):
        graph, _ = edge_graph(vertices, fcs)
        res = dict(mean_edge_mm=mean_edge_length(vertices, fcs))
        errs = {'dijkstra': ([], [])}
        heat = {tf: HeatGeodesic(vertices, fcs, time_factor=tf) for tf in TIME_FACTORS}
        for tf in TIME_FACTORS:
            errs[f'heat_t{tf:g}'] = ([], [])
        for c in srcs:
            exact = radius * np.arccos(np.clip(idx_unit @ idx_unit[c], -1, 1))
            sel = exact > 0
            d = dijkstra(graph, directed=False, indices=int(c))
            errs['dijkstra'][0].append(d[sel] - exact[sel])
            errs['dijkstra'][1].append(exact[sel])
            for tf, solver in heat.items():
                d = solver.distance(int(c))
                errs[f'heat_t{tf:g}'][0].append(d[sel] - exact[sel])
                errs[f'heat_t{tf:g}'][1].append(exact[sel])
        for name, (e, x) in errs.items():
            e, x = np.concatenate(e), np.concatenate(x)
            in_range = x <= 120.0
            res[name] = dict(rel_bias_0_120=float((e[in_range] / x[in_range]).mean()),
                             rel_abs_0_120=float(np.abs(e[in_range] / x[in_range]).mean()), bins=binned(e, x))
        out[label] = res

    run(s, f, 'fs5_sphere', unit, sources)
    v2, f2, _ = midpoint_subdivide(s, f)
    v2 = radius * v2 / np.linalg.norm(v2, axis=1, keepdims=True)           # refined sphere mesh, vertices on the sphere
    unit2 = v2 / radius
    run(v2, f2, 'fs5_sphere_subdivided', unit2, sources)                    # original vertices keep their indices
    return out


def crossing_radius(weights, d_ref, edges):
    """Median reference distance where the footprint crosses 1/2, linearly interpolated along mesh edges."""
    wi, wj = weights[edges[:, 0]], weights[edges[:, 1]]
    cross = (wi - 0.5) * (wj - 0.5) < 0
    if not cross.any():
        return np.nan
    a, b = edges[cross, 0], edges[cross, 1]
    t = (weights[a] - 0.5) / (weights[a] - weights[b])
    d = d_ref[a] + t * (d_ref[b] - d_ref[a])
    d = d[np.isfinite(d)]
    return float(np.median(d)) if len(d) else np.nan


def layer23_cortex(g, rng):
    vertices, faces, mask = g.vertices, g.data['faces'], g.mask
    fm = faces[mask[faces].all(axis=1)]
    h = mean_edge_length(vertices, fm)
    t0 = time.perf_counter()
    heat = HeatGeodesic(vertices, faces, mask, time_factor=1.0, fallback_graph=g.graph)
    setup_heat = time.perf_counter() - t0
    v2, f2, _ = midpoint_subdivide(vertices, fm)
    t0 = time.perf_counter()
    fine = HeatGeodesic(v2, f2, time_factor=1.0)
    setup_fine = time.perf_counter() - t0
    graph2, _ = edge_graph(v2, f2)
    edges = np.vstack([np.asarray(sparse.triu(g.graph).nonzero()).T])
    centres = rng.choice(g.cortex_index, N_CENTRES, replace=False)
    mass = g.mass
    per = {s: dict(dijkstra=[], heat=[], area_dijkstra=[], area_heat=[], ref_disk=[], legacy_dijkstra=[],
                   legacy_heat=[]) for s in SIGMAS}
    conv = dict(heat=[], dijkstra=[])
    covered = heat.covered
    times = dict(dijkstra=[], heat=[])
    for c in centres:
        c = int(c)
        t0 = time.perf_counter()
        d_dij = g.geodesic(c, np.inf)
        times['dijkstra'].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        d_heat = heat.distance(c)
        times['heat'].append(time.perf_counter() - t0)
        d_ref = fine.distance(c)[:len(vertices)]
        d_ref_full = np.full(len(vertices), np.inf)
        d_ref_full[covered] = d_ref[covered]
        d_ref_full[heat.fallback] = d_dij[heat.fallback]
        d_ref = d_ref_full
        d_dij2 = dijkstra(graph2, directed=False, indices=c)[:len(vertices)]
        sel = np.isfinite(d_ref) & (d_ref > 2 * h) & (d_ref <= 120)
        conv['heat'].append(float(np.mean((d_heat[sel] - d_ref[sel]) / d_ref[sel])))
        conv['dijkstra'].append(float(np.mean((d_dij[sel] - d_ref[sel]) / d_ref[sel])))
        conv.setdefault('dijkstra_on_subdivided', []).append(float(np.mean((d_dij2[sel] - d_ref[sel]) / d_ref[sel])))
        for s in SIGMAS:
            r_nom = HALF * s
            ref_disk = float(mass[np.isfinite(d_ref) & (d_ref <= r_nom)].sum())
            per[s]['ref_disk'].append(ref_disk)
            for name, d in (('dijkstra', d_dij), ('heat', d_heat)):
                w = np.where(np.isfinite(d) & (d <= TRUNCATE * s), np.exp(-np.minimum(d, 1e6) ** 2 / (2 * s * s)), 0.0)
                per[s][name].append(crossing_radius(w, d_ref, edges) / r_nom)
                area = float(mass[w >= 0.5].sum())
                per[s][f'area_{name}'].append(area / ref_disk if ref_disk > 0 else np.nan)
                per[s][f'legacy_{name}'].append(2 * np.sqrt(area / np.pi) / (2 * r_nom))
    layer2, layer3 = {}, {}
    for s in SIGMAS:
        tol = tolerance(s, h)
        row2 = dict(sigma_mm=s, nominal_half_max_radius_mm=float(HALF * s), tolerance=float(tol),
                    resolution_dependent=bool(tol > 0.05 + 1e-3))
        row3 = dict(sigma_mm=s)
        for name in ('dijkstra', 'heat'):
            r = np.asarray(per[s][name], float)
            r = r[np.isfinite(r)]
            med = float(np.median(r))
            row2[name] = dict(median=med, p10=float(np.percentile(r, 10)), p90=float(np.percentile(r, 90)),
                              n=int(len(r)), passed=bool(abs(med - 1) <= tol))
            a = np.asarray(per[s][f'area_{name}'], float)
            leg = np.asarray(per[s][f'legacy_{name}'], float)
            row3[name] = dict(area_over_reference_disk_median=float(np.nanmedian(a)),
                              area_equivalent_width_ratio_median=float(np.nanmedian(leg)))
        disk = np.asarray(per[s]['ref_disk'])
        row3['reference_disk_area_equivalent_ratio_median'] = float(np.median(np.sqrt(disk / np.pi) / (HALF * s)))
        layer2[str(s)] = row2
        layer3[str(s)] = row3
    convergence = {k: dict(mean=float(np.mean(v)), p10=float(np.percentile(v, 10)), p90=float(np.percentile(v, 90)))
                   for k, v in conv.items()}
    return dict(mean_edge_mm=h, n_centres=int(N_CENTRES), heat_setup_s=setup_heat, fine_setup_s=setup_fine,
                fine_vertices=int(len(v2)), heat_fallback_vertices=int(len(heat.fallback)),
                seconds_per_query={k: float(np.median(v)) for k, v in times.items()},
                convergence_vs_reference=convergence, layer2=layer2, layer3=layer3)


def decide(result):
    l2 = result['cortex']['layer2']
    dij_fail = any(not row['dijkstra']['passed'] for row in l2.values())
    heat_pass = all(row['heat']['passed'] for row in l2.values())
    bias = result['sphere']['fs5_sphere']['dijkstra']['rel_bias_0_120']
    shortfall = np.median([1 - row['dijkstra']['median'] for row in l2.values() if not row['resolution_dependent']])
    explains = abs(shortfall - bias / (1 + bias)) <= 0.03         # radius shrinks by 1/(1 + bias) under a uniform bias
    switch = bool(dij_fail and heat_pass and explains)
    return dict(dijkstra_fails_layer2=bool(dij_fail), heat_passes_layer2=bool(heat_pass),
                sphere_dijkstra_bias=float(bias), layer2_dijkstra_shortfall=float(shortfall),
                bias_explains_shortfall=bool(explains), switch_to_heat=switch)


def main():
    from Simulation_Compose.geometry import Geometry
    g = Geometry(GEOMETRY)
    rng = np.random.default_rng(SEED)
    start = time.perf_counter()
    result = dict(task='T2.08', date='2026-12-01', seed=SEED, sigmas_mm=list(SIGMAS), truncate_sigma=TRUNCATE,
                  geometry_sha256=g.sha256, rules=dict(
                      half_max_ratio=[0.95, 1.05], resolution_tolerance='0.05 + (h / sigma)^2 / 8',
                      switch='Dijkstra fails layer 2, heat passes, and the sphere bias explains the shortfall (+-0.03)'))
    result['sphere'] = layer1_sphere(g.data['sphere'], g.data['faces'], rng)
    result['cortex'] = layer23_cortex(g, rng)
    result['decision'] = decide(result)
    result['seconds'] = time.perf_counter() - start
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2))
    print(json.dumps(result['decision'], indent=2))
    for s, row in result['cortex']['layer2'].items():
        print(s, {k: (round(row[k]['median'], 3), row[k]['passed']) for k in ('dijkstra', 'heat')}, 'tol', round(row['tolerance'], 3))


if __name__ == '__main__':
    main()
