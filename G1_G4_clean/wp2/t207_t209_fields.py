"""T2.07 (cross-atlas continuity, smooth spatial modes) and T2.09 (stratified slots, composed-field report).

Rules declared before the run:
- Contrast = mean normalized jump across a boundary set / mean over the adjacent non-crossing edges
  (Simulation_Compose.field_checks). A family passes a boundary set if its median contrast is <= 1.5.
- T2.07 continuity: every smooth training family passes every held-out atlas (tasks.yaml spatial.held_out_atlases).
  Controls must behave: smooth LBO fields pass; a field that is uniform inside each parcel of an atlas (hard
  partition), and a uniform Yeo-7 network field (network_uniform), fail on their own atlas.
- T2.09 boundary jumps: every smooth family passes on its own component support edges (slot footprints at 3 sigma,
  ERD footprints). Absolute jumps > 30 % of the field peak are reported only.
- T2.09 strata: per-block counts of (gain stratum x planned extent bin) equal the largest-remainder quotas exactly;
  realized extent-bin counts (after the copula) are reported.
Calibration subjects are not involved: everything here is source-space and generator-side.

    python -m wp2.t207_t209_fields --part controls|families|strata [--jobs 20]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
OUT = CODE_ROOT / 'reports' / 'wp2' / 't207_t209_fields.json'
SEED = 20261202
N_CONTROL = 40
N_FAMILY = 100
BLOCK = 100
FAMILIES = ('compose_full', 'compose_indep', 'background_only', 'local_only', 'sharp_background', 'irregular_local',
            'inverted_scale', 'G1')
_W = {}


def _setup(load_g1=False):
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    from Simulation_Compose.compose import Composer
    from Simulation_Compose.config import load_config
    from Simulation_Compose import field_checks as FC
    c = Composer(load_config(), load_g1=load_g1)
    a = c.cfg['assets']
    atlases = FC.load_atlases(a['cortex'], c.geometry.n_vertices,
                              aal_dir=Path(a['cortex']).parent / 'G4_AAL_cortical', fs994_path=a['g2_projection'])
    edges = FC.EdgeSet(c.geometry)
    boundaries = {name: FC.label_boundary(edges, lab) for name, lab in atlases.items()}
    _W.update(c=c, FC=FC, atlases=atlases, edges=edges, boundaries=boundaries, mirror=FC.mirror_index(c.geometry))


def atlas_contrasts(field):
    FC, edges = _W['FC'], _W['edges']
    j, _ = edges.jumps(field)
    return {name: FC.contrast(edges, j, b) for name, b in _W['boundaries'].items()}


def summarize(values):
    v = np.asarray([x for x in values if x is not None and not np.isnan(x)], float)   # inf = a pure step, kept
    if not len(v):
        return None
    q = np.percentile(v, [10, 50, 90], method='lower')
    return dict(median=float(q[1]), p10=float(q[0]), p90=float(q[2]), n=int(len(v)), n_inf=int(np.isinf(v).sum()))


# ------------------------------------------------------------------------------------------------ controls
def controls():
    _setup()
    c, FC, g = _W['c'], _W['FC'], _W['c'].geometry
    rng = np.random.default_rng(SEED)
    n_t = 64
    out = {}
    # smooth references: LBO background fields
    rows = []
    for i in range(N_CONTROL):
        from Simulation_Compose.fields import draw_lbo_background
        _, factors = draw_lbo_background(rng, g, c.cfg, c.n_t, c.srate)
        rows.append(atlas_contrasts(g.phi @ factors['coeff'][:, :n_t]))
    out['smooth_lbo'] = {name: summarize([r[name] for r in rows]) for name in _W['atlases']}
    # hard partitions: uniform inside each parcel of one atlas, independent white time courses per parcel
    hard = {}
    for name, lab in _W['atlases'].items():
        vals = []
        for i in range(10):
            ids = np.unique(lab[lab >= 0])
            tc = rng.standard_normal((len(ids), n_t))
            field = np.zeros((g.n_vertices, n_t))
            index = np.searchsorted(ids, lab[lab >= 0])
            field[lab >= 0] = tc[index]
            vals.append(atlas_contrasts(field))
        hard[name] = {other: summarize([v[other] for v in vals]) for other in _W['atlases']}
    out['hard_partition_by_atlas'] = hard
    # network_uniform: one Yeo-7 network active uniformly (others zero), plus the same network diffused (10 mm)
    from Simulation_Compose.geodesic import diffuse
    yeo = _W['atlases']['Yeo 7 Networks']
    nets = np.unique(yeo[yeo >= 0])
    nu, ns = [], []
    for k in nets:
        ind = (yeo == k).astype(float)
        tc = rng.standard_normal(n_t)
        nu.append(atlas_contrasts(ind[:, None] * tc[None, :]))
        ns.append(atlas_contrasts(diffuse(ind, g.vertices, g.data['faces'], g.mask, 10.0)[:, None] * tc[None, :]))
    out['network_uniform_yeo7'] = {name: summarize([r[name] for r in nu]) for name in _W['atlases']}
    out['network_smoothed_yeo7_10mm'] = {name: summarize([r[name] for r in ns]) for name in _W['atlases']}
    # G4 ESI view: AAL78 membership vs the smooth projection (diffused membership, 10 mm)
    aal = _W['atlases']['AAL78 (G4)']
    ids = np.unique(aal[aal >= 0])
    member = (aal[:, None] == ids[None, :]).astype(float)
    smooth = diffuse(member, g.vertices, g.data['faces'], g.mask, 10.0)
    views = {}
    for label, P in (('membership', member), ('smooth_10mm', smooth)):
        vals = [atlas_contrasts(P @ rng.standard_normal((len(ids), n_t))) for _ in range(10)]
        views[label] = {name: summarize([v[name] for v in vals]) for name in _W['atlases']}
    rows_sum = smooth[g.mask].sum(axis=1)
    out['g4_aal78_views'] = dict(views, smooth_row_sum=dict(min=float(rows_sum.min()), max=float(rows_sum.max())))
    # G2 projection: is FS994 a hard partition?
    import h5py
    from scipy import sparse
    with h5py.File(c.cfg['assets']['g2_projection'], 'r') as f:
        w = f['Wnmm2source']
        m = sparse.csc_matrix((np.asarray(w['data']), np.asarray(w['ir']), np.asarray(w['jc'])))
    m = m.tocsr() if m.shape[0] == g.n_vertices else m.T.tocsr()
    nnz = np.diff(m.indptr)
    out['g2_fs994_projection'] = dict(shape=list(m.shape), nonzeros_per_vertex=dict(
        min=int(nnz.min()), median=float(np.median(nnz)), max=int(nnz.max())),
        distinct_values=int(len(np.unique(np.round(m.data, 6)))))
    return out


# ------------------------------------------------------------------------------------------------ families
def _finit():
    _setup(load_g1=True)
    _W['plans'] = {}


def _fjob(job):
    family, index = job
    try:
        c, FC, g, edges = _W['c'], _W['FC'], _W['c'].geometry, _W['edges']
        cells = None
        if family != 'G1':
            block = index // BLOCK
            if (family, block) not in _W['plans']:
                req = [(i, family, None) for i in range(block * BLOCK, (block + 1) * BLOCK)]
                _W['plans'][(family, block)] = c.plan_slots(SEED, req, block)
            cells = _W['plans'][(family, block)][index]
        out = c.generate(SEED, index, family=family, dense=True, slot_cells=cells)
        rec, x = out['record'], out['dense']['total']
        j, absdiff = edges.jumps(x)
        peak = float(np.max(np.sqrt(np.mean(x ** 2, axis=1))))
        row = dict(family=family, index=index, atlas=atlas_contrasts(x),
                   abs_jump_share_atlas={n: FC.abs_jump_share(edges, absdiff, b, peak) for n, b in _W['boundaries'].items()})
        own = {}
        slots = rec.get('slots', [])
        if slots:
            sup = np.zeros(g.n_vertices, bool)
            for s in slots:
                sup[np.asarray(s['indices'])] = True
            b = FC.support_boundary(edges, sup)
            own['slot_support'] = FC.contrast(edges, j, b)
            own['slot_support_abs_jump_share'] = FC.abs_jump_share(edges, absdiff, b, peak)
            erd = [s for s in slots if s.get('erd_indices') is not None and len(s.get('erd_indices'))]
            if erd:
                sup = np.zeros(g.n_vertices, bool)
                for s in erd:
                    sup[np.asarray(s['erd_indices'])] = True
                own['erd_support'] = FC.contrast(edges, j, FC.support_boundary(edges, sup))
        if rec.get('background', {}).get('kind') == 'voronoi':
            from Simulation_Compose.fields import voronoi_assignment
            lab = voronoi_assignment(g, rec['params']['voronoi_seeds'])
            b = FC.label_boundary(edges, lab)
            own['voronoi'] = FC.contrast(edges, j, b)
            own['voronoi_abs_jump_share'] = FC.abs_jump_share(edges, absdiff, b, peak)
        row['own'] = own
        row['composed'] = FC.composed_report(g, x, c.srate, _W['mirror'])
        row['separation'] = FC.slot_separation(g, slots)
        row['strata'] = [dict(gain=s.get('gain_stratum'), planned=s.get('extent_bin_planned'), realized=s.get('extent_bin'),
                              coupled=s.get('rho') is not None) for s in slots]
        return row
    except Exception as error:
        return dict(family=family, index=index, error=f'{type(error).__name__}: {error}', trace=traceback.format_exc()[-800:])


def families(jobs):
    work = [(f, i) for f in FAMILIES for i in range(N_FAMILY)]
    rows = []
    with cf.ProcessPoolExecutor(jobs, initializer=_finit) as pool:
        for k, r in enumerate(pool.map(_fjob, work, chunksize=2)):
            rows.append(r)
            if (k + 1) % 100 == 0:
                print(f'{k + 1}/{len(work)} errors {sum("error" in x for x in rows)}', flush=True)
    return rows


def summarize_families(rows):
    from Simulation_Compose import field_checks as FC
    out = {}
    for fam in FAMILIES:
        rs = [r for r in rows if r['family'] == fam and 'error' not in r]
        if not rs:
            continue
        atlas = {n: summarize([r['atlas'][n] for r in rs]) for n in rs[0]['atlas']}
        own = {}
        for key in sorted({k for r in rs for k in r['own']}):
            own[key] = summarize([r['own'].get(key) for r in rs])
        comp = [r['composed'] for r in rs if r['composed']]
        bands = {}
        for b in FC.BANDS:
            vals = [x['bands'][b] for x in comp if x['bands'].get(b)]
            if vals:
                bands[b] = {k: float(np.median([v[k] for v in vals])) for k in vals[0]}
        sep = [p for r in rs for p in r['separation']]
        out[fam] = dict(
            n=len(rs), errors=sum(1 for r in rows if r['family'] == fam and 'error' in r), atlas=atlas, own=own,
            abs_jump_share_atlas_max_median={n: float(np.median([r['abs_jump_share_atlas'][n] or 0 for r in rs]))
                                             for n in rs[0]['abs_jump_share_atlas']},
            composed=dict(constant_mode_share=summarize([x['constant_mode_share'] for x in comp]),
                          effective_rank=summarize([x['effective_rank'] for x in comp]),
                          hemisphere_mean_corr=summarize([x['hemisphere_mean_corr'] for x in comp]),
                          homologous_vertex_corr=summarize([x.get('homologous_vertex_corr') for x in comp]),
                          bands_median=bands),
            separation=dict(pairs=len(sep), same_hemisphere=sum(p['same_hemisphere'] for p in sep),
                            dice_zero_share=float(np.mean([p['dice_half_max'] == 0 for p in sep])) if sep else None,
                            separation_ratio=summarize([p['separation_ratio'] for p in sep if p['same_hemisphere']])))
    return out


def judge(doc):
    import yaml
    sp = yaml.safe_load((CODE_ROOT / 'Simulation_Common' / 'tasks.yaml').read_text(encoding='utf-8'))['spatial']
    limit = 1.5
    ctrl = doc.get('controls', {})
    verdict = dict(limit=limit)
    if ctrl:
        verdict['smooth_controls_pass'] = all(v['median'] <= limit for v in ctrl['smooth_lbo'].values() if v)
        verdict['hard_partition_controls_fail_own_atlas'] = {
            n: bool(ctrl['hard_partition_by_atlas'][n][n]['median'] > limit) for n in ctrl['hard_partition_by_atlas']}
        verdict['network_uniform_fails_yeo7'] = bool(ctrl['network_uniform_yeo7']['Yeo 7 Networks']['median'] > limit)
        verdict['g4_membership_fails_aal'] = bool(ctrl['g4_aal78_views']['membership']['AAL78 (G4)']['median'] > limit)
        verdict['g4_smooth_passes_aal'] = bool(ctrl['g4_aal78_views']['smooth_10mm']['AAL78 (G4)']['median'] <= limit)
    fam = doc.get('family_summary', {})
    if fam:
        cont, jumps = {}, {}
        for f, s in fam.items():
            mode = sp['families'][f]
            cont[f] = dict(mode=mode, passed=all(v['median'] <= limit for v in s['atlas'].values() if v),
                           worst=max((v['median'], n) for n, v in s['atlas'].items() if v))
            own = {k: v['median'] for k, v in s['own'].items() if v and 'abs' not in k}
            jumps[f] = dict(mode=mode, passed=all(v <= limit for v in own.values()) if own else None, medians=own)
        verdict['continuity'] = cont
        verdict['boundary_jumps'] = jumps
        verdict['smooth_families_continuity_pass'] = all(v['passed'] for v in cont.values() if v['mode'] == 'smooth')
        verdict['smooth_families_jumps_pass'] = all(v['passed'] is not False for v in jumps.values() if v['mode'] == 'smooth')
    return verdict


# ------------------------------------------------------------------------------------------------ strata
def strata(rows):
    from Simulation_Compose.compose import Composer
    from Simulation_Compose.config import load_config
    from Simulation_Compose.strata import cell_counts
    from Simulation_Common import task_mix as TM
    c = Composer(load_config(), load_g1=False)
    st = c.cfg['slots']['stratify']
    G, E = int(st['gain_strata']), int(st['extent_bins'])
    out = dict(gain_strata=G, extent_bins=E, block_size=BLOCK)
    # realized samples (families run): per family block, planned cell counts equal the quotas exactly
    per = {}
    for fam in FAMILIES:
        if fam == 'G1':
            continue
        cells = [(s['gain'], s['planned']) for r in rows if r['family'] == fam and 'error' not in r for s in r['strata']]
        if not cells:
            continue
        counts = np.zeros((G, E), int)
        for gs, eb in cells:
            counts[gs, eb] += 1
        quota = cell_counts(len(cells), G * E).reshape(G, E)
        realized = np.zeros(E, int)
        for r in rows:
            if r['family'] == fam and 'error' not in r:
                for s in r['strata']:
                    realized[s['realized']] += 1
        unc = [s for r in rows if r['family'] == fam and 'error' not in r for s in r['strata'] if not s['coupled']]
        per[fam] = dict(n_slots=len(cells), planned_counts=counts.tolist(),
                        quota_sorted_equal=bool(sorted(counts.ravel().tolist()) == sorted(quota.ravel().tolist())),
                        realized_extent_counts=realized.tolist(),
                        uncoupled_in_planned_bin=float(np.mean([s['planned'] == s['realized'] for s in unc])) if unc else None)
    out['families'] = per
    # task-mix production plan: 10 blocks of 100 samples; event requests need >= 1 slot
    mix = TM.resolve_mix(compose_shares=c.cfg['families'])
    plan = TM.plan(1000, SEED, BLOCK, mix)
    blocks = {}
    for row in plan:
        blocks.setdefault(row['block'], []).append((row['index'], row['family'], row['task']))
    worst, exact = 0, True
    from Simulation_Compose.compose import SLOT_FAMILIES
    for b, req in blocks.items():
        reqs = [(k, f, 1 if t == 'event' else None) for k, f, t in req if f in SLOT_FAMILIES]
        p = c.plan_slots(SEED, reqs, b)
        cells = [x for v in p.values() for x in v]
        counts = np.bincount([gs * E + eb for gs, eb in cells], minlength=G * E)
        exact &= bool(sorted(counts.tolist()) == sorted(cell_counts(len(cells), G * E).tolist()))
        worst = max(worst, int(counts.max() - counts.min()))
    out['task_mix_plan'] = dict(n_samples=1000, blocks=len(blocks), per_block_exact=exact, max_cell_spread=worst)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', required=True, choices=('controls', 'families', 'strata', 'judge'))
    ap.add_argument('--jobs', type=int, default=20)
    a = ap.parse_args(argv)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = json.loads(OUT.read_text(encoding='utf-8')) if OUT.exists() else dict(declared_rules=__doc__, seed=SEED)
    t0 = time.time()
    if a.part == 'controls':
        doc['controls'] = controls()
    elif a.part == 'families':
        rows = families(a.jobs)
        (OUT.parent / 't207_t209_family_rows.json').write_text(json.dumps(rows, default=float), encoding='utf-8')
        doc['family_summary'] = summarize_families(rows)
        doc['family_errors'] = [dict(family=r['family'], index=r['index'], error=r['error']) for r in rows if 'error' in r]
    elif a.part == 'strata':
        rows = json.loads((OUT.parent / 't207_t209_family_rows.json').read_text(encoding='utf-8'))
        doc['strata'] = strata(rows)
    doc[a.part + '_seconds'] = time.time() - t0
    doc['verdict'] = judge(doc)
    OUT.write_text(json.dumps(doc, indent=1, default=float), encoding='utf-8')
    print(json.dumps(doc['verdict'], indent=1, default=float)[:4000], flush=True)


if __name__ == '__main__':
    main()
