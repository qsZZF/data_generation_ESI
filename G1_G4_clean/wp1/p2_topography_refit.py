"""P2 next-step 16 prerequisite: evoked source complexity refit for topo_top2_share (owner 2026-12-03: "Refit
topography first"). CALIBRATION ONLY; not a look.

Why: the v5 calibration rehearsal (wp1.evoked_gate folds --acceptance v5, 2026-12-03, 14,000-row pool after #13/#15
and background round 4) passes the five P1 evoked core statistics but fails topo_top2_share: position 0.72 S
(limit 0.5; sim median ~0.974 vs real ~0.946, S = 0.031). The share falls only with noise (sim median 0.994 at
+5 dB single-trial SNR, 0.918 at -15 dB); the SNR range is pinned by the other statistics, so the clean simulated
response has too few spatial components. Lever: Simulation_Common/tasks.yaml evoked_avg.erp_source (the target
source and, through pre_event, the preceding-event source).

Rules, declared before any run (written to the output first):
  1. Only evoked_avg.erp_source.n_patches and .sigma_mm change. G-Compose, the residual routes, the SNR / rel
     procedure (wp1.evoked_gate joint rule) and the acceptance file are unchanged.
  2. Candidates: n_patches in N_PATCHES x sigma_mm in SIGMAS (c0 = the current setting).
  3. Screen: N_SCREEN rows per calibration view (7 views), single-trial SNR and rel drawn inside the production
     ranges (an exact uniform draw on the production rectangle, as restricting the wide pool), the same per-index
     seeds for every candidate. Scored in-sample against the 7 calibration subjects (subject value = median of its 3
     condition values; position = |median of subject values - sim median| / S, v5 evoked scale), as
     wp1.evoked_gate.shipped.
  4. Feasible: every one of the five P1 evoked core statistics has screen position <= OTHER_MAX. Among feasible
     candidates the smallest topo_top2_share position wins; ties within TIE go to the smallest move (candidate
     order). If the winner's topo position > TOPO_MAX (no room for fold refits and validation), stop and report.
  5. Confirmation: the winner is written to tasks.yaml, the 2,000-per-view calibration pool is rebuilt
     (wp2.t216_pools evoked) and the v5 rehearsal folds are rerun. The look goes ahead only if all six evoked core
     statistics pass the rehearsal; otherwise the owner decides.

    python -m wp1.p2_topography_refit [--jobs 16]        resumable per candidate
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import itertools
import json
from pathlib import Path

import numpy as np

from wp1 import evoked_gate as G

CODE_ROOT = Path(__file__).resolve().parents[1]
OUT = CODE_ROOT / 'reports' / 'wp1' / 'p2_topography_refit.json'
N_PATCHES = ([1, 4], [2, 6], [3, 8], [4, 10])
SIGMAS = ([5.0, 30.0], [5.0, 20.0])
N_SCREEN = 100
OTHER_MAX = 0.4
TOPO_MAX = 0.35
TIE = 0.05
CORE = G.RESIDUAL + G.SIGNAL + G.TOPO


def _init(erp, snr, rel):
    G._init(False)
    cfg = G._S['cfg']['evoked_avg']
    cfg['erp_source'].update(erp)
    cfg['single_trial_snr_db'] = list(snr)
    cfg['pre_event']['rel_amplitude'] = list(rel)


def screen_rows(erp, n, jobs):
    from stats.real import subjects
    prod = G.production_ranges()
    views = subjects('ds000117', splits=('calibration',))
    work = [(v, i) for v in views for i in range(n)]
    with cf.ProcessPoolExecutor(jobs, initializer=_init, initargs=(erp, prod['snr'], prod['rel'])) as pool:
        rows = list(pool.map(G._job, work, chunksize=2))
    return [r for r in rows if 'error' not in r], [r for r in rows if 'error' in r]


def score(rows, real, scale):
    out = {}
    for st in CORE + G.REPORT_ONLY:
        v = np.array([r['stats'][st] for r in rows], float)
        lo, q25, med, q75, hi = np.nanpercentile(v, [2.5, 25, 50, 75, 97.5])
        vals = np.array([float(np.median(real[s][st])) for s in real])
        out[st] = dict(position=abs(float(np.median(vals)) - float(med)) / scale[st],
                       width=float(q75 - q25) / scale[st], covered=int(np.sum((vals >= lo) & (vals <= hi))),
                       n=len(vals), sim_median=float(med), real_median=float(np.median(vals)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=16)
    a = ap.parse_args(argv)
    from Simulation_Common.tasks import tasks_config
    from wp0.version_manifest import gcompose_provenance
    cur = tasks_config()['evoked_avg']['erp_source']
    if [list(cur['n_patches']), list(map(float, cur['sigma_mm']))] != [N_PATCHES[0], SIGMAS[0]]:
        raise SystemExit(f'erp_source is not the expected starting point: {cur}')
    cands = [dict(n_patches=list(n), sigma_mm=list(s)) for n, s in itertools.product(N_PATCHES, SIGMAS)]
    doc = json.loads(OUT.read_text(encoding='utf-8')) if OUT.exists() else dict(
        declared_rules=__doc__, declared_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
        g_compose=gcompose_provenance(), production_ranges=G.production_ranges(), start=cur, candidates=cands,
        n_screen=N_SCREEN, results=[])
    if doc['candidates'] != cands or doc['declared_rules'] != __doc__:
        raise SystemExit('the declared rules or candidates changed since the first run')
    OUT.write_text(json.dumps(doc, indent=1, default=float), encoding='utf-8')
    real = G.real_values(('calibration',))
    scale = G._scale(True)
    done = {json.dumps(r['erp_source'], sort_keys=True) for r in doc['results']}
    for k, erp in enumerate(cands):
        if json.dumps(erp, sort_keys=True) in done:
            continue
        rows, errors = screen_rows(erp, N_SCREEN, a.jobs)
        st = score(rows, real, scale)
        others = max(st[s]['position'] for s in G.RESIDUAL + G.SIGNAL)
        doc['results'].append(dict(k=k, erp_source=erp, n_rows=len(rows), n_errors=len(errors),
                                   errors=errors[:2], feasible=bool(others <= OTHER_MAX), worst_other=others,
                                   topo_position=st['topo_top2_share']['position'], statistics=st))
        OUT.write_text(json.dumps(doc, indent=1, default=float), encoding='utf-8')
        print(f"c{k} {erp}: topo pos {st['topo_top2_share']['position']:.2f} (sim "
              f"{st['topo_top2_share']['sim_median']:.4f} real {st['topo_top2_share']['real_median']:.4f}) "
              f"worst other {others:.2f} " +
              ' '.join(f"{s[:12]}={st[s]['position']:.2f}" for s in G.RESIDUAL + G.SIGNAL) +
              f" errors {len(errors)}", flush=True)
    ok = sorted((r for r in doc['results'] if r['feasible']), key=lambda r: r['k'])
    if not ok:
        doc['winner'] = None
        doc['outcome'] = 'no feasible candidate; stopped'
    else:
        best = min(r['topo_position'] for r in ok)
        w = next(r for r in ok if r['topo_position'] <= best + TIE)
        doc['winner'] = dict(k=w['k'], erp_source=w['erp_source'], topo_position=w['topo_position'],
                             worst_other=w['worst_other'])
        doc['outcome'] = ('winner; confirm by the 2,000-per-view pool and the v5 rehearsal folds'
                          if w['topo_position'] <= TOPO_MAX else
                          f'best topo position {w["topo_position"]:.2f} > {TOPO_MAX}: stopped, owner decides')
    OUT.write_text(json.dumps(doc, indent=1, default=float), encoding='utf-8')
    print('winner', doc['winner'], '|', doc['outcome'], flush=True)


if __name__ == '__main__':
    main()
