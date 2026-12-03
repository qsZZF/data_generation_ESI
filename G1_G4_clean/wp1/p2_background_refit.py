"""P2 next-step 11, option 1 (owner 2026-11-30): refit the background spectral exponent with the merged G-Compose
libraries, then re-run the merge check. CALIBRATION ONLY; not a look.

Why: the 11-27 retarget (libraries in compose_cache/timecourses + frequency balancing) lowers the simulated aperiodic
exponent by ~0.07 in every view (reports/wp1/p2_gcompose_merge.md); the T1.08 background was fitted against the
look-3 libraries.

Rules, declared before any run (written to the output first):
  1. G-Compose config: the merge candidate (compose.default.yaml with the retarget restored). Everything else stays:
     background_field.yaml except `ongoing.background.temporal_alpha`, tasks.yaml ongoing noise.
  2. Candidates for temporal_alpha (the per-mode aperiodic exponent range of the LBO background field): CANDIDATES.
  3. Fit as T1.08: GigaDB + LEMON calibration subjects; objective = sum over the two datasets and the four core
     statistics of position + width penalty max(0, 0.75 - w) + max(0, w - 3), S from frozen acceptance-v5; rows =
     the 7 compose families at production shares (no G1, v5), N_FIT per family, calibration views.
  4. The lowest objective wins; ties within TIE go to the smallest shift from the current range.
  5. Confirmation = the merge check (wp1.p2_gcompose_merge): N_CONFIRM per family through all three calibration
     datasets with the winner, against the pinned look-4 run; no core position may worsen by more than 0.1 S.

    python -m wp1.p2_background_refit [--jobs 20]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import yaml

from wp1 import p2_gcompose_merge as M
from wp1.ongoing_sims import COMPOSE_FAMILIES, calibrated_background, run

CODE_ROOT = Path(__file__).resolve().parents[1]
OUT = CODE_ROOT / 'reports' / 'wp1' / 'p2_background_refit.json'
FIT_DATASETS = ('gigadb', 'lemon')
CURRENT = [0.3, 1.6]
CANDIDATES = ([0.3, 1.6], [0.4, 1.7], [0.5, 1.8], [0.6, 1.9], [0.7, 2.0], [0.4, 1.9])
N_FIT = 150
N_CONFIRM = 1000
TIE = 0.02
WIDTH_LOW, WIDTH_HIGH = 0.75, 3.0


def objective(run_name, real, S, shares, core):
    total, detail = 0.0, {}
    for d in FIT_DATASETS:
        X, w, names, _, _, _ = M.sim_rows(run_name, d, shares)
        res = {}
        for st in core:
            v = X[:, names.index(st)]
            q = {p: M.wq(v, w, p) for p in (.25, .5, .75)}
            pos = abs(q[.5] - float(np.median(real[d][st]))) / S[st]
            ratio = (q[.75] - q[.25]) / S[st]
            pen = max(0.0, WIDTH_LOW - ratio) + max(0.0, ratio - WIDTH_HIGH)
            res[st] = dict(sim_median=q[.5], real_median=float(np.median(real[d][st])), position=pos, width_ratio=ratio,
                           score=pos + pen)
            total += pos + pen
        detail[d] = res
    return total, detail


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=20)
    a = ap.parse_args(argv)
    from wp0.version_manifest import gcompose_provenance
    prov = gcompose_provenance()
    if prov['p1_pinned']:
        raise SystemExit('compose.default.yaml is still pinned; apply the merge candidate first')
    v5 = json.loads((CODE_ROOT / 'acceptance-v5.json').read_text(encoding='utf-8'))
    core = v5['core']['statistics']
    S = {k: v5['pooled_scale'][k]['S'] for k in core}
    shares = yaml.safe_load((CODE_ROOT / 'Simulation_Compose' / 'compose.default.yaml').read_text(encoding='utf-8'))['families']
    real = {d: M.calibration_real(d, core) for d in M.DATASETS}
    doc = dict(declared_rules=__doc__, declared_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
               g_compose=prov, candidates=CANDIDATES, current=CURRENT, n_fit=N_FIT, n_confirm=N_CONFIRM,
               fit_datasets=FIT_DATASETS, results=[])
    OUT.write_text(json.dumps(doc, indent=1, default=float), encoding='utf-8')
    base = calibrated_background()
    for k, t in enumerate(CANDIDATES):
        tag = f'p2_refit/c{k}'
        r = run(N_FIT, list(COMPOSE_FAMILIES), a.jobs, tag, datasets=FIT_DATASETS, background=dict(base, temporal_alpha=t),
                quiet=True)
        score, detail = objective(tag, real, S, shares, core)
        doc['results'].append(dict(tag=tag, temporal_alpha=t, score=score, detail=detail,
                                   errors=sum('error' in s for s in r['samples'])))
        OUT.write_text(json.dumps(doc, indent=1, default=float), encoding='utf-8')
        print(f"{t}: score {score:.3f} errors {doc['results'][-1]['errors']} " + ' '.join(
            f"{d[:4]}:{st[:6]}={v['sim_median']:.3f}/{v['real_median']:.3f}" for d, x in detail.items()
            for st, v in x.items() if st == 'aperiodic_exponent'), flush=True)
    best = min(r['score'] for r in doc['results'])
    shift = lambda r: abs(r['temporal_alpha'][0] - CURRENT[0]) + abs(r['temporal_alpha'][1] - CURRENT[1])
    winner = min((r for r in doc['results'] if r['score'] <= best + TIE), key=shift)
    doc['winner'] = dict(temporal_alpha=winner['temporal_alpha'], score=winner['score'], tag=winner['tag'])
    OUT.write_text(json.dumps(doc, indent=1, default=float), encoding='utf-8')
    print('winner', winner['temporal_alpha'], round(winner['score'], 3), flush=True)
    name = 'p2_gcompose_merge_candidate_refit'
    r = run(N_CONFIRM, list(COMPOSE_FAMILIES), a.jobs, name, background=dict(base, temporal_alpha=winner['temporal_alpha']),
            quiet=True)
    doc['confirmation_run'] = dict(name=name, errors=sum('error' in s for s in r['samples']))
    OUT.write_text(json.dumps(doc, indent=1, default=float), encoding='utf-8')
    M.OUT = CODE_ROOT / 'reports' / 'wp1' / 'p2_gcompose_merge_refit.json'
    M.main(['--candidate', name])
    print('done', flush=True)


if __name__ == '__main__':
    main()
