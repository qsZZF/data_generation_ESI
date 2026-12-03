"""#13 calibration check: T2.08 heat-method footprints + T2.09 stratified slots (wp1.ongoing_sims plans per block).

Same rule as every P2 G-Compose change (acceptance-v5 gates.progress.gcompose_merge): calibration subjects only,
7 compose families x 1,000, gate against the pinned look-4 run (no core statistic worsens by more than 0.1 S),
per-dataset spatial diagnostics report-only; also reported against the current version (the T2.06 run).

    python -m wp2.t213_merge --jobs 20
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = CODE_ROOT / 'reports' / 'wp2'
N_MERGE = 1000
MERGED = 'p2_t206_candidate'                 # current version (T2.06)
CANDIDATE = 'p2_t213_candidate'


def merge(jobs):
    from wp1 import p2_gcompose_merge as M
    from wp1 import spatial_diagnostics as SD
    from wp1.ongoing_sims import COMPOSE_FAMILIES, run
    t0 = time.time()
    r = run(N_MERGE, list(COMPOSE_FAMILIES), jobs, CANDIDATE, quiet=True)
    errors = sum('error' in s for s in r['samples'])
    M.OUT = OUT_DIR / 't213_merge_check.json'
    M.main(['--candidate', CANDIDATE])
    doc = json.loads(M.OUT.read_text(encoding='utf-8'))
    import yaml
    v5 = json.loads((CODE_ROOT / 'acceptance-v5.json').read_text(encoding='utf-8'))
    core = v5['core']['statistics']
    S = {k: v5['pooled_scale'][k]['S'] for k in core}
    het = [k for k, v in v5['heterogeneity'].items() if v['heterogeneous']]
    shares = yaml.safe_load((CODE_ROOT / 'Simulation_Compose' / 'compose.default.yaml').read_text(encoding='utf-8'))['families']
    real = {d: M.calibration_real(d, core) for d in M.DATASETS}
    merged = M.score_run(MERGED, real, S, shares, core, het)
    cand = doc['candidate_scores']
    vs = {}
    for d in M.DATASETS:
        for st in core:
            if st not in het:
                vs[f'{d}/{st}'] = cand['datasets'][d][st]['position'] - merged['datasets'][d][st]['position']
    for st in het:
        vs[f'pooled/{st}'] = cand['pooled'][st]['position'] - merged['pooled'][st]['position']
    doc['vs_current_merged'] = dict(run=MERGED, changes=vs)
    doc['spatial_diagnostics']['vs_current_merged'] = SD.compare(SD.profile(CANDIDATE), SD.profile(MERGED))
    doc['run'] = dict(name=CANDIDATE, errors=errors, seconds=time.time() - t0)
    M.OUT.write_text(json.dumps(doc, indent=1, default=float), encoding='utf-8')
    print('vs merged:', {k: round(v, 3) for k, v in vs.items()}, 'errors', errors, flush=True)
    print('opposing vs merged:', doc['spatial_diagnostics']['vs_current_merged']['opposing'] or 'none', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=20)
    merge(ap.parse_args().jobs)
