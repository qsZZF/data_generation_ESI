"""P2 next-step 11, option 1, round 2 (owner 2026-11-30: "try again"). CALIBRATION ONLY; not a look.

Round 1 (wp1.p2_background_refit, p2_background_refit.json) fitted temporal_alpha by the T1.08 objective on GigaDB +
LEMON and chose [0.6, 1.9]; the merge check then failed on GigaDB (aperiodic exponent position 0.13 -> 0.53): a
uniform exponent shift cannot serve GigaDB (real 1.11) and LEMON (real 1.35) at once, and the objective was free to
favour LEMON. Round 2 builds the merge rule into the selection.

Rules, declared before any round-2 run (written to the output first):
  1. G-Compose config: the merge candidate (retarget restored); everything else as round 1.
  2. Candidates: temporal_alpha in CANDIDATES, a finer grid around the shift that the merge rule allows (from the
     merged run's exponent 1.088, a uniform +0.03 to +0.11 keeps every dataset within 0.1 S of pinned).
  3. Screen: N_SCREEN per family through all three calibration datasets; feasible if every merge check (as
     wp1.p2_gcompose_merge: per dataset for the non-heterogeneous core statistics, pooled for corr_0_40mm) worsens
     by at most 0.1 - MARGIN S against the pinned look-4 positions at n = 1000 (MARGIN for sampling noise).
  4. Among feasible candidates the lowest T1.08 objective (GigaDB + LEMON, as round 1) wins; ties within TIE go to
     the smallest shift. If none is feasible, stop and report (no confirmation run).
  5. Confirmation = the merge check with N_CONFIRM per family; that alone decides the merge.

    python -m wp1.p2_background_refit2 [--jobs 20]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import yaml

from wp1 import p2_gcompose_merge as M
from wp1.ongoing_sims import COMPOSE_FAMILIES, calibrated_background, run
from wp1.p2_background_refit import CURRENT, objective

CODE_ROOT = Path(__file__).resolve().parents[1]
OUT = CODE_ROOT / 'reports' / 'wp1' / 'p2_background_refit2.json'
CANDIDATES = ([0.35, 1.65], [0.4, 1.7], [0.45, 1.75])
N_SCREEN = 300
N_CONFIRM = 1000
MARGIN = 0.03
TIE = 0.02


def checks(pinned, cand, core, het):
    out = {}
    for d in M.DATASETS:
        for st in core:
            if st not in het:
                out[f'{d}/{st}'] = cand['datasets'][d][st]['position'] - pinned['datasets'][d][st]['position']
    for st in het:
        out[f'pooled/{st}'] = cand['pooled'][st]['position'] - pinned['pooled'][st]['position']
    return out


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
    het = [k for k, v in v5['heterogeneity'].items() if v['heterogeneous']]
    shares = yaml.safe_load((CODE_ROOT / 'Simulation_Compose' / 'compose.default.yaml').read_text(encoding='utf-8'))['families']
    real = {d: M.calibration_real(d, core) for d in M.DATASETS}
    pinned = M.score_run(M.PINNED, real, S, shares, core, het)
    doc = dict(declared_rules=__doc__, declared_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
               g_compose=prov, candidates=CANDIDATES, n_screen=N_SCREEN, margin=MARGIN, results=[])
    OUT.write_text(json.dumps(doc, indent=1, default=float), encoding='utf-8')
    base = calibrated_background()
    for k, t in enumerate(CANDIDATES):
        tag = f'p2_refit2/c{k}'
        r = run(N_SCREEN, list(COMPOSE_FAMILIES), a.jobs, tag, background=dict(base, temporal_alpha=t), quiet=True)
        cand = M.score_run(tag, real, S, shares, core, het)
        ch = checks(pinned, cand, core, het)
        score, _ = objective(tag, real, S, shares, core)
        feasible = all(v <= 0.1 - MARGIN for v in ch.values())
        doc['results'].append(dict(tag=tag, temporal_alpha=t, objective=score, feasible=feasible, changes=ch,
                                   exponent={d: cand['datasets'][d]['aperiodic_exponent']['sim_median'] for d in M.DATASETS},
                                   errors=sum('error' in s for s in r['samples'])))
        OUT.write_text(json.dumps(doc, indent=1, default=float), encoding='utf-8')
        worst = max(ch, key=ch.get)
        print(f"{t}: objective {score:.3f} feasible {feasible} worst {worst} {ch[worst]:+.2f} exponent " +
              ' '.join(f"{d[:4]}={v:.3f}" for d, v in doc['results'][-1]['exponent'].items()), flush=True)
    ok = [r for r in doc['results'] if r['feasible']]
    if not ok:
        doc['winner'] = None
        OUT.write_text(json.dumps(doc, indent=1, default=float), encoding='utf-8')
        print('no feasible candidate; stopped', flush=True)
        return
    best = min(r['objective'] for r in ok)
    shift = lambda r: abs(r['temporal_alpha'][0] - CURRENT[0]) + abs(r['temporal_alpha'][1] - CURRENT[1])
    winner = min((r for r in ok if r['objective'] <= best + TIE), key=shift)
    doc['winner'] = dict(temporal_alpha=winner['temporal_alpha'], objective=winner['objective'], tag=winner['tag'])
    OUT.write_text(json.dumps(doc, indent=1, default=float), encoding='utf-8')
    print('winner', winner['temporal_alpha'], flush=True)
    name = 'p2_gcompose_merge_candidate_refit2'
    r = run(N_CONFIRM, list(COMPOSE_FAMILIES), a.jobs, name, background=dict(base, temporal_alpha=winner['temporal_alpha']),
            quiet=True)
    doc['confirmation_run'] = dict(name=name, errors=sum('error' in s for s in r['samples']))
    OUT.write_text(json.dumps(doc, indent=1, default=float), encoding='utf-8')
    M.OUT = CODE_ROOT / 'reports' / 'wp1' / 'p2_gcompose_merge_refit2.json'
    M.main(['--candidate', name])
    print('done', flush=True)


if __name__ == '__main__':
    main()
