"""P2 next-step 11: calibration check of the G-Compose multiscale merge (acceptance-v5 gates.progress.gcompose_merge).

CALIBRATION ONLY; not a look. The four ongoing core statistics are scored on the calibration subjects of gigadb,
lemon and eegmmidb for two runs with the same seed, parents and views (wp1.ongoing_sims, calibration views):
  pinned     p1_ongoing_gate_r4 (look-3 libraries, balancing off; the P1 look-4 run)
  candidate  the merged version (compose_cache/timecourses, library frequency balancing on)
G1 rows are excluded from both (v5: G1 is event-only; G1 does not use the slot libraries). Rows are weighted by the
production family shares. S is the frozen v5 pooled scale. Position = |median_sim - median of calibration subject
medians| / S per dataset; for the heterogeneous corr_0_40mm the rule uses the pooled position with equal dataset
weights (as v4/v5), per-dataset positions reported. Rule: no position worsens by more than 0.1 S against the
REFERENCE run. Owner decision 2026-12-02 (#15): the reference is the #13 merged run p2_t213_candidate (up to #13
it was the pinned look-4 run p1_ongoing_gate_r4, whose margin #13 had used up); the change against look 4 is
still reported (report-only). Also reported:
width ratio and coverage per dataset, and the per-dataset spatial diagnostics (wp1.spatial_diagnostics).

    python -m wp1.p2_gcompose_merge [--candidate p2_gcompose_merge_candidate]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom

from divergence import metrics as D
from wp1 import spatial_diagnostics as SD

CODE_ROOT = Path(__file__).resolve().parents[1]
CACHE = CODE_ROOT.parents[1] / 'Dataset' / 'RealEEG' / 'stats_cache'
OUT = CODE_ROOT / 'reports' / 'wp1' / 'p2_gcompose_merge.json'
DATASETS = ('gigadb', 'lemon', 'eegmmidb')
PINNED = 'p1_ongoing_gate_r4'
REFERENCE = 'p2_t213_candidate'          # owner 2026-12-02: gate reference for P2 changes after #13
TOL = 0.1


def calibration_real(dataset, stats):
    subjects = json.loads((CACHE / f'{dataset}_subjects.json').read_text())
    cal = sorted(s for s, v in subjects.items() if v.get('split') == 'calibration' and 'error' not in v)
    with np.load(CACHE / f'{dataset}_windows.npz') as z:
        m = np.isin(z['subject'], cal)
        W, names, owner = z['stats'][m], [str(s) for s in z['stat_names']], z['subject'][m]
    return {n: np.array([np.nanmedian(W[owner == s, names.index(n)]) for s in cal]) for n in stats}


def sim_rows(run, dataset, shares):
    doc = json.loads((CACHE / run / 'samples.json').read_text())
    keep = [s for s in doc['samples'] if 'error' not in s and s['family'] != 'G1']
    fam = np.array([s['family'] for s in keep])
    X = np.array([s['rows'][dataset]['stats'] for s in keep], float)
    tot = sum(shares[f] for f in set(fam))
    w = np.array([shares[f] / tot / np.sum(fam == f) for f in fam])
    return X, w, doc['stat_names'], doc.get('g_compose'), sorted(set(fam)), len(keep)


def wq(v, w, q):
    ok = np.isfinite(v)
    return float(D.weighted_quantile(v[ok], w[ok] / w[ok].sum(), q))


def score_run(run, real, S, shares, core, het):
    out = dict(datasets={}, pooled={})
    rows = {}
    for d in DATASETS:
        X, w, names, prov, fams, n = sim_rows(run, d, shares)
        rows[d] = (X, w, names)
        per = {}
        for st in core:
            v = X[:, names.index(st)]
            q = {p: wq(v, w, p) for p in (.025, .25, .5, .75, .975)}
            meds = real[d][st]
            per[st] = dict(sim_median=q[.5], real_median=float(np.median(meds)),
                           position=abs(q[.5] - float(np.median(meds))) / S[st], width_ratio=(q[.75] - q[.25]) / S[st],
                           covered=int(np.sum((meds >= q[.025]) & (meds <= q[.975]))), n=len(meds),
                           need=int(binom.ppf(0.05, len(meds), 0.95)))
        out['datasets'][d] = per
        out.update(g_compose=prov, families=fams, n_rows=n)
    for st in het:                                     # equal dataset weights, as v4/v5 rules.heterogeneous
        vals, wts, sv, sw = [], [], [], []
        for d in DATASETS:
            meds = real[d][st]
            vals += list(meds)
            wts += [1 / (3 * len(meds))] * len(meds)
            X, w, names = rows[d]
            sv += list(X[:, names.index(st)])
            sw += list(w / w.sum() / 3)
        rm = wq(np.array(vals), np.array(wts), .5)
        sm = wq(np.array(sv), np.array(sw), .5)
        out['pooled'][st] = dict(sim_median=sm, real_median=rm, position=abs(sm - rm) / S[st])
    return out


def main(argv=None):
    import yaml
    ap = argparse.ArgumentParser()
    ap.add_argument('--candidate', default='p2_gcompose_merge_candidate')
    ap.add_argument('--reference', default=REFERENCE)
    a = ap.parse_args(argv)
    v5 = json.loads((CODE_ROOT / 'acceptance-v5.json').read_text(encoding='utf-8'))
    if not v5.get('frozen'):
        raise SystemExit('acceptance-v5 must be frozen before any P2 evaluation')
    core = v5['core']['statistics']
    S = {k: v5['pooled_scale'][k]['S'] for k in core}
    het = [k for k, v in v5['heterogeneity'].items() if v['heterogeneous']]
    shares = yaml.safe_load((CODE_ROOT / 'Simulation_Compose' / 'compose.default.yaml').read_text(encoding='utf-8'))['families']
    real = {d: calibration_real(d, core) for d in DATASETS}
    res = dict(scope='calibration subjects only; not a validation look', acceptance=dict(schema=v5['schema'],
               rules_sha256=v5['rules_sha256']), tolerance_S=TOL, pinned=PINNED, reference=a.reference,
               candidate=a.candidate)
    res['pinned_scores'] = p0 = score_run(PINNED, real, S, shares, core, het)
    res['reference_scores'] = p = p0 if a.reference == PINNED else score_run(a.reference, real, S, shares, core, het)
    res['candidate_scores'] = c = score_run(a.candidate, real, S, shares, core, het)
    if p['families'] != c['families']:
        raise SystemExit(f"family sets differ: {p['families']} vs {c['families']}")
    if p['g_compose'] == c['g_compose']:
        raise SystemExit('the two runs have the same G-Compose version')
    checks, fails = {}, []
    for d in DATASETS:
        for st in core:
            if st in het:
                continue
            ch = c['datasets'][d][st]['position'] - p['datasets'][d][st]['position']
            checks[f'{d}/{st}'] = dict(reference=p['datasets'][d][st]['position'],
                                       candidate=c['datasets'][d][st]['position'], change=ch, ok=ch <= TOL,
                                       pinned_look4=p0['datasets'][d][st]['position'],
                                       change_vs_look4=c['datasets'][d][st]['position'] - p0['datasets'][d][st]['position'])
    for st in het:
        ch = c['pooled'][st]['position'] - p['pooled'][st]['position']
        checks[f'pooled/{st}'] = dict(reference=p['pooled'][st]['position'], candidate=c['pooled'][st]['position'],
                                      change=ch, ok=ch <= TOL, pinned_look4=p0['pooled'][st]['position'],
                                      change_vs_look4=c['pooled'][st]['position'] - p0['pooled'][st]['position'])
    fails = [k for k, v in checks.items() if not v['ok']]
    res.update(checks=checks, failures=fails, passed=not fails)
    res['spatial_diagnostics'] = dict(candidate=SD.profile(a.candidate), comparison=SD.compare(SD.profile(a.candidate),
                                                                                                 SD.profile(a.reference)))
    OUT.write_text(json.dumps(res, indent=1, default=float), encoding='utf-8')
    for k, v in checks.items():
        print(f"{k:32s} reference {v['reference']:.2f} -> candidate {v['candidate']:.2f} ({v['change']:+.2f}) "
              f"{'ok' if v['ok'] else 'WORSE > 0.1'}   [vs look 4 {v['change_vs_look4']:+.2f}, report-only]")
    for d in DATASETS:
        print(d, {st: (round(c['datasets'][d][st]['position'], 2), round(c['datasets'][d][st]['width_ratio'], 2),
                       f"{c['datasets'][d][st]['covered']}/{c['datasets'][d][st]['n']}") for st in core})
    print('opposing spatial moves:', res['spatial_diagnostics']['comparison']['opposing'] or 'none')
    print('PASSED' if res['passed'] else f'FAILED: {fails}')


if __name__ == '__main__':
    main()
