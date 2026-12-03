"""T1.06 effect check on CALIBRATION subjects (no validation data read; not a validation look).

Two paired runs of the ongoing path on calibration views, artifact residual off and on (same parents, same noise;
the artifact has its own random stream). For each dataset and run, against the calibration subjects:
position |median_sim − median_cal| / S, width IQR_sim / S, coverage (calibration subjects' medians inside the
simulated 2.5–97.5 % range vs binom.ppf(0.05, n, 0.95)); for heterogeneous statistics (acceptance-v3) also the
pooled position with each dataset weighted 1/3. Plus the paired per-sample change (on − off) of every core statistic.

    python -m wp1.t106_effect [--n 150 --jobs 12]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from wp0 import realism_v2 as R
from wp1.calibrate_round2 import score
from wp1.ongoing_sims import COMPOSE_FAMILIES, run

CODE_ROOT = Path(__file__).resolve().parents[1]
OUT = CODE_ROOT / 'reports' / 'wp1' / 't106_effect.json'
DATASETS = ('gigadb', 'lemon', 'eegmmidb')


def rows(doc, d):
    names = doc['stat_names']
    keep = [s for s in doc['samples'] if 'error' not in s]
    return (np.array([s['family'] for s in keep]), np.array([s['rows'][d]['stats'] for s in keep], float), names,
            {(s['family'], s['index']): s['rows'][d] for s in keep})


def pooled_equal(docs_rows, n, shares, S):
    """v3 rule on calibration: pooled sim (each dataset 1/3) vs pooled calibration subjects (each dataset 1/3)."""
    vals, wts, meds, mw = [], [], [], []
    for d, (fam, X, names, _) in docs_rows.items():
        fams = [f for f in np.unique(fam) if shares.get(f, 0) > 0]
        tot = sum(shares[f] for f in fams)
        for f in fams:
            m = fam == f
            vals.append(X[m, names.index(n)])
            wts.append(np.full(m.sum(), shares[f] / tot / m.sum() / len(docs_rows)))
        cal = np.asarray(R.real_summary(d, [n])['calibration']['stats'][n]['subject_medians'], float)
        meds.append(cal)
        mw.append(np.full(len(cal), 1 / (len(docs_rows) * len(cal))))
    v, w = np.concatenate(vals), np.concatenate(wts)
    ok = np.isfinite(v)
    sim = float(R.D.weighted_quantile(v[ok], w[ok] / w[ok].sum(), .5))
    real = float(R.D.weighted_quantile(np.concatenate(meds), np.concatenate(mw), .5))
    return dict(sim_median=sim, cal_median=real, position=abs(sim - real) / S)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--n', type=int, default=150)
    p.add_argument('--jobs', type=int, default=12)
    args = p.parse_args(argv)
    shares = yaml.safe_load((CODE_ROOT / 'Simulation_Compose' / 'compose.default.yaml').read_text(encoding='utf-8'))['families']
    scale = R.pooled_scale(R.CORE)
    het = R.heterogeneity(R.CORE)
    docs = {}
    for label, art in (('off', False), ('on', True)):
        docs[label] = run(args.n, ['G1', *COMPOSE_FAMILIES], args.jobs, f't106/{label}', datasets=DATASETS,
                          view_split='calibration', quiet=True, artifact=art)
    report = dict(n_per_family=args.n, split='calibration', errors={k: sum('error' in s for s in d['samples'])
                                                                     for k, d in docs.items()}, datasets={}, pooled={})
    for d in DATASETS:
        real = R.real_summary(d, R.CORE)['calibration']['stats']
        entry = {}
        for label, doc in docs.items():
            fam, X, names, _ = rows(doc, d)
            total, det = score(fam, X, names, d, shares, scale, real)
            entry[label] = dict(score=total, stats=det)
        _, _, names, on = rows(docs['on'], d)
        _, _, _, off = rows(docs['off'], d)
        common = sorted(set(on) & set(off))
        applied = [on[k]['artifact'] == 'applied' for k in common]
        diff = {}
        for n in R.CORE:
            j = names.index(n)
            a = np.array([on[k]['stats'][j] - off[k]['stats'][j] for k, ap in zip(common, applied) if ap], float)
            diff[n] = dict(median_change_when_applied=float(np.nanmedian(a)) if len(a) else None,
                           p10_p90=np.nanpercentile(a, [10, 90]).tolist() if len(a) else None)
        reasons = {}
        for k in common:
            reasons[on[k]['artifact']] = reasons.get(on[k]['artifact'], 0) + 1
        entry.update(paired=len(common), artifact_outcomes=reasons, paired_change=diff)
        report['datasets'][d] = entry
    for label in docs:
        report['pooled'][label] = {n: pooled_equal({d: rows(docs[label], d) for d in DATASETS}, n, shares,
                                                    scale[n]['S']) for n in R.CORE if het[n]['heterogeneous']}
    OUT.write_text(json.dumps(report, indent=1, default=float), encoding='utf-8')
    for d, e in report['datasets'].items():
        print(d, 'outcomes', e['artifact_outcomes'])
        for label in ('off', 'on'):
            print('  ', label, round(e[label]['score'], 3), {n: (round(v['position'], 2), round(v['width_ratio'], 2),
                                                                 f"{v['covered']}/{v['n_cal']}")
                                                             for n, v in e[label]['stats'].items()})
        print('   change', {n: v['median_change_when_applied'] for n, v in e['paired_change'].items()})
    print('pooled corr (equal weights, calibration):', json.dumps(report['pooled'], default=float))


if __name__ == '__main__':
    main()
