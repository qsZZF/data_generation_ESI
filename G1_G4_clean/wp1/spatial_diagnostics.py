"""Per-dataset spatial diagnostics for every P2 calibration step (acceptance-v5 gates.progress.calibration_diagnostics;
owner 2026-11-30). REPORT-ONLY, CALIBRATION ONLY.

The C2ST (wp1.c2st_features) showed that simulation differs in the SHAPE of the spatial covariance, with level errors
of opposite sign between datasets (too smooth for GigaDB/EEGMMIDB, not smooth enough for LEMON), which a pooled
statistic averages away. So each calibration step reports, per dataset (gigadb, lemon, eegmmidb):
  * the correlation-by-distance profile: corr_0_40mm, corr_40_80mm, corr_80_120mm, corr_120_1000mm;
  * the eigenvalue levels λ1–λ10 (shares of the trace);
each as real median (calibration windows, subject-weighted), simulated median, and d = (sim - real) / IQR_real.
With a reference run it also reports, per statistic, the change |d_new| - |d_ref| in every dataset, and flags
`opposing` when one dataset moves toward real (by > 0.1) while another moves away (by > 0.1). Nothing gates on it.

Simulated rows: an ongoing run in the stats cache (wp1.ongoing_sims output, calibration views), G1 rows excluded by
default (v5: G1 is event-only).

    python -m wp1.spatial_diagnostics --run <run> [--reference <run>] [--with-g1]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from divergence import metrics as D

CODE_ROOT = Path(__file__).resolve().parents[1]
CACHE = CODE_ROOT.parents[1] / 'Dataset' / 'RealEEG' / 'stats_cache'
OUT_DIR = CODE_ROOT / 'reports' / 'wp1' / 'spatial_diagnostics'
DATASETS = ('gigadb', 'lemon', 'eegmmidb')
STATS = ('corr_0_40mm', 'corr_40_80mm', 'corr_80_120mm', 'corr_120_1000mm') + tuple(f'eig_{k}' for k in range(1, 11))
MOVE = 0.1


def real_reference(dataset):
    subjects = json.loads((CACHE / f'{dataset}_subjects.json').read_text())
    cal = sorted(s for s, v in subjects.items() if v.get('split') == 'calibration' and 'error' not in v)
    with np.load(CACHE / f'{dataset}_windows.npz') as z:
        m = np.isin(z['subject'], cal)
        W, names, owner = z['stats'][m], [str(s) for s in z['stat_names']], z['subject'][m]
    out = {}
    for n in STATS:
        x, g = W[:, names.index(n)], owner
        ok = np.isfinite(x)
        w = D.subject_weights(g[ok])
        q25, q50, q75 = (float(D.weighted_quantile(x[ok], w, q)) for q in (.25, .5, .75))
        out[n] = dict(median=q50, iqr=max(q75 - q25, 1e-12))
    return out, len(cal)


def profile(run, with_g1=False):
    doc = json.loads((CACHE / run / 'samples.json').read_text())
    names = doc['stat_names']
    res = dict(run=run, with_g1=with_g1, g_compose=doc.get('g_compose'), datasets={})
    for d in DATASETS:
        real, n_cal = real_reference(d)
        rows = np.array([s['rows'][d]['stats'] for s in doc['samples']
                         if 'error' not in s and (with_g1 or s['family'] != 'G1')], float)
        per = {}
        for n in STATS:
            v = rows[:, names.index(n)]
            sim = float(np.nanmedian(v))
            per[n] = dict(real=real[n]['median'], sim=sim, d=(sim - real[n]['median']) / real[n]['iqr'])
        res['datasets'][d] = dict(n_calibration_subjects=n_cal, n_sim=len(rows), stats=per)
    return res


def compare(new, ref):
    out, opposing = {}, []
    for n in STATS:
        ch = {d: abs(new['datasets'][d]['stats'][n]['d']) - abs(ref['datasets'][d]['stats'][n]['d']) for d in DATASETS}
        better = [d for d, c in ch.items() if c < -MOVE]
        worse = [d for d, c in ch.items() if c > MOVE]
        out[n] = dict(change_abs_d=ch, better=better, worse=worse, opposing=bool(better and worse))
        if better and worse:
            opposing.append(n)
    return dict(per_statistic=out, opposing=opposing)


def table(res):
    lines = []
    for d, r in res['datasets'].items():
        lines.append(f"{d} (n_cal {r['n_calibration_subjects']}, n_sim {r['n_sim']}): "
                     + ' '.join(f"{n.replace('corr_', 'c').replace('mm', '')}={v['d']:+.2f}" for n, v in r['stats'].items()))
    return '\n'.join(lines)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--reference')
    p.add_argument('--with-g1', action='store_true')
    a = p.parse_args(argv)
    res = profile(a.run, a.with_g1)
    if a.reference:
        res['reference'] = a.reference
        res['comparison'] = compare(res, profile(a.reference, a.with_g1))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = a.run + (f'_vs_{a.reference}' if a.reference else '') + ('_g1' if a.with_g1 else '')
    (OUT_DIR / f'{tag}.json').write_text(json.dumps(res, indent=1, default=float), encoding='utf-8')
    print(table(res))
    if a.reference:
        print('opposing moves:', res['comparison']['opposing'] or 'none')


if __name__ == '__main__':
    main()
