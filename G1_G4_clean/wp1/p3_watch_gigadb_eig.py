"""P3 watch item (owner, 2026-11-30): diagnose GigaDB λ2–5 share, bridged-channel averaging first. CALIBRATION ONLY.

GigaDB λ2–5 passes on the calibration subjects (T1.08 confirmation: position 0.10) and fails on validation (looks 3
and 4: 0.68, 0.72). This script reads only calibration subjects: their cached window statistics, their qc.json
(bad channels, bridged groups) and simulated rows whose projection view is a calibration subject. Validation
statistics and validation qc records are never opened (the subject list is filtered before any file is read).

Questions:
  1. Does a subject's real λ2–5 depend on its channel set (channels kept, bridged groups merged)?
  2. Does the simulation, projected through that subject's own view, follow the same dependence (per-view medians
     of the existing calibration-view run p1_ongoing_gate_r4: no new simulation, no new look)?
  3. Does the per-subject gap (sim through own view − real) depend on bridging? A bridged group is one channel in
     the data and the mean of the group's leadfield rows in the simulation (RealEEG.leadfield.subject_leadfield).
  4. Bridged-row choice: the same sources projected through each bridged calibration view with the group-mean row
     (production) and with the kept channel's own row; the λ2–5 change bounds what the averaging can explain.

    python -m wp1.p3_watch_gigadb_eig [--n 120]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
ESI_ROOT = CODE_ROOT.parents[1]
CACHE = ESI_ROOT / 'Dataset' / 'RealEEG' / 'stats_cache'
RUN = 'p1_ongoing_gate_r4'
OUT = CODE_ROOT / 'reports' / 'wp1' / 'p3_watch_gigadb_eig.json'
STAT = 'eig_2to5_share'
DATASET = 'gigadb'


def calibration_subjects():
    subjects = json.loads((CACHE / f'{DATASET}_subjects.json').read_text())
    return sorted(s for s, v in subjects.items() if v.get('split') == 'calibration' and 'error' not in v)


def real_rows(cal):
    with np.load(CACHE / f'{DATASET}_windows.npz') as z:
        names = [str(s) for s in z['stat_names']]
        owner = z['subject']
        keep = np.isin(owner, cal)                          # calibration windows only
        W, owner = z['stats'][keep], owner[keep]
    j = names.index(STAT)
    return {s: W[owner == s, j] for s in cal}, {s: W[owner == s, names.index('eig_1')] for s in cal}


def qc_rows(cal):
    from RealEEG import leadfield as lf
    out = {}
    for s in cal:
        qc = json.loads((lf._dataset_root(DATASET) / s / 'qc.json').read_text())
        br = qc.get('bridged') or {}
        out[s] = dict(n_kept=int(qc['n_channels_kept']), n_bad=int(qc['n_bad']), n_groups=len(br.get('groups', [])),
                      n_bridge_dropped=int(br.get('n_dropped', 0)), groups=br.get('groups', []),
                      min_pair_ratio=min([p[2] for p in br.get('pairs', [])], default=None))
    return out


def sim_rows(cal):
    doc = json.loads((CACHE / RUN / 'samples.json').read_text())
    j = doc['stat_names'].index(STAT)
    per = {}
    for r in doc['samples']:
        row = (r.get('rows') or {}).get(DATASET)
        if row and row['subject_view'] in cal:
            per.setdefault(row['subject_view'], []).append(row['stats'][j])
    return per, dict(version=doc['version'], g_compose_pinned=doc['g_compose'].get('p1_pinned'))


def spearman(a, b):
    from scipy.stats import spearmanr
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    r = spearmanr(a[ok], b[ok])
    return dict(rho=float(r.statistic), p=float(r.pvalue), n=int(ok.sum()))


def bridged_row_check(cal, qc, n):
    """Same G-Compose ongoing sources through each bridged calibration view: group-mean rows vs own rows."""
    from Simulation_Compose.compose import Composer
    from Simulation_Compose.config import load_config
    from RealEEG import leadfield as lf
    from stats import ongoing
    from wp0.sim_preprocess import bandpass
    from wp1.ongoing_sims import calibrated_background, ongoing_overrides
    composer = Composer(load_config(overrides=ongoing_overrides(calibrated_background())))
    bridged = [s for s in cal if qc[s]['n_groups']]
    views = {}
    for s in bridged:
        with np.load(next((lf._dataset_root(DATASET) / s).glob('*.npz'))) as z:
            chans = [str(c) for c in z['ch_names']]
        with np.load(lf.LIBRARY / f'{DATASET}.npz') as z:
            pos = dict(zip([str(c) for c in z['ch_names']], z['ch_pos_head']))
        bins = ongoing.distance_bins(np.array([pos[c] for c in chans]))
        views[s] = dict(mean=lf.subject_leadfield(DATASET, chans, subject=s),
                        own=lf.subject_leadfield(DATASET, chans, bridged=[]), bins=bins)
    rng = np.random.default_rng(20261130)
    rows = {s: dict(mean=[], own=[]) for s in bridged}
    k = ongoing.STAT_NAMES.index(STAT)
    for i in range(n):
        fam = ('compose_full', 'background_only', 'local_only')[i % 3]
        src = composer.generate(20261130, i, family=fam, dense=True)['dense']['total']
        for s, v in views.items():
            noise = rng.standard_normal((v['mean'].shape[0], src.shape[1]))
            for key in ('mean', 'own'):
                x = v[key] @ src
                x = x + noise * (0.1 * np.std(x))             # small channel-independent floor, same draw for both
                x = x - x.mean(0, keepdims=True)
                m = ongoing.window_measures(bandpass(x, 'ongoing'), 128.0, v['bins'])
                rows[s][key].append(m[STAT])
    out = {}
    for s in bridged:
        a, b = np.array(rows[s]['mean']), np.array(rows[s]['own'])
        out[s] = dict(n_groups=qc[s]['n_groups'], median_mean_rows=float(np.median(a)), median_own_rows=float(np.median(b)),
                      median_paired_diff=float(np.median(a - b)))
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--n', type=int, default=120, help='sources for the bridged-row check')
    a = p.parse_args(argv)
    cal = calibration_subjects()
    real, eig1 = real_rows(cal)
    qc = qc_rows(cal)
    sim, run = sim_rows(cal)
    table = []
    for s in cal:
        table.append(dict(subject=s, real_median=float(np.median(real[s])), real_eig1=float(np.median(eig1[s])),
                          sim_median=float(np.median(sim[s])) if s in sim else None, n_sim=len(sim.get(s, [])),
                          **{k: v for k, v in qc[s].items() if k != 'groups'}))
    col = lambda k: [r[k] if r[k] is not None else np.nan for r in table]
    gap = np.array(col('sim_median')) - np.array(col('real_median'))
    S = json.loads((CODE_ROOT / 'acceptance-v4.json').read_text(encoding='utf-8'))
    res = dict(
        scope='GigaDB calibration subjects only; no validation file opened',
        run=RUN, run_meta=run, n_subjects=len(cal),
        real_vs_n_kept=spearman(col('real_median'), col('n_kept')),
        real_vs_n_groups=spearman(col('real_median'), col('n_groups')),
        sim_vs_n_kept=spearman(col('sim_median'), col('n_kept')),
        sim_vs_real_per_subject=spearman(col('sim_median'), col('real_median')),
        gap_vs_n_groups=spearman(gap, col('n_groups')),
        gap_vs_n_kept=spearman(gap, col('n_kept')),
        gap_median=float(np.nanmedian(gap)),
        bridged_vs_not=dict(
            gap_bridged=float(np.nanmedian(gap[np.array(col('n_groups')) > 0])) if any(np.array(col('n_groups')) > 0) else None,
            gap_unbridged=float(np.nanmedian(gap[np.array(col('n_groups')) == 0])) if any(np.array(col('n_groups')) == 0) else None,
            n_bridged=int(np.sum(np.array(col('n_groups')) > 0))),
        table=table)
    res['bridged_row_check'] = bridged_row_check(cal, qc, a.n) if a.n else None
    OUT.write_text(json.dumps(res, indent=1, default=float), encoding='utf-8')
    print(json.dumps({k: v for k, v in res.items() if k not in ('table', 'bridged_row_check')}, indent=1, default=float))
    if res['bridged_row_check']:
        d = [v['median_paired_diff'] for v in res['bridged_row_check'].values()]
        print('bridged-row paired diff (mean rows - own rows): median', float(np.median(d)), 'range', min(d), max(d))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
