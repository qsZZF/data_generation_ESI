"""T0.12 summary: per noise condition × dataset, simulated vs real (validation) on the diagnosis statistics.

Real side: selected validation subjects; the real median is the median of subject medians, the real IQR is
the subject-weighted window-level IQR (as in `divergence.metrics.w1_scaled`). Simulated side: one window per
sample (distinct parent). "Closes" is descriptive: |median_sim − median_real| ≤ 0.5 × real IQR.
Production mix uses the G-Compose `families` shares; per-family results are in the JSON.

    python -m wp0.t012_report
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from divergence import metrics as D
from stats.real import CACHE
from wp0.baseline_report import mixtures, real_data
from wp0.baseline_sims import DATASETS
from wp0.t012_noise import CONDITIONS, OUT as SIM_DIR

CODE_ROOT = Path(__file__).resolve().parents[1]
OUT = CODE_ROOT / 'reports' / 'wp0' / 't012_noise.json'
SEED = 20261125
REPORT_STATS = (['aperiodic_exponent', 'alpha_peak_db', 'eig_2to5_share', 'corr_0_40mm', 'band_gamma_low', 'band_delta']
                + [f'eig_{k}' for k in range(1, 11)] + ['corr_40_80mm', 'corr_80_120mm', 'corr_120_1000mm'])


def real_reference(dataset, split='validation'):
    subjects, W, names, owner = real_data(dataset)
    keep = sorted(s for s, v in subjects.items() if v.get('split') == split and 'error' not in v)
    m = np.isin(owner, keep)
    out = {}
    for n in REPORT_STATS:
        j = names.index(n)
        x, g = W[m, j], owner[m]
        ok = np.isfinite(x)
        w = D.subject_weights(g[ok])
        med = float(np.median([np.nanmedian(x[g == s]) for s in keep]))
        iqr = float(D.weighted_quantile(x[ok], w, .75) - D.weighted_quantile(x[ok], w, .25))
        out[n] = dict(median=med, iqr=iqr)
    return out, keep, (W, names, owner, subjects)


def condition_table(samples, names, dataset, condition):
    per = {}
    for s in samples:
        if 'error' in s:
            continue
        per.setdefault(s['family'], []).append(s['rows'][dataset]['stats'][condition])
    return {f: np.array(v, float) for f, v in per.items()}


def c2st(X, real, names, rng):
    W, rnames, owner, subjects = real
    val = sorted(s for s, v in subjects.items() if v.get('split') == 'validation' and 'error' not in v)
    cal = sorted(s for s, v in subjects.items() if v.get('split') == 'calibration' and 'error' not in v)
    keep = [i for i, n in enumerate(rnames) if n != 'rms_uv']
    sim_keep = [names.index(rnames[i]) for i in keep]
    z = D.standardizer(W[np.isin(owner, cal)][:, keep])
    idx = []
    for s in val:
        k = np.nonzero(owner == s)[0]
        idx += list(rng.choice(k, min(30, len(k)), replace=False))
    xr, gr = z(W[idx][:, keep]), owner[idx]
    xs = z(X[:, sim_keep])
    ok_r, ok_s = np.isfinite(xr).all(1), np.isfinite(xs).all(1)
    res = D.c2st_grouped(xr[ok_r], gr[ok_r], xs[ok_s], np.arange(ok_s.sum()), n_boot=100,
                         feature_names=[rnames[i] for i in keep])
    return dict(auc=res['auc'], auc_ci95=res['auc_ci95'], top_features=res['top_features'][:3])


def main():
    rng = np.random.default_rng(SEED)
    data = json.loads((SIM_DIR / 'samples.json').read_text())
    names = data['stat_names']
    shares = yaml.safe_load((CODE_ROOT / 'Simulation_Compose' / 'compose.default.yaml').read_text(encoding='utf-8'))['families']
    report = dict(conditions=dict(
        A1='production: iid white at requested SNR', A2='clean (no nuisance)',
        A3='simulated brain background through the leadfield at requested SNR + instrument white −20 dB',
        A4='measured calibration donor (same view subject) at requested SNR',
        A5='A3 with background aperiodic exponent +0.4', A6='A3 with alpha 5-15 dB, probability 0.9'),
        n_errors=sum('error' in s for s in data['samples']), datasets={})
    for d in DATASETS:
        ref, val, real = real_reference(d)
        cal_ref, _, _ = real_reference(d, 'calibration')
        dres = dict(n_validation=len(val), real=ref, real_calibration=cal_ref, conditions={})
        for c in CONDITIONS:
            per = condition_table(data['samples'], names, d, c)
            mix = mixtures(per, shares, rng)
            cres = {}
            for label, X in [('production_mix', mix['production_mix'])] + sorted(per.items()):
                st = {}
                for n in REPORT_STATS:
                    v = X[:, names.index(n)]
                    v = v[np.isfinite(v)]
                    med = float(np.median(v))
                    shift = abs(med - ref[n]['median']) / max(ref[n]['iqr'], 1e-12)
                    st[n] = dict(sim_median=med, sim_iqr=float(np.subtract(*np.percentile(v, [75, 25]))),
                                 shift_in_real_iqr=float(shift), closes=bool(shift <= 0.5))
                cres[label] = dict(n=len(X), stats=st, c2st=c2st(X, real, names, rng))
            dres['conditions'][c] = cres
            print(d, c, 'mix', {n: round(cres['production_mix']['stats'][n]['sim_median'], 3) for n in REPORT_STATS[:5]},
                  'AUC', round(cres['production_mix']['c2st']['auc'], 3), flush=True)
        report['datasets'][d] = dres
    fc = SIM_DIR / 'filter_check.json'
    if fc.exists():
        report['filter_check'] = filter_check(json.loads(fc.read_text()))
    OUT.write_text(json.dumps(report, indent=1, default=float), encoding='utf-8')


def filter_check(data):
    names = data['stat_names']
    out = {}
    for d in DATASETS:
        for c in ('A1', 'A3'):
            diffs = {n: [] for n in ('band_delta', 'aperiodic_exponent', 'alpha_peak_db')}
            for s in data['samples']:
                if 'error' in s:
                    continue
                r = s['rows'][d][c]
                for n in diffs:
                    j = names.index(n)
                    diffs[n].append((r['short'][j], r['long'][j]))
            out[f'{d}/{c}'] = {n: dict(n=len(v), median_short=float(np.median([a for a, _ in v])),
                                       median_long=float(np.median([b for _, b in v])),
                                       median_diff_short_minus_long=float(np.median([a - b for a, b in v])),
                                       p90_abs_diff=float(np.percentile([abs(a - b) for a, b in v], 90)))
                               for n, v in diffs.items()}
    return out


if __name__ == '__main__':
    main()
