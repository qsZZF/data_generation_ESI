"""Item 10 (owner, 2026-11-30): re-report what drives the ongoing C2ST. CALIBRATION ONLY.

The look-4 C2ST (report-only) compared the production mix with validation subjects and recorded only the top 3
logistic weights per dataset. This re-report uses the same simulated run (p1_ongoing_gate_r4, projected through
calibration views) against the CALIBRATION subjects' windows, so no validation value is read:
  * grouped C2ST as in wp0.t012_report.c2st (features standardized on calibration real windows, rms_uv excluded,
    30 windows per subject, 800 simulated rows drawn by the production family shares), all weights with signs
    (positive = a higher value looks simulated);
  * per feature: (median_sim − median_real) / IQR_real, real = subject-weighted calibration windows;
  * the AUC when one feature group is left out (spectral, eigen, correlation) — how much each group carries;
  * the same with G1 removed from the mix (v5 proposal: G1 is event-only and leaves the ongoing rules).

    python -m wp1.c2st_features
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from divergence import metrics as D

CODE_ROOT = Path(__file__).resolve().parents[1]
CACHE = CODE_ROOT.parents[1] / 'Dataset' / 'RealEEG' / 'stats_cache'
RUN = 'p1_ongoing_gate_r4'
OUT = CODE_ROOT / 'reports' / 'wp1' / 'c2st_features.json'
DATASETS = ('gigadb', 'lemon', 'eegmmidb')
SEED = 20261130
GROUPS = dict(spectral=('aperiodic_exponent', 'alpha_peak_hz', 'alpha_peak_db', 'alpha_width_hz', 'band_'),
              eigen=('eig_', 'participation_ratio'), correlation=('corr_',))


def group_of(name):
    for g, prefixes in GROUPS.items():
        if any(name.startswith(p) for p in prefixes):
            return g
    return 'other'


def calibration_windows(dataset):
    subjects = json.loads((CACHE / f'{dataset}_subjects.json').read_text())
    cal = sorted(s for s, v in subjects.items() if v.get('split') == 'calibration' and 'error' not in v)
    with np.load(CACHE / f'{dataset}_windows.npz') as z:
        m = np.isin(z['subject'], cal)
        return z['stats'][m], [str(s) for s in z['stat_names']], z['subject'][m], cal


def run_dataset(dataset, per_family, sim_names, shares, rng):
    W, names, owner, cal = calibration_windows(dataset)
    keep = [i for i, n in enumerate(names) if n != 'rms_uv']
    feat = [names[i] for i in keep]
    sim_cols = [sim_names.index(n) for n in feat]
    z = D.standardizer(W[:, keep])
    idx = []
    for s in cal:
        k = np.nonzero(owner == s)[0]
        idx += list(rng.choice(k, min(30, len(k)), replace=False))
    xr, gr = z(W[idx][:, keep]), owner[idx]
    out = {}
    for label, fams in (('production_mix', [f for f in per_family if shares.get(f, 0) > 0]),
                        ('without_G1', [f for f in per_family if shares.get(f, 0) > 0 and f != 'G1'])):
        tot = sum(shares[f] for f in fams)
        counts = rng.multinomial(800, [shares[f] / tot for f in fams])
        X = np.vstack([per_family[f][rng.integers(len(per_family[f]), size=c)] for f, c in zip(fams, counts) if c])
        xs = z(X[:, sim_cols])
        ok_r, ok_s = np.isfinite(xr).all(1), np.isfinite(xs).all(1)

        def auc(cols):
            r = D.c2st_grouped(xr[ok_r][:, cols], gr[ok_r], xs[ok_s][:, cols], np.arange(ok_s.sum()), n_boot=100,
                               feature_names=[feat[c] for c in cols])
            return r
        full = auc(list(range(len(feat))))
        from sklearn.linear_model import LogisticRegression
        Xa = np.vstack([xr[ok_r], xs[ok_s]])
        y = np.r_[np.zeros(ok_r.sum()), np.ones(ok_s.sum())]
        w = np.r_[D.subject_weights(gr[ok_r]) * 0.5, np.full(ok_s.sum(), 0.5 / ok_s.sum())] * len(y)
        coef = LogisticRegression(C=1.0, max_iter=2000).fit(Xa, y, sample_weight=w).coef_[0]
        drop = {}
        for g in GROUPS:
            cols = [c for c in range(len(feat)) if group_of(feat[c]) != g]
            drop[g] = auc(cols)['auc']
        diff = {}
        for c, n in enumerate(feat):
            j = names.index(n)
            x = W[:, j]
            okw = np.isfinite(x)
            wts = D.subject_weights(owner[okw])
            q25, q50, q75 = (D.weighted_quantile(x[okw], wts, q) for q in (.25, .5, .75))
            sv = X[:, sim_cols[c]]
            diff[n] = float((np.nanmedian(sv) - q50) / max(q75 - q25, 1e-12))
        out[label] = dict(n_sim=int(ok_s.sum()), auc=full['auc'], auc_ci95=full['auc_ci95'],
                          weights=sorted(((n, float(v)) for n, v in zip(feat, coef)), key=lambda t: -abs(t[1])),
                          auc_without_group=drop,
                          median_diff_over_iqr=dict(sorted(diff.items(), key=lambda t: -abs(t[1]))))
    return dict(n_calibration_subjects=len(cal), **out)


def main():
    rng = np.random.default_rng(SEED)
    doc = json.loads((CACHE / RUN / 'samples.json').read_text())
    shares = yaml.safe_load((CODE_ROOT / 'Simulation_Compose' / 'compose.default.yaml').read_text(encoding='utf-8'))['families']
    shares = dict(shares, G1=shares.get('G1', 0))
    res = dict(scope='calibration subjects only; simulated run projected through calibration views', run=RUN,
               shares=shares, datasets={})
    for d in DATASETS:
        per = {}
        for s in doc['samples']:
            if 'error' not in s:
                per.setdefault(s['family'], []).append(s['rows'][d]['stats'])
        per = {f: np.array(v, float) for f, v in per.items()}
        res['datasets'][d] = r = run_dataset(d, per, doc['stat_names'], shares, rng)
        for label in ('production_mix', 'without_G1'):
            x = r[label]
            print(f"{d} {label}: AUC {x['auc']:.3f} | without spectral {x['auc_without_group']['spectral']:.3f} "
                  f"eigen {x['auc_without_group']['eigen']:.3f} corr {x['auc_without_group']['correlation']:.3f} | "
                  f"top weights {[(n, round(v, 2)) for n, v in x['weights'][:4]]} | top diffs "
                  f"{[(n, round(v, 2)) for n, v in list(x['median_diff_over_iqr'].items())[:4]]}", flush=True)
    OUT.write_text(json.dumps(res, indent=1, default=float), encoding='utf-8')


if __name__ == '__main__':
    main()
