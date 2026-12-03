"""Realism rules of acceptance-v2 (ongoing core), computed from simulated rows and the real statistics cache.

Definitions (frozen in acceptance-v2.json; this module only executes them):
  S_n             pooled scale of statistic n: median over gigadb, lemon, eegmmidb of the calibration IQR
                  (subject-weighted window-level IQR, as in divergence.metrics.w1_scaled)
  position        |median_sim − median_real| / S_n ≤ 0.5, point estimate; median_real = median of the
                  validation subjects' medians
  width           IQR_sim / S_n; fails only if its 95 % bootstrap interval (resampling simulated parents,
                  stratified by family; S fixed) lies entirely below 0.75 or entirely above 3
  coverage        covered ≥ binom.ppf(0.05, n_gate, 0.95), covered = validation subjects whose median lies in
                  the simulated 2.5-97.5 % quantiles; the exact (Clopper-Pearson) lower bound is also reported
  evaluable       ≥ 1000 distinct simulated parents in the stratum; otherwise report-only and flagged
  heterogeneous   (amendment of 2026-11-25, before validation look 3) a statistic whose calibration-subject
                  medians differ across the three datasets by more than HETEROGENEITY_MAX · S (max − min of the
                  per-dataset median of subject medians). For it, position is judged once against the pooled
                  validation subjects of all three datasets: median_real = median of all their subject medians;
                  median_sim = weighted median of the simulated rows of all three views, each dataset weighted by
                  its share of pooled validation subjects. Width and coverage stay per dataset. The per-dataset
                  position is still reported (`position_dataset`, report only).
Report only: W1 / max(IQR_real, floor), grouped C2ST, real-vs-real.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_dist, binom

from divergence import metrics as D
from stats.real import CACHE

CODE_ROOT = Path(__file__).resolve().parents[1]
DATASETS = ('gigadb', 'lemon', 'eegmmidb')
CORE = ('aperiodic_exponent', 'alpha_peak_db', 'eig_2to5_share', 'corr_0_40mm')
POSITION_MAX = 0.5
WIDTH_LOW, WIDTH_HIGH = 0.75, 3.0
COVERAGE_P, COVERAGE_ALPHA = 0.95, 0.05
MIN_PARENTS = 1000
N_BOOT = 2000
HETEROGENEITY_MAX = 1.0


def real_table(dataset):
    subjects = json.loads((CACHE / f'{dataset}_subjects.json').read_text())
    with np.load(CACHE / f'{dataset}_windows.npz') as z:
        return subjects, z['stats'], [str(s) for s in z['stat_names']], z['subject']


def split_subjects(subjects, split):
    return sorted(s for s, v in subjects.items() if v.get('split') == split and 'error' not in v)


def weighted_iqr(x, groups=None, weights=None):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    if weights is None:
        weights = D.subject_weights(np.asarray(groups)[ok]) if groups is not None else np.full(ok.sum(), 1 / ok.sum())
    else:
        weights = np.asarray(weights, float)[ok]
    return float(D.weighted_quantile(x[ok], weights, .75) - D.weighted_quantile(x[ok], weights, .25))


def real_summary(dataset, names_wanted):
    subjects, W, names, owner = real_table(dataset)
    out = {}
    for split in ('calibration', 'validation'):
        keep = split_subjects(subjects, split)
        m = np.isin(owner, keep)
        out[split] = dict(n_subjects=len(keep), subjects=keep, stats={})
        for n in names_wanted:
            j = names.index(n)
            x, g = W[m, j], owner[m]
            meds = np.array([np.nanmedian(x[g == s]) for s in keep])
            out[split]['stats'][n] = dict(iqr=weighted_iqr(x, g), median_of_subject_medians=float(np.median(meds)),
                                          subject_medians=meds.tolist())
    return out


def pooled_scale(names_wanted):
    """S_n = median over the three ongoing datasets of the calibration IQR."""
    per = {d: real_summary(d, names_wanted)['calibration']['stats'] for d in DATASETS}
    return {n: dict(S=float(np.median([per[d][n]['iqr'] for d in DATASETS])),
                    calibration_iqr={d: per[d][n]['iqr'] for d in DATASETS}) for n in names_wanted}


def heterogeneity(names_wanted):
    """Classification from calibration subjects only: spread of the per-dataset medians in units of S."""
    scale = pooled_scale(names_wanted)
    out = {}
    for n in names_wanted:
        meds = {d: real_summary(d, [n])['calibration']['stats'][n]['median_of_subject_medians'] for d in DATASETS}
        spread = (max(meds.values()) - min(meds.values())) / scale[n]['S']
        out[n] = dict(calibration_medians=meds, spread_over_S=float(spread),
                      heterogeneous=bool(spread > HETEROGENEITY_MAX))
    return out


def coverage_threshold(n_gate):
    return int(binom.ppf(COVERAGE_ALPHA, n_gate, COVERAGE_P))


def clopper_pearson_lower(k, n, alpha=0.05):
    return 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2, k, n - k + 1))


def evaluate_stratum(values, weights, families, real_val_meds, real_val_median, S, rng, n_parents):
    """values: simulated statistic per parent; weights: mixture weights (sum 1); families: stratum labels."""
    ok = np.isfinite(values)
    v, w, fam = values[ok], weights[ok] / weights[ok].sum(), families[ok]
    med = float(D.weighted_quantile(v, w, .5))
    lo, hi = D.weighted_quantile(v, w, .025), D.weighted_quantile(v, w, .975)
    iqr = float(D.weighted_quantile(v, w, .75) - D.weighted_quantile(v, w, .25))
    boots = []
    groups = {f: np.nonzero(fam == f)[0] for f in np.unique(fam)}
    for _ in range(N_BOOT):
        idx = np.concatenate([rng.choice(ix, len(ix)) for ix in groups.values()])
        ww = w[idx] / w[idx].sum()
        boots.append((D.weighted_quantile(v[idx], ww, .75) - D.weighted_quantile(v[idx], ww, .25)) / S)
    ci = np.percentile(boots, [2.5, 97.5]).tolist()
    covered = int(np.sum((real_val_meds >= lo) & (real_val_meds <= hi)))
    n_gate = len(real_val_meds)
    need = coverage_threshold(n_gate)
    position = abs(med - real_val_median) / S
    evaluable = n_parents >= MIN_PARENTS
    res = dict(
        sim_median=med, sim_iqr=iqr, sim_p025_p975=[float(lo), float(hi)], real_median=float(real_val_median),
        position=float(position), position_pass=bool(position <= POSITION_MAX),
        width_ratio=float(iqr / S), width_ci95=ci,
        width_pass=bool(not (ci[1] < WIDTH_LOW or ci[0] > WIDTH_HIGH)),
        coverage_count=covered, coverage_n=n_gate, coverage_needed=need, coverage_pass=bool(covered >= need),
        coverage_lower95=clopper_pearson_lower(covered, n_gate), n_parents=int(n_parents), evaluable=bool(evaluable))
    res['pass'] = (res['position_pass'] and res['width_pass'] and res['coverage_pass']) if evaluable else None
    res['status'] = ('pass' if res['pass'] else 'fail') if evaluable else 'report-only (fewer than 1000 parents)'
    return res


def evaluate(sim_rows, sim_names, shares, *, stats=CORE, seed=20261125, w1_floors=None, pool_weighting='subjects'):
    """sim_rows: {dataset: {family: array (n_parents × n_stats)}}. Returns per dataset × stratum × statistic."""
    rng = np.random.default_rng(seed)
    scale = pooled_scale(stats)
    out = dict(S=scale, datasets={})
    for d in DATASETS:
        real = real_summary(d, stats)
        per = sim_rows[d]
        fams = [f for f in per if len(per[f])]
        strata = {f: (per[f], np.full(len(per[f]), 1.0 / len(per[f])), np.array([f] * len(per[f]))) for f in fams}
        mix_f = [f for f in fams if shares.get(f, 0) > 0]
        if mix_f:
            tot = sum(shares[f] for f in mix_f)
            strata['production_mix'] = (np.vstack([per[f] for f in mix_f]),
                                        np.concatenate([np.full(len(per[f]), shares[f] / tot / len(per[f])) for f in mix_f]),
                                        np.concatenate([[f] * len(per[f]) for f in mix_f]))
        dres = dict(n_validation=real['validation']['n_subjects'], strata={})
        subjects, W, names, owner = real_table(d)
        mv = np.isin(owner, real['validation']['subjects'])
        for label, (X, w, fam) in strata.items():
            sres = {}
            for n in stats:
                j = sim_names.index(n)
                rv = real['validation']['stats'][n]
                r = evaluate_stratum(X[:, j], w, fam, np.array(rv['subject_medians']), rv['median_of_subject_medians'],
                                     scale[n]['S'], rng, len(X))
                if w1_floors:
                    k = names.index(n)
                    r['w1_over_iqr_report_only'] = D.w1_scaled(W[mv, k], X[:, j], real_groups=owner[mv], floor=w1_floors[n])[0]
                sres[n] = r
            ev = [r for r in sres.values() if r['evaluable']]
            dres['strata'][label] = dict(n_parents=len(X), stats=sres,
                                         n_evaluable=len(ev), n_fail=sum(not r['pass'] for r in ev))
        out['datasets'][d] = dres
    het = heterogeneity(stats)
    out['heterogeneity'] = het
    for n in [n for n in stats if het[n]['heterogeneous']]:
        _pool_position(out, sim_rows, sim_names, shares, n, scale[n]['S'], weighting=pool_weighting)
    return out


def _pool_position(out, sim_rows, sim_names, shares, n, S, weighting='subjects'):
    """Replace the per-dataset position of heterogeneous statistic n by the pooled-validation position.

    weighting 'subjects' (acceptance-v2, frozen): every validation subject counts once, so a dataset weighs by its
    subject count; 'datasets' (acceptance-v3): each dataset counts 1/3 on both the real and the simulated side.
    """
    if weighting not in ('subjects', 'datasets'):
        raise ValueError("weighting must be 'subjects' or 'datasets'")
    j = sim_names.index(n)
    reals = {d: real_summary(d, [n])['validation'] for d in DATASETS}
    n_val = {d: reals[d]['n_subjects'] for d in DATASETS}
    meds = [np.asarray(reals[d]['stats'][n]['subject_medians'], float) for d in DATASETS]
    if weighting == 'subjects':
        real_med = float(np.median(np.concatenate(meds)))
        dw = {d: n_val[d] / sum(n_val.values()) for d in DATASETS}
    else:
        rw = np.concatenate([np.full(len(m), 1.0 / (len(DATASETS) * len(m))) for m in meds])
        real_med = float(D.weighted_quantile(np.concatenate(meds), rw, .5))
        dw = {d: 1.0 / len(DATASETS) for d in DATASETS}
    for label in out['datasets'][DATASETS[0]]['strata']:
        vals, wts = [], []
        for d in DATASETS:
            per = sim_rows[d]
            fams = ([f for f in per if len(per[f]) and shares.get(f, 0) > 0] if label == 'production_mix' else [label])
            tot = sum(shares[f] for f in fams) if label == 'production_mix' else 1.0
            for f in fams:
                share = shares[f] / tot if label == 'production_mix' else 1.0
                vals.append(per[f][:, j])
                wts.append(np.full(len(per[f]), share / len(per[f]) * dw[d]))
        v, w = np.concatenate(vals), np.concatenate(wts)
        ok = np.isfinite(v)
        med = float(D.weighted_quantile(v[ok], w[ok] / w[ok].sum(), .5))
        pos = abs(med - real_med) / S
        for d in DATASETS:
            st = out['datasets'][d]['strata'][label]
            r = st['stats'][n]
            r.update(position_dataset=r['position'], real_median_dataset=r['real_median'], position=float(pos),
                     sim_median_pooled=med, real_median=real_med, position_basis=f'pooled validation (heterogeneous; weighting {weighting})',
                     position_pass=bool(pos <= POSITION_MAX))
            if r['evaluable']:
                r['pass'] = r['position_pass'] and r['width_pass'] and r['coverage_pass']
                r['status'] = 'pass' if r['pass'] else 'fail'
            ev = [x for x in st['stats'].values() if x['evaluable']]
            st['n_fail'] = sum(not x['pass'] for x in ev)
