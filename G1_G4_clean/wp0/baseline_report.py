"""T0.11 current-version baseline, step 2: score simulated families against validation subjects with the
acceptance rules (acceptance.json), and re-check two design-review numbers (G1 stationary share, G4 peak ratio).

Writes reports/wp0/baseline_P0.json; the narrative is reports/baseline_P0.md.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml
from scipy.signal import welch
from scipy.stats import beta as beta_dist

from divergence import metrics as D
from stats.real import CACHE
from wp0.baseline_rr import CORE, FLOORS

CODE_ROOT = Path(__file__).resolve().parents[1]
SIMS = CACHE / 'baseline_P0' / 'samples.json'
DATASETS = ('gigadb', 'lemon', 'eegmmidb')
EVENT_FAMILIES = {'erp', 'spike', 'gaussian_pulse'}
SEED = 20261124


def clopper_pearson_lower(k, n, alpha=0.05):
    return 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2, k, n - k + 1))


def real_data(dataset):
    subjects = json.loads((CACHE / f'{dataset}_subjects.json').read_text())
    with np.load(CACHE / f'{dataset}_windows.npz') as z:
        return subjects, z['stats'], [str(s) for s in z['stat_names']], z['subject']


def family_values(samples, dataset, names):
    out = {}
    for s in samples:
        if 'error' in s:
            continue
        out.setdefault(s['family'], []).append(s['rows'][dataset]['stats'])
    return {f: np.array(v) for f, v in out.items()}


def mixtures(per_family, shares, rng, n=800):
    fams = [f for f in shares if f in per_family]
    w = np.array([shares[f] for f in fams], float)
    w /= w.sum()
    def draw(weights):
        counts = rng.multinomial(n, weights)
        return np.vstack([per_family[f][rng.integers(len(per_family[f]), size=c)] for f, c in zip(fams, counts) if c])
    return dict(production_mix=draw(w), equal_weight=draw(np.full(len(fams), 1 / len(fams))))


def score(dataset, sims, rr, rng):
    subjects, W, names, owner = real_data(dataset)
    val = sorted(s for s, v in subjects.items() if v.get('split') == 'validation' and 'error' not in v)
    cal = sorted(s for s, v in subjects.items() if v.get('split') == 'calibration' and 'error' not in v)
    mv, mc = np.isin(owner, val), np.isin(owner, cal)
    medians = {s: np.nanmedian(W[owner == s], axis=0) for s in val}
    z = D.standardizer(W[mc])
    out = {}
    for fam, X in sims.items():
        res = dict(n_sim=len(X), stats={})
        for j, n in enumerate(names):
            if n == 'rms_uv':
                continue                                   # relative units: not comparable
            sim = X[:, j][np.isfinite(X[:, j])]
            lo, hi = np.percentile(sim, [2.5, 97.5])
            k = sum(lo <= medians[s][j] <= hi for s in val)
            gap, iqr = D.w1_scaled(W[mv, j], sim, real_groups=owner[mv], floor=FLOORS[n])
            base = rr.get(n, {}).get('median')
            tol = 3 * max(base, 0.1) if base is not None else None
            res['stats'][n] = dict(
                coverage=k / len(val), coverage_lower95=clopper_pearson_lower(k, len(val)), coverage_pass=k / len(val) >= 0.9,
                gap=gap, gap_tolerance=tol, gap_pass=None if n not in CORE['ongoing'] else bool(gap <= tol),
                real_median=float(np.median([medians[s][j] for s in val])), sim_median=float(np.median(sim)),
                sim_p025_p975=[float(lo), float(hi)], real_percentile_in_sim=float(np.mean(sim <= np.median([medians[s][j] for s in val])) * 100))
        keep = [i for i, n in enumerate(names) if n != 'rms_uv']
        idx = []
        for s in val:
            k_ = np.nonzero(owner == s)[0]
            idx += list(rng.choice(k_, min(30, len(k_)), replace=False))
        xr, gr = z(W[idx])[:, keep], owner[idx]
        xs = z(X)[:, keep]
        ok_r, ok_s = np.isfinite(xr).all(1), np.isfinite(xs).all(1)
        c2 = D.c2st_grouped(xr[ok_r], gr[ok_r], xs[ok_s], np.arange(ok_s.sum()), n_boot=100,
                            feature_names=[names[i] for i in keep])
        res['c2st'] = c2
        res['core_gap_pass'] = all(res['stats'][n]['gap_pass'] for n in CORE['ongoing'])
        res['n_stats_coverage_pass'] = sum(v['coverage_pass'] for v in res['stats'].values())
        out[fam] = res
    return dict(n_validation=len(val), n_calibration=len(cal), families=out)


def g1_temporal_mix():
    path = CODE_ROOT / 'generated_simulation_dataset' / 'compose_cache' / 'G1_recipes' / 'recipes-00000.jsonl'
    rows = [json.loads(l) for l in path.open(encoding='utf-8')]
    kinds = {'event': 0, 'event_locked_modulation': 0, 'random_burst': 0, 'stationary': 0}
    for r in rows:
        fams = {w[0] if isinstance(w, list) else str(w) for w in r['config']['waveform_params']}
        if fams & EVENT_FAMILIES:
            kinds['event'] += 1
        elif 'ersp' in fams:
            kinds['event_locked_modulation'] += 1
        elif 'burst_oscillation' in fams:
            kinds['random_burst'] += 1
        else:
            kinds['stationary'] += 1
    return {k: dict(n=v, fraction=v / len(rows)) for k, v in kinds.items()} | dict(n_recipes=len(rows))


def nmm_spectra():
    out = {}
    lib = CODE_ROOT / 'generated_simulation_dataset' / 'compose_cache' / 'timecourses'
    for key in ('G2', 'G3', 'G4'):
        x = np.load(lib / f'{key}.npz')['data'].astype(float)
        x = x.reshape(-1, x.shape[-1])
        x = x[np.std(x, axis=1) > 0]
        f, p = welch(x - x.mean(1, keepdims=True), 128.0, nperseg=min(512, x.shape[-1]), axis=-1)
        band = (f >= 1) & (f <= 45)
        peak_ratio = p[:, band].max(1) / np.median(p[:, band], axis=1)
        dom = f[band][np.argmax(p[:, band], axis=1)]
        centroid = (p[:, band] * f[band]).sum(1) / p[:, band].sum(1)
        out[key] = dict(n_series=len(x), peak_over_median_median=float(np.median(peak_ratio)),
                        peak_over_median_p90=float(np.percentile(peak_ratio, 90)),
                        dominant_hz_median=float(np.median(dom)), centroid_hz_median=float(np.median(centroid)))
    return out


def main():
    rng = np.random.default_rng(SEED)
    data = json.loads(SIMS.read_text())
    rr = json.loads((CODE_ROOT / 'baseline_real_vs_real.json').read_text())['within']
    shares = yaml.safe_load((CODE_ROOT / 'Simulation_Compose' / 'compose.default.yaml').read_text(encoding='utf-8'))['families']
    report = dict(gate_split='validation', rules=f"acceptance.json ({json.loads((CODE_ROOT / 'acceptance.json').read_text(encoding='utf-8'))['status']})", datasets={})
    for d in DATASETS:
        _, _, names, _ = real_data(d)
        if data.get('stat_names') != names:
            raise SystemExit('T0.11 samples and the real cache have different statistic lists (the cache gained '
                             'λ1-λ10 and eig_2to5_share on 2026-11-25); baseline_P0.json is the frozen T0.11 record. '
                             'Use wp0.baseline_v2_report for new runs.')
        per_family = family_values(data['samples'], d, names)
        per_family.update(mixtures(per_family, shares, rng))
        report['datasets'][d] = score(d, per_family, rr[d], rng)
        fams = report['datasets'][d]['families']
        print(d, 'validation n =', report['datasets'][d]['n_validation'])
        for f, r in fams.items():
            st = r['stats']
            print(f"  {f:16s} cov-pass {r['n_stats_coverage_pass']:2d}/19  core-gap {r['core_gap_pass']!s:5s} "
                  f"AUC {r['c2st']['auc']:.3f}  exp sim/real {st['aperiodic_exponent']['sim_median']:.2f}/"
                  f"{st['aperiodic_exponent']['real_median']:.2f} gap {st['aperiodic_exponent']['gap']:.2f}  "
                  f"eig1 {st['eig_1']['sim_median']:.2f}/{st['eig_1']['real_median']:.2f}  "
                  f"top {r['c2st']['top_features'][0][0]}", flush=True)
    report['g1_temporal_mix'] = g1_temporal_mix()
    report['nmm_timecourse_spectra'] = nmm_spectra()
    report['family_shares'] = shares
    report['errors'] = [dict(family=s['family'], index=s['index'], error=s['error']) for s in data['samples'] if 'error' in s]
    print(json.dumps(report['g1_temporal_mix'])); print(json.dumps(report['nmm_timecourse_spectra']))
    (CODE_ROOT / 'reports' / 'wp0' / 'baseline_P0.json').write_text(json.dumps(report, indent=1, default=float), encoding='utf-8')


if __name__ == '__main__':
    main()
