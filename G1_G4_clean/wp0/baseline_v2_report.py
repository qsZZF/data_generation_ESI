"""P0 baseline beside v1 and v2 (Step B fields + Step C recompute).

Input: a `baseline_sims` run (default `baseline_P0_v2`: production noise, 1000 samples per family, stable seeds).
Output JSON (default reports/wp0/baseline_P0_v2.json):
  fields     per statistic and dataset: real IQR (validation, calibration), pooled S, simulated IQR (production
             mix and per family), effective n_sim (distinct parents), incl. the new eig_2to5_share
  v1         the frozen v1 rules applied to these draws (W1 gap vs 3 × max(rvr, 0.1), coverage ≥ 90 %)
  v2         the v2 rules (wp0.realism_v2), production mix and per family
  v1_original  verdicts of the T0.11 run (reports/wp0/baseline_P0.json), copied for reference

    python -m wp0.baseline_v2_report [--run baseline_P0_v2] [--out reports/wp0/baseline_P0_v2.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from stats.real import CACHE
from wp0 import realism_v2 as R
from wp0.baseline_report import family_values, mixtures, real_data, score
from wp0.baseline_rr import CORE as V1_CORE, FLOORS

CODE_ROOT = Path(__file__).resolve().parents[1]
FIELD_STATS = (['aperiodic_exponent', 'alpha_peak_hz', 'alpha_peak_db', 'alpha_width_hz', 'band_delta', 'band_theta',
                'band_alpha', 'band_beta', 'band_gamma_low'] + [f'eig_{k}' for k in range(1, 11)]
               + ['eig_2to5_share', 'participation_ratio', 'corr_0_40mm', 'corr_40_80mm', 'corr_80_120mm',
                  'corr_120_1000mm'])
SEED = 20261125


def sim_rows(samples, names):
    out = {d: {} for d in R.DATASETS}
    for s in samples:
        if 'error' in s:
            continue
        for d in R.DATASETS:
            out[d].setdefault(s['family'], []).append(s['rows'][d]['stats'])
    return {d: {f: np.array(v, float) for f, v in fams.items()} for d, fams in out.items()}


def parents(samples):
    """Distinct parents per family: (family, index) for G-Compose, the recipe id for G1."""
    out = {}
    for s in samples:
        if 'error' in s:
            continue
        key = s.get('recipe', s['index']) if s['family'] == 'G1' else s['index']
        out.setdefault(s['family'], set()).add(key)
    return {f: len(v) for f, v in out.items()}


def fields(rows, names, shares, n_parents):
    scale = R.pooled_scale(FIELD_STATS)
    out = {}
    for d in R.DATASETS:
        real = R.real_summary(d, FIELD_STATS)
        per = rows[d]
        mix_f = [f for f in per if shares.get(f, 0) > 0]
        tot = sum(shares[f] for f in mix_f)
        Xm = np.vstack([per[f] for f in mix_f])
        wm = np.concatenate([np.full(len(per[f]), shares[f] / tot / len(per[f])) for f in mix_f])
        dres = {}
        for n in FIELD_STATS:
            j = names.index(n)
            dres[n] = dict(real_iqr_validation=real['validation']['stats'][n]['iqr'],
                           real_iqr_calibration=real['calibration']['stats'][n]['iqr'],
                           real_median_validation=real['validation']['stats'][n]['median_of_subject_medians'],
                           pooled_S=scale[n]['S'],
                           sim_iqr_production_mix=R.weighted_iqr(Xm[:, j], weights=wm),
                           sim_iqr_by_family={f: R.weighted_iqr(per[f][:, j]) for f in per},
                           n_sim_distinct_parents=dict(production_mix=int(sum(n_parents[f] for f in mix_f)),
                                                       **{f: int(n_parents[f]) for f in per}))
        out[d] = dres
    return out


def v1_verdicts(rows, names, shares, rng):
    rr = json.loads((CODE_ROOT / 'baseline_real_vs_real.json').read_text())['within']
    out = {}
    for d in R.DATASETS:
        per = rows[d]
        mix = mixtures(per, shares, rng)
        sims = dict(per, **mix)
        res = score(d, sims, rr[d], rng)
        out[d] = {f: dict(core_gap_pass=v['core_gap_pass'],
                          gap={n: dict(gap=v['stats'][n]['gap'], tolerance=v['stats'][n]['gap_tolerance'],
                                       passed=v['stats'][n]['gap_pass']) for n in V1_CORE['ongoing']},
                          coverage_pass={n: v['stats'][n]['coverage_pass'] for n in V1_CORE['ongoing']},
                          n_stats_coverage_pass=v['n_stats_coverage_pass'], c2st_auc=v['c2st']['auc'])
                  for f, v in res['families'].items()}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default='baseline_P0_v2')
    parser.add_argument('--out', default=str(CODE_ROOT / 'reports' / 'wp0' / 'baseline_P0_v2.json'))
    parser.add_argument('--skip-v1', action='store_true')
    args = parser.parse_args(argv)
    data = json.loads((CACHE / args.run / 'samples.json').read_text())
    names = data['stat_names']
    _, _, real_names, _ = real_data('gigadb')
    if names != real_names:
        raise SystemExit('simulated and real statistic lists differ; rebuild one of them')
    shares = yaml.safe_load((CODE_ROOT / 'Simulation_Compose' / 'compose.default.yaml').read_text(encoding='utf-8'))['families']
    rows = sim_rows(data['samples'], names)
    n_par = parents(data['samples'])
    rng = np.random.default_rng(SEED)
    report = dict(run=args.run, n_samples=len(data['samples']), n_errors=sum('error' in s for s in data['samples']),
                  n_parents=n_par, fields=fields(rows, names, shares, n_par),
                  v2=R.evaluate(rows, names, shares, w1_floors=FLOORS))
    if not args.skip_v1:
        report['v1'] = v1_verdicts(rows, names, shares, rng)
    orig = CODE_ROOT / 'reports' / 'wp0' / 'baseline_P0.json'
    if orig.exists():
        b = json.loads(orig.read_text())
        report['v1_original'] = {d: {f: dict(core_gap_pass=v['core_gap_pass'],
                                             gap_pass={n: v['stats'][n]['gap_pass'] for n in V1_CORE['ongoing']})
                                     for f, v in b['datasets'][d]['families'].items()} for d in R.DATASETS}
    Path(args.out).write_text(json.dumps(report, indent=1, default=float), encoding='utf-8')
    for d in R.DATASETS:
        m = report['v2']['datasets'][d]['strata']['production_mix']
        print(d, {n: (round(v['position'], 2), round(v['width_ratio'], 2), v['coverage_count'], v['status'])
                  for n, v in m['stats'].items()})


if __name__ == '__main__':
    main()
