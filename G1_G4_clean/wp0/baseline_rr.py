"""T0.10: real-vs-real baselines (calibration subjects only) and the proposed acceptance rules.

Within a dataset: calibration subjects are split into random halves (20 repeats); one half plays "real", the
other "simulated". Between datasets: same task, scale-free spectral statistics only (eigen and distance
measures depend on the channel set). Outputs baseline_real_vs_real.json and acceptance.json. Once acceptance.json
is frozen (signed off 2026-11-24) it is never overwritten; a re-run writes reports/wp0/acceptance_recomputed.json.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from divergence import metrics as D
from stats import ongoing
from stats.real import CACHE

CODE_ROOT = Path(__file__).resolve().parents[1]
REPEATS = 20
SEED = 20261124
FLOORS = dict(aperiodic_exponent=0.05, alpha_peak_hz=0.25, alpha_peak_db=0.25, alpha_width_hz=0.25,
              band_delta=0.01, band_theta=0.01, band_alpha=0.01, band_beta=0.01, band_gamma_low=0.005,
              eig_1=0.01, eig_2=0.005, eig_3=0.005, eig_4=0.002, eig_5=0.002, eig_6=0.001, eig_7=0.001, eig_8=0.001,
              eig_9=0.001, eig_10=0.001, eig_2to5_share=0.01, participation_ratio=0.25,
              corr_0_40mm=0.02, corr_40_80mm=0.02, corr_80_120mm=0.02, corr_120_1000mm=0.02, rms_uv=0.25,
              snr_f_db=0.5, snr_2f_db=0.5, apparent_latency_ms=5.0, occipital_fraction=0.02,
              mu_erd_contra=0.02, mu_erd_ipsi=0.02, mu_lateralization=0.02, beta_erd_contra=0.02,
              beta_lateralization=0.02, mu_onset_ms=25.0,
              gfp_peak_latency_ms=5.0, gfp_peak_over_baseline=0.25, pm_residual_over_evoked=0.02,
              rms_vs_n_slope=0.02, baseline_ratio_avg_over_single=0.005, n_topo_components_95=0.5,
              pm_residual_exponent=0.05, gfp_peak_uv=0.1, topo_top2_share=0.01)
SPECTRAL = ['aperiodic_exponent', 'alpha_peak_hz', 'alpha_peak_db', 'alpha_width_hz', 'band_delta', 'band_theta',
            'band_alpha', 'band_beta', 'band_gamma_low']
CORE = dict(ongoing=['aperiodic_exponent', 'alpha_peak_db', 'eig_1', 'corr_40_80mm'],
            event_ssvep=['snr_f_db', 'apparent_latency_ms'], event_erd=['mu_erd_contra', 'mu_lateralization'],
            evoked_avg=['pm_residual_over_evoked', 'rms_vs_n_slope'], physical=['rms_uv'])


def _load(dataset):
    subjects = json.loads((CACHE / f'{dataset}_subjects.json').read_text())
    with np.load(CACHE / f'{dataset}_windows.npz') as z:
        windows = dict(stats=z['stats'], names=[str(s) for s in z['stat_names']], subject=z['subject'], label=z['label'])
    return subjects, windows


def _calibration(subjects):
    return sorted(s for s, v in subjects.items() if v.get('split') == 'calibration' and 'error' not in v)


def _halves(items, rng):
    p = rng.permutation(len(items))
    return [items[i] for i in p[:len(items) // 2]], [items[i] for i in p[len(items) // 2:]]


def window_baseline(dataset, names=None, rng=None, max_per_subject=30):
    subjects, w = _load(dataset)
    cal = _calibration(subjects)
    names = names or w['names']
    cols = [w['names'].index(n) for n in names]
    out = {n: [] for n in names}
    joint = dict(mmd=[], energy=[], c2st_auc=[])
    for _ in range(REPEATS):
        a, b = _halves(cal, rng)
        ma, mb = np.isin(w['subject'], a), np.isin(w['subject'], b)
        for n, c in zip(names, cols):
            out[n].append(D.w1_scaled(w['stats'][ma, c], w['stats'][mb, c], real_groups=w['subject'][ma],
                                      floor=FLOORS[n])[0])
        def sample(mask):
            idx = []
            for s in np.unique(w['subject'][mask]):
                k = np.nonzero(w['subject'] == s)[0]
                idx += list(rng.choice(k, min(max_per_subject, len(k)), replace=False))
            idx = np.array(idx)
            return w['stats'][idx][:, cols], w['subject'][idx]
        xa, ga = sample(ma)
        xb, gb = sample(mb)
        ok_a, ok_b = np.isfinite(xa).all(1), np.isfinite(xb).all(1)
        xa, ga, xb, gb = xa[ok_a], ga[ok_a], xb[ok_b], gb[ok_b]
        z = D.standardizer(xa)
        za, zb = z(xa), z(xb)
        h = D.median_bandwidth(za, rng=rng)
        sub_a, sub_b = za[rng.choice(len(za), min(1500, len(za)), replace=False)], zb[rng.choice(len(zb), min(1500, len(zb)), replace=False)]
        joint['mmd'].append(D.mmd_rbf(sub_a, sub_b, h))
        joint['energy'].append(D.energy_distance(sub_a, sub_b))
        joint['c2st_auc'].append(D.c2st_grouped(za, ga, zb, gb, n_boot=20)['auc'])
    summary = {n: dict(median=float(np.median(v)), p90=float(np.percentile(v, 90))) for n, v in out.items()}
    summary['_joint'] = {k: dict(median=float(np.median(v)), p90=float(np.percentile(v, 90))) for k, v in joint.items()}
    summary['_n_calibration_subjects'] = len(cal)
    return summary


def subject_level_values(dataset):
    """{stat: {subject: value}} for subject-level (event/evoked) statistics, calibration + validation."""
    subjects, _ = _load(dataset)
    vals = {}
    for s, v in subjects.items():
        if 'error' in v:
            continue
        flat = {}
        if 'ssvep' in v:
            flat = {k: v['ssvep'][k] for k in ('snr_f_db', 'snr_2f_db', 'apparent_latency_ms', 'occipital_fraction')}
        elif 'evoked' in v:
            for k in ('gfp_peak_latency_ms', 'gfp_peak_over_baseline', 'pm_residual_over_evoked', 'rms_vs_n_slope',
                      'baseline_ratio_avg_over_single', 'n_topo_components_95', 'pm_residual_exponent', 'gfp_peak_uv'):
                flat[k] = float(np.mean([v['evoked'][c][k] for c in v['evoked']]))
        elif v.get('erd'):
            for mode in ('exec', 'imag'):
                if v['erd'].get(mode):
                    for k in ('mu_erd_contra', 'mu_erd_ipsi', 'mu_lateralization', 'beta_erd_contra', 'beta_lateralization', 'mu_onset_ms'):
                        flat[f'{mode}_{k}'] = float(np.nanmean([v['erd'][mode][side][k] for side in ('left', 'right')]))
        for k, x in flat.items():
            vals.setdefault(k, {})[s] = (x, v['split'])
    return vals


def subject_baseline(dataset, rng):
    vals = subject_level_values(dataset)
    out = {}
    for k, table in vals.items():
        cal = [s for s, (x, sp) in table.items() if sp == 'calibration' and np.isfinite(x)]
        if len(cal) < 4:
            continue
        floor = FLOORS.get(k.split('_', 1)[1] if k.startswith(('exec_', 'imag_')) else k, 0.02)
        d = []
        for _ in range(REPEATS):
            a, b = _halves(cal, rng)
            d.append(D.w1_scaled([table[s][0] for s in a], [table[s][0] for s in b], floor=floor)[0])
        cv = np.array([table[s][0] for s in cal])
        out[k] = dict(median=float(np.median(d)), p90=float(np.percentile(d, 90)), n_calibration=len(cal),
                      real_median=float(np.median(cv)), real_iqr=float(np.subtract(*np.percentile(cv, [75, 25]))))
    return out


def between_datasets(pairs=(('gigadb', 'lemon'), ('gigadb', 'eegmmidb'), ('lemon', 'eegmmidb'))):
    out = {}
    for a, b in pairs:
        sa, wa = _load(a)
        sb, wb = _load(b)
        ca, cb = _calibration(sa), _calibration(sb)
        ma, mb = np.isin(wa['subject'], ca), np.isin(wb['subject'], cb)
        res = {}
        for n in SPECTRAL:
            ia, ib = wa['names'].index(n), wb['names'].index(n)
            res[n] = D.w1_scaled(wa['stats'][ma, ia], wb['stats'][mb, ib], real_groups=wa['subject'][ma], floor=FLOORS[n])[0]
        out[f'{a}_vs_{b}'] = res
    return out


def acceptance(baseline):
    split = json.loads((CODE_ROOT / 'split_manifest.json').read_text())
    rules = []
    def rule(task, dataset, stat, rr, unit='subject'):
        rr_med = rr.get('median') if rr else None
        rules.append(dict(
            task=task, dataset=dataset, statistic=stat, direction='simulated covers real; gap smaller is better',
            coverage=dict(rule='>= 90 % of validation subjects inside simulated 2.5-97.5 % quantiles',
                          also_report='exact binomial 95 % lower bound of the covered fraction',
                          small_n='report only when n_validation < 10'),
            gap=dict(metric='W1 / max(real IQR, floor)', floor=FLOORS.get(stat.split('_', 1)[1] if stat.startswith(('exec_', 'imag_')) else stat),
                     real_vs_real_median=rr_med, relative_tolerance='3 x real-vs-real median',
                     absolute_tolerance=None if rr_med is None else float(3 * max(rr_med, 0.1)),
                     note='absolute tolerance = 3 x max(real-vs-real median, 0.1) so a near-zero baseline cannot make the gate unreachable'),
            interval='subject-level bootstrap 95 % (2,000 resamples)', statistical_unit=unit, gate='core'))
    for d, task in (('gigadb', 'ongoing'), ('lemon', 'ongoing'), ('eegmmidb', 'ongoing')):
        for stat in CORE['ongoing']:
            rule(task, d, stat, baseline['within'][d].get(stat))
        rule('physical', d, 'rms_uv', baseline['within'][d].get('rms_uv'))
    for stat in CORE['event_ssvep']:
        rule('event', 'ssvep', stat, baseline['subject_level']['ssvep'].get(stat))
    for stat in CORE['event_erd']:
        for mode in ('exec', 'imag'):
            rule('event', 'eegmmidb', f'{mode}_{stat}', baseline['subject_level']['eegmmidb'].get(f'{mode}_{stat}'))
    for stat in CORE['evoked_avg']:
        rule('evoked_avg', 'ds000117', stat, baseline['subject_level']['ds000117'].get(stat))
    sheet = [
        dict(statistic='aperiodic slope median difference', tolerance=0.3, unit='subject, bootstrap interval', task='T1.08'),
        dict(statistic='task quota deviation', tolerance='<= 2 percentage points', unit='epoch/shard', task='T2.01'),
        dict(statistic='band-balanced recipe', tolerance='>= 15 % per band', unit='band-balance experiment only', task='T2.04'),
        dict(statistic='NMM spectral peak prominence', tolerance='<= 2 x real 99th percentile', unit='subject', task='T2.05, T2.11'),
        dict(statistic='footprint half-width ratio', tolerance='[0.95, 1.05]; resolution-dependent near mesh spacing', unit='per sigma', task='T2.08'),
        dict(statistic='normalized boundary jump', tolerance='to be set in P0B; 30 % absolute jump diagnostic only', unit='-', task='T2.09'),
        dict(statistic='C2ST AUC', tolerance='report only', unit='grouped by subject/ancestor, bootstrap', task='T0.09-T0.11'),
        dict(statistic='non-inferiority (rollback)', tolerance='per task, P0B; 5 % as reference', unit='paired fixed set', task='R.03'),
        dict(statistic='G1 recomputation tolerance', tolerance='0.002 dB', unit='same definition twice', task='T0.02'),
        dict(statistic='storage per sample', tolerance='<= 2.5 MB target', unit='-', task='T1.09'),
        dict(statistic='float16 relative error', tolerance='< 1e-3 else keep float32', unit='-', task='T1.09'),
    ]
    tests = {d: v['test_list_sha256'] for d, v in split['real'].items()}
    return dict(schema='acceptance-v1', status='proposed', frozen=False,
                note='Becomes frozen (no later change) only after sign-off; validation subjects gate, test subjects are not read before P4.',
                created_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
                gate_split='validation', fit_split='calibration', test_lists_sha256=tests,
                split_manifest_sha256=hashlib.sha256((CODE_ROOT / 'split_manifest.json').read_bytes()).hexdigest(),
                realism_rules=rules, sheet_thresholds=sheet,
                correctness_checks='units, closure, splits and storage are exact checks; not relaxed',
                illustration_only='real median inside simulated 25-75 % quantiles (figure, not a gate)')


def main():
    rng = np.random.default_rng(SEED)
    baseline = dict(created_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'), repeats=REPEATS,
                    split='calibration only', within={}, subject_level={}, between=None)
    for d in ('gigadb', 'lemon', 'eegmmidb'):
        baseline['within'][d] = window_baseline(d, rng=rng)
        print(d, {k: round(v['median'], 3) for k, v in baseline['within'][d].items() if not k.startswith('_')},
              baseline['within'][d]['_joint'], flush=True)
    for d in ('eegmmidb', 'ssvep', 'ds000117'):
        baseline['subject_level'][d] = subject_baseline(d, rng)
        print(d, {k: (round(v['median'], 3), v['n_calibration']) for k, v in baseline['subject_level'][d].items()}, flush=True)
    baseline['between'] = between_datasets()
    print('between', {k: {n: round(x, 2) for n, x in v.items()} for k, v in baseline['between'].items()})
    (CODE_ROOT / 'baseline_real_vs_real.json').write_text(json.dumps(baseline, indent=1), encoding='utf-8')
    target = CODE_ROOT / 'acceptance.json'
    if target.exists() and json.loads(target.read_text(encoding='utf-8')).get('frozen'):
        # Frozen rules never change; a re-run writes a side file for comparison only.
        target = CODE_ROOT / 'reports' / 'wp0' / 'acceptance_recomputed.json'
        print('acceptance.json is frozen; recomputed rules written to', target)
    target.write_text(json.dumps(acceptance(baseline), indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
