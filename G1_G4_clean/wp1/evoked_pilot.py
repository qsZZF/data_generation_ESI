"""T1.02 pilot on Wakeman–Henson CALIBRATION subjects (diagnostic; evoked gate rules are still pending in
acceptance-v3, and no validation subject is read).

Simulated evoked_avg samples on the 7 calibration views, N fixed at 285 to match the real per-condition trial counts
(several statistics depend on N), residual route drawn with the production probabilities. Each sample's trials are
filtered with the evoked profile and summarized with stats.evoked.condition_measures, exactly as the real cache.
Compared with the real calibration subjects' per-condition values (7 subjects × 3 conditions).

    python -m wp1.evoked_pilot [--n 600 --jobs 12]  ->  reports/wp1/t102_evoked_pilot.json
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import traceback
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
OUT = CODE_ROOT / 'reports' / 'wp1' / 't102_evoked_pilot.json'
N_MATCHED = 285
SEED = 20261127
_S = {}


def _init(snr=None):
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    import mne
    mne.set_log_level('ERROR')
    from Simulation_Common.evoked import EpochBank
    from Simulation_Compose.compose import Composer
    from Simulation_Compose.config import load_config
    _S['comp'] = Composer(load_config(), load_g1=False)
    _S['bank'] = EpochBank()
    from Simulation_Common.tasks import tasks_config
    cfg = json.loads(json.dumps(tasks_config()))
    if snr:
        cfg['evoked_avg']['single_trial_snr_db'] = list(snr)
    _S['cfg'] = cfg


def _job(i):
    from Simulation_Common import evoked as E
    from stats import evoked as SE
    from wp0.sim_preprocess import bandpass, view_operator
    try:
        rng = np.random.default_rng([SEED, i])
        s = _S['bank'].subjects[int(rng.integers(len(_S['bank'].subjects)))]
        A, _ = view_operator('ds000117', s)
        view = dict(A=A, view_id=f'ds000117:{s}', montage='ds000117', subject=s, profile='evoked_avg')
        sample, trials = E.generate(rng, _S['comp'], view, sample_id=f'pilot:{i}', split='calibration', ancestors={},
                                    index=i, version='t102-pilot', epoch_bank=_S['bank'], n_trials=N_MATCHED,
                                    cfg=_S['cfg'])
        tr = bandpass(trials.reshape(-1, trials.shape[-1]), 'evoked_avg').reshape(trials.shape)
        m = SE.condition_measures(tr, 128.0, np.random.default_rng([SEED, i, 1]))
        p = sample.extra['task_params']
        return dict(index=i, view=s, stats={k: float(m[k]) for k in SE.STAT_NAMES},
                    params={k: p[k] for k in ('route', 'single_trial_snr_db_requested', 'latency_jitter_sd_ms', 'amp_cv',
                                              'evoked_snr_db', 'n_effective', 'cov_mean_trace_over_iid')},
                    n_patches=len(p['erp_source']['patches']))
    except Exception as error:
        return dict(index=i, error=f'{type(error).__name__}: {error}', trace=traceback.format_exc()[-600:])


def main(argv=None):
    from stats import evoked as SE
    from stats.real import CACHE, subjects
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=600)
    ap.add_argument('--jobs', type=int, default=12)
    ap.add_argument('--snr', type=float, nargs=2, help='override single_trial_snr_db (calibration scan)')
    ap.add_argument('--out', default=str(OUT))
    args = ap.parse_args(argv)
    with cf.ProcessPoolExecutor(args.jobs, initializer=_init, initargs=(args.snr,)) as pool:
        rows = list(pool.map(_job, range(args.n), chunksize=4))
    ok = [r for r in rows if 'error' not in r]
    real_all = json.loads((CACHE / 'ds000117_subjects.json').read_text())
    cal = subjects('ds000117', splits=('calibration',))
    real = {k: [real_all[s]['evoked'][c][k] for s in cal for c in real_all[s]['evoked']] for k in SE.STAT_NAMES}
    summary = {}
    for k in SE.STAT_NAMES:
        v = np.array([r['stats'][k] for r in ok])
        rv = np.array(real[k], float)
        lo, hi = np.nanpercentile(v, [2.5, 97.5])
        entry = dict(real_median=float(np.median(rv)), real_min=float(rv.min()), real_max=float(rv.max()),
                     sim_median=float(np.nanmedian(v)), sim_iqr=float(np.subtract(*np.nanpercentile(v, [75, 25]))),
                     sim_p025_p975=[float(lo), float(hi)], real_inside=int(np.sum((rv >= lo) & (rv <= hi))),
                     n_real=len(rv))
        entry['by_route'] = {rt: float(np.nanmedian([r['stats'][k] for r in ok if r['params']['route'] == rt]))
                             for rt in ('donor_epoch_mean', 'simulated_trials', 'sensor_colored')}
        summary[k] = entry
    report = dict(n=args.n, errors=len(rows) - len(ok), n_trials=N_MATCHED, snr_override=args.snr, real_subjects=cal,
                  summary=summary,
                  first_error=next((r for r in rows if 'error' in r), None), rows=ok)
    Path(args.out).write_text(json.dumps(report, indent=1, default=float), encoding='utf-8')
    print('errors', report['errors'])
    for k, e in summary.items():
        print(f"{k:32s} real {e['real_median']:9.3f} [{e['real_min']:.3f}, {e['real_max']:.3f}]  sim {e['sim_median']:9.3f} "
              f"(IQR {e['sim_iqr']:.3f}; 95% {e['sim_p025_p975'][0]:.3f}..{e['sim_p025_p975'][1]:.3f})  inside "
              f"{e['real_inside']}/{e['n_real']}  routes {json.dumps({a[:5]: round(b, 3) for a, b in e['by_route'].items()})}")


if __name__ == '__main__':
    main()
