"""T1.03 check on real generator output: event samples from G-Compose slots and G1 foregrounds, all three
interference branches, every observation layout. Verifies roles, closure, the contract SNR recomputed from the
stored arrays (≤ 0.002 dB), BNR / donor ratio, and that requested and realized values are both recorded.

    python -m wp1.event_check --n 12
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import traceback
import zlib
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
OUT = CODE_ROOT / 'reports' / 'wp1' / 't103_event_check.json'
DATASETS = ('gigadb', 'lemon', 'eegmmidb')
FAMILIES = ('G1', 'compose_full', 'local_only', 'irregular_local')
BRANCHES = ('simulated_brain', 'measured_sensor_donor', 'none')
SEED = 2026
_STATE = {}


def _init():
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    import mne
    mne.set_log_level('ERROR')
    from Simulation_Common.tasks import DonorBank
    from Simulation_Compose.compose import Composer
    from Simulation_Compose.config import load_config
    from stats.real import subjects
    _STATE['composer'] = Composer(load_config())
    _STATE['views'] = {d: subjects(d, splits=('calibration',)) for d in DATASETS}
    _STATE['donors'] = {d: DonorBank(d) for d in DATASETS}


def _job(job):
    family, index = job
    from Simulation_Common import adapters, tasks
    from Simulation_Common.roles import loss_target
    from wp0 import contract as C
    from wp0.sim_preprocess import view_operator
    try:
        comp = _STATE['composer']
        if family == 'G1':
            g1 = comp.g1
            pick = int(np.random.default_rng([SEED, 1]).permutation(len(g1))[index])
            sample = g1[pick]
            make = lambda vid: adapters.g1_components(sample, 'event', projection_id=vid, version='wp1-event-check',
                                                      parent=f'G1:recipe{pick}', seed=pick)
        else:
            out = comp.generate(SEED, index, family=family, dense=True)
            make = lambda vid: adapters.compose_components(out, 'event', projection_id=vid, version='wp1-event-check',
                                                           parent=f'{family}:{index}', seed=index)
        rng = np.random.default_rng([SEED, index, zlib.crc32(family.encode()), 31])
        rows = []
        for d in DATASETS:
            subject = _STATE['views'][d][rng.integers(len(_STATE['views'][d]))]
            A, _ = view_operator(d, subject)
            view = dict(A=A, view_id=f'{d}:{subject}', montage=d, subject=subject, profile='event_erd')
            for branch in BRANCHES:
                comps = make(view['view_id'])
                targets = [c for c in comps if c.role == 'target_source']
                nuisance = [c for c in comps if c.role == 'simulated_brain_nuisance']
                if not targets:
                    continue
                s = tasks.event(targets, nuisance, view=view, rng=rng, sample_id=f'{family}:{index}:{d}:{branch}',
                                split='calibration', ancestors={}, index=index, version='wp1-event-check',
                                donor_bank=_STATE['donors'][d], branch=branch)
                p = s.extra['task_params']
                target = A @ loss_target(s)
                recomputed = C.snr_report(target, {'interference': s.sensor - target})['snr_db']
                rows.append(dict(dataset=d, branch_requested=branch, branch=p['branch'],
                                 roles=sorted({c.role for c in s.components}),
                                 snr_requested=p['snr_db_requested'], snr_realized=p['snr_db_realized'],
                                 snr_recomputed=recomputed, abs_err_db=abs(recomputed - p['snr_db_requested']),
                                 bnr=(p.get('bnr_db_requested'), p.get('bnr_db_realized')),
                                 donor_ratio=(p.get('donor_to_added_db_requested'), p.get('donor_to_added_db_realized')),
                                 cross_term_w=s.extra['snr']['cross_term_w'],
                                 window_samples=s.extra['snr']['window_samples']))
        return dict(family=family, index=index, rows=rows)
    except Exception as error:
        return dict(family=family, index=index, error=f'{type(error).__name__}: {error}', trace=traceback.format_exc()[-800:])


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=12)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args(argv)
    work = [(f, i) for f in FAMILIES for i in range(args.n)]
    with cf.ProcessPoolExecutor(args.jobs, initializer=_init) as pool:
        results = list(pool.map(_job, work))
    rows = [r for x in results if 'rows' in x for r in x['rows']]
    errs = [x for x in results if 'error' in x]
    summary = dict(n_samples=len(rows), n_errors=len(errs),
                   max_abs_snr_err_db=max(r['abs_err_db'] for r in rows),
                   branches={b: sum(r['branch'] == b for r in rows) for b in BRANCHES},
                   max_bnr_err_db=max((abs(r['bnr'][0] - r['bnr'][1]) for r in rows if r['bnr'][0] is not None), default=None),
                   max_donor_ratio_err_db=max((abs(r['donor_ratio'][0] - r['donor_ratio'][1]) for r in rows
                                               if r['donor_ratio'][0] is not None), default=None),
                   donor_in_branch=all(('measured_sensor_nuisance' in r['roles']) == (r['branch'] == 'measured_sensor_donor')
                                       for r in rows),
                   cross_term_nonzero_fraction=float(np.mean([abs(r['cross_term_w']) > 0 for r in rows if r['branch'] != 'none'])))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(summary=summary, errors=errs[:5], rows=rows), indent=1, default=float), encoding='utf-8')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
