"""T1.05 check on real generator output (calibration subjects only): the 2 s baseline of every task path.

For each sample, generated once without and once with its baseline (same seeds), this verifies:
  window      the stored window, its components and parameters are identical with and without the baseline
  target      event / evoked_avg baselines contain no target_source; ongoing baselines contain the target
  mechanisms  attach_baseline's checks (same mechanisms and gains, 2 s, not looped, guard or recorded waiver)
  averaging   evoked_avg: baseline averaged over the same N; its power over the window's non-target power (≈ 1 when
              averaged like the window, ≈ N if it were a single trial)
  process     ongoing: paired baseline − window differences of the ongoing statistics; event: baseline power over
              the window interference power
  covariance  role (ongoing data, event / evoked_avg noise), model_usable, effective rank; oracle stays diagnostic

    python -m wp1.t105_baseline_check --n 10 --jobs 12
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
OUT = CODE_ROOT / 'reports' / 'wp1' / 't105_baseline_check.json'
DATASETS = ('gigadb', 'lemon', 'eegmmidb')
ONGOING_FAMILIES = ('G1', 'compose_full', 'compose_indep', 'background_only', 'local_only', 'sharp_background',
                    'irregular_local', 'inverted_scale')
EVENT_FAMILIES = ('G1', 'compose_full', 'local_only', 'irregular_local')
BRANCHES = ('simulated_brain', 'measured_sensor_donor', 'none')
ROUTES = ('donor_epoch_mean', 'simulated_trials', 'sensor_colored')
SEED = 20261129
VERSION = 't105-check'
_S = {}


def _init():
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    import copy
    import mne
    mne.set_log_level('ERROR')
    from Simulation_Common.artifact_residual import ArtifactBank
    from Simulation_Common.baseline import SIBLING_DURATION_S
    from Simulation_Common.evoked import EpochBank
    from Simulation_Common.tasks import DonorBank
    from Simulation_Compose.compose import Composer
    from Simulation_Compose.config import load_config
    from stats.real import subjects
    from wp1.ongoing_sims import calibrated_background, ongoing_overrides
    over = ongoing_overrides(calibrated_background())
    sib = copy.deepcopy(over)
    sib['sampling'] = {'duration_s': SIBLING_DURATION_S}
    _S['ongoing'] = (Composer(load_config(overrides=over)), Composer(load_config(overrides=sib), load_g1=False))
    _S['event'] = (Composer(load_config()), Composer(load_config(overrides={'sampling': {'duration_s': SIBLING_DURATION_S}}),
                                                      load_g1=False))
    _S['views'] = {d: subjects(d, splits=('calibration',)) for d in DATASETS}
    _S['donors'] = {d: DonorBank(d) for d in DATASETS}
    _S['artifacts'] = {d: ArtifactBank(d) for d in DATASETS}
    _S['epochs'] = EpochBank()


def _meta(s):
    """Everything about the window that must not depend on the baseline."""
    return dict(sensor=s.sensor, comps=[(c.component_id, c.role, c.gain, c.data) for c in s.components],
                params=json.dumps(s.extra.get('task_params'), sort_keys=True, default=str))


def _same(a, b):
    return (np.array_equal(a['sensor'], b['sensor']) and a['params'] == b['params'] and len(a['comps']) == len(b['comps'])
            and all(x[:3] == y[:3] and np.array_equal(x[3], y[3]) for x, y in zip(a['comps'], b['comps'])))


def _cov(s, leadfield):
    from Simulation_Common import baseline as B
    c = s.extra['covariance']
    o = B.oracle_covariance(s, leadfield)
    return dict(role=c['covariance_role'], model_usable=c['model_usable'], rank=c['effective_rank'],
                n_channels=int(c['matrix'].shape[0]), estimator=c['estimator'], regularization=c['regularization'],
                oracle_role=o['covariance_role'], oracle_usable=o['model_usable'])


def _power(x):
    return float(np.mean(np.asarray(x, np.float64) ** 2))


def _sources(task, family, index):
    """(window factory, baseline factory, pairing, info) for one parent; factories take the view id."""
    from Simulation_Common import adapters
    comp, sibling = _S[task]
    parent = f'{family}:{SEED}:{index}'
    if family == 'G1':
        ds = comp.g1
        if task == 'ongoing':                        # the recipes the ongoing runner uses (no event waveforms)
            from wp1.ongoing_sims import g1_ongoing_indices
            eligible = g1_ongoing_indices()
            pick = int(eligible[np.random.default_rng([SEED, 1]).permutation(len(eligible))[index]])
        else:
            pick = int(np.random.default_rng([SEED, 1]).permutation(len(ds))[index])
        sample, base = adapters.g1_replay_with_baseline(ds, pick)
        ref = ds[pick]
        same = all(np.array_equal(ref[k], sample[k]) for k in ref if isinstance(ref[k], np.ndarray))
        win = lambda vid: adapters.g1_components(sample, task, projection_id=vid, version=VERSION,
                                                 parent=f'G1:recipe{pick}', seed=pick)
        info = dict(recipe=pick, g1_outputs_unchanged=bool(same))
        if task == 'ongoing':                        # fresh realization of the same recipe (owner, 2026-11-29)
            fresh, detail = adapters.g1_fresh_realization(ds, pick, ref)
            info['fresh'] = detail
            bas = lambda vid: adapters.g1_components(fresh, task, projection_id=vid, version=VERSION,
                                                     parent=f'G1:recipe{pick}:fresh', seed=pick)
            return win, bas, 'fresh_realization', info
        bas = lambda vid: adapters.g1_baseline_components(base, task, projection_id=vid, version=VERSION,
                                                          parent=f'G1:recipe{pick}', seed=pick)
        return win, bas, 'g1_joint_background', info
    out = comp.generate(SEED, index, family=family, dense=True)
    sib = sibling.generate(SEED, index, family=family, dense=True)
    win = lambda vid: adapters.compose_components(out, task, projection_id=vid, version=VERSION, parent=parent, seed=index)
    bas = lambda vid: adapters.compose_baseline_components(out, sib, task, projection_id=vid, version=VERSION,
                                                           parent=parent, seed=index)
    return win, bas, 'sibling_realization', {}


def _ongoing_job(family, index):
    from Simulation_Common import tasks
    from stats import ongoing
    from wp0.sim_preprocess import bandpass, view_operator
    from wp1.ongoing_sims import _bins, _STATE
    _STATE.setdefault('bins', {})
    win, bas, pairing, info = _sources('ongoing', family, index)
    rows = []
    for d in DATASETS:
        pick = np.random.default_rng([SEED, index, zlib.crc32((family + d).encode())])
        subject = _S['views'][d][pick.integers(len(_S['views'][d]))]
        A, chans = view_operator(d, subject)
        view = dict(A=A, view_id=f'{d}:{subject}', montage=d, subject=subject, profile='ongoing')
        seeds = [SEED, index, zlib.crc32(family.encode()), zlib.crc32(d.encode())]
        kw = dict(view=view, sample_id=f'{family}:{index}:{d}', split='calibration', ancestors={}, index=index,
                  version=VERSION, artifact_bank=_S['artifacts'][d])
        plain = tasks.ongoing(win(view['view_id']), rng=np.random.default_rng(seeds), artifact_rng=np.random.default_rng(seeds + [6]), **kw)
        s = tasks.ongoing(win(view['view_id']), rng=np.random.default_rng(seeds), artifact_rng=np.random.default_rng(seeds + [6]),
                          baseline_sources=bas(view['view_id']), baseline_rng=np.random.default_rng(seeds + [5]),
                          baseline_pairing=pairing, covariance='oas', **kw)
        b = s.extra['baseline']
        bins = _bins(d, chans)
        mw = ongoing.window_measures(bandpass(s.sensor, 'ongoing'), 128.0, bins)
        mb = ongoing.window_measures(bandpass(b['sensor'], 'ongoing'), 128.0, bins)
        rows.append(dict(dataset=d, window_identical=_same(_meta(plain), _meta(s)), pairing=b['pairing'],
                         guard_s=b['guard_s'], guard_waiver=b['guard_waiver'] is not None,
                         target_in_baseline=any(c['role'] == 'target_source' for c in b['components']),
                         power_ratio=_power(b['sensor']) / _power(s.sensor),
                         stat_diff={k: float(mb[k] - mw[k]) for k in ongoing.STAT_NAMES},
                         stat_window={k: float(mw[k]) for k in ongoing.STAT_NAMES},
                         covariance=_cov(s, A)))
    return dict(task='ongoing', family=family, index=index, rows=rows, **info)


def _event_job(family, index):
    from Simulation_Common import tasks
    from Simulation_Common.roles import loss_target
    from wp0.sim_preprocess import view_operator
    win, bas, pairing, info = _sources('event', family, index)
    rows = []
    for d in DATASETS:
        pick = np.random.default_rng([SEED, index, zlib.crc32((family + d).encode()), 2])
        subject = _S['views'][d][pick.integers(len(_S['views'][d]))]
        A, _ = view_operator(d, subject)
        view = dict(A=A, view_id=f'{d}:{subject}', montage=d, subject=subject, profile='event_erd')
        for branch in BRANCHES:
            seeds = [SEED, index, zlib.crc32((family + d + branch).encode())]
            parts = []
            for _ in range(2):
                comps = win(view['view_id'])
                parts.append(([c for c in comps if c.role == 'target_source'],
                              [c for c in comps if c.role == 'simulated_brain_nuisance']))
            if not parts[0][0]:
                continue
            kw = dict(view=view, sample_id=f'{family}:{index}:{d}:{branch}', split='calibration', ancestors={},
                      index=index, version=VERSION, donor_bank=_S['donors'][d], branch=branch,
                      artifact_bank=_S['artifacts'][d])
            plain = tasks.event(*parts[0], rng=np.random.default_rng(seeds), artifact_rng=np.random.default_rng(seeds + [6]), **kw)
            nuis = [c for c in bas(view['view_id']) if c.component_id in {x.component_id for x in parts[1][1]}]
            s = tasks.event(*parts[1], rng=np.random.default_rng(seeds), artifact_rng=np.random.default_rng(seeds + [6]),
                            baseline_nuisance=nuis, baseline_rng=np.random.default_rng(seeds + [5]),
                            baseline_pairing=pairing, covariance='oas', **kw)
            b = s.extra['baseline']
            interference = s.sensor - A @ loss_target(s)
            rows.append(dict(dataset=d, branch=s.extra['task_params']['branch'],
                             window_identical=_same(_meta(plain), _meta(s)), pairing=b['pairing'],
                             guard_waiver=b['guard_waiver'] is not None,
                             target_in_baseline=any(c['role'] == 'target_source' for c in b['components']),
                             mechanisms=sorted(c['component_id'] for c in b['components']),
                             power_ratio=_power(b['sensor']) / _power(interference), covariance=_cov(s, A)))
    return dict(task='event', family=family, index=index, rows=rows, **info)


def _evoked_job(route, index):
    from Simulation_Common import evoked as E
    from wp0.sim_preprocess import view_operator
    subjects = sorted({k.split('/')[0] for k in _S['epochs'].data if k.endswith('/residuals')})
    subject = subjects[index % len(subjects)]
    A, _ = view_operator('ds000117', subject)
    view = dict(A=A, view_id=f'ds000117:{subject}', montage='ds000117', subject=subject, profile='evoked_avg')
    seeds = [SEED, index, zlib.crc32(route.encode())]
    n = int(np.random.default_rng(seeds + [1]).integers(20, 301))
    kw = dict(sample_id=f'evoked:{route}:{index}', split='calibration', ancestors={}, index=index, version=VERSION,
              epoch_bank=_S['epochs'], route=route, n_trials=n)
    plain, _ = E.generate(np.random.default_rng(seeds), _S['event'][0], view, **kw)
    s, trials = E.generate(np.random.default_rng(seeds), _S['event'][0], view, baseline_rng=np.random.default_rng(seeds + [5]),
                           covariance='oas', **kw)
    b = s.extra['baseline']
    noise = sum(s.sensor_component(c, A) for c in s.components
                if c.role != 'target_source' and c.component_id not in b['event_locked_excluded'])
    shared = (len(set(b['trials']['epoch_indices']) & set(s.extra['task_params']['epoch_indices']))
              if route == 'donor_epoch_mean' else None)
    return dict(task='evoked_avg', family=route, index=index,
                rows=[dict(dataset='ds000117', subject=subject, n_trials=n, baseline_n_trials=b['n_trials'],
                           window_identical=_same(_meta(plain), _meta(s)), pairing=b['pairing'],
                           target_in_baseline=any(c['role'] == 'target_source' for c in b['components']),
                           event_locked_excluded=b['event_locked_excluded'],
                           mechanisms=sorted(c['component_id'] for c in b['components']),
                           power_ratio=_power(b['sensor']) / _power(noise),
                           single_trial_power_over_baseline=float(np.mean([_power(x) for x in trials]) / _power(b['sensor'])),
                           epochs_shared_with_window=shared, covariance=_cov(s, A))])


def _job(job):
    task, family, index = job
    try:
        return dict(ongoing=_ongoing_job, event=_event_job, evoked_avg=_evoked_job)[task](family, index)
    except Exception as error:
        return dict(task=task, family=family, index=index, error=f'{type(error).__name__}: {error}',
                    trace=traceback.format_exc()[-1200:])


def _q(x):
    x = np.asarray([v for v in x if v is not None], float)
    return dict(n=int(x.size), median=float(np.median(x)), q05=float(np.quantile(x, .05)),
                q95=float(np.quantile(x, .95))) if x.size else None


def summarize(results):
    from stats import ongoing
    out = {}
    for task in ('ongoing', 'event', 'evoked_avg'):
        res = [r for r in results if r.get('task') == task]
        rows = [dict(row, family=r['family']) for r in res if 'rows' in r for row in r['rows']]
        expected_role = 'data' if task == 'ongoing' else 'noise'
        t = dict(n_parents=len(res), n_samples=len(rows), n_errors=sum('error' in r for r in res),
                 window_identical=all(x['window_identical'] for x in rows),
                 target_in_baseline=sorted({x['target_in_baseline'] for x in rows}),
                 covariance_role_ok=all(x['covariance']['role'] == expected_role and x['covariance']['model_usable']
                                        and x['covariance']['oracle_role'] == 'oracle_diagnostic'
                                        and not x['covariance']['oracle_usable'] for x in rows),
                 covariance_rank=_q([x['covariance']['rank'] / (x['covariance']['n_channels'] - 1) for x in rows]),
                 pairings={p: sum(x['pairing'] == p for x in rows) for p in sorted({x['pairing'] for x in rows})},
                 power_ratio={f: _q([x['power_ratio'] for x in rows if x['family'] == f])
                              for f in sorted({x['family'] for x in rows})})
        if task == 'ongoing':
            g1 = [r for r in res if r.get('family') == 'G1' and 'rows' in r]
            t['g1_outputs_unchanged'] = all(r['g1_outputs_unchanged'] for r in g1)
            for group, fams in (('compose', [f for f in ONGOING_FAMILIES if f != 'G1']), ('G1', ['G1'])):
                sel = [x for x in rows if x['family'] in fams]
                t[f'stat_diff_{group}'] = {}
                for k in ongoing.STAT_NAMES:
                    w = np.array([x['stat_window'][k] for x in sel], float)
                    iqr = float(np.subtract(*np.nanquantile(w, [.75, .25]))) if sel else np.nan
                    dif = np.array([x['stat_diff'][k] for x in sel], float)
                    t[f'stat_diff_{group}'][k] = dict(median_diff_over_window_iqr=float(np.nanmedian(dif) / iqr) if iqr else None,
                                                      median_abs_diff_over_window_iqr=float(np.nanmedian(np.abs(dif)) / iqr) if iqr else None)
        if task == 'event':
            t['power_ratio_by_branch'] = {b: _q([x['power_ratio'] for x in rows if x['branch'] == b]) for b in BRANCHES}
        if task == 'evoked_avg':
            t['n_trials_match'] = all(x['n_trials'] == x['baseline_n_trials'] for x in rows)
            t['epochs_shared_with_window'] = max((x['epochs_shared_with_window'] or 0) for x in rows) if rows else None
            t['single_trial_power_over_baseline_over_n'] = _q([x['single_trial_power_over_baseline'] / x['n_trials']
                                                                for x in rows])
            t['power_ratio_by_route'] = {r: _q([x['power_ratio'] for x in rows if x['family'] == r]) for r in ROUTES}
        out[task] = t
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=10, help='parents per family / route')
    parser.add_argument('--jobs', type=int, default=12)
    args = parser.parse_args(argv)
    work = ([('ongoing', f, i) for f in ONGOING_FAMILIES for i in range(args.n)]
            + [('event', f, i) for f in EVENT_FAMILIES for i in range(args.n)]
            + [('evoked_avg', r, i) for r in ROUTES for i in range(args.n)])
    with cf.ProcessPoolExecutor(args.jobs, initializer=_init) as pool:
        results = list(pool.map(_job, work))
    summary = summarize(results)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(summary=summary, errors=[r for r in results if 'error' in r][:10], results=results),
                              indent=1, default=float), encoding='utf-8')
    print(json.dumps(summary, indent=1, default=float))


if __name__ == '__main__':
    main()
