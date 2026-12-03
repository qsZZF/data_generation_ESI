"""T0.12 diagnosis: the T0.11 baseline under six noise conditions, plus a filtering check.

Same 8 families, same sample indices (seed 2026) and the same observation views as T0.11 (random calibration
subject per dataset, kept channels, bridged groups averaged, average reference, 1-45 Hz, no ICA). Only the
sensor-side nuisance changes:

  A1 production: iid white, active_rms, the generator's requested SNR (legacy power window)
  A2 clean: no nuisance at all
  A3 simulated brain background (G-Compose `background` ranges, LBO field) through the view's leadfield at the
     requested SNR, plus iid white instrument noise at −20 dB re the brain signal (target + background)
  A4 measured donor: a good 2 s window of the view subject's own cleaned recording (calibration split),
     added in sensor space at the requested SNR
  A5 = A3 with the background aperiodic exponent range shifted by +0.4      (sensitivity, not a config change)
  A6 = A3 with alpha height 5-15 dB and alpha probability 0.9               (sensitivity, not a config change)

A3, A5 and A6 share the background random stream, so they differ only by the changed parameter. SNR scaling
uses the production rule in every condition: P(reference, W) / P(nuisance) = 10^(SNR/10), with W the legacy
active window of the generator's reference.

Filtering check: 20 samples per G-Compose family generated at 10 s (G1 recipes are fixed at 2 s), conditions
A1 and A3; "long" = filter 10 s then crop the middle 2 s (as the real data), "short" = crop the middle 2 s
then filter with reflect padding (as T0.11).

T0.11 drew the view subject and white noise from a seed containing Python's per-process `hash(family)`, which
is randomized per interpreter, so T0.11 draws cannot be reproduced exactly. This run uses a stable CRC32 of the
family name; A1 is therefore a statistically equivalent re-draw of T0.11, not a bit-identical one.

    python -m wp0.t012_noise --n 100 --jobs 8
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import json
import os
import time
import traceback
import zlib
from pathlib import Path

import numpy as np

from wp0.baseline_sims import COMPOSE_FAMILIES, DATASETS, SEED, SFREQ

CODE_ROOT = Path(__file__).resolve().parents[1]
ESI_ROOT = CODE_ROOT.parents[1]
OUT = ESI_ROOT / 'Dataset' / 'RealEEG' / 'stats_cache' / 't012'
CONDITIONS = ('A1', 'A2', 'A3', 'A4', 'A5', 'A6')
INSTRUMENT_DB = -20.0
DONOR_WINDOWS = 24
FILTER_CHECK_N = 20
FILTER_CHECK_S = 10.0
_STATE = {}


def crc(text):
    return zlib.crc32(str(text).encode())


# ---------------------------------------------------------------------------------------------- donor bank
def build_donor_bank(n_windows=DONOR_WINDOWS):
    """Good 2 s windows of every selected calibration subject (cleaned, 1-45 Hz, average reference)."""
    from stats.real import DIRS, REAL, subjects
    from wp0.sim_preprocess import subject_channels
    OUT.mkdir(parents=True, exist_ok=True)
    n = int(2 * SFREQ)
    for d in DATASETS:
        path = OUT / f'donor_{d}.npz'
        if path.exists():
            continue
        bank = {}
        for s in subjects(d, splits=('calibration',)):
            folder = REAL / DIRS[d] / 'derivatives' / 'wp0_128hz' / s
            files = [folder / 'run01.npz', folder / 'run02.npz'] if d == 'eegmmidb' else sorted(folder.glob('*.npz'))
            segments = []
            for f in files:
                with np.load(f) as z:
                    if [str(c) for c in z['ch_names']] != list(subject_channels(d)[s]):
                        raise ValueError(f'{d} {s}: derivative channels differ from the view')
                    x = z['data']
                    segments += [x[:, a:a + n] for a, g in zip(z['window_start'], z['window_good'])
                                 if g and a + n <= x.shape[1]]
            rng = np.random.default_rng([SEED, crc(d), crc(s)])
            pick = rng.choice(len(segments), min(n_windows, len(segments)), replace=False)
            bank[s] = np.stack([segments[i] for i in pick]).astype(np.float32)
        np.savez_compressed(path, **bank)
        print(f'donor bank {d}: {len(bank)} calibration subjects', flush=True)


# ------------------------------------------------------------------------------------------------- workers
def _init():
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    import mne
    mne.set_log_level('ERROR')
    from stats.real import subjects
    from wp0 import baseline_sims
    baseline_sims._init()
    _STATE['views'] = {d: subjects(d, splits=('calibration',)) for d in DATASETS}
    _STATE['donors'] = {d: dict(np.load(OUT / f'donor_{d}.npz')) for d in DATASETS}
    base = baseline_sims._composer().cfg
    a5 = copy.deepcopy(base)
    a5['background']['temporal_alpha'] = [v + 0.4 for v in base['background']['temporal_alpha']]
    a6 = copy.deepcopy(base)
    a6['background']['alpha_peak'].update(height_db=[5.0, 15.0], probability=0.9)
    _STATE['bg_cfg'] = dict(A3=base, A5=a5, A6=a6)


def _composer10():
    if 'c10' not in _STATE:
        from Simulation_Compose.compose import Composer
        from Simulation_Compose.config import load_config
        from wp0 import baseline_sims
        c2 = baseline_sims._composer()
        _STATE['c10'] = Composer(load_config(overrides={'sampling': {'duration_s': FILTER_CHECK_S}}),
                                 geometry=c2.geometry, leadfields=c2.raw_leadfields, library=c2.library, load_g1=False)
    return _STATE['c10']


def background_sources(composer, family, index, n_t):
    """Brain-background nuisance fields (vertices × time) for A3, A5, A6 from one shared random stream."""
    from Simulation_Compose.fields import draw_lbo_background
    out = {}
    for key, cfg in _STATE['bg_cfg'].items():
        rng = np.random.default_rng([SEED, index, crc(family), 3])
        params, factors = draw_lbo_background(rng, composer.geometry, cfg, n_t, composer.srate)
        record = dict(background=dict(kind='lbo', gain=1.0, **factors), params=params)
        out[key] = (composer.background_dense(record), dict(
            temporal_alpha=params['temporal_alpha'], alpha_present=params['alpha_present'],
            alpha_height_db=params.get('alpha_height_db'), beta=params['beta'], ell0_mm=params['ell0_mm']))
    return out


def _bins(dataset, chans):
    from stats import ongoing
    from wp0.baseline_sims import _lib_path
    key = (dataset, chans)
    if key not in _STATE.setdefault('bins', {}):
        with np.load(_lib_path(dataset)) as z:
            pos = dict(zip([str(c) for c in z['ch_names']], z['ch_pos_head']))
        _STATE['bins'][key] = ongoing.distance_bins(np.array([pos[c] for c in chans]))
    return _STATE['bins'][key]


def _nuisances(clean, ref, q, snr_db, bg_sensor, donor, rng_white, rng_inst):
    """Sensor-side signal for each condition (before filtering)."""
    from wp0 import contract as C
    window = C.power_window(ref, q, within_support=False)
    target = C.power(ref, window)

    def at_snr(n):
        n = n - n.mean(0, keepdims=True)
        if not np.any(n):                     # no donor in the filtering check
            return n
        return n * np.sqrt(target / C.power(n) / 10 ** (snr_db / 10))

    white = rng_white.normal(size=clean.shape)
    inst = rng_inst.normal(size=clean.shape)
    inst -= inst.mean(0, keepdims=True)
    out = dict(A1=clean + at_snr(white), A2=clean.copy(), A4=clean + at_snr(donor))
    for key in ('A3', 'A5', 'A6'):
        brain = clean + at_snr(bg_sensor[key])
        out[key] = brain + inst * np.sqrt(C.power(brain) / C.power(inst) * 10 ** (INSTRUMENT_DB / 10))
    return out


def _job(job):
    family, index = job
    from stats import ongoing
    from wp0.baseline_sims import _composer, _sources
    from wp0.sim_preprocess import bandpass, view_operator
    try:
        t0 = time.time()
        reference, total, snr_db, q, meta = _sources(family, index)
        composer = _composer()
        backgrounds = background_sources(composer, family, index, total.shape[1])
        rng = np.random.default_rng([SEED, index, crc(family)])
        rows = {}
        for d in DATASETS:
            subject = _STATE['views'][d][rng.integers(len(_STATE['views'][d]))]
            A, chans = view_operator(d, subject)
            bank = _STATE['donors'][d][subject]
            donor = bank[np.random.default_rng([SEED, index, crc(family), 4, crc(d)]).integers(len(bank))].astype(float)
            signals = _nuisances(A @ total, A @ reference, q, snr_db, {k: A @ v[0] for k, v in backgrounds.items()},
                                 donor, rng, np.random.default_rng([SEED, index, crc(family), 5, crc(d)]))
            bins = _bins(d, chans)
            rows[d] = dict(subject_view=subject, stats={
                c: [ongoing.window_measures(bandpass(signals[c], 'ongoing'), SFREQ, bins)[k] for k in ongoing.STAT_NAMES]
                for c in CONDITIONS})
        return dict(family=family, index=index, snr_db=snr_db, seconds=time.time() - t0, rows=rows,
                    background={k: v[1] for k, v in backgrounds.items()}, **meta)
    except Exception as error:
        return dict(family=family, index=index, error=f'{type(error).__name__}: {error}', trace=traceback.format_exc()[-800:])


def _filter_job(job):
    family, index = job
    from stats import ongoing
    from wp0.sim_preprocess import bandpass, view_operator
    try:
        composer = _composer10()
        out = composer.generate(SEED, index, family=family, dense=True)
        total = out['dense']['total']
        snr_db, q = float(out['record']['params']['sensor_snr_db']), float(composer.cfg['sensor']['clip_quantile'])
        backgrounds = background_sources(composer, family, index, total.shape[1])
        rng = np.random.default_rng([SEED, index, crc(family), 6])
        n = int(2 * SFREQ)
        mid = slice((total.shape[1] - n) // 2, (total.shape[1] - n) // 2 + n)
        rows = {}
        for d in DATASETS:
            subject = _STATE['views'][d][rng.integers(len(_STATE['views'][d]))]
            A, chans = view_operator(d, subject)
            clean = A @ total
            signals = _nuisances(clean, clean, q, snr_db, {k: A @ v[0] for k, v in backgrounds.items()},
                                 np.zeros_like(clean), rng, np.random.default_rng([SEED, index, crc(family), 7, crc(d)]))
            bins = _bins(d, chans)
            rows[d] = {}
            for c in ('A1', 'A3'):
                long_ = ongoing.window_measures(bandpass(signals[c], 'ongoing')[:, mid], SFREQ, bins)
                short = ongoing.window_measures(bandpass(signals[c][:, mid], 'ongoing'), SFREQ, bins)
                rows[d][c] = dict(long=[long_[k] for k in ongoing.STAT_NAMES], short=[short[k] for k in ongoing.STAT_NAMES])
        return dict(family=family, index=index, rows=rows)
    except Exception as error:
        return dict(family=family, index=index, error=f'{type(error).__name__}: {error}', trace=traceback.format_exc()[-800:])


def _run(pool, fn, jobs, label):
    results = []
    for k, r in enumerate(pool.map(fn, jobs, chunksize=2)):
        results.append(r)
        if (k + 1) % 50 == 0 or k + 1 == len(jobs):
            print(f'{label} {k + 1}/{len(jobs)} errors {sum("error" in x for x in results)}', flush=True)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=100)
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--families', nargs='+', default=['G1', *COMPOSE_FAMILIES])
    parser.add_argument('--skip-filter-check', action='store_true')
    args = parser.parse_args(argv)
    from stats import ongoing
    build_donor_bank()
    jobs = [(f, i) for f in args.families for i in range(args.n)]
    with cf.ProcessPoolExecutor(args.jobs, initializer=_init) as pool:
        results = _run(pool, _job, jobs, 'conditions')
        (OUT / 'samples.json').write_text(json.dumps(dict(
            stat_names=list(ongoing.STAT_NAMES), seed=SEED, conditions=list(CONDITIONS), instrument_db=INSTRUMENT_DB,
            samples=results), default=float), encoding='utf-8')
        if not args.skip_filter_check:
            fjobs = [(f, i) for f in COMPOSE_FAMILIES if f in args.families for i in range(FILTER_CHECK_N)]
            fres = _run(pool, _filter_job, fjobs, 'filter-check')
            (OUT / 'filter_check.json').write_text(json.dumps(dict(
                stat_names=list(ongoing.STAT_NAMES), seconds=FILTER_CHECK_S, samples=fres), default=float), encoding='utf-8')
    errors = [r for r in results if 'error' in r]
    print(f'{len(results) - len(errors)} samples ok, {len(errors)} errors')
    for r in errors[:5]:
        print(r['family'], r['index'], r['error'], r.get('trace', '')[-300:])


if __name__ == '__main__':
    main()
