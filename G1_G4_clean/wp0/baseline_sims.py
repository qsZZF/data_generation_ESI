"""T0.11 current-version baseline, step 1: simulated windows through the real observation views.

For every sample of a family, the generator's own source arrays are projected through the view of a random
calibration subject of each ongoing dataset (kept channels, bridged groups averaged, average reference). Then
the generator's own production noise rule is applied on that view (iid white, active_rms), and the 1-45 Hz
filter. No ICA. Each family/dataset pair yields one row of ongoing statistics per sample. A sample is the
simulated statistical unit (independent ancestor).

    python -m wp0.baseline_sims --n 80 --jobs 8
    python -m wp0.baseline_sims --n 1000 --out baseline_P0_v2      # P0 baseline at v2 sample size

Seeds: T0.11 (`baseline_P0`) mixed Python's per-process `hash(family)` into the view/noise seed, which is
randomized per interpreter; those draws cannot be replayed. Since 2026-11-25 the seed uses a stable CRC32 of
the family name, so indices 0-99 equal condition A1 of T0.12 (`wp0.t012_noise`).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import time
import traceback
import zlib
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
ESI_ROOT = CODE_ROOT.parents[1]
OUT = ESI_ROOT / 'Dataset' / 'RealEEG' / 'stats_cache' / 'baseline_P0'
DATASETS = ('gigadb', 'lemon', 'eegmmidb')
COMPOSE_FAMILIES = ('compose_full', 'compose_indep', 'background_only', 'local_only', 'sharp_background',
                    'irregular_local', 'inverted_scale')
SEED = 2026
SFREQ = 128.0
_STATE = {}


def _init():
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    import mne
    mne.set_log_level('ERROR')
    from stats.real import subjects
    _STATE['views'] = {d: subjects(d, splits=('calibration',)) for d in DATASETS}


def _composer():
    if 'composer' not in _STATE:
        from Simulation_Compose.compose import Composer
        from Simulation_Compose.config import load_config
        _STATE['composer'] = Composer(load_config())
    return _STATE['composer']


def _g1():
    if 'g1' not in _STATE:
        from Simulation_G1.g1_simulation_core import G1SourceSimulator
        from Simulation_G1.training_recipes import RecipeDataset
        from Simulation_G2.g2_simulation_core import load_brainstorm_cortex, load_brainstorm_leadfield
        anatomy = ESI_ROOT / 'Dataset' / 'Anatomy'
        L = load_brainstorm_leadfield(str(anatomy / 'Gain_20k_FS.mat'), 20484)
        sim = G1SourceSimulator.from_brainstorm_cortex(L, load_brainstorm_cortex(str(anatomy / 'Cortex_FS_20k.mat')))
        from Simulation_Common.g1_guard import install                  # T1.11
        install(sim)
        _STATE['g1'] = RecipeDataset(CODE_ROOT / 'generated_simulation_dataset' / 'compose_cache' / 'G1_recipes', sim, split=None)
    return _STATE['g1']


def _sources(family, index):
    """(target-for-SNR source, total source, requested SNR dB, quantile, meta) in the generator's own terms."""
    if family == 'G1':
        recipes = _g1()
        rng = np.random.default_rng([SEED, 1])
        pick = rng.permutation(len(recipes))[index]
        s = recipes[int(pick)]
        m = s['manifest']
        fg, total = np.asarray(s['source_foreground'], float), np.asarray(s['source_total'], float)
        reference = fg if m.get('sensor_snr_reference') == 'foreground' else total
        q = float(m.get('sensor_snr_clip_quantile', .95))
        fams = [w[0] if isinstance(w, list) else str(w) for w in (m.get('waveform_params') or [])]
        return reference, total, float(m['sensor_snr_db']), q, dict(recipe=int(pick), waveforms=sorted(set(fams)))
    composer = _composer()
    out = composer.generate(SEED, index, family=family, dense=True)
    total = out['dense']['total']
    return total, total, float(out['record']['params']['sensor_snr_db']), float(composer.cfg['sensor']['clip_quantile']), {}


def _job(job):
    family, index = job
    from stats import ongoing
    from wp0 import contract as C
    from wp0.sim_preprocess import bandpass, view_operator
    try:
        t0 = time.time()
        reference, total, snr_db, q, meta = _sources(family, index)
        rng = np.random.default_rng([SEED, index, zlib.crc32(family.encode())])
        rows = {}
        for d in DATASETS:
            subject = _STATE['views'][d][rng.integers(len(_STATE['views'][d]))]
            A, chans = view_operator(d, subject)
            clean, ref = A @ total, A @ reference
            noise = rng.normal(size=clean.shape)
            noise -= noise.mean(0, keepdims=True)
            window = C.power_window(ref, q, within_support=False)          # production (legacy) rule
            noise *= np.sqrt(C.power(ref, window) / C.power(noise) / 10 ** (snr_db / 10))
            y = bandpass(clean + noise, 'ongoing')
            with np.load(_lib_path(d)) as z:
                pos = dict(zip([str(c) for c in z['ch_names']], z['ch_pos_head']))
            bins = ongoing.distance_bins(np.array([pos[c] for c in chans]))
            m = ongoing.window_measures(y, SFREQ, bins)
            rows[d] = dict(subject_view=subject, stats=[m[k] for k in ongoing.STAT_NAMES])
        return dict(family=family, index=index, snr_db=snr_db, seconds=time.time() - t0, rows=rows, **meta)
    except Exception as error:
        return dict(family=family, index=index, error=f'{type(error).__name__}: {error}', trace=traceback.format_exc()[-800:])


def _lib_path(dataset):
    from RealEEG import leadfield as lf
    return lf.LIBRARY / f'{dataset}.npz'


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=80)
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--families', nargs='+', default=['G1', *COMPOSE_FAMILIES])
    parser.add_argument('--out', default='baseline_P0', help='folder name under stats_cache')
    args = parser.parse_args(argv)
    out = OUT.parent / args.out
    if out == OUT and (OUT / 'samples.json').exists():
        raise SystemExit('baseline_P0/samples.json is the frozen T0.11 record; pass --out')
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(f, i) for f in args.families for i in range(args.n)]
    results = []
    with cf.ProcessPoolExecutor(args.jobs, initializer=_init) as pool:
        for k, r in enumerate(pool.map(_job, jobs, chunksize=2)):
            results.append(r)
            if (k + 1) % 50 == 0:
                print(f'{k + 1}/{len(jobs)} errors {sum("error" in x for x in results)}', flush=True)
    from stats import ongoing
    (out / 'samples.json').write_text(json.dumps(dict(stat_names=list(ongoing.STAT_NAMES), seed=SEED,
                                                      samples=results), default=float), encoding='utf-8')
    errors = [r for r in results if 'error' in r]
    print(f'{len(results) - len(errors)} samples ok, {len(errors)} errors')
    for r in errors[:5]:
        print(r['family'], r['index'], r['error'])


if __name__ == '__main__':
    main()
