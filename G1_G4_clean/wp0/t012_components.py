"""T0.12 spectral decomposition: the aperiodic exponent of each component on its own, then of the sum.

Same views and filter as T0.11/T0.12. Per sample and dataset, the sensor median spectrum (2-40 Hz fit, 7-14 Hz
excluded) of:
  G-Compose: background, local, residual, clean total, production white noise (A1), noisy total (A1)
  G1:        foreground (event/target patches), rest of the source (G1 background), clean total, noise, noisy total
plus each component's share of sensor power, so the flat total can be traced to the component that dominates it.

    python -m wp0.t012_components --n 30
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import time
import traceback
import zlib

import numpy as np

from wp0.baseline_sims import COMPOSE_FAMILIES, DATASETS, SEED, SFREQ
from wp0.t012_noise import OUT, _bins, _init

COMPONENTS = dict(compose=('background', 'local', 'residual', 'clean', 'noise', 'noisy'),
                  G1=('foreground', 'g1_background', 'clean', 'noise', 'noisy'))


def _parts(family, index):
    from wp0.baseline_sims import _composer, _sources
    if family == 'G1':
        reference, total, snr_db, q, meta = _sources(family, index)
        return dict(foreground=reference, g1_background=total - reference, clean=total), reference, snr_db, q
    composer = _composer()
    out = composer.generate(SEED, index, family=family, dense=True)
    dn = out['dense']
    return (dict(background=dn['background'], local=dn['local'], residual=dn['residual'], clean=dn['total']),
            dn['total'], float(out['record']['params']['sensor_snr_db']), float(composer.cfg['sensor']['clip_quantile']))


def _job(job):
    family, index = job
    from stats.spectral import aperiodic_fit, psd
    from wp0 import contract as C
    from wp0.sim_preprocess import bandpass, view_operator
    from wp0.t012_noise import _STATE
    try:
        parts, reference, snr_db, q = _parts(family, index)
        rng = np.random.default_rng([SEED, index, zlib.crc32(family.encode())])
        rows = {}
        for d in DATASETS:
            subject = _STATE['views'][d][rng.integers(len(_STATE['views'][d]))]
            A, _ = view_operator(d, subject)
            sens = {k: A @ v for k, v in parts.items()}
            ref = A @ reference
            noise = rng.normal(size=ref.shape)
            noise -= noise.mean(0, keepdims=True)
            window = C.power_window(ref, q, within_support=False)
            noise *= np.sqrt(C.power(ref, window) / C.power(noise) / 10 ** (snr_db / 10))
            sens['noise'] = noise
            sens['noisy'] = sens['clean'] + noise
            total_power = C.power(bandpass(sens['noisy'], 'ongoing'))
            out = {}
            for k, x in sens.items():
                if not np.any(x):
                    continue
                y = bandpass(x, 'ongoing')
                f, p = psd(y, SFREQ)
                pm = np.median(p, axis=0)
                if not np.all(np.isfinite(pm)) or pm.max() <= 0:
                    continue
                exponent, _ = aperiodic_fit(f, pm)
                out[k] = dict(exponent=exponent, power_share=C.power(y) / total_power)
            rows[d] = out
        return dict(family=family, index=index, snr_db=snr_db, rows=rows)
    except Exception as error:
        return dict(family=family, index=index, error=f'{type(error).__name__}: {error}', trace=traceback.format_exc()[-600:])


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=30)
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args(argv)
    jobs = [(f, i) for f in ['G1', *COMPOSE_FAMILIES] for i in range(args.n)]
    t0 = time.time()
    with cf.ProcessPoolExecutor(args.jobs, initializer=_init) as pool:
        results = list(pool.map(_job, jobs, chunksize=2))
    (OUT / 'components.json').write_text(json.dumps(dict(seed=SEED, samples=results), default=float), encoding='utf-8')
    errors = [r for r in results if 'error' in r]
    print(f'{len(results) - len(errors)} ok, {len(errors)} errors, {time.time() - t0:.0f} s')
    for r in errors[:3]:
        print(r['family'], r['index'], r['error'], r['trace'][-300:])


if __name__ == '__main__':
    main()
