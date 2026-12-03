"""Process-parallel generation. Each worker builds its own Composer; jobs are (seed, index, family)."""
from __future__ import annotations

import multiprocessing
import os

import numpy as np

from .compose import Composer
from .config import load_config
from .diagnostics import electrode_angles, load_chanlocs, window_measures
from .storage import flatten_record, record_bytes

_STATE = {}


def _initialize(config_path, overrides):
    cfg = load_config(config_path, overrides)
    _STATE['composer'] = Composer(cfg)
    diag = cfg['diagnostics']
    _STATE['angles'] = electrode_angles(load_chanlocs(cfg['assets']['chanlocs']))
    _STATE['measure_args'] = dict(srate=cfg['sampling']['srate_hz'], band=diag['prior_predictive_band_hz'],
                                  n_eigen=diag['prior_predictive_eigen'], angles=_STATE['angles'],
                                  angle_bins=diag['prior_predictive_angle_bins_deg'],
                                  alpha_band=diag['prior_predictive_alpha_band_hz'],
                                  aperiodic_exclusion=diag['prior_predictive_aperiodic_exclusion_hz'])


def summarize(record, composer, measure_args):
    params = record['params']
    eeg = record['sensors'].get('eeg', {})
    return dict(
        family=record['family'], index=params['index'], n_slots=params.get('n_slots'),
        slots=[dict(sigma_mm=s['sigma_mm'], stratum=s['gain_stratum'], source=s['source']['source'],
                    rho=s.get('rho'), dominant_hz=s['dominant_hz']) for s in record['slots']],
        R_bl_db=params.get('R_bl_db'), R_bl_db_source=params.get('R_bl_db_source'),
        coupling=params.get('coupling', {}), scale_frequency=params.get('scale_frequency_coupling'),
        sensor_snr_db=params.get('sensor_snr_db'),
        realized_snr_db=params.get('eeg_realized_snr_db', _realized(eeg)),
        local_effective_snr_db=params.get('eeg_local_effective_snr_db'),
        observability=record['observability'], seconds=params['seconds'],
        bytes=record_bytes(record, composer.cfg['storage']),
        measures=window_measures(eeg['noisy'], **measure_args) if measure_args else None)


def _realized(sensors):
    if not sensors:
        return None
    noise = sensors['noisy'] - sensors['clean']
    return float(10 * np.log10(np.mean(sensors['clean'] ** 2) / np.mean(noise ** 2)))


def _summary_job(job):
    seed, index, family = job
    record = _STATE['composer'].generate(seed, index, family=family)['record']
    return summarize(record, _STATE['composer'], _STATE['measure_args'])


def _record_job(job):
    seed, index, family, want_dense = job
    composer = _STATE['composer']
    result = composer.generate(seed, index, family=family, dense=want_dense)
    flat = flatten_record(result['record'], composer.cfg['storage'])
    dense = result['dense']['total'].astype(np.float32) if want_dense else None
    return result['record'], flat, dense


def pool_map(function, jobs, *, config_path, overrides=None, workers=4, blas_threads=2):
    """Ordered results; BLAS threads per worker are fixed through the inherited environment."""
    saved = {key: os.environ.get(key) for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}
    for key in saved:
        os.environ[key] = str(blas_threads)
    try:
        context = multiprocessing.get_context('spawn')
        with context.Pool(workers, initializer=_initialize, initargs=(config_path, overrides)) as pool:
            return list(pool.imap(function, jobs, chunksize=1))
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def summary_job(job):
    return _summary_job(job)


def record_job(job):
    return _record_job(job)
