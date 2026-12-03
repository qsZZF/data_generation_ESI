"""Background fields: LBO Gaussian random field (4.2) and sharp Voronoi field (sharp_background).

Sources are per-vertex activity; no area weighting is applied when generating.
The LBO field is x_b(t) = sum_j phi_j sqrt(P(lambda_j)) c_j(t) with
P(lambda) = (1 + lambda/lambda0)^-beta and lambda0 = (2 pi / ell0)^2 (mm^-2).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .timecourses import aperiodic_amplitude, alpha_scale, bump_amplitude, spectral_process


def spatial_spectrum(eigenvalues, beta, ell0_mm):
    lambda0 = (2 * np.pi / ell0_mm) ** 2
    return (1.0 + np.maximum(eigenvalues, 0.0) / lambda0) ** (-beta)


def draw_temporal_parameters(rng, cfg):
    bg = cfg['background']
    params = dict(temporal_alpha=float(rng.uniform(*bg['temporal_alpha'])))
    peak = bg['alpha_peak']
    params['alpha_present'] = bool(rng.random() < peak['probability'])
    if params['alpha_present']:
        params.update(alpha_frequency_hz=float(rng.uniform(*peak['frequency_hz'])),
                      alpha_height_db=float(rng.uniform(*peak['height_db'])),
                      alpha_width_hz=float(peak['width_hz']))
    slow = bg['slow_modulation']
    params['slow_modulation'] = bool(slow['enabled'] and rng.random() < slow['probability'])
    if params['slow_modulation']:
        params.update(slow_period_s=float(rng.uniform(*slow['period_s'])),
                      slow_depth=float(rng.uniform(*slow['depth'])),
                      slow_phase=float(rng.uniform(0, 2 * np.pi)))
    return params


def temporal_amplitudes(params, n_times, srate, cfg):
    aperiodic = aperiodic_amplitude(n_times, srate, params['temporal_alpha'], cfg['background']['low_frequency_hz'])
    if not params['alpha_present']:
        return aperiodic, None, 0.0
    bump = bump_amplitude(n_times, srate, params['alpha_frequency_hz'], params['alpha_width_hz'])
    gain = alpha_scale(n_times, srate, aperiodic, bump, params['alpha_frequency_hz'], params['alpha_height_db'])
    return aperiodic, bump, gain


def slow_modulation(params, n_times, srate):
    if not params.get('slow_modulation'):
        return np.ones(n_times)
    t = np.arange(n_times) / srate
    return 1.0 + params['slow_depth'] * np.sin(2 * np.pi * t / params['slow_period_s'] + params['slow_phase'])


def draw_lbo_background(rng, geometry, cfg, n_times, srate):
    """Return parameters and LBO-domain factors (float64; caller quantizes for storage)."""
    if cfg['background']['hemispheres_correlated']:
        raise NotImplementedError('Correlated hemispheres are not implemented (open question 8)')
    bg = cfg['background']
    params = dict(beta=float(rng.uniform(*bg['beta'])),
                  ell0_mm=float(np.exp(rng.uniform(*np.log(bg['ell0_mm'])))))
    params.update(draw_temporal_parameters(rng, cfg))
    sqrt_p = np.sqrt(spatial_spectrum(geometry.eigenvalues, params['beta'], params['ell0_mm']))
    aperiodic, bump, gain = temporal_amplitudes(params, n_times, srate, cfg)
    n_modes = len(sqrt_p)
    factors = dict(coeff=sqrt_p[:, None] * spectral_process(rng, n_modes, aperiodic, n_times))
    if bump is not None:
        factors['alpha_coeff'] = gain * sqrt_p[:, None] * spectral_process(rng, n_modes, bump, n_times)
        factors['alpha_topography_coeff'] = sqrt_p * rng.standard_normal(n_modes)
    return params, factors


def alpha_topography(geometry, topography_coeff):
    """Nonnegative per-vertex alpha amplitude |Phi a|, mean square 1 over cortex."""
    field = np.abs(geometry.phi @ topography_coeff)
    scale = np.sqrt(np.mean(field[geometry.mask] ** 2))
    return field / scale


def draw_voronoi_background(rng, geometry, cfg, n_times, srate):
    n_regions = int(rng.integers(cfg['voronoi']['n_regions'][0], cfg['voronoi']['n_regions'][1] + 1))
    n_left = int(rng.integers(1, n_regions))
    seeds = []
    for hemi, count in ((0, n_left), (1, n_regions - n_left)):
        candidates = geometry.cortex_index[geometry.hemisphere[geometry.cortex_index] == hemi]
        seeds.extend(rng.choice(candidates, count, replace=False).tolist())
    params = dict(n_regions=n_regions, voronoi_seeds=[int(s) for s in seeds])
    params.update(draw_temporal_parameters(rng, cfg))
    aperiodic, bump, gain = temporal_amplitudes(params, n_times, srate, cfg)
    series = spectral_process(rng, n_regions, aperiodic, n_times)
    if bump is not None:
        series = series + gain * spectral_process(rng, n_regions, bump, n_times)
    return params, dict(region_timecourses=series)


def voronoi_assignment(geometry, seeds):
    """Nearest seed on the fsaverage sphere within the same hemisphere; -1 on the medial wall."""
    seeds = np.asarray(seeds)
    sphere = geometry.data['sphere'] / np.linalg.norm(geometry.data['sphere'], axis=1, keepdims=True)
    assignment = -np.ones(geometry.n_vertices, np.int64)
    for hemi in range(2):
        own = np.flatnonzero(geometry.hemisphere[seeds] == hemi)
        vertices = geometry.cortex_index[geometry.hemisphere[geometry.cortex_index] == hemi]
        _, nearest = cKDTree(sphere[seeds[own]]).query(sphere[vertices])
        assignment[vertices] = own[nearest]
    return assignment
