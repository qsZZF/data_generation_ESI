"""Opt-in parameter sampling that widens G1 network/rest/ERP coverage around the presets.

The presets fix one spectrum, one spatial scale and networks [3, 5, 6], and every
``erp_network`` sample puts its primary response in the same map. This module draws
those settings per realization group (spatial choices) and per sample (temporal
choices) from documented ranges. It changes nothing unless called.

Ranges are plausibility bounds for adult scalp/source EEG, not fitted posteriors:
individual alpha frequency 8-12.5 Hz, aperiodic exponents roughly 1-2, alpha
strength from weak (eyes open) to strong (eyes closed), optional beta peak. The
calibrated presets lie inside every range. Sampled combinations are NOT covered by
the presets' measured-EEG comparisons.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import numpy as np

from .presets import NETWORK_PATH, PRESET_NAMES, make_g1_config

LIBRARIES = {
    'neuro_motifs': NETWORK_PATH,
    'class200': 'projected_source_priors/fsaverage5_20k/SIM_data/SIM_data_fsaverage5_20k_source_priors_signed_maxabs.npz',
}
VERSION = 2  # 2: erp_roi_power_ratio range 0.5-8 -> 2-32
# ('uniform'|'log', low, high) draws; integer pairs are inclusive counts; plain floats are probabilities.
RANGES = dict(
    # group level: spatial structure shared by every preset and variant of a realization group
    n_networks=(1, 4), n_erp_networks=(1, 3), network_fraction=('uniform', .1, .6),
    spatial_length_mm=('log', 12., 48.), lateralized_probability=.5, lateralization=('uniform', -.8, .8),
    rhythm_localized_probability=.6, n_rhythm_networks=(1, 2), rhythm_network_fraction=('uniform', .3, .8),
    erp_local_width_mm=('uniform', 20., 50.),
    # variant level: temporal and spectral settings of one sample
    temporal_exponent=('uniform', 1., 2.), alpha_hz=('uniform', 8., 12.5), alpha_width_hz=('uniform', .8, 2.5),
    alpha_power_ratio=('log', .03, 1.5), beta_probability=.5, beta_hz=('uniform', 14., 26.),
    beta_width_hz=('uniform', 2., 5.), beta_power_ratio=('log', .02, .3),
    erp_latency_s=('uniform', .06, .3), erp_width_s=('uniform', .03, .1),
    erp_component_interval_s=('uniform', .1, .3), erp_secondary_gain=('uniform', .05, .5),
    erp_roi_power_ratio=('log', 2., 32.), erp_latency_jitter_s=('uniform', 0., .03),
)
GROUP_KEYS = ('n_networks', 'n_erp_networks', 'network_fraction', 'spatial_length_mm', 'lateralized_probability',
              'lateralization', 'rhythm_localized_probability', 'n_rhythm_networks', 'rhythm_network_fraction',
              'erp_local_width_mm')


def resolve_ranges(ranges=None):
    """Merge overrides into RANGES and validate every entry."""
    resolved = deepcopy(RANGES)
    unknown = set(ranges or {}) - set(RANGES)
    if unknown:
        raise ValueError(f'Unknown diversity ranges: {sorted(unknown)}')
    resolved.update(deepcopy(ranges or {}))
    for key, value in resolved.items():
        if key.endswith('probability'):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
                raise ValueError(f'{key} must be a probability')
        elif key.startswith('n_'):
            if (not isinstance(value, (tuple, list)) or len(value) != 2 or any(isinstance(v, bool) or not isinstance(v, int) for v in value)
                    or not 1 <= value[0] <= value[1]):
                raise ValueError(f'{key} must be an inclusive positive integer pair')
            resolved[key] = tuple(value)
        else:
            if (not isinstance(value, (tuple, list)) or len(value) != 3 or value[0] not in ('uniform', 'log')
                    or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v) for v in value[1:])
                    or value[1] > value[2] or (value[0] == 'log' and value[1] <= 0)):
                raise ValueError(f'{key} must be (uniform|log, low, high)')
            resolved[key] = (value[0], float(value[1]), float(value[2]))
    if resolved['lateralization'][1] < -1 or resolved['lateralization'][2] > 1:
        raise ValueError('lateralization range must lie in [-1,1]')
    return resolved


def _draw(rng, spec):
    kind, low, high = spec
    value = rng.uniform(low, high) if kind == 'uniform' else np.exp(rng.uniform(np.log(low), np.log(high)))
    return float(value)


def _count(rng, pair, limit):
    low, high = pair[0], min(pair[1], limit)
    if low > high:
        raise ValueError('Network library has fewer maps than the minimum requested count')
    return int(rng.integers(low, high + 1))


def sample_group(rng, n_maps, ranges=None):
    """Spatial choices for one realization group; networks are ordered, primary first."""
    if isinstance(n_maps, bool) or not isinstance(n_maps, (int, np.integer)) or n_maps < 1:
        raise ValueError('n_maps must be a positive integer')
    r = resolve_ranges(ranges)
    count = _count(rng, r['n_networks'], n_maps)
    networks = [int(i) for i in rng.choice(n_maps, size=count, replace=False)]
    group = dict(network_indices=networks, n_erp_networks=_count(rng, r['n_erp_networks'], count),
                 network_fraction=_draw(rng, r['network_fraction']),
                 spatial_length_mm=_draw(rng, r['spatial_length_mm']),
                 erp_local_width_mm=_draw(rng, r['erp_local_width_mm']))
    if rng.random() < r['lateralized_probability']:
        group['network_lateralization'] = [_draw(rng, r['lateralization']) for _ in networks]
    if rng.random() < r['rhythm_localized_probability']:
        rhythm = _count(rng, r['n_rhythm_networks'], n_maps)
        group['rhythm_network_indices'] = [int(i) for i in rng.choice(n_maps, size=rhythm, replace=False)]
        group['rhythm_network_fraction'] = _draw(rng, r['rhythm_network_fraction'])
    return group


def sample_variant(rng, ranges=None):
    """Temporal/spectral choices for one sample (both rest and ERP keys are drawn, in a fixed order)."""
    r = resolve_ranges(ranges)
    variant = {key: _draw(rng, r[key]) for key in ('temporal_exponent', 'alpha_hz', 'alpha_width_hz', 'alpha_power_ratio')}
    beta = {key: _draw(rng, r[key]) for key in ('beta_hz', 'beta_width_hz', 'beta_power_ratio')}
    variant['beta_power_ratio'] = beta['beta_power_ratio'] if rng.random() < r['beta_probability'] else 0.
    if variant['beta_power_ratio']:
        variant.update(beta_hz=beta['beta_hz'], beta_width_hz=beta['beta_width_hz'])
    for key in ('erp_latency_s', 'erp_width_s', 'erp_component_interval_s', 'erp_secondary_gain',
                'erp_roi_power_ratio', 'erp_latency_jitter_s'):
        variant[key] = _draw(rng, r[key])
    return variant


def spectral_overrides(preset, group, variant):
    """Spectral settings for one preset from a group draw and a variant draw."""
    if preset not in PRESET_NAMES:
        raise ValueError(f'Unknown G1 preset {preset!r}; choose from {PRESET_NAMES}')
    spectral = {key: variant[key] for key in ('temporal_exponent', 'alpha_hz', 'alpha_width_hz',
                                              'alpha_power_ratio', 'beta_power_ratio')}
    spectral.update({key: variant[key] for key in ('beta_hz', 'beta_width_hz') if key in variant})
    spectral['spatial_length_mm'] = group['spatial_length_mm']
    if preset == 'rest_lbo':
        return spectral  # no network asset in this preset; only spectral/scale diversity applies
    networks = list(group['network_indices'])
    lateral = group.get('network_lateralization')
    if preset == 'erp_network':
        count = group['n_erp_networks']
        networks = networks[:count]
        lateral = None if lateral is None else lateral[:count]
        spectral.update({key: variant[key] for key in ('erp_latency_s', 'erp_width_s', 'erp_component_interval_s',
                                                       'erp_secondary_gain', 'erp_roi_power_ratio', 'erp_latency_jitter_s')},
                        erp_local_width_mm=group['erp_local_width_mm'], erp_polarity_mode='random')
    spectral.update(network_indices=networks, network_fraction=group['network_fraction'])
    if lateral is not None:
        spectral['network_lateralization'] = list(lateral)
    if 'rhythm_network_indices' in group:
        spectral.update(rhythm_network_indices=list(group['rhythm_network_indices']),
                        rhythm_network_fraction=group['rhythm_network_fraction'])
    return spectral


@lru_cache(maxsize=8)
def _library_size(path, size, mtime):
    with np.load(path, allow_pickle=False) as data:
        return int(data['source_prior_weights'].shape[1])


def library_size(path):
    resolved = Path(path).resolve()
    stat = resolved.stat()
    return _library_size(str(resolved), stat.st_size, stat.st_mtime_ns)


def library_path(library, resource_root=None):
    if library not in LIBRARIES:
        raise ValueError(f'Unknown network library {library!r}; choose from {sorted(LIBRARIES)}')
    root = Path(resource_root).resolve() if resource_root is not None else Path(__file__).resolve().parents[1]
    return str(root / LIBRARIES[library])


def make_diverse_g1_config(preset, *, seed, group_seed=None, library='neuro_motifs', resource_root=None,
                           ranges=None, n_maps=None, **overrides):
    """Preset config with sampled diversity; group_seed fixes spatial choices shared across samples.

    Explicit ``spectral`` overrides win over sampled values. ``random_seed`` defaults to ``seed``.
    """
    for name, value in (('seed', seed), ('group_seed', seed if group_seed is None else group_seed)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f'{name} must be a nonnegative integer')
    group_seed = seed if group_seed is None else group_seed
    supplied = deepcopy(overrides)
    explicit = supplied.pop('spectral', {})
    if not isinstance(explicit, dict):
        raise ValueError('spectral overrides must be a dictionary')
    network_path = explicit.get('network_path') or library_path(library, resource_root)
    if n_maps is None:
        n_maps = library_size(network_path)
    group = sample_group(np.random.default_rng([int(group_seed), 1]), n_maps, ranges)
    variant = sample_variant(np.random.default_rng([int(seed), 2]), ranges)
    spectral = spectral_overrides(preset, group, variant)
    if preset != 'rest_lbo':
        spectral['network_path'] = network_path
    spectral.update(explicit)
    supplied.setdefault('random_seed', int(seed))
    return make_g1_config(preset, resource_root=resource_root, spectral=spectral, **supplied)
