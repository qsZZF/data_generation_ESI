"""Generator outputs → role-labelled source components (T1.01). Generators are not modified.

The adapters only split what a generator already returns into components and attach roles from
roles.default.yaml; sensor-side components are added by the task paths (`tasks.py`).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from .roles import Component

ROLES_CONFIG = Path(__file__).with_name('roles.default.yaml')


@lru_cache(maxsize=4)
def role_table(path=str(ROLES_CONFIG)):
    cfg = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if cfg.get('schema') != 'esi-roles-v1':
        raise ValueError('unsupported roles config')
    return cfg


def _component(name, role, data, *, version, parent, seed, projection_id, requested=None, applied=None):
    return Component(component_id=name, role=role, domain='source', data=np.asarray(data, np.float64),
                     generator_version=version, parent_record_id=parent, seed=int(seed), units='relative',
                     projection_id=projection_id, requested=requested or {}, applied=applied or {})


def compose_components(output, task, *, projection_id, version, parent, seed):
    """G-Compose `generate(..., dense=True)` output → background / local / residual components."""
    table = role_table()['compose']
    dense = output['dense']
    params = output['record']['params']
    out = []
    for name in ('background', 'local', 'residual'):
        x = dense[name]
        if not np.any(x):
            continue
        applied = {}
        if name == 'background':
            applied = {k: params.get(k) for k in ('temporal_alpha', 'alpha_present', 'alpha_height_db', 'beta', 'ell0_mm')
                       if k in params}
        if name == 'residual':
            applied = dict(std=output['record']['residual']['std'])
        out.append(_component(f'compose_{name}', table[name][task], x, version=version, parent=parent, seed=seed,
                              projection_id=projection_id, applied=applied))
    return out


def g1_components(sample, task, *, projection_id, version, parent, seed):
    """G1 replay sample → foreground (event patches) and the rest of the source (G1 background)."""
    table = role_table()['g1']
    fg = np.asarray(sample['source_foreground'], np.float64)
    bg = np.asarray(sample['source_total'], np.float64) - fg
    out = [_component('g1_foreground', table['foreground'][task], fg, version=version, parent=parent, seed=seed,
                      projection_id=projection_id)]
    if np.any(bg):
        out.append(_component('g1_background', table['background'][task], bg, version=version, parent=parent,
                              seed=seed, projection_id=projection_id))
    return out


# ------------------------------------------------------------------------------------------- baselines (T1.05)
# Record fields G-Compose measures on the realization (not drawn), and slot fields that carry its timing.
COMPOSE_REALIZED = {'R_bl_db_source', 'R_bl_db_sensor_realized', 'eeg_local_effective_snr_db', 'eeg_realized_snr_db',
                    'seconds', 'eeg_noise_gain', 'config_sha256'}
SLOT_DRAWN = ('centre', 'indices', 'weights', 'sigma0_mm', 'sigma_eps', 'sigma_mm', 'rho', 'freq_v', 'shape', 'sign',
              'gain', 'gain_stratum', 'extent_bin_planned', 'depth_sulc', 'erd_indices', 'erd_weights')
# With scale-frequency coupling (rho set; T2.06 Gaussian copula, Simulation_Compose.slots.copula_sigma) sigma depends
# on the dominant frequency measured on the slot's own time-course segment, so the footprint is a realized quantity
# there; its drawn inputs (centre, sigma score eps, rho, the PIT jitter v) must still match.
SLOT_COUPLED_REALIZED = ('indices', 'weights', 'sigma_mm', 'erd_indices', 'erd_weights')
SHAPE_COUPLED_REALIZED = ('lobe_centres',)          # lobe offsets are multiples of sigma
SLOT_SOURCE_DRAWN = ('source', 'recording', 'region', 'clip', 'label')


def _same(a, b):
    try:
        return bool(np.array_equal(np.asarray(a), np.asarray(b)))
    except (TypeError, ValueError):
        return a == b


def compose_sibling_check(output, sibling):
    """Raise unless the sibling realization drew every parameter of the window's realization (same footprints,
    library rows, field and temporal parameters); only realized quantities and timing may differ."""
    # nested records (coupling, T2.06) carry realized measures too: drop keys naming 'realized' at every level
    drawn = lambda v: {k: drawn(x) for k, x in v.items() if 'realized' not in k} if isinstance(v, dict) else v
    pa, pb = output['record']['params'], sibling['record']['params']
    bad = [k for k in set(pa) | set(pb) if k not in COMPOSE_REALIZED and 'realized' not in k
           and not _same(drawn(pa.get(k)), drawn(pb.get(k)))]
    sa, sb = output['record']['slots'], sibling['record']['slots']
    if len(sa) != len(sb):
        bad.append('n_slots')
    for i, (x, y) in enumerate(zip(sa, sb)):
        coupled = x.get('rho') is not None
        drawn = [k for k in SLOT_DRAWN if not (coupled and k in SLOT_COUPLED_REALIZED) and k != 'shape']
        bad += [f'slot{i}.{k}' for k in drawn if not _same(x.get(k), y.get(k))]
        sx, sy = ({k: v for k, v in (z.get('shape') or {}).items() if not (coupled and k in SHAPE_COUPLED_REALIZED)}
                  for z in (x, y))
        if set(sx) != set(sy) or any(not _same(sx[k], sy[k]) for k in sx):
            bad.append(f'slot{i}.shape')
        xs, ys = x.get('source') or {}, y.get('source') or {}
        bad += [f'slot{i}.source.{k}' for k in SLOT_SOURCE_DRAWN if str(xs.get(k)) != str(ys.get(k))]
    if bad:
        raise ValueError(f'sibling realization differs in drawn parameters: {sorted(bad)[:8]}')


def compose_baseline_components(output, sibling, task, *, projection_id, version, parent, seed, n_baseline=256):
    """Baseline source components from the 4.5 s sibling realization: its first 2 s, same component names and roles
    as `compose_components(output, ...)`."""
    compose_sibling_check(output, sibling)
    crop = dict(dense={k: np.asarray(v)[:, :n_baseline] for k, v in sibling['dense'].items()}, record=sibling['record'])
    window_names = {c.component_id for c in compose_components(output, task, projection_id=projection_id,
                                                                version=version, parent=parent, seed=seed)}
    out = [c for c in compose_components(crop, task, projection_id=projection_id, version=version,
                                         parent=parent + ':baseline', seed=seed) if c.component_id in window_names]
    if {c.component_id for c in out} != window_names:
        raise ValueError('sibling baseline is missing a component the window has')
    return out


def g1_replay_with_baseline(dataset, index):
    """G1 recipe replay exactly as `RecipeDataset.__getitem__`, also asking G1 for its source components, which
    include the baseline background (the outputs are unchanged; tests/test_wp1_baseline_paths.py)."""
    config, row = dataset.recipe(index)
    parts = {}
    sample = dataset.simulator.generate_sample(config, compute_diagnostics=False, noise_reader=dataset.noise_reader,
                                               source_components=parts)
    sample['manifest'].update(recipe_schema=dataset.manifest['schema'], support_id=row['support_id'], split=row['split'],
                              difficulty=row['difficulty'], variant_index=row['variant_index'],
                              temporal_group=row['temporal_group'], spatial_profile=row['spatial_profile'])
    if 'baseline_background_coarse' not in parts:
        return sample, None
    return sample, parts['baseline_background_coarse'] + parts['baseline_background_residual']


def g1_baseline_components(baseline_source, task, *, projection_id, version, parent, seed):
    """G1's baseline background as the baseline counterpart of `g1_components(...)`'s g1_background (same role).
    G1 generates no foreground there, so for ongoing the foreground is reported missing by the caller."""
    if baseline_source is None:      # no G1 background: nothing to pair (an ongoing baseline then fails its target check)
        return []
    table = role_table()['g1']
    return [_component('g1_background', table['background'][task], baseline_source, version=version,
                       parent=parent + ':baseline', seed=seed, projection_id=projection_id)]


# G1 ongoing baseline: a fresh realization of the same recipe (owner, 2026-11-29). Only the waveform, background and
# sensor random streams change (rhythm phases and envelopes, burst timing, background field, sensor noise); the
# support, patch gains, waveform parameters, SNR settings and every other recipe field stay as they are. The G1
# manifest of the fresh draw must equal the window's except for these realized quantities and seeds:
G1_FRESH_STREAMS = ('waveform', 'background', 'sensor')
G1_REALIZED_KEYS = {
    'baseline.seed', 'baseline.shared_noise_gain', 'clean_sensor_power', 'noise_sensor_power', 'source_background_power',
    'effective_target_active_snr_db', 'effective_target_active_window_snr_db', 'effective_target_event_snr_db',
    'effective_target_global_snr_db', 'effective_target_snr_db', 'event_sensor_snr_db', 'realized_sensor_snr_db',
    'realized_sensor_snr_reference_db', 'realized_source_snr_db', 'whole_mesh_snr_vs_total_background_db',
    'target_activity_threshold', 'target_activity_samples', 'local_source_snr_region.local_contrast_db',
    'local_source_snr_region.whole_mesh_snr_db', 'local_source_snr_region.active_samples', 'noise_covariance_info.shrinkage',
    'source_background_metadata.shared_source_background_gain', 'source_background_metadata.spectral_seed',
    'source_background_metadata.multiscale_metadata.settings.seed', 'source_background_metadata.multiscale_metadata.spatial.seed',
}
G1_REALIZED_PREFIXES = ('component_seeds.', 'quality.metrics.', 'source_background_metadata.multiscale_metadata.mixing.',
                        'source_background_metadata.multiscale_metadata.spatial.max_mass_')
G1_BASELINE_TAG = 20261129


def _flat_manifest(d, prefix=''):
    import json
    if isinstance(d, dict):
        for k, v in d.items():
            yield from _flat_manifest(v, f'{prefix}{k}.')
    elif isinstance(d, list) and d and all(isinstance(x, dict) for x in d):
        for i, v in enumerate(d):
            yield from _flat_manifest(v, f'{prefix}[{i}].')
    else:
        yield prefix[:-1], json.dumps(d, default=str, sort_keys=True)


def g1_fresh_realization(dataset, index, window_sample):
    """A fresh G1 realization of recipe `index` for the ongoing baseline (see G1_FRESH_STREAMS). Raises when the
    recipe has no background (refused, owner 2026-11-29) or when anything but realized quantities differs."""
    import dataclasses
    config, _ = dataset.recipe(index)
    if config.source_background_type is None:
        raise ValueError('G1 recipe without a background: no ongoing baseline (refused)')
    if config.component_seeds is None:
        raise ValueError('G1 recipe without component seeds: its random streams cannot be changed separately')
    seeds = dict(config.component_seeds)
    state = np.random.SeedSequence([G1_BASELINE_TAG, *(seeds[k] for k in G1_FRESH_STREAMS)]).generate_state(3)
    seeds.update({k: int(v) for k, v in zip(G1_FRESH_STREAMS, state)})
    fresh = dataset.simulator.generate_sample(dataclasses.replace(config, component_seeds=seeds), compute_diagnostics=False,
                                              noise_reader=dataset.noise_reader)
    for key in ('recipe_schema', 'support_id', 'split', 'difficulty', 'variant_index', 'temporal_group', 'spatial_profile'):
        if key in window_sample['manifest']:                 # recipe-row fields RecipeDataset adds (fixed per row)
            fresh['manifest'][key] = window_sample['manifest'][key]
    a, b = dict(_flat_manifest(window_sample['manifest'])), dict(_flat_manifest(fresh['manifest']))
    bad = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k) and k not in G1_REALIZED_KEYS
                 and not k.startswith(G1_REALIZED_PREFIXES))
    support = [np.flatnonzero(np.abs(np.asarray(x['source_foreground'])).sum(1)) for x in (window_sample, fresh)]
    if not np.array_equal(*support):
        bad.append('foreground support')
    if bad:
        raise ValueError(f'fresh G1 realization differs in more than its random streams: {bad[:8]}')
    return fresh, dict(streams_changed=list(G1_FRESH_STREAMS), seeds={k: seeds[k] for k in G1_FRESH_STREAMS})
