"""Build configuration-only G1 datasets and replay indexed recipes on demand.

Production: python -m Simulation_G1.training_recipes --config
Simulation_G1/training_recipe.production.json. JSON path_root is relative to the
config file; resource paths (including basis/network paths inside referenced
settings JSON) resolve against that root. Explicit CLI options override defaults.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, OrderedDict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import scipy

from .g1_simulation_core import (G1SimulationConfig, G1ScenarioSampler, G1SourceSimulator,
                                GLOBAL_BACKGROUND_MODES, MIN_LOCAL_SOURCE_SNR_DB, SOURCE_SNR_MODES)

SCHEMA = "g1-recipes-v4"
LEGACY_SCHEMA = "g1-recipes-v1"
RESOURCE_SCHEMA = "g1-recipes-v2"
STREAMS = ("spatial", "waveform", "gain", "background", "sensor")
PROFILES = ("uniform", "decay", "diffuse", "contract", "pulse")
# label, fraction, possible source counts, area range(cm2), sensor SNR, local source SNR, seed spacing(mm)
# Local source SNR, used only by source_snr_mode='local_active': area-weighted power on the patch
# supports during active samples, patches vs the spectral_rest background. Never below
# MIN_LOCAL_SOURCE_SNR_DB (5 dB). Not used in production: calibrating a whole-cortex background on the
# patch buries the patch at the sensors (DATA_GENERATION_PLAN.md section 2.3).
LEVELS = (
    ("easy", .20, (1, 1, 1, 2, 2), (.5, 4.), (15., 30.), (15., 25.), 30.),
    ("medium", .35, (2, 3, 4), (.5, 8.), (5., 20.), (10., 20.), 25.),
    ("hard", .35, (3, 4, 5, 6), (.25, 12.), (-5., 10.), (6., 14.), 20.),
    ("extreme", .10, (4, 5, 6, 7, 8), (.25, 20.), (-10., 5.), (5., 10.), 15.),
)
# Whole-cortex SNR ranges of the legacy 'global' mode (whole-epoch mean power).
WHOLE_CORTEX_SNR = {"easy": (35., 50.), "medium": (25., 40.), "hard": (18., 30.), "extreme": (10., 22.)}
# source_snr_mode='summed_active' (production since 2026-11-17: area-summed active-window power,
# patches vs whole cortex). 5 dB below WHOLE_CORTEX_SNR (2026-11-17) so the source background stays
# visible near the patches; extreme sits on the 5 dB floor. See DATA_GENERATION_PLAN.md section 2.3.
SUMMED_ACTIVE_SNR = {"easy": (30., 45.), "medium": (20., 35.), "hard": (13., 25.), "extreme": (5., 17.)}


def _seed(root, *keys):
    return int(np.random.SeedSequence([root, *keys]).generate_state(1)[0])


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b""):
            result.update(chunk)
    return result.hexdigest()


def _array_hash(*arrays):
    result = hashlib.sha256()
    for value in arrays:
        value = np.ascontiguousarray(value)
        result.update(str((value.shape, value.dtype.str)).encode())
        result.update(value.tobytes())
    return result.hexdigest()


def asset_identity(simulator):
    conn = simulator.vert_conn
    identity = {"mesh_sha256": _array_hash(simulator.vertices, simulator.faces, conn.indptr, conn.indices, conn.data),
            "leadfield_sha256": _array_hash(simulator.leadfield),
            "n_vertices": simulator.n_sources, "n_sensors": simulator.n_sensors,
            "cortex_mask_sha256": simulator.cortex_mask_metadata['sha256'],
            "coordinate_scale_to_mm": simulator.coord_to_mm}
    if getattr(simulator, 'channel_names', None) is not None:
        identity['channel_names'] = list(simulator.channel_names)
    return identity


def generator_identity():
    folder = Path(__file__).resolve().parent
    return {"files": {name: _digest(folder/name) for name in
                      ("g1_simulation_core.py", "spatial.py", "training_recipes.py", "noise_covariance.py",
                       "geometry.py", "spectral.py", "cortical.py", "geodesic.py",
                       "amplitude.py", "observability.py", "multiscale.py", "real_noise.py", "sample_io.py", "quality.py",
                       "presets.py", "network_erp.py", "wx_pilot.py", "wx_partitioned.py", "network_recipes.py",
                       "diversity.py")},
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}


def _counts(total, fractions):
    raw = np.asarray(fractions)*total
    counts = np.floor(raw).astype(int)
    for index in np.argsort(-(raw-counts), kind="stable")[:total-int(counts.sum())]:
        counts[index] += 1
    return counts


def _write_rows(path, rows):
    offsets = []
    with path.open("xb") as handle:
        for row in rows:
            offsets.append(handle.tell())
            handle.write((_json(row)+"\n").encode("utf-8"))
    index_path = path.with_suffix(".offsets.npy")
    np.save(index_path, np.asarray(offsets, dtype=np.int64), allow_pickle=False)
    return {"file": path.name, "index": index_path.name, "count": len(offsets),
            "sha256": _digest(path), "index_sha256": _digest(index_path)}


# Per-variant jitter inside a temporal group: amplitude is multiplied by exp(U(-a, a)) and event
# latencies move by U(-f, f) of the window, so grouped samples are related but not identical.
TEMPORAL_JITTER = dict(log_amplitude=.2, latency_fraction=.05)


def _variant(support, index, base, dataset_seed, families, global_background_modes=None):
    # Five profile variants share one temporal design (families, arrangement, connectivity, coupling,
    # source SNR) but not one realization: each variant gets its own stochastic seeds, patch gains
    # and a small jitter of amplitude, event timing and carrier phase.
    group = index//len(PROFILES)
    root = _seed(dataset_seed, support["index"], group, 23)
    rng = np.random.default_rng(root)
    variant_seed = _seed(dataset_seed, support["index"], index, 31)
    temporal_rng = np.random.default_rng(_seed(variant_seed, 7))
    sampler = G1ScenarioSampler(random_seed=_seed(root, 1))
    level = next(item for item in LEVELS if item[0] == support["difficulty"])
    count = len(support["seed_vertices"])
    family = families[(support["index"]+group) % len(families)]
    arrangement = ("same_family", "mixed", "synchronous", "mixed")[group % 4] if count > 1 else "single"
    kinds = [family]*count if arrangement != "mixed" else [families[(families.index(family)+i) % len(families)] for i in range(count)]
    waveforms = [sampler._sample_waveform(kind) for kind in kinds]
    t0, t1 = base["time_window"]
    duration = t1-t0
    event_times = []
    for kind, params in waveforms:
        # One shift per waveform keeps the shape of a multi-component ERP; events stay in [.2, .7] of the window.
        shift = float(temporal_rng.uniform(-TEMPORAL_JITTER["latency_fraction"], TEMPORAL_JITTER["latency_fraction"])*duration)
        params["amplitude"] = float(params.get("amplitude", 1.)*np.exp(temporal_rng.uniform(
            -TEMPORAL_JITTER["log_amplitude"], TEMPORAL_JITTER["log_amplitude"])))
        if kind == "erp":
            for component in params["components"]:
                component["latency_s"] = float(t0+rng.uniform(.25, .65)*duration+shift)
                event_times.append(component["latency_s"]-t0)
        elif kind == "spike":
            params["latency_s"] = float(t0+rng.uniform(.25, .65)*duration+shift)
            event_times.append(params["latency_s"]-t0)
        elif kind == "ersp":
            params["base_phase_rad"] = float(temporal_rng.uniform(0., 2*np.pi))
            if params["modulation"]["type"] != "ampmod":
                params["modulation"]["latency_s"] = float(t0+rng.uniform(.25, .65)*duration+shift)
                event_times.append(params["modulation"]["latency_s"]-t0)
    mode = "independent"
    coupling = 0.
    if arrangement == "synchronous":
        mode = "synchronous"
        waveforms = [waveforms[0]]*count
    elif count > 1 and level[0] != "easy":
        mode = ("independent", "correlated", "causal")[(support["index"]+group) % 3]
        if mode == "correlated":
            coupling = float(rng.uniform(.2, .85))
        elif mode == "causal":
            coupling = rng.uniform(-.15, .15, count*count).tolist()
    profile = PROFILES[index % len(PROFILES)]
    decays = rng.uniform(5., 25., count).tolist()
    if profile == "uniform":
        decays = [0.]*count
    transition = float(rng.uniform(.15, .45)*duration)
    center = float(np.median(event_times)) if event_times else .5*duration
    start = float(np.clip(center-transition/2, 0., duration-transition))
    noise_rng = np.random.default_rng(variant_seed)
    background_enabled = bool(rng.integers(6))
    background_settings = base.get('source_background_spectral', {})
    bg_type = 'spectral_rest' if background_settings and background_enabled else None
    snr_mode = base.get('source_snr_mode', 'global')
    source_snr_range = {'local_active': level[5], 'summed_active': SUMMED_ACTIVE_SNR[level[0]]}.get(
        snr_mode, WHOLE_CORTEX_SNR[level[0]])
    config = dict(
        sample_id=f"g1_{support['support_id'][:16]}_{index:03d}",
        random_seed=variant_seed,
        component_seeds={name: _seed(root if name == "spatial" else variant_seed, stream)
                         for stream, name in enumerate(STREAMS)},
        patch_gains=[1.]*count if arrangement == "synchronous" else temporal_rng.uniform(.9, 1.1, count).tolist(),
        decay_mm=decays, waveform_params=waveforms, connectivity_mode=mode, coupling=coupling,
        spatial=dict(mode="static" if profile in {"uniform", "decay"} else profile,
                     area_threshold_cm2=None, hop_threshold=None, start_s=start, duration_s=transition),
        source_background_type=bg_type,
        source_background_spectral=background_settings if bg_type == 'spectral_rest' else {},
        source_snr_db=None if bg_type is None else float(rng.uniform(*source_snr_range)),
        sensor_noise_type='iid_white',
        sensor_snr_db=float(noise_rng.uniform(*level[4])),
    )
    config["component_seeds"]["sensor"] = _seed(variant_seed, 4)
    if bg_type == 'spectral_rest' and snr_mode != 'global':
        # The smooth global field binds to source_snr_db; only its mode count is stored ({} = off).
        config["source_global_background"] = (dict(n_modes=int(global_background_modes))
                                              if global_background_modes else {})
    if base.get('amplitude_mode') == 'physical':
        config['sensor_snr_db'] = None
    return dict(support_index=support["index"], support_id=support["support_id"], split=support["split"],
                difficulty=support["difficulty"], variant_index=index, temporal_group=group,
                spatial_profile=profile, waveform_arrangement=arrangement, config=config)


def _registered_noise_options(path, simulator, *, srate, duration_s, required_splits, amplitude, baseline_duration_s=2.):
    """Inspect registry metadata only; raw sensor recordings stay on disk."""
    from .real_noise import load_noise_registry
    channels = getattr(simulator, 'channel_names', None)
    if channels is None:
        raise ValueError('Registered recipe noise requires explicit simulator channel_names')
    path = Path(path).resolve()
    checksum = _digest(path)
    manifest = load_noise_registry(path)
    if _digest(path) != checksum:
        raise ValueError('Noise registry checksum changed while building recipes')
    compatible = {split: [] for split in required_splits}
    # The recipe baseline is two seconds; neither resampling nor tiling is implicit.
    minimum_samples = int(round((baseline_duration_s + duration_s)*srate))
    physical = amplitude.get('amplitude_mode') == 'physical'
    if physical:
        from .amplitude import normalize_sensor_units
        dummy = np.ones((len(channels), 1))
        _, expected_dimensions = normalize_sensor_units(dummy, amplitude['sensor_units'])
    for record in manifest['records']:
        if (record['split'] in compatible and record['fs_hz'] == srate
                and record['reference'] == 'average'
                and set(record['channel_names']) == set(channels)
                and record['shape'][1] >= minimum_samples):
            units = [record['sensor_units'][record['channel_names'].index(name)] for name in channels]
            if physical:
                _, dimensions = normalize_sensor_units(dummy, units)
                if dimensions != expected_dimensions:
                    continue
            elif len(set(units)) != 1:
                # Relative global-RMS calibration cannot pool V/uV or EEG/MEG rows.
                continue
            compatible[record['split']].append(record)
    for split, records in compatible.items():
        if not records:
            raise ValueError(f'No compatible measured-noise records for {split}: check rate, channels, reference, units and length')
        records.sort(key=lambda record: record['record_id'])
    return dict(path=str(path), sha256=checksum), compatible


def build_recipe_dataset(simulator, output_dir, *, n_supports=25000, variants_per_support=32,
                         eval_variants_per_support=16, seed=42, srate=256., duration_s=2.,
                         shard_size=4096, sensor_noise_peak_ratio=1., resource_paths=None,
                         source_background_spectral=None, covariance_estimator='empirical',
                         patch_geometry='geodesic', amplitude_settings=None, record_observability=False,
                         real_noise_registry=None, allow_combined_real_source_background=False,
                         source_background_multiscale=None, sensor_snr_mode='active_rms', baseline_duration_s=2.,
                         source_snr_mode='summed_active', global_background_modes=0):
    """Write recipes only; no source signals, sensor arrays or PSDs are computed.

    source_snr_mode='summed_active' (default) sets the spectral_rest background by area-summed
    active-window power, patches vs the whole cortex, with the SUMMED_ACTIVE_SNR ranges;
    'local_active' calibrates it on the patch supports with the LEVELS ranges; 'global' is the
    legacy whole-epoch mean. In the two active-window modes, global_background_modes>0 also adds a
    smooth whole-cortex field from that many low LBO modes to every background-enabled recipe,
    bound to the same source SNR (0 or None disables it). The legacy global mode never adds it.
    """
    if source_snr_mode not in SOURCE_SNR_MODES:
        raise ValueError(f'source_snr_mode must be one of {SOURCE_SNR_MODES}')
    floors = {'local_active': min(level[5][0] for level in LEVELS),
              'summed_active': min(low for low, _ in SUMMED_ACTIVE_SNR.values())}
    if floors.get(source_snr_mode, np.inf) < MIN_LOCAL_SOURCE_SNR_DB:
        raise ValueError(f'{source_snr_mode} source SNR ranges must stay >= {MIN_LOCAL_SOURCE_SNR_DB} dB')
    if global_background_modes is not None and (isinstance(global_background_modes, bool)
            or not isinstance(global_background_modes, int) or global_background_modes < 0):
        raise ValueError('global_background_modes must be a nonnegative integer or None')
    for name, value in (("n_supports", n_supports), ("variants_per_support", variants_per_support),
                        ("eval_variants_per_support", eval_variants_per_support), ("shard_size", shard_size)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not np.isfinite(srate) or srate < 100 or not np.isfinite(duration_s) or duration_s < 1:
        raise ValueError("The current waveform plan requires srate>=100 and duration_s>=1")
    if not np.isclose(srate*duration_s, round(srate*duration_s)):
        raise ValueError("duration_s must contain whole samples")
    if sensor_noise_peak_ratio is not None and (not np.isfinite(sensor_noise_peak_ratio) or sensor_noise_peak_ratio <= 0):
        raise ValueError("sensor_noise_peak_ratio must be positive or None")
    if covariance_estimator not in ('empirical', 'oas'):
        raise ValueError('covariance_estimator must be empirical or oas')
    if sensor_snr_mode not in ('active_rms', 'global_rms', 'robust_global_rms'):
        raise ValueError('Unsupported sensor_snr_mode')
    background_settings = dict(source_background_spectral or {})
    if source_background_multiscale is not None and not isinstance(source_background_multiscale, dict):
        raise ValueError('source_background_multiscale must be a dictionary')
    multiscale_settings = dict(source_background_multiscale or {})
    if multiscale_settings and not background_settings:
        raise ValueError('Multiscale recipe backgrounds require source_background_spectral')
    if multiscale_settings:
        from .spectral import validate_multiscale_settings
        validate_multiscale_settings(multiscale_settings)
    if not isinstance(allow_combined_real_source_background, bool):
        raise ValueError('allow_combined_real_source_background must be Boolean')
    amplitude = dict(amplitude_settings or {})
    allowed_amplitude = {'amplitude_mode', 'foreground_peak_am', 'leadfield_source_unit', 'sensor_units', 'sensor_noise_std'}
    if set(amplitude) - allowed_amplitude:
        raise ValueError('Unknown amplitude setting')
    physical = amplitude.get('amplitude_mode') == 'physical'
    check = G1SimulationConfig(**amplitude, patch_geometry=patch_geometry, record_observability=record_observability,
        srate=srate, baseline_duration_s=baseline_duration_s,
        normalize_source=not physical, sensor_snr_db=None if physical else 10.,
        sensor_noise_peak_ratio=None if physical else sensor_noise_peak_ratio)
    check.validate_recipe()
    if background_settings:
        if not background_settings.get('basis_path'):
            raise ValueError('Spectral recipe backgrounds require basis_path')
        for asset in ('basis', 'network'):
            if background_settings.get(asset + '_path'):
                path = Path(background_settings[asset + '_path']).resolve()
                digest = _digest(path)
                if background_settings.get(asset + '_sha256', digest) != digest:
                    raise ValueError('Background asset checksum differs from requested recipe')
                background_settings[asset + '_path'] = str(path)
                background_settings[asset + '_sha256'] = digest
    split_counts = _counts(n_supports, [.8, .1, .1])
    noise_identity, noise_records = None, None
    if real_noise_registry is not None:
        if physical:
            requested_std = amplitude.get('sensor_noise_std')
            if requested_std is None or not np.any(np.asarray(requested_std) > 0):
                raise ValueError('Registered physical noise requires positive sensor_noise_std in at least one channel')
            units = amplitude['sensor_units']
            if not isinstance(units, str) and len(set(units)) != 1:
                raise ValueError('Average-referenced physical recipes require identical destination sensor units')
        noise_identity, noise_records = _registered_noise_options(real_noise_registry, simulator,
            srate=float(srate), duration_s=float(duration_s),
            required_splits=[split for split, count in zip(('train', 'val', 'test'), split_counts) if count],
            amplitude=amplitude, baseline_duration_s=baseline_duration_s)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    generator_version = generator_identity()
    snapshot = output/"generator_snapshot"/"Simulation_G1"
    snapshot.mkdir(parents=True)
    for name in generator_version["files"]:
        (snapshot/name).write_bytes((Path(__file__).resolve().parent/name).read_bytes())
    assets = asset_identity(simulator)
    base = asdict(G1SimulationConfig(srate=float(srate), time_window=(0., float(duration_s)),
        baseline_duration_s=float(baseline_duration_s),
        source_space_id=assets["mesh_sha256"], leadfield_id=assets["leadfield_sha256"],
        sensor_snr_mode=sensor_snr_mode, sensor_noise_peak_ratio=sensor_noise_peak_ratio,
        covariance_estimator=covariance_estimator, patch_geometry=patch_geometry,
        record_observability=record_observability, **amplitude,
        normalize_source=not physical, roi_normalization='rms', source_snr_mode=source_snr_mode))
    if physical:
        base.update(sensor_noise_peak_ratio=None, sensor_snr_db=None)
    base['source_background_spectral'] = background_settings
    if noise_identity is not None:
        base.update(real_noise_registry=noise_identity['path'],
                    allow_combined_real_source_background=allow_combined_real_source_background)
    splits = np.repeat(["train", "val", "test"], split_counts)
    np.random.default_rng(_seed(seed, 0)).shuffle(splits)
    levels = []
    for label in ("train", "val", "test"):
        indices = np.flatnonzero(splits == label)
        names = np.repeat([item[0] for item in LEVELS], _counts(len(indices), [item[1] for item in LEVELS]))
        np.random.default_rng(_seed(seed, 1, len(levels))).shuffle(names)
        levels.extend(zip(indices.tolist(), names.tolist()))
    difficulty = dict(levels)
    supports, seen = [], set()
    for index in range(n_supports):
        level = next(item for item in LEVELS if item[0] == difficulty[index])
        for attempt in range(32):
            geometry_seed = _seed(seed, index, attempt, 17)
            rng = np.random.default_rng(geometry_seed)
            count = int(rng.choice(level[2]))
            areas = (100*np.exp(rng.uniform(np.log(level[3][0]), np.log(level[3][1]), count))).tolist()
            geometry = G1SimulationConfig(n_patch=count, patch_area_mm2=areas, decay_mm=0.,
                min_seed_distance_mm=level[6], random_seed=geometry_seed, patch_geometry=patch_geometry)
            try:
                centers, patches, _ = simulator._resolve_spatial_patches(geometry, rng)
            except RuntimeError:
                continue
            identity = dict(mesh=assets["mesh_sha256"], vertices=sorted(sorted(p.tolist()) for p in patches))
            support_id = hashlib.sha256(_json(identity).encode()).hexdigest()
            if support_id in seen:
                continue
            seen.add(support_id)
            supports.append(dict(index=index, support_id=support_id, split=str(splits[index]),
                difficulty=level[0], spatial_seed=geometry_seed,
                seed_vertices=centers.tolist(), patch_vertices=[p.tolist() for p in patches],
                patch_area_mm2=areas, min_seed_distance_mm=level[6],
                actual_area_mm2=[float(simulator.vertex_area_coord2[p].sum()*simulator.coord_to_mm**2) for p in patches]))
            break
        else:
            raise RuntimeError(f"Could not sample unique disjoint support {index}; reduce area/count or use a larger mesh")
    support_record = _write_rows(output/"supports.jsonl", supports)
    families = G1ScenarioSampler().waveforms
    batch, shards, total = [], [], 0
    split_indices = {label: [] for label in ("train", "val", "test")}
    counts = {name: Counter() for name in ("split", "difficulty", "source_count", "spatial_profile", "waveform_family", "connectivity_mode")}
    for support in supports:
        count = variants_per_support if support["split"] == "train" else eval_variants_per_support
        for variant_index in range(count):
            row = _variant(support, variant_index, base, seed, families, global_background_modes)
            if row['config']['source_background_type'] == 'spectral_rest' and multiscale_settings:
                row['config']['source_background_multiscale'] = multiscale_settings
            if noise_records is not None:
                records = noise_records[support['split']]
                noise_rng = np.random.default_rng(_seed(seed, support['index'], variant_index, 53))
                record = records[int(noise_rng.integers(len(records)))]
                row['config'].update(sensor_noise_type='real', real_noise_record_id=record['record_id'],
                                     real_noise_split=support['split'])
                row['real_noise'] = {key: record[key] for key in
                    ('record_id', 'noise_role', 'parent_group_id', 'parent_data_group_ids', 'record_sha256')}
                if (record['noise_role'] in ('resting_background', 'prestimulus', 'residual')
                        and not allow_combined_real_source_background):
                    row['config'].update(source_background_type=None, source_snr_db=None,
                                         source_background_spectral={}, source_background_multiscale={},
                                         source_global_background={})
            for key in ("split", "difficulty", "spatial_profile"):
                counts[key][row[key]] += 1
            counts["source_count"][len(support["seed_vertices"])]+=1
            counts["connectivity_mode"][row["config"]["connectivity_mode"]]+=1
            for family, _ in row["config"]["waveform_params"]:
                counts["waveform_family"][family]+=1
            split_indices[row["split"]].append(total+len(batch))
            batch.append(row)
            if len(batch) == shard_size:
                entry = _write_rows(output/f"recipes-{len(shards):05d}.jsonl", batch)
                shards.append(dict(start=total, **entry)); total += len(batch); batch=[]
    if batch:
        entry = _write_rows(output/f"recipes-{len(shards):05d}.jsonl", batch)
        shards.append(dict(start=total, **entry)); total += len(batch)
    split_indexes = {}
    for label, indices in split_indices.items():
        path = output/f"{label}.indices.npy"
        np.save(path, np.asarray(indices, dtype=np.int64), allow_pickle=False)
        split_indexes[label] = dict(file=path.name, sha256=_digest(path), count=len(indices))
    manifest = dict(schema=SCHEMA,
        generator=generator_version, assets=assets,
        resource_paths=resource_paths or {}, base_config=base, dataset_seed=seed,
        n_supports=n_supports, n_samples=total, variants_per_support=variants_per_support,
        eval_variants_per_support=eval_variants_per_support,
        split_support_counts=dict(zip(("train", "val", "test"), map(int, split_counts))),
        support_table=support_record, shards=shards, split_indexes=split_indexes,
        counts={k: dict(v) for k,v in counts.items()},
        difficulty_definition="nominal requested SNR/source count/geometry stratum; actual capped SNR is reported at replay",
        real_sensor_noise_enabled=noise_identity is not None, metadata_only=True,
        split_policy="exact foreground-support identity held out; not anatomical-region or forward-model holdout",
        generator_snapshot="generator_snapshot/Simulation_G1")
    manifest['production_noise_policy'] = dict(
        sensor_noise='registered_real' if noise_identity is not None else 'iid_white',
        source_background='explicit_pinned_spectral_rest_or_none',
        spectral_background_group_probability=5/6 if background_settings else 0.,
        old_synthetic_background_families='excluded_from_new_recipes')
    if noise_identity is not None:
        manifest['real_noise_registry'] = noise_identity
        manifest['split_policy'] += '; measured-noise acquisition/subject/content parent groups held out by registry'
    (output/"dataset.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    return manifest


class RecipeDataset:
    """Random access returning named samples with a per-process noise reader."""
    def __init__(self, path, simulator, *, split="train", noise_reader=None):
        self.path = Path(path)
        self.manifest = json.loads((self.path/"dataset.json").read_text(encoding="utf-8"))
        if self.manifest["schema"] not in (SCHEMA, 'g1-recipes-v3', RESOURCE_SCHEMA, LEGACY_SCHEMA):
            raise ValueError("Unsupported G1 recipe schema")
        if self.manifest["generator"] != generator_identity():
            raise ValueError("Generator code or environment differs from the frozen recipe version")
        if self.manifest["assets"] != asset_identity(simulator):
            raise ValueError("Recipe mesh/leadfield differs from the supplied simulator")
        self._check_noise_registry()
        self._spectral_resource_signatures = {}
        self._check_spectral_resources()
        self.simulator = simulator
        from .real_noise import NoiseWindowReader
        self.noise_reader = NoiseWindowReader() if noise_reader is None else noise_reader
        self._indexes, self._support_cache = {}, OrderedDict()
        self._starts = [row["start"] for row in self.manifest["shards"]]
        self._selection = None
        if split is not None:
            if split not in self.manifest["split_indexes"]:
                raise ValueError("split must be train, val, test or None for audit")
            entry = self.manifest["split_indexes"][split]
            if _digest(self.path/entry["file"]) != entry["sha256"]:
                raise ValueError("Split index checksum mismatch")
            self._selection = np.load(self.path/entry["file"], allow_pickle=False)

    def __len__(self):
        return self.manifest["n_samples"] if self._selection is None else len(self._selection)

    def _check_noise_registry(self):
        resource = self.manifest.get('real_noise_registry')
        if resource is not None and _digest(resource['path']) != resource['sha256']:
            raise ValueError('Noise registry checksum differs from frozen recipes')

    def _check_spectral_resources(self):
        for resource in self.manifest.get('spectral_resources', []):
            path = Path(resource['path'])
            stat = path.stat()
            signature = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            if self._spectral_resource_signatures.get(str(path)) != signature:
                if _digest(path) != resource['sha256']:
                    raise ValueError('Spectral resource checksum differs from frozen recipes')
                self._spectral_resource_signatures[str(path)] = signature

    def _read(self, table, index):
        key = table["file"]
        if key not in self._indexes:
            for name, digest_key in (("file", "sha256"), ("index", "index_sha256")):
                if _digest(self.path/table[name]) != table[digest_key]:
                    raise ValueError(f"Recipe checksum mismatch: {table[name]}")
            self._indexes[key] = np.load(self.path/table["index"], allow_pickle=False)
        offsets = self._indexes[key]
        with (self.path/table["file"]).open("rb") as handle:
            handle.seek(int(offsets[index]))
            return json.loads(handle.readline())

    def recipe(self, index):
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or not 0 <= index < len(self):
            raise IndexError("Recipe index outside dataset")
        self._check_noise_registry()
        self._check_spectral_resources()
        if self._selection is not None:
            index = int(self._selection[index])
        shard = self.manifest["shards"][bisect_right(self._starts, index)-1]
        row = self._read(shard, index-shard["start"])
        support_index = row["support_index"]
        if support_index not in self._support_cache:
            self._support_cache[support_index] = self._read(self.manifest["support_table"], support_index)
            if len(self._support_cache) > 128:
                self._support_cache.popitem(last=False)
        support = self._support_cache[support_index]
        self._support_cache.move_to_end(support_index)
        if support["support_id"] != row["support_id"] or support["split"] != row["split"]:
            raise ValueError("Recipe support/split identity mismatch")
        config = {**self.manifest["base_config"], **row["config"]}
        if support.get('kind') != 'spectral_realization_group':
            config.update(n_patch=len(support['seed_vertices']),
                          **{key: support[key] for key in ('seed_vertices', 'patch_vertices', 'patch_area_mm2', 'min_seed_distance_mm')})
        return G1SimulationConfig(**config), row

    def __getitem__(self, index):
        config, row = self.recipe(index)
        sample = self.simulator.generate_sample(config, compute_diagnostics=False, noise_reader=self.noise_reader)
        metadata = sample['manifest']
        metadata.update(recipe_schema=self.manifest['schema'], support_id=row["support_id"], split=row["split"],
                        difficulty=row["difficulty"], variant_index=row["variant_index"],
                        temporal_group=row["temporal_group"], spatial_profile=row["spatial_profile"])
        return sample


def _read_settings(value, path_root):
    if value is None:
        return None
    settings = dict(value) if isinstance(value, dict) else json.loads(Path(value).read_text(encoding='utf-8'))
    for key in ('basis_path', 'network_path'):
        if settings.get(key) and not Path(settings[key]).is_absolute():
            settings[key] = str((path_root/settings[key]).resolve())
    return settings


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, help='JSON CLI defaults; path_root is relative to this JSON file')
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--n-supports", type=int, default=25000)
    parser.add_argument("--variants-per-support", type=int, default=32)
    parser.add_argument("--eval-variants-per-support", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--srate", type=float, default=256.)
    parser.add_argument("--duration-s", type=float, default=2.)
    parser.add_argument('--baseline-duration-s', type=float, default=2.)
    parser.add_argument("--shard-size", type=int, default=4096)
    parser.add_argument('--background-spectral-config', type=Path)
    parser.add_argument('--background-multiscale-config', type=Path)
    parser.add_argument('--real-noise-registry', type=Path)
    parser.add_argument('--channel-names', type=Path, help='JSON array in leadfield sensor-row order')
    parser.add_argument('--allow-combined-real-source-background', action='store_true')
    parser.add_argument('--sensor-snr-mode', choices=('active_rms', 'global_rms', 'robust_global_rms'),
                        default='active_rms', help='Activity-window calibration by default')
    parser.add_argument('--covariance-estimator', choices=('empirical', 'oas'), default='empirical')
    parser.add_argument('--source-snr-mode', choices=SOURCE_SNR_MODES, default='summed_active',
                        help='summed_active: area-summed active power, patches vs whole cortex; '
                             'local_active: on the patch supports only')
    parser.add_argument('--global-background-modes', type=int, default=0,
                        help=f'Low LBO modes of the bound smooth whole-cortex field (0 = off; was {GLOBAL_BACKGROUND_MODES})')
    parser.add_argument('--patch-geometry', choices=('geodesic', 'legacy_bfs'), default='geodesic')
    parser.add_argument('--amplitude-config', type=Path, help='Explicit physical amplitude/unit settings JSON')
    parser.add_argument('--record-observability', action='store_true')
    parser.add_argument("--sensor-noise-peak-ratio", type=float, default=1., help="0 disables the peak limit")
    anatomy = Path(__file__).resolve().parents[1]/"Anatomy"
    parser.add_argument("--cortex", type=Path, default=anatomy/"Cortex_FS_20k.mat")
    parser.add_argument("--leadfield", type=Path, default=anatomy/"Gain_20k_FS.mat")
    preliminary, _ = parser.parse_known_args(argv)
    path_root = Path.cwd()
    if preliminary.config is not None:
        settings = json.loads(preliminary.config.read_text(encoding='utf-8'))
        path_root = (preliminary.config.resolve().parent/settings.pop('path_root', '.')).resolve()
        known = {action.dest for action in parser._actions} - {'help', 'config'}
        if set(settings)-known:
            parser.error(f'Unknown production config keys: {sorted(set(settings)-known)}')
        for key in ('output_dir', 'background_spectral_config', 'background_multiscale_config',
                    'real_noise_registry', 'channel_names', 'amplitude_config', 'cortex', 'leadfield'):
            if settings.get(key) and isinstance(settings[key], str):
                settings[key] = (path_root/settings[key]).resolve()
        parser.set_defaults(**settings)
    args = parser.parse_args(argv)
    if args.output_dir is None:
        parser.error('--output-dir or config output_dir is required')
    args.path_root = path_root
    return args


def main(argv=None):
    args = _parse_args(argv)
    from Simulation_G2.g2_simulation_core import load_brainstorm_cortex, load_brainstorm_leadfield
    cortex = load_brainstorm_cortex(args.cortex)
    leadfield = load_brainstorm_leadfield(args.leadfield, n_vertices=np.asarray(cortex["Vertices"]).shape[-1])
    simulator_options = {}
    if args.channel_names:
        simulator_options['channel_names'] = json.loads(args.channel_names.read_text(encoding='utf-8'))
    simulator = G1SourceSimulator.from_brainstorm_cortex(leadfield, cortex, **simulator_options)
    manifest = build_recipe_dataset(simulator, args.output_dir, n_supports=args.n_supports,
        variants_per_support=args.variants_per_support, eval_variants_per_support=args.eval_variants_per_support,
        seed=args.seed, srate=args.srate, duration_s=args.duration_s, shard_size=args.shard_size,
        baseline_duration_s=args.baseline_duration_s,
        sensor_noise_peak_ratio=None if args.sensor_noise_peak_ratio == 0 else args.sensor_noise_peak_ratio,
        source_background_spectral=_read_settings(args.background_spectral_config, args.path_root),
        source_background_multiscale=_read_settings(args.background_multiscale_config, args.path_root),
        real_noise_registry=args.real_noise_registry,
        allow_combined_real_source_background=args.allow_combined_real_source_background,
        sensor_snr_mode=args.sensor_snr_mode,
        source_snr_mode=args.source_snr_mode, global_background_modes=args.global_background_modes,
        covariance_estimator=args.covariance_estimator,
        patch_geometry=args.patch_geometry, record_observability=args.record_observability,
        amplitude_settings=_read_settings(args.amplitude_config, args.path_root),
        resource_paths={"cortex": str(args.cortex.resolve()), "leadfield": str(args.leadfield.resolve())})
    print(json.dumps({key: manifest[key] for key in ("n_supports", "n_samples", "split_support_counts", "counts")}, indent=2))


if __name__ == "__main__":
    main()
