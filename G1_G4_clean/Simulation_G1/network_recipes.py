"""Metadata-only spectral recipes, replayed by the shared RecipeDataset.

Splits hold out realization groups, not cortical regions or network maps.
"""
from dataclasses import asdict
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import diversity as diversity_sampler
from .g1_simulation_core import G1SimulationConfig
from .presets import make_g1_config
from .training_recipes import (SCHEMA, STREAMS, RecipeDataset, _counts, _digest,
                               _json, _seed, _write_rows, asset_identity, generator_identity)


def build_network_recipes(output_dir, simulator, *, presets=('rest_calibrated', 'erp_network'),
                          n_groups=30, variants_per_group=3, split_fractions=(.8,.1,.1),
                          seed=42, sensor_snrs=(0.,10.,20.), resource_root=None, config_overrides=None,
                          diversity=None, diversity_ranges=None, network_library=None, preset_overrides=None):
    """Freeze spatial seeds per group and vary waveform/background/sensor seeds.

    All presets and variants belonging to a group share one split. Spectral
    overrides may point at alternative mesh-aligned resources; their hashes are
    pinned before any recipes are written. This does not change patch recipes.

    diversity='broad' samples spatial settings (networks, scale, lateralization,
    rhythm maps) once per group and spectral/ERP timing per sample; see
    Simulation_G1.diversity. Explicit config_overrides['spectral'] keys still win.
    network_library selects the map file for network presets (rest_lbo has none).
    preset_overrides maps a preset name to config overrides for that preset only, applied after
    config_overrides, e.g. {'rest_calibrated': {'sensor_snr_mode': 'global_rms'}}.
    """
    if diversity not in (None, 'none', 'broad'):
        raise ValueError("diversity must be None, 'none' or 'broad'")
    diversity = None if diversity == 'none' else diversity
    ranges = diversity_sampler.resolve_ranges(diversity_ranges) if diversity else None
    if diversity_ranges is not None and not diversity:
        raise ValueError('diversity_ranges requires diversity')
    library = (diversity_sampler.library_path(network_library, resource_root)
               if network_library is not None else None)
    for name,value in (('n_groups',n_groups),('variants_per_group',variants_per_group),('seed',seed)):
        if isinstance(value,bool) or not isinstance(value,(int,np.integer)) or value < (0 if name=='seed' else 1):
            raise ValueError(f'{name} must be an integer in range')
    n_groups,variants_per_group,seed=map(int,(n_groups,variants_per_group,seed))
    fractions=np.asarray(split_fractions,dtype=float)
    snrs=np.asarray(sensor_snrs,dtype=float)
    if fractions.shape!=(3,) or not np.isfinite(fractions).all() or np.any(fractions<0) or not np.isclose(fractions.sum(),1,rtol=0,atol=1e-12):
        raise ValueError('split_fractions must be three nonnegative values summing to one')
    if snrs.ndim!=1 or not snrs.size or not np.isfinite(snrs).all():
        raise ValueError('sensor_snrs must be a finite nonempty sequence')
    if isinstance(presets,str) or not presets or len(set(presets))!=len(presets):
        raise ValueError('presets must be a nonempty sequence of unique names')
    overrides=dict(config_overrides or {})
    per_preset={name:dict(value) for name,value in dict(preset_overrides or {}).items()}
    if set(per_preset)-set(presets):
        raise ValueError(f'preset_overrides for presets not in this recipe set: {sorted(set(per_preset)-set(presets))}')
    owned={'random_seed','component_seeds','sample_id','sensor_snr_db'}
    forbidden=owned & (overrides.keys()|{key for value in per_preset.values() for key in value})
    if forbidden:
        raise ValueError(f'Recipe-owned config overrides: {sorted(forbidden)}')
    configs, resources, explicit_by_preset = {}, {}, {}
    n_maps = None
    from .spectral import _load_assets, _settings
    for name in presets:
        own=per_preset.get(name,{})
        merged={**overrides,**{key:value for key,value in own.items() if key!='spectral'}}
        explicit_spectral=dict(overrides.get('spectral',{}))
        explicit_spectral.update(own.get('spectral',{}))
        explicit_by_preset[name]=explicit_spectral
        if explicit_spectral:
            merged['spectral']=explicit_spectral
        if library is not None and name!='rest_lbo' and 'network_path' not in explicit_spectral:
            merged['spectral']={**explicit_spectral,'network_path':library}
        config=make_g1_config(name,resource_root=resource_root,**merged)
        if config.amplitude_mode!='relative' or config.real_noise_registry:
            raise ValueError('Network recipe builder currently supports relative synthetic-noise recipes')
        config.validate_recipe()
        settings=_settings(config.spectral)
        loaded=_load_assets(simulator,settings,config.source_model)
        if loaded['network_coefficients'] is not None:
            maps=int(loaded['network_coefficients'].shape[1])
            if n_maps is not None and maps!=n_maps:
                raise ValueError('Network presets in one recipe set must share one map library')
            n_maps=maps
        for kind in ('basis','network'):
            key=kind+'_path'
            if key in config.spectral:
                path=Path(config.spectral[key]).resolve()
                digest=_digest(path)
                if digest!=loaded[kind+'_sha256']:
                    raise ValueError('Spectral resource changed during recipe construction')
                config.spectral[key]=str(path)
                config.spectral[kind+'_sha256']=digest
                resources[str(path)]=dict(path=str(path),sha256=digest)
        configs[name]=asdict(config)
    output=Path(output_dir)
    output.mkdir(parents=True,exist_ok=False)
    identity=generator_identity()
    snapshot=output/'generator_snapshot/Simulation_G1'
    snapshot.mkdir(parents=True)
    for name in identity['files']:
        (snapshot/name).write_bytes((Path(__file__).parent/name).read_bytes())
    assets=asset_identity(simulator)
    counts=_counts(n_groups,fractions)
    splits=np.repeat(['train','val','test'],counts)
    np.random.default_rng(_seed(seed,901)).shuffle(splits)
    supports,rows=[],[]
    indices={label:[] for label in ('train','val','test')}
    for group in range(n_groups):
        spatial_seed=_seed(seed,group,902)
        group_identity=dict(mesh=assets['mesh_sha256'],spatial_seed=spatial_seed,resources=resources,presets=list(presets))
        group_draw=None
        if diversity:
            group_draw=diversity_sampler.sample_group(np.random.default_rng(_seed(seed,group,904)),n_maps or 1,ranges)
            group_identity.update(diversity=dict(version=diversity_sampler.VERSION,ranges=ranges,group=group_draw))
        group_id=hashlib.sha256(_json(group_identity).encode()).hexdigest()
        split=str(splits[group])
        support=dict(index=group,support_id=group_id,split=split,
            kind='spectral_realization_group',spatial_seed=spatial_seed)
        if group_draw is not None:
            support['diversity_group']=group_draw
        supports.append(support)
        for preset_index,name in enumerate(presets):
            for variant in range(variants_per_group):
                root=_seed(seed,group,preset_index,variant,903)
                streams={stream:_seed(root,i) for i,stream in enumerate(STREAMS)}
                streams['spatial']=spatial_seed
                config={**configs[name], 'sample_id':f'g1_{name}_{group:06d}_{variant:03d}',
                    'random_seed':root,'component_seeds':streams,
                    'sensor_snr_db':float(snrs[variant%len(snrs)])}
                if group_draw is not None:
                    sampled=diversity_sampler.spectral_overrides(name,group_draw,
                        diversity_sampler.sample_variant(np.random.default_rng(_seed(root,905)),ranges))
                    explicit=explicit_by_preset[name]
                    if 'network_indices' in explicit and 'network_lateralization' not in explicit:
                        sampled.pop('network_lateralization',None)
                    spectral={**configs[name]['spectral'],**sampled}
                    spectral.update({key:configs[name]['spectral'][key] for key in explicit})
                    config['spectral']=spectral
                    _settings(spectral)
                    G1SimulationConfig(**config).validate_recipe()
                row=dict(support_index=group,support_id=group_id,split=split,preset=name,
                    difficulty='configured',variant_index=variant,temporal_group=variant,
                    spatial_profile='spectral_realization_group',config=config)
                indices[split].append(len(rows))
                rows.append(row)
    support_table=_write_rows(output/'supports.jsonl',supports)
    shard=_write_rows(output/'recipes-00000.jsonl',rows)
    split_indexes={}
    for label,values in indices.items():
        path=output/f'{label}.indices.npy'
        np.save(path,np.asarray(values,dtype=np.int64),allow_pickle=False)
        split_indexes[label]=dict(file=path.name,count=len(values),sha256=_digest(path))
    manifest=dict(schema=SCHEMA,generator=identity,assets=assets,base_config={},dataset_seed=int(seed),
        n_supports=n_groups,n_groups=n_groups,n_samples=len(rows),variants_per_group=variants_per_group,
        presets=list(presets),preset_overrides=per_preset,support_table=support_table,shards=[dict(start=0,**shard)],split_indexes=split_indexes,
        split_support_counts=dict(zip(('train','val','test'),map(int,counts))),
        spectral_resources=list(resources.values()),metadata_only=True,
        diversity=(dict(mode=diversity,version=diversity_sampler.VERSION,ranges=ranges,
                        group_level=list(diversity_sampler.GROUP_KEYS),
                        scope='sampled settings lie outside the presets\' measured-EEG comparisons')
                   if diversity else None),
        generator_snapshot='generator_snapshot/Simulation_G1',
        split_policy='parent realization groups held out; all presets/variants grouped; NOT anatomical-support or network-map holdout')
    (output/'dataset.json').write_text(json.dumps(manifest,indent=2,allow_nan=False),encoding='utf-8')
    return manifest


PATH_KEYS=('output','resource_root','cortex','leadfield','diversity_ranges','basis_path')


def _parse_args(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,help='JSON CLI defaults; path_root is relative to this JSON file')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--resource-root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--cortex',type=Path,help='Default: <resource-root>/Anatomy/Cortex_FS_20k.mat')
    parser.add_argument('--leadfield',type=Path,help='Default: <resource-root>/Anatomy/Gain_20k_FS.mat')
    parser.add_argument('--basis-path',type=Path,help='LBO basis; default: the presets\' file under --resource-root')
    parser.add_argument('--n-groups',type=int,default=30)
    parser.add_argument('--variants-per-group',type=int,default=3)
    parser.add_argument('--presets',nargs='+',default=['rest_calibrated','erp_network'])
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--sensor-snrs',nargs='+',type=float,default=[0,10,20],
                        help='Cycled over variants: variant v gets sensor_snrs[v %% len]')
    parser.add_argument('--srate',type=float,help='Sampling rate (Hz); default: the presets\' 256 Hz')
    parser.add_argument('--duration-s',type=float,help='Event window (s); default: the presets\' 2 s')
    parser.add_argument('--baseline-duration-s',type=float,help='Baseline (s); default: the presets\' 2 s')
    parser.add_argument('--diversity',choices=('none','broad'),default='none',
                        help='broad: sample networks/scale/lateralization per group and spectra/ERP timing per sample')
    parser.add_argument('--diversity-ranges',type=Path,help='JSON overrides of Simulation_G1.diversity.RANGES')
    parser.add_argument('--network-library',choices=sorted(diversity_sampler.LIBRARIES),
                        help='Network map file for network presets (default: the presets\' neuro_motifs file)')
    parser.add_argument('--preset-overrides',type=json.loads,
                        help='JSON object: preset name -> config overrides for that preset only')
    preliminary,_=parser.parse_known_args(argv)
    if preliminary.config is not None:
        settings=json.loads(preliminary.config.read_text(encoding='utf-8'))
        path_root=(preliminary.config.resolve().parent/settings.pop('path_root','.')).resolve()
        known={action.dest for action in parser._actions}-{'help','config'}
        if set(settings)-known:
            parser.error(f'Unknown network recipe config keys: {sorted(set(settings)-known)}')
        for key in PATH_KEYS:
            if isinstance(settings.get(key),str):
                settings[key]=(path_root/settings[key]).resolve()
        parser.set_defaults(**settings)
    args=parser.parse_args(argv)
    if args.output is None:
        parser.error('--output or config output is required')
    return args


def _overrides(args):
    """Explicit sampling/window/basis settings; None keeps the presets' values."""
    overrides={}
    if args.srate is not None:
        overrides['srate']=float(args.srate)
    if args.duration_s is not None:
        overrides['time_window']=(0.,float(args.duration_s))
    if args.baseline_duration_s is not None:
        overrides['baseline_duration_s']=float(args.baseline_duration_s)
    if args.basis_path is not None:
        overrides['spectral']=dict(basis_path=str(Path(args.basis_path).resolve()))
    return overrides or None


def main(argv=None):
    args=_parse_args(argv)
    from Simulation_G2.g2_simulation_core import load_brainstorm_cortex,load_brainstorm_leadfield
    from .g1_simulation_core import G1SourceSimulator
    cortex=load_brainstorm_cortex(args.cortex or args.resource_root/'Anatomy/Cortex_FS_20k.mat')
    gain=load_brainstorm_leadfield(args.leadfield or args.resource_root/'Anatomy/Gain_20k_FS.mat',
                                  n_vertices=np.asarray(cortex['Vertices']).shape[-1])
    simulator=G1SourceSimulator.from_brainstorm_cortex(gain,cortex)
    manifest=build_network_recipes(args.output,simulator,presets=args.presets,n_groups=args.n_groups,
        variants_per_group=args.variants_per_group,seed=args.seed,sensor_snrs=args.sensor_snrs,resource_root=args.resource_root,
        config_overrides=_overrides(args),preset_overrides=args.preset_overrides,
        diversity=args.diversity,network_library=args.network_library,
        diversity_ranges=(json.loads(Path(args.diversity_ranges).read_text(encoding='utf-8')) if args.diversity_ranges else None))
    print(json.dumps(dict(n_samples=manifest['n_samples'],output=str(args.output))))


if __name__=='__main__':
    main()

