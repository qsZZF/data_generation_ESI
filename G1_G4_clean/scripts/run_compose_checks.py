"""Run the G-Compose checks (sections 5.1-5.5) and write reports/compose/metrics.json.

Stages write reports/compose/stages/<stage>.json and can be rerun separately:

    python scripts/run_compose_checks.py --stages unit family observability prior dense figures metrics
"""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Simulation_Compose import checks, diagnostics
from Simulation_Compose.compose import Composer
from Simulation_Compose.config import FAMILIES, load_config
from Simulation_Compose.runner import pool_map, record_job, summary_job
from Simulation_Compose.storage import ComposeDataset, ComposeWriter, flatten_record, json_safe

STAGES = ('unit', 'family', 'observability', 'prior', 'dense', 'figures', 'metrics')
FAMILY_OFFSET = 1_000_000


def _write(stage_dir, name, payload):
    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / f'{name}.json').write_text(json.dumps(json_safe(payload), indent=1), encoding='utf-8')


def _read(stage_dir, name):
    path = stage_dir / f'{name}.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def stage_unit(cfg, composer, args):
    diag = cfg['diagnostics']
    seed = diag['seed']
    g = composer.geometry
    out = dict(lbo_orthogonality=checks.lbo_orthogonality(g), lbo_eigenvalues=checks.lbo_eigenvalues(g),
               hierarchy=checks.hierarchy(g))
    rng = np.random.default_rng(seed)
    spatial = []
    for beta in (cfg['background']['beta'][0], float(np.mean(cfg['background']['beta'])), cfg['background']['beta'][1]):
        ell0 = float(np.exp(rng.uniform(*np.log(cfg['background']['ell0_mm']))))
        spatial.append(checks.background_spatial_spectrum(composer, beta, ell0, diag['spectrum_draws'], seed))
    out['background_spatial_spectrum'] = dict(passed=all(r['passed'] for r in spatial),
                                              value=max(abs(r['value']) for r in spatial), threshold=0.1, cases=spatial)
    temporal = [checks.background_temporal_spectrum(composer, a, diag['spectrum_draws'], diag['spectrum_fit_band_hz'], seed)
                for a in np.linspace(*cfg['background']['temporal_alpha'], 4)]
    out['background_temporal_spectrum'] = dict(passed=all(r['passed'] for r in temporal),
                                               value=max(abs(r['value']) for r in temporal), threshold=0.15, cases=temporal)
    widths = [checks.footprint_width(composer, s, diag['footprint_centres'], seed) for s in diag['footprint_sigmas_mm']]
    gated = [w for w in widths if w['gated']]
    out['footprint_width'] = dict(passed=all(w['passed'] for w in gated),
                                  value=[w['value'] for w in gated], threshold=[0.85, 1.15], cases=widths,
                                  mean_vertex_spacing_mm=g.metadata['mean_edge_length_mm'])
    indices = list(range(len(FAMILIES)))
    out['reproducibility'] = checks.reproducibility(composer, seed, indices, FAMILIES)
    # Parallel independence: the same (seed, index) in worker processes, reversed order.
    jobs = [(seed, i, f, False) for i, f in zip(indices, FAMILIES)][::-1]
    parallel = {r[0]['params']['index']: r[1] for r in pool_map(record_job, jobs, config_path=args.config,
                                                               workers=min(4, args.workers))}
    serial_mismatch = []
    for i, family in zip(indices, FAMILIES):
        record = composer.generate(seed, i, family=family)['record']
        flat = flatten_record(record, cfg['storage'])
        other = parallel[i]
        same = set(flat) == set(other) and all(
            np.array_equal(flat[k], other[k]) for k in flat if k != 'json')
        doc_a, doc_b = json.loads(str(flat['json'])), json.loads(str(other['json']))
        doc_a['params'].pop('seconds'), doc_b['params'].pop('seconds')
        if not (same and doc_a == doc_b):
            serial_mismatch.append(family)
    out['reproducibility']['parallel_vs_serial_mismatched'] = serial_mismatch
    out['reproducibility']['passed'] = out['reproducibility']['passed'] and not serial_mismatch
    reconstruction, forward = checks.reconstruction_and_forward(composer, seed + 1, indices, FAMILIES)
    out['reconstruction'], out['forward_consistency'] = reconstruction, forward
    regression = subprocess.run([sys.executable, '-B', str(ROOT / 'scripts/compose_regression.py'), '--compare'],
                                capture_output=True, text=True, cwd=ROOT)
    text = regression.stdout[regression.stdout.find('{'):]
    result = json.loads(text) if text else dict(error=regression.stderr[-2000:])
    generators = {k: v for k, v in result.items() if k != 'file_manifest'}
    manifest = result.get('file_manifest', {})
    g1_g4 = [path for path in manifest.get('modified', []) + manifest.get('removed', [])
             if path.split('/')[0] in ('Simulation_G1', 'Simulation_G2', 'Simulation_G3', 'Simulation_G4')
             or path in ('nmm_simulation.py', 'simulate_source_sensor.py')]
    out['g1_g4_regression'] = dict(passed=regression.returncode == 0 and not g1_g4 and all(
        v.get('identical') for v in generators.values()), value=len(g1_g4), threshold=0,
        generators=generators, file_manifest=manifest)
    return out


def _family_jobs(cfg):
    n = cfg['diagnostics']['family_samples']
    seed = cfg['diagnostics']['seed']
    return [(seed, k * FAMILY_OFFSET + i, family, ) for k, family in enumerate(FAMILIES) for i in range(n)]


def stage_family(cfg, composer, args):
    start = time.perf_counter()
    summaries = pool_map(summary_job, _family_jobs(cfg), config_path=args.config, workers=args.workers)
    wall = time.perf_counter() - start
    measures = [dict(family=s['family'], **{k: v for k, v in s['measures'].items() if k not in ('freqs',)})
                for s in summaries]
    np.savez_compressed(args.stage_dir / 'family_measures.npz',
                        family=np.array([m['family'] for m in measures]),
                        eigen=np.array([m['eigen'] for m in measures]),
                        aperiodic_exponent=np.array([m['aperiodic_exponent'] for m in measures]),
                        alpha_peak_db=np.array([m['alpha_peak_db'] for m in measures]),
                        correlation_by_angle=np.array([m['correlation_by_angle'] for m in measures]),
                        psd=np.array([m['psd'] for m in measures]))
    for s in summaries:
        s.pop('measures')
    table = diagnostics.family_table(summaries, cfg['slots']['stratify']['gain_strata'])
    observability = {name: diagnostics.observability_by_family(summaries, name) for name in composer.leadfields}
    seconds = [s['seconds'] for s in summaries]
    sizes = [s['bytes'] for s in summaries]
    perf = dict(sec_per_sample_worker_mean=float(np.mean(seconds)),
                sec_per_sample_by_family={f: float(np.mean([s['seconds'] for s in summaries if s['family'] == f]))
                                          for f in FAMILIES},
                bytes_per_sample_mean=float(np.mean(sizes)), bytes_per_sample_max=int(np.max(sizes)),
                bytes_by_family={f: float(np.mean([s['bytes'] for s in summaries if s['family'] == f])) for f in FAMILIES},
                wall_seconds=wall, workers=args.workers, n_samples=len(summaries))
    (args.stage_dir / 'family_summaries.json').write_text(json.dumps(json_safe(summaries)), encoding='utf-8')
    return dict(family_stats=table, observability_by_family=observability, performance=perf)


def stage_observability(cfg, composer, args):
    diag = cfg['diagnostics']
    out = {}
    for name in composer.leadfields:
        modes, fractions, gains = diagnostics.mode_observability(composer, name, diag['mode_groups'])
        np.savez_compressed(args.stage_dir / f'mode_observability_{name}.npz', fractions=fractions, gains=gains,
                            rank=composer.geometry.mode_rank, eigenvalues=composer.geometry.eigenvalues)
        out[name] = dict(
            whitening='average reference (IID white sensor noise; no separate noise covariance asset)',
            rank=int(composer.rowspaces[name].shape[0]),
            lbo_modes=modes,
            local_in_background_span=diagnostics.local_background_overlap(
                composer, name, diag['overlap_sigmas_mm'], diag['overlap_centres'], diag['overlap_modes'], diag['seed']),
            depth_extent_ambiguity=diagnostics.depth_extent_ambiguity(
                composer, name, diag['ambiguity_deep_sigma_mm'], diag['ambiguity_shallow_sigma_mm'],
                diag['ambiguity_deep_centres'], diag['ambiguity_shallow_candidates'], diag['seed']))
    return out


def stage_prior(cfg, composer, args):
    diag = cfg['diagnostics']
    gigadb = Path(cfg['assets']['gigadb_dir'])
    windows, subjects = diagnostics.real_windows(gigadb, range(1, diag['prior_predictive_subjects'] + 1),
                                                 cfg['sampling']['srate_hz'], composer.n_t)
    if not windows:
        return dict(status='not run: no GigaDB rest recordings found')
    angles = diagnostics.electrode_angles(diagnostics.load_chanlocs(cfg['assets']['chanlocs']))
    measure_args = dict(srate=cfg['sampling']['srate_hz'], band=diag['prior_predictive_band_hz'],
                        n_eigen=diag['prior_predictive_eigen'], angles=angles,
                        angle_bins=diag['prior_predictive_angle_bins_deg'],
                        alpha_band=diag['prior_predictive_alpha_band_hz'],
                        aperiodic_exclusion=diag['prior_predictive_aperiodic_exclusion_hz'])
    real = diagnostics.summarize_measures([diagnostics.window_measures(w, **measure_args) for w in windows])
    np.savez_compressed(args.stage_dir / 'real_measures.npz', **real)
    sim_all = dict(np.load(args.stage_dir / 'family_measures.npz', allow_pickle=False))
    table = {}
    for family in FAMILIES + ('all',):
        chosen = np.ones(len(sim_all['family']), bool) if family == 'all' else sim_all['family'] == family
        sim = {key: value[chosen] for key, value in sim_all.items() if key != 'family'}
        table[family] = diagnostics.compare_to_real(sim, real)
    return dict(status='run', real_data='GigaDB (Cho et al. 2017) eyes-open rest, 64 EEG channels',
                subjects=list(subjects), n_real_windows=len(windows),
                preprocessing='resample_poly to 128 Hz on the whole recording (real only); per 2 s window: '
                              'linear detrend, average reference; identical window measures for real and simulated',
                simulated='noisy EEG sensors of the 5.2 samples', angle_bins_deg=diag['prior_predictive_angle_bins_deg'],
                table=table)


def stage_dense(cfg, composer, args):
    diag = cfg['diagnostics']
    seed = diag['seed'] + 100
    n = diag['dense_validation_samples']
    directory = Path(cfg['assets']['dense_validation_dir'])
    if directory.exists():
        raise FileExistsError(f'{directory} exists; remove it to regenerate the dense validation set')
    writer = ComposeWriter(directory / 'factored', cfg, seed=seed)
    dense_dir = directory / 'dense'
    dense_dir.mkdir(parents=True)
    start = time.perf_counter()
    results = pool_map(record_job, [(seed, i, None, True) for i in range(n)], config_path=args.config,
                       workers=args.workers)
    for record, flat, dense in results:
        writer.add(record)
        index = record['params']['index']
        np.save(dense_dir / f'{index:08d}.npy', dense)
    writer.finalize(dict(dense_dir='../dense', dense_dtype='float32'))
    generate_seconds = time.perf_counter() - start
    del results
    dataset = ComposeDataset(directory / 'factored', composer)
    errors, families, forward = [], [], []
    for index in dataset.indices:
        rebuilt = dataset.dense(index)['total']
        stored = np.load(dense_dir / f'{index:08d}.npy').astype(np.float64)
        errors.append(float(np.linalg.norm(rebuilt - stored) / np.linalg.norm(stored)))
        record = dataset.record(index)
        families.append(record['family'])
        G = composer.leadfields['eeg']
        forward.append(float(np.linalg.norm(record['sensors']['eeg']['clean'] - G @ rebuilt) / np.linalg.norm(G @ rebuilt)))
    dataset.close()
    dense_bytes = sum(p.stat().st_size for p in dense_dir.glob('*.npy'))
    factored_bytes = sum(p.stat().st_size for p in (directory / 'factored').glob('*'))
    return dict(n_samples=n, family_counts={f: families.count(f) for f in FAMILIES},
                max_relative_error_vs_stored_float32_dense=max(errors), median_relative_error=float(np.median(errors)),
                threshold=1e-6, passed=max(errors) < 1e-6, max_forward_error=max(forward),
                dense_bytes_on_disk=dense_bytes, factored_bytes_on_disk=factored_bytes,
                factored_bytes_per_sample_on_disk=factored_bytes / n, generation_wall_seconds=generate_seconds,
                note='stored dense is float32, so the error floor is float32 rounding')


def stage_figures(cfg, composer, args):
    from Simulation_Compose import figures
    return figures.make_all(cfg, composer, args.stage_dir, Path(cfg['assets']['report_dir']),
                            include_prior=not args.no_real_data)


def stage_metrics(cfg, composer, args):
    unit, family, obs = _read(args.stage_dir, 'unit'), _read(args.stage_dir, 'family'), _read(args.stage_dir, 'observability')
    prior, dense = _read(args.stage_dir, 'prior'), _read(args.stage_dir, 'dense')
    notes = json.loads((Path(cfg['assets']['report_dir']) / 'notes.json').read_text(encoding='utf-8'))
    unit_tests = {key: dict(passed=value['passed'], value=value['value'], threshold=value['threshold'])
                  for key, value in (unit or {}).items() if isinstance(value, dict)}
    if dense:
        unit_tests['reconstruction_dense_validation_set'] = dict(
            passed=dense['passed'], value=dense['max_relative_error_vs_stored_float32_dense'], threshold=1e-6)
    geometry = composer.geometry.metadata
    perf = (family or {}).get('performance', {})
    metrics = dict(
        survey=notes['survey'], unit_tests=unit_tests,
        family_stats=(family or {}).get('family_stats', {}),
        observability={'eeg': dict(**(obs or {}).get('eeg', {}),
                                   by_family=(family or {}).get('observability_by_family', {}).get('eeg')),
                       'meg': dict(status='not available: no MEG forward model exists for Cortex_FS_20k')},
        prior_predictive=(dict(status='not rerun: real-EEG comparisons are limited by the acceptance split policy '
                                        '(GigaDB calibration/validation/test); the table is from the 2026-11-20 run '
                                        'with the previous time-course libraries',
                               previous_run=prior or {}) if args.no_real_data else (prior or {})),
        performance=dict(sec_per_sample=perf.get('sec_per_sample_worker_mean'),
                         bytes_per_sample=int(round(perf.get('bytes_per_sample_mean', 0))),
                         geometry_sec=geometry['geometry_seconds'],
                         geometry_cache_bytes=composer.geometry.path.stat().st_size,
                         details=perf, dense_validation=dense),
        deviations=notes['deviations'], open_questions=notes['open_questions'])
    path = Path(cfg['assets']['report_dir']) / 'metrics.json'
    path.write_text(json.dumps(json_safe(metrics), indent=1), encoding='utf-8')
    return dict(written=str(path))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--stages', nargs='*', default=list(STAGES))
    parser.add_argument('--workers', type=int)
    parser.add_argument('--no-real-data', action='store_true',
                        help='Do not compare with real EEG (no 5.4 stage, no prior-predictive figure)')
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    args.config = cfg['_config_path']
    args.workers = args.workers or cfg['diagnostics']['workers']
    args.stage_dir = Path(cfg['assets']['report_dir']) / 'stages'
    args.stage_dir.mkdir(parents=True, exist_ok=True)
    if args.no_real_data and 'prior' in args.stages:
        parser.error('--no-real-data excludes the prior stage')
    composer = Composer(cfg)
    for stage in args.stages:
        start = time.perf_counter()
        payload = globals()[f'stage_{stage}'](cfg, composer, args)
        if stage != 'metrics':
            payload = dict(payload, stage_seconds=time.perf_counter() - start)
            _write(args.stage_dir, stage, payload)
        print(json.dumps(dict(stage=stage, seconds=round(time.perf_counter() - start, 1)), indent=None), flush=True)


if __name__ == '__main__':
    main()
