"""Fixed-seed G1-G4 regression reference for the G-Compose layer.

``--save`` writes one reference archive per generator (G1 retaken 2026-11-28 after the 11-22 G1
changes, and again 2026-11-29 with one BLAS thread; the 11-20 originals are in
reports/compose/regression/v20261120/, the 11-28 G1 references in v20261128/; see README.md there);
``--compare`` regenerates with the same seeds and requires element-wise equality.
Element-wise equality only holds at a fixed BLAS thread count (other counts change the summation order and
give ~1e-15 relative differences), so this script pins every BLAS/OpenMP pool to one thread, the setting the
generation pools use. Since 2026-11-29 (T1.10) the references are taken that way; the 11-28 G1 references,
taken at the default thread count, are archived in reports/compose/regression/v20261128/.
ESI is not a git repository, so the code identity check is a SHA256 manifest
(``--manifest``) of every G1-G4 file instead of ``git diff``.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

# Before numpy is imported: one BLAS/OpenMP thread, so the references are reproducible bit for bit.
THREAD_VARS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
               'VECLIB_MAXIMUM_THREADS')
for _var in THREAD_VARS:
    os.environ[_var] = '1'

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Runtime outputs and TVB's own log folder are not code.
SKIP_PARTS = {'__pycache__', 'reports', 'generated_simulation_dataset', '.pytest_cache', '.tvb_home'}
GENERATORS = ('G1_plain', 'G1_recipe', 'G2_legacy', 'G3_tvb', 'G4_jr')


def _arrays(sample):
    return {key: np.asarray(value) for key, value in sample.items()
            if isinstance(value, np.ndarray) and value.dtype != object}


def run_g1_plain(assets):
    from Simulation_G1.g1_simulation_core import G1SimulationConfig
    config = G1SimulationConfig(srate=128., time_window=(0., 2.), n_patch=2, patch_area_mm2=[300., 600.],
                                random_seed=20261117, sensor_snr_db=5., covariance_estimator='oas',
                                source_space_id='Cortex_FS_20k', leadfield_id='Gain_20k_FS')
    return _arrays(assets['g1'].generate_sample(config, compute_diagnostics=False))


def run_g1_recipe(assets):
    from Simulation_G1.training_recipes import RecipeDataset
    dataset = RecipeDataset(assets['g1_recipes'], assets['g1'], split=None)
    out = {}
    for index in (0, 1, 7, len(dataset) - 1):
        for key, value in _arrays(dataset[index]).items():
            out[f'{index}/{key}'] = value
    return out


def run_g2(assets):
    from Simulation_G2.g2_simulation_core import G2SimulationConfig
    config = G2SimulationConfig(random_seed=11, sensor_snr_mode='active_rms')
    # generate_sensor returns (sensor, clean, noise, source, meta). The saved reference stores the
    # noisy and the clean sensor arrays; the key "source" holds the clean sensor (name kept so the
    # pre-change reference stays comparable).
    sensor, clean, *_ = assets['g2'].generate_sensor(config)
    return dict(sensor=np.asarray(sensor), source=np.asarray(clean))


def run_g3(assets):
    from Simulation_G3.g3_tvb_core import TVBSignalConfig, TVBSourceGenerator
    config = TVBSignalConfig(signal_type='spike_jr', connectivity_path=str(assets['g3_connectivity']),
                             active_regions=[3], simulation_length_ms=200., warmup_ms=100.,
                             reshape_to_994=False, normalize=False, random_seed=5,
                             jr_active_A=3.6, jr_mu=.087, jr_noise_scale=.2757716446627535)
    source, times, _ = TVBSourceGenerator(assets['g3_connectivity']).generate(config)
    return dict(source=np.asarray(source), times=np.asarray(times))


def run_g4(assets):
    from Simulation_G4.simulator import sample_parameters, simulate
    rng = np.random.default_rng(3)
    n = 6
    connectivity = rng.uniform(0, 1, (n, n))
    parameters = sample_parameters(rng, n)
    source, times, _ = simulate(parameters, connectivity, duration_s=1., warmup_s=.5, seed=9,
                                drive_mode='independent')
    return dict(source=np.asarray(source), times=np.asarray(times))


RUNNERS = dict(G1_plain=run_g1_plain, G1_recipe=run_g1_recipe, G2_legacy=run_g2, G3_tvb=run_g3, G4_jr=run_g4)


def load_assets(args):
    from Simulation_G1.g1_simulation_core import G1SourceSimulator
    from Simulation_G2.g2_simulation_core import (G2SourceSimulator, load_brainstorm_cortex,
                                                 load_brainstorm_leadfield, load_projection_matrix)
    cortex = load_brainstorm_cortex(args.anatomy / 'Cortex_FS_20k.mat')
    leadfield = load_brainstorm_leadfield(args.anatomy / 'Gain_20k_FS.mat', n_vertices=np.asarray(cortex['Vertices']).shape[-1])
    from Simulation_Common.g1_guard import install                 # T1.11: guard always on; outputs bitwise equal
    g1 = G1SourceSimulator.from_brainstorm_cortex(leadfield, cortex)
    install(g1)
    return dict(g1=g1, g1_recipes=args.g1_recipes,
                g2=G2SourceSimulator(leadfield, cortex, load_projection_matrix(
                    args.anatomy / 'FS_994nmm_to_20k.mat', n_vertices=leadfield.shape[1]), args.nmm_root),
                g3_connectivity=args.anatomy / 'G3_AAL78_TVB/connectivity_78.zip')


def file_manifest(root):
    skip = SKIP_PARTS
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(root.rglob('*'))
            if path.is_file() and not any(part in skip for part in path.relative_to(root).parts)}


def compare_manifest(before_path, root):
    before = json.loads(Path(before_path).read_text(encoding='utf-8'))['files']
    before = {key: value for key, value in before.items()
              if not key.startswith('../') and not SKIP_PARTS & set(key.split('/'))}
    after = file_manifest(root)
    added = sorted(set(after) - set(before))
    removed = sorted(set(before) - set(after))
    modified = sorted(key for key in set(before) & set(after) if before[key] != after[key])
    return dict(added=added, removed=removed, modified=modified)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--save', action='store_true')
    mode.add_argument('--compare', action='store_true')
    parser.add_argument('--reference-dir', type=Path, default=ROOT / 'reports/compose/regression')
    parser.add_argument('--anatomy', type=Path, default=ROOT.parents[1] / 'Dataset/Anatomy')
    parser.add_argument('--nmm-root', type=Path, default=ROOT.parents[1] / 'Dataset/nmm_spikes')
    parser.add_argument('--g1-recipes', type=Path, default=ROOT / 'generated_simulation_dataset/compose_cache/G1_recipes')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'reports/compose/regression/reference_manifest_20261129.json',
                        help='code manifest of the current reference (the pre-G-Compose snapshot is pre_change_manifest.json)')
    parser.add_argument('--generators', nargs='*', default=list(GENERATORS))
    args = parser.parse_args(argv)
    with threadpool_limits(limits=1):    # also when imported after numpy (wp1.t110_g1_drift)
        return _run(args)


def _run(args):
    assets = load_assets(args)
    args.reference_dir.mkdir(parents=True, exist_ok=True)
    result = {}
    for name in args.generators:
        arrays = RUNNERS[name](assets)
        path = args.reference_dir / f'{name}.npz'
        if args.save:
            if path.exists():
                raise FileExistsError(f'{path} exists; references are written once')
            np.savez_compressed(path, **arrays)
            result[name] = dict(saved=len(arrays))
            continue
        with np.load(path, allow_pickle=False) as reference:
            keys = sorted(set(reference.files) | set(arrays))
            mismatched = [key for key in keys if key not in reference.files or key not in arrays
                          or reference[key].shape != arrays[key].shape
                          or not np.array_equal(reference[key], arrays[key], equal_nan=True)]
        result[name] = dict(n_arrays=len(keys), identical=not mismatched, mismatched=mismatched[:10])
    if args.compare and args.manifest.exists():
        result['file_manifest'] = compare_manifest(args.manifest, ROOT)
    print(json.dumps(result, indent=1))
    return 0 if all(entry.get('identical', True) for entry in result.values() if isinstance(entry, dict)) else 1


if __name__ == '__main__':
    raise SystemExit(main())
