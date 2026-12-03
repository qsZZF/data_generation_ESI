"""T0.01 version freeze: code, configuration and asset hashes plus the production entry points.

ESI is not a git repository, so the version is the SHA-256 of every file that defines the generators, the
real-data pipeline and the assets they read. `--verify` recomputes everything and lists differences.

    python -m wp0.version_manifest            # write version_manifest.json
    python -m wp0.version_manifest --verify   # compare the tree with version_manifest.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]          # G1_G4_clean
ESI_ROOT = CODE_ROOT.parents[1]                          # ESI
DATASET = ESI_ROOT / 'Dataset'
OUT = CODE_ROOT / 'version_manifest.json'

CODE_SUFFIXES = {'.py', '.yaml', '.yml', '.json', '.md', '.ps1', '.txt', '.csv'}
SKIP_DIRS = {'__pycache__', 'generated_simulation_dataset', '.tvb_home', 'resolution_benchmark', '.pytest_cache'}
SKIP_FILES = {'version_manifest.json'}

# Production entry points as used today (2026-11-24). "config" paths are relative to CODE_ROOT.
ENTRY_POINTS = {
    'G1_recipes': dict(call='Simulation_G1.training_recipes.RecipeDataset[i]',
                       config='Simulation_G1/training_recipe.production.json',
                       note='recipes are replayed on read; the 1,152-recipe set used by G-Compose is '
                            'generated_simulation_dataset/compose_cache/G1_recipes (g1-recipes-v4)'),
    'G1_network_recipes': dict(call='Simulation_G1.network_recipes', config='Simulation_G1/network_recipe.production.json'),
    'G1_direct': dict(call='Simulation_G1.g1_simulation_core.G1SourceSimulator.generate_sample(G1SimulationConfig)'),
    'G2_G3_unified': dict(call='nmm_simulation.NMMSourceSimulator.generate_sample(NMMSimulationConfig)',
                          config='Simulation_G3/nmm_unified_example.json'),
    'G3_bank': dict(call='Simulation_G3.generate_nmm_bank', config='Simulation_G3/aal78_pilot_plan.json'),
    'G4_simulate': dict(call='Simulation_G4.simulator.simulate', config='Simulation_G4/dataset_registry.json'),
    'G_Compose': dict(call='Simulation_Compose.compose.Composer(load_config()).generate(seed, index, family)',
                      config='Simulation_Compose/compose.default.yaml'),
    'RealEEG_pipeline': dict(call='RealEEG.pipeline (python -m RealEEG.pipeline --dataset <ds>)'),
    'RealEEG_selection': dict(call='RealEEG.select_subjects'),
    'RealEEG_leadfields': dict(call='RealEEG.leadfield (python -m RealEEG.leadfield)'),
}

# Assets read by the entry points, relative to ESI_ROOT. Directories are hashed file by file.
ASSETS = [
    'Dataset/Anatomy/Cortex_FS_20k.mat', 'Dataset/Anatomy/Gain_20k_FS.mat', 'Dataset/Anatomy/Chanlocs.mat',
    'Dataset/Anatomy/FS_994nmm_to_20k.mat', 'Dataset/Anatomy/G3_AAL78_TVB', 'Dataset/Anatomy/G4_AAL_cortical',
    'Dataset/Anatomy/G4_resources',
    'data_generation_ESI/G1_G4_clean/generated_simulation_dataset/compose_cache',
    'data_generation_ESI/G1_G4_clean/generated_simulation_dataset/G1_spectral_validation',
    'data_generation_ESI/G1_G4_clean/projected_source_priors',
    'Dataset/RealEEG/leadfields',
]
# Large trees: hash (path, size, sha256) per file; still exact, just slow (~13 GB).
DERIVATIVES = ['Dataset/RealEEG/GigaDB/derivatives', 'Dataset/RealEEG/LEMON/derivatives',
               'Dataset/RealEEG/EEGMMIDB/derivatives', 'Dataset/RealEEG/SSVEP_Benchmark/derivatives',
               'Dataset/RealEEG/ds000117/derivatives']
EXTERNAL = {'mne_fsaverage_bem': Path.home() / 'mne_data' / 'MNE-fsaverage-data' / 'fsaverage' / 'bem'}
PACKAGES = ['numpy', 'scipy', 'mne', 'mne-icalabel', 'python-picard', 'h5py', 'pyyaml', 'pandas', 'nibabel',
            'nilearn', 'scikit-learn', 'torch', 'numba', 'tvb-library', 'threadpoolctl', 'onnxruntime']


def sha256(path, block=1 << 22):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        while chunk := handle.read(block):
            digest.update(chunk)
    return digest.hexdigest()


def _files(root):
    root = Path(root)
    if root.is_file():
        return [root]
    return sorted(p for p in root.rglob('*') if p.is_file() and not set(p.relative_to(root).parts) & SKIP_DIRS)


def tree(root, base):
    """{relative path: sha256} for one file or every file under a directory."""
    return {p.relative_to(base).as_posix(): sha256(p) for p in _files(root)}


def tree_digest(entries):
    digest = hashlib.sha256()
    for key in sorted(entries):
        digest.update(f'{key}\0{entries[key]}\n'.encode())
    return digest.hexdigest()


def code_files():
    out = {}
    for p in sorted(CODE_ROOT.rglob('*')):
        rel = p.relative_to(CODE_ROOT)
        if p.is_file() and p.suffix in CODE_SUFFIXES and not set(rel.parts) & SKIP_DIRS and p.name not in SKIP_FILES:
            out[rel.as_posix()] = sha256(p)
    return out


def packages():
    out = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


# P1 pin (2026-11-28, owner): the G-Compose slot libraries the P1 progress gate (look 3) used = the 11-20 build,
# archived in compose_cache/timecourses_v20261120 (sha256 equal to version_manifest.json of 2026-11-24).
LOOK3_LIBRARIES = {
    'G2.npz': '6ad5e6908b33bf2bb387d6d9e53df70441dafcc8c771971ce15a852830564d4b',
    'G3.npz': '1b38aa4e5a24c9ec0da53f3e9561e36742ef87c7880c9f9c6c5bcacb0d3969c9',
    'G4.npz': '56b4bdd82065ae4e7561d3ecf56ce5a3e25eed772134f7123bca9e729fb52d6f',
}
# P2 merge (2026-11-30, next-step 11): the 11-27 multiscale retarget libraries in compose_cache/timecourses, with
# library frequency balancing on; merged after the calibration check (reports/wp1/p2_gcompose_merge.md).
P2_MERGED_LIBRARIES = {
    'G2.npz': 'dc279f3214a6cd1c23e83cf8b262239bee55ccc5b574c9e07b7e5bc1eaa77da6',
    'G3.npz': '1ba244cbd10888e6485f455b46356e8c2e93b655534e85d129766a1acee8a56d',
    'G4.npz': '70ba17a34fbd902aed3bdc4dd894b97c145feafe1ce4f2241c59184ed97a992b',
}

# #15 merge (2026-12-02, T2.05): G4.npz replaced by the G4 ESI-mode library (g4_prior_v1, prominence-gated rows);
# G2/G3 as P2_MERGED_LIBRARIES. The 11-30 set is archived in compose_cache/timecourses_v20261130.
P2_T215_LIBRARIES = dict(P2_MERGED_LIBRARIES, **{
    'G4.npz': 'daddce26df16c6a565ff7611f5f935af5d1fd1d54c7446610af67f86c0a18371'})


def gcompose_provenance():
    """The G-Compose version a run uses: library files and their hashes, frequency balancing, a digest of the
    G-Compose code and config, and the git HEAD of data_generation_ESI (most work is uncommitted, so the digest is
    the version). `p1_pinned` is True when the libraries are the look-3 ones and balancing is off."""
    import subprocess
    import yaml
    cfg_path = CODE_ROOT / 'Simulation_Compose' / 'compose.default.yaml'
    cfg = yaml.safe_load(cfg_path.read_text(encoding='utf-8'))
    lib_dir = CODE_ROOT / cfg['assets']['timecourse_cache_dir']
    libs = {p.name: sha256(p) for p in sorted(lib_dir.glob('*.npz'))}
    balancing = bool(cfg['slots'].get('library_frequency_balancing', {}).get('enabled', False))
    code = sorted((CODE_ROOT / 'Simulation_Compose').glob('*.py')) + [cfg_path]
    digest = hashlib.sha256(''.join(f'{p.name}:{sha256(p)};' for p in code).encode()).hexdigest()
    try:
        head = subprocess.run(['git', '-C', str(CODE_ROOT.parent), 'rev-parse', 'HEAD'], capture_output=True,
                              text=True, timeout=20).stdout.strip() or None
    except Exception:
        head = None
    return dict(timecourse_cache_dir=cfg['assets']['timecourse_cache_dir'], libraries=libs,
                library_frequency_balancing=balancing, code_and_config_sha256=digest, git_head=head,
                git_note='G-Compose and WP0/WP1 code are uncommitted; the digest identifies the version',
                p1_pinned=bool(libs == LOOK3_LIBRARIES and not balancing),
                p2_merged=bool(libs == P2_MERGED_LIBRARIES and balancing),
                p2_t215=bool(libs == P2_T215_LIBRARIES and balancing))


def build(include_derivatives=True):
    code = code_files()
    assets = {}
    for rel in ASSETS:
        path = ESI_ROOT / rel
        if not path.exists():
            assets[rel] = dict(missing=True)
            continue
        files = tree(path, ESI_ROOT)
        assets[rel] = dict(n_files=len(files), digest=tree_digest(files), files=files)
    for name, path in EXTERNAL.items():
        files = {p.name: sha256(p) for p in _files(path)} if path.exists() else {}
        assets[name] = dict(path=str(path), n_files=len(files), digest=tree_digest(files), files=files)
    derivatives = {}
    if include_derivatives:
        for rel in DERIVATIVES:
            files = tree(ESI_ROOT / rel, ESI_ROOT)
            derivatives[rel] = dict(n_files=len(files), digest=tree_digest(files),
                                    selection_json=files.get(f'{rel}/wp0_128hz/selection.json'),
                                    qc_summary_csv=files.get(f'{rel}/wp0_128hz/qc_summary.csv'))
    return dict(
        schema='version-manifest-v1',
        created_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
        note='ESI is not a git repository; this manifest is the version record (SHA-256 per file).',
        code_root=str(CODE_ROOT), esi_root=str(ESI_ROOT),
        environment=dict(python=sys.version.split()[0], executable=sys.executable, platform=platform.platform(),
                         packages=packages()),
        entry_points=ENTRY_POINTS,
        code=dict(n_files=len(code), digest=tree_digest(code), files=code),
        assets=assets,
        real_derivatives=derivatives,
    )


def compare(old, new):
    diffs = []
    for section in ('code',):
        a, b = old[section]['files'], new[section]['files']
        diffs += [f'{section}: changed {k}' for k in sorted(a.keys() & b.keys()) if a[k] != b[k]]
        diffs += [f'{section}: removed {k}' for k in sorted(a.keys() - b.keys())]
        diffs += [f'{section}: added {k}' for k in sorted(b.keys() - a.keys())]
    for name in old['assets']:
        if old['assets'][name].get('digest') != new['assets'].get(name, {}).get('digest'):
            diffs.append(f'asset changed: {name}')
    for name in old.get('real_derivatives', {}):
        if old['real_derivatives'][name]['digest'] != new.get('real_derivatives', {}).get(name, {}).get('digest'):
            diffs.append(f'derivatives changed: {name}')
    return diffs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--skip-derivatives', action='store_true')
    args = parser.parse_args(argv)
    manifest = build(include_derivatives=not args.skip_derivatives)
    if args.verify:
        old = json.loads(OUT.read_text(encoding='utf-8'))
        if args.skip_derivatives:
            old['real_derivatives'] = {}
        diffs = compare(old, manifest)
        print('\n'.join(diffs) if diffs else 'identical to version_manifest.json')
        return 1 if diffs else 0
    OUT.write_text(json.dumps(manifest, indent=1), encoding='utf-8')
    print(f"code {manifest['code']['n_files']} files digest {manifest['code']['digest'][:16]}; "
          f"assets {len(manifest['assets'])}; derivatives {len(manifest['real_derivatives'])} -> {OUT}")


if __name__ == '__main__':
    sys.exit(main())
