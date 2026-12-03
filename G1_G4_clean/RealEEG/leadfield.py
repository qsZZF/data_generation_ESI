"""WP0.2 leadfield library: one EEG leadfield per dataset layout, on the simulation cortex.

    python -m RealEEG.leadfield [--datasets gigadb lemon eegmmidb ssvep ds000117] [--overwrite]

Sources: the 20,484 vertices of Dataset/Anatomy/Cortex_FS_20k.mat (fsaverage5 pial, Brainstorm vertex order),
fixed orientation along its vertex normals, i.e. the same sources and orientations the G1-G4 generators use with
Gain_20k_FS. The Brainstorm cortex is the nilearn fsaverage5 pial surface after a rigid rotation and m -> mm
(fit residual < 1e-9 mm), which places it in the fsaverage MRI frame of MNE's fsaverage BEM.

Head model: MNE fsaverage three-layer BEM (5120 triangles per layer, linear collocation), conductivities
0.3 / 0.006 / 0.3 S/m (brain / skull / scalp). Fetched with RealEEG's one-time download of the fsaverage BEM.

Electrodes (fsaverage head frame, projected onto the BEM scalp by MNE):
  GigaDB, LEMON, EEGMMIDB: standard_1005 by label.
  SSVEP: standard_1005 by label; CB1/CB2 (not in 10-05) at I1/I2, from the data (see SSVEP_POSITION_ALIASES).
  ds000117: subject digitization, fitted to the fsaverage scalp (fiducials, then ICP with uniform scale),
         median over subjects per channel.

Output in Dataset/RealEEG/leadfields/:
  <dataset>.npz   leadfield (channels x 20484, V/(A*m), recording reference, not re-referenced), ch_names,
                  ch_pos_head (m), per-channel position spread (ds000117), meta (JSON string);
  <dataset>_gain.h5  dataset 'Gain' readable by Simulation_G2.g2_simulation_core.load_brainstorm_leadfield;
  index.json      library summary and checks.

Rows for one subject: subject_leadfield(dataset, ch_names, subject=...) selects that subject's kept channels in the
order of its .npz, averages the rows of each gel-bridged group into the channel that represents it, and applies the
same average reference as the data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import mne
import nibabel as nib
import numpy as np
from mne.surface import _project_onto_surface

from RealEEG import loaders
from RealEEG.pipeline import DERIVATIVE

FS_SUBJECTS = Path.home() / 'mne_data' / 'MNE-fsaverage-data'
CORTEX = loaders.DATA_ROOT / 'Anatomy' / 'Cortex_FS_20k.mat'
PIAL_GIFTI = loaders.DATA_ROOT / 'fsaverage_mesh_hierarchy' / 'data' / 'fsaverage' / 'raw_gifti'
LIBRARY = loaders.REAL_ROOT / 'leadfields'
CONDUCTIVITY = (0.3, 0.006, 0.3)
BEM_SOL = FS_SUBJECTS / 'fsaverage' / 'bem' / 'fsaverage-5120-5120-5120-bem-sol.fif'


# ---------------------------------------------------------------- sources
def cortex_sources():
    """Cortex_FS_20k vertices and normals in the fsaverage MRI frame (m)."""
    with h5py.File(CORTEX, 'r') as f:
        group = f['Cortex_FS_20k']
        vertices, normals = group['Vertices'][()].T, group['VertNormals'][()].T
    pial = np.vstack([nib.load(PIAL_GIFTI / f'fsaverage5_pial_{h}.gii.gz').darrays[0].data
                      for h in ('lh', 'rh')]).astype(float) / 1000.0
    design = np.c_[vertices, np.ones(len(vertices))]
    affine = np.linalg.lstsq(design, pial, rcond=None)[0]
    residual = np.abs(design @ affine - pial).max()
    singular = np.linalg.svd(affine[:3], compute_uv=False)
    if residual > 1e-6 or not np.allclose(singular, 1.0, atol=1e-6):
        raise ValueError(f'Cortex_FS_20k is not a rigid copy of fsaverage5 pial (residual {residual:.2e} m)')
    nn = normals @ affine[:3]
    nn /= np.linalg.norm(nn, axis=1, keepdims=True)
    return pial, nn, dict(rigid_fit_residual_m=float(residual))


def _fsaverage_trans():
    trans = mne.read_trans(FS_SUBJECTS / 'fsaverage' / 'bem' / 'fsaverage-trans.fif')
    return trans if trans['from'] == mne.io.constants.FIFF.FIFFV_COORD_HEAD else mne.transforms.invert_transform(trans)


# ---------------------------------------------------------------- layouts
def _dataset_root(dataset):
    return loaders.REAL_ROOT / loaders.DATASET_DIRS[dataset] / 'derivatives' / DERIVATIVE


def subject_channels(dataset):
    """{subject: kept channel names in .npz order} and {subject: bad or bridge-merged channel names}."""
    good, bad = {}, {}
    for qc_path in sorted(_dataset_root(dataset).glob('sub-*/qc.json')):
        npz = sorted(qc_path.parent.glob('*.npz'))
        if not npz or (qc_path.parent / 'error.txt').exists():
            continue
        qc = json.loads(qc_path.read_text())
        with np.load(npz[0]) as z:
            good[qc['subject']] = [str(c) for c in z['ch_names']]
        merged = [c for g in qc.get('bridged', {}).get('groups', []) for c in g[1:]]
        bad[qc['subject']] = list(qc['bad_channels']) + merged
    return good, bad


def bridged_groups(dataset, subject):
    qc = json.loads((_dataset_root(dataset) / subject / 'qc.json').read_text())
    return qc.get('bridged', {}).get('groups', [])


def recorded_order(dataset):
    """Full recorded channel set: the order of a subject without bad channels, plus any other names seen."""
    good, bad = subject_channels(dataset)
    complete = [s for s in good if not bad[s]]
    names = list(good[complete[0]]) if complete else []
    for s in good:
        for c in good[s] + bad[s]:
            if c not in names:
                names.append(c)
    return names


def _standard_positions(names):
    """standard_1005 positions in the head frame of its fiducials (= fsaverage head frame, as in RealEEG.loaders)."""
    info = mne.create_info(list(names), 128.0, 'eeg')
    info.set_montage(mne.channels.make_standard_montage('standard_1005'), match_case=False, on_missing='raise')
    return np.array([ch['loc'][:3] for ch in info['chs']])


# CB1/CB2 (Neuroscan cerebellar electrodes) are not 10-05 labels. In the data they sit just below O1/O2 near the
# midline: without gel bridging, CB1's most correlated channels are O1 (r 0.86), Oz (0.80) and CB2 (0.78), and P7
# only 0.56. The 64-channels.loc display angles (+-135 deg) would put them ~5 cm lateral of O1, so the 10-05
# inion-ring positions one 10% step below O1/O2 are used instead.
SSVEP_POSITION_ALIASES = {'CB1': 'I1', 'CB2': 'I2'}


def ssvep_positions(names):
    pos = _standard_positions([SSVEP_POSITION_ALIASES.get(c, c) for c in names])
    return pos, dict(
        positions='standard_1005 by label; CB1, CB2 at I1, I2 (one 10% step below O1, O2)',
        note='64-channels.loc places M1 right and M2 left, but in the data M1 correlates with TP7 (median r 0.57 '
             'vs 0.12 with TP8): the 10-05 convention holds, so standard_1005 M1 (left) and M2 (right) are used')


def ds000117_positions(names):
    """Subject digitization -> fsaverage head frame (fiducials, then ICP with uniform scale); median over subjects."""
    raw_root = loaders.REAL_ROOT / 'ds000117' / 'raw'
    mri_to_head = mne.transforms.invert_transform(_fsaverage_trans())
    per_subject, fits = [], {}
    for subject in loaders.ds000117_subjects():
        fif = sorted((raw_root / subject / 'ses-meg' / 'meg').glob('*_run-01_meg.fif'))[0]
        info = mne.io.read_info(fif, verbose='ERROR')
        coreg = mne.coreg.Coregistration(info, 'fsaverage', subjects_dir=FS_SUBJECTS, fiducials='auto')
        coreg.set_scale_mode('uniform')
        coreg.fit_fiducials(verbose='ERROR')
        coreg.fit_icp(n_iterations=40, nasion_weight=2.0, verbose='ERROR')
        coreg.omit_head_shape_points(distance=5.0 / 1000)
        coreg.fit_icp(n_iterations=40, nasion_weight=2.0, verbose='ERROR')
        distance = coreg.compute_dig_mri_distances() * 1000
        eeg = {info['ch_names'][i]: info['chs'][i]['loc'][:3] for i in mne.pick_types(info, meg=False, eeg=True)}
        scale = float(np.mean(coreg.scale))
        head_to_scaled_mri = coreg.trans
        row = []
        for c in names:
            if c not in eeg or not np.isfinite(eeg[c]).all() or not eeg[c].any():
                row.append(np.full(3, np.nan))
                continue
            mri = mne.transforms.apply_trans(head_to_scaled_mri, eeg[c]) / scale
            row.append(mne.transforms.apply_trans(mri_to_head, mri))
        per_subject.append(row)
        fits[subject] = dict(scale=round(scale, 3), dig_scalp_distance_mm_median=round(float(np.median(distance)), 2))
    per_subject = np.array(per_subject)                     # subjects x channels x 3
    pos = np.nanmedian(per_subject, axis=0)
    spread = np.nanmedian(np.linalg.norm(per_subject - pos, axis=2), axis=0) * 1000
    return pos, dict(positions='subject digitization fitted to fsaverage (fiducials, ICP, uniform scale); '
                               'per-channel median over subjects',
                     coregistration=fits,
                     channel_spread_mm=dict(median=float(np.median(spread)), max=float(spread.max()))), spread


def _lemon_localizer(path):
    """Brainstorm channel file inside a LEMON EEG_Localizer tar.gz -> ({label: pos m}, {fiducial: pos m})."""
    import io
    import tarfile
    import scipy.io as sio
    with tarfile.open(path, 'r:gz') as tar:
        member = next(m for m in tar.getmembers() if m.isfile() and m.name.endswith('.mat'))
        raw = tar.extractfile(member).read()                 # read in memory; nothing is extracted to disk
    mat = sio.loadmat(io.BytesIO(raw), squeeze_me=True, struct_as_record=False)
    ch = {}
    for c in np.atleast_1d(mat['Channel']):
        label = 'FCz' if c.Name == 'Reference' else c.Name.split('_')[-1]
        ch[label] = np.ravel(c.Loc)[:3].astype(float)
    hp = mat['HeadPoints']
    loc, kinds = np.atleast_2d(hp.Loc), np.atleast_1d(hp.Label)
    fid = {k: loc[:, kinds == k].mean(axis=1) for k in ('NA', 'LPA', 'RPA')}
    return ch, fid


def lemon_positions(names):
    """LEMON digitized positions (EEG_Localizer, 145 of 215 subjects) -> fsaverage head frame (fiducials, then
    ICP on the electrodes with uniform scale); per-channel median over subjects."""
    root = loaders.REAL_ROOT / 'LEMON' / 'raw' / 'EEG_Localizer_BIDS_ID'
    mri_to_head = mne.transforms.invert_transform(_fsaverage_trans())
    lower = {c.lower(): c for c in names}
    per_subject, fits = [], {}
    for path in sorted(root.glob('sub-*.tar.gz')):
        subject = path.name.split('.')[0]
        ch, fid = _lemon_localizer(path)
        ch = {lower[k.lower()]: v for k, v in ch.items() if k.lower() in lower and np.isfinite(v).all() and v.any()}
        montage = mne.channels.make_dig_montage(ch_pos=ch, nasion=fid['NA'], lpa=fid['LPA'], rpa=fid['RPA'],
                                                coord_frame='unknown')
        info = mne.create_info(list(ch), 128.0, 'eeg')
        info.set_montage(montage)                             # to the head frame of the subject's fiducials
        coreg = mne.coreg.Coregistration(info, 'fsaverage', subjects_dir=FS_SUBJECTS, fiducials='auto')
        coreg.set_scale_mode('uniform')
        coreg.fit_fiducials(verbose='ERROR')
        coreg.fit_icp(n_iterations=40, nasion_weight=2.0, verbose='ERROR')
        distance = coreg.compute_dig_mri_distances() * 1000
        scale = float(np.mean(coreg.scale))
        head = {info['ch_names'][i]: info['chs'][i]['loc'][:3] for i in range(len(info['ch_names']))}
        row = []
        for c in names:
            if c not in head:
                row.append(np.full(3, np.nan))
                continue
            mri = mne.transforms.apply_trans(coreg.trans, head[c]) / scale
            row.append(mne.transforms.apply_trans(mri_to_head, mri))
        per_subject.append(row)
        fits[subject] = dict(scale=round(scale, 3), n_channels=len(ch),
                             electrode_scalp_distance_mm_median=round(float(np.median(distance)), 2))
    per_subject = np.array(per_subject)
    pos = np.nanmedian(per_subject, axis=0)
    if not np.isfinite(pos).all():
        missing = [c for c, p in zip(names, pos) if not np.isfinite(p).all()]
        raise ValueError(f'no digitized position for {missing}')
    spread = np.nanmedian(np.linalg.norm(per_subject - pos, axis=2), axis=0) * 1000
    return pos, dict(positions=f'LEMON digitization ({len(fits)} subjects) fitted to fsaverage (fiducials, ICP on '
                               'electrodes, uniform scale); per-channel median over subjects',
                     coregistration=fits,
                     channel_spread_mm=dict(median=float(np.median(spread)), max=float(spread.max()))), spread


# LEMON digitized positions are not used for the template leadfield (checked 2026-11-24, reports/wp0/forward_loop.md):
# the localizer files carry only NA/LPA/RPA and electrodes, no head shape. A fiducial-only fit leaves electrodes
# 17-23 mm off the fsaverage scalp (the landmarks differ from fsaverage's), and ICP on the electrodes alone lets the
# cap slide 10-19 mm posterior (rotation about the left-right axis is unconstrained on a near-spherical scalp).
# They are kept for individual-head models (WP5), where fiducials and MRI belong to the same head.
def layout(dataset, lemon_digitized=False):
    names = recorded_order(dataset)
    spread = None
    if dataset == 'lemon' and lemon_digitized:
        pos, meta, spread = lemon_positions(names)
    elif dataset in ('gigadb', 'lemon', 'eegmmidb'):
        pos, meta = _standard_positions(names), dict(positions='standard_1005 by label')
    elif dataset == 'ssvep':
        pos, meta = ssvep_positions(names)
    elif dataset == 'ds000117':
        pos, meta, spread = ds000117_positions(names)
    else:
        raise ValueError(dataset)
    return names, pos, meta, spread


# ---------------------------------------------------------------- forward
def compute_leadfield(names, pos_head, rr, nn, bem_solution=None):
    """Fixed-orientation EEG leadfield (V/(A·m), unreferenced) and the electrodes projected onto the BEM scalp.
    `bem_solution` (path or ConductorModel) defaults to the fsaverage 3-layer solution BEM_SOL."""
    montage = mne.channels.make_dig_montage(ch_pos=dict(zip(names, pos_head)), coord_frame='head')
    info = mne.create_info(names, 128.0, 'eeg')
    info.set_montage(montage)
    src = mne.setup_volume_source_space('fsaverage', pos=dict(rr=rr, nn=nn), subjects_dir=FS_SUBJECTS,
                                        verbose='ERROR')
    if src[0]['nuse'] != len(rr):
        raise ValueError(f'{len(rr) - src[0]["nuse"]} sources fall outside the inner skull')
    if isinstance(bem_solution, mne.bem.ConductorModel):
        sol = bem_solution
    else:
        sol = mne.read_bem_solution(bem_solution or BEM_SOL, verbose='ERROR')
    fwd = mne.make_forward_solution(info, 'fsaverage', src, sol, meg=False, eeg=True, mindist=0.0, verbose='ERROR')
    if fwd['info']['ch_names'] != names or fwd['source_ori'] != mne.io.constants.FIFF.FIFFV_MNE_FREE_ORI:
        raise ValueError('unexpected forward layout')
    gain = fwd['sol']['data'].reshape(len(names), -1, 3)     # free orientation, head frame
    nn_head = mne.transforms.apply_trans(fwd['mri_head_t'], nn, move=False)
    # MNE projects EEG electrodes onto the BEM scalp internally; recompute that projection for the record
    scalp = [s for s in sol['surfs'] if s['id'] == mne.io.constants.FIFF.FIFFV_BEM_SURF_ID_HEAD][0]
    head_to_mri = _fsaverage_trans()
    on_scalp = _project_onto_surface(mne.transforms.apply_trans(head_to_mri, pos_head), scalp, project_rrs=True)[2]
    projected = mne.transforms.apply_trans(mne.transforms.invert_transform(head_to_mri), on_scalp)
    return np.einsum('cik,ik->ci', gain, nn_head), projected


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def build(dataset, rr, nn, source_meta, overwrite=False):
    out = LIBRARY / f'{dataset}.npz'
    if out.exists() and not overwrite:
        print(f'{dataset}: exists, skipped')
        return json.loads(str(np.load(out)['meta']))
    names, pos, meta, spread = layout(dataset)
    leadfield, used = compute_leadfield(names, pos, rr, nn)
    good, bad = subject_channels(dataset)
    missing = {s: sorted(set(c) - set(names)) for s, c in good.items() if set(c) - set(names)}
    if missing:
        raise ValueError(f'channels missing from the {dataset} layout: {missing}')
    referenced = leadfield - leadfield.mean(0)
    meta.update(
        dataset=dataset, n_channels=len(names), n_sources=leadfield.shape[1], units='V/(A*m)',
        reference='none (recording reference); average-reference after selecting a subject\'s good channels',
        orientation='fixed, Cortex_FS_20k VertNormals', sources=f'{CORTEX.name} (sha256 {_sha(CORTEX)})',
        head_model=f'MNE fsaverage BEM 5120x3, conductivity {CONDUCTIVITY} S/m (brain, skull, scalp)',
        mne_version=mne.__version__, n_subjects_processed=len(good),
        scalp_projection_mm=dict(median=float(np.median(np.linalg.norm(used - pos, axis=1)) * 1000),
                                 max=float(np.linalg.norm(used - pos, axis=1).max() * 1000)),
        rank_average_reference=int(np.linalg.matrix_rank(referenced, tol=1e-6 * np.linalg.norm(referenced, 2))),
        **source_meta)
    LIBRARY.mkdir(parents=True, exist_ok=True)
    np.savez(out, leadfield=leadfield, ch_names=np.array(names), ch_pos_head=pos, ch_pos_scalp=used,
             ch_spread_mm=spread if spread is not None else np.zeros(len(names)), meta=json.dumps(meta))
    with h5py.File(LIBRARY / f'{dataset}_gain.h5', 'w') as f:
        f.create_dataset('Gain', data=leadfield.T)           # MATLAB-style layout: sources x channels
        f.create_dataset('ChannelNames', data=np.array(names, dtype='S'))
        f.attrs['units'] = 'V/(A*m)'
        f.attrs['meta'] = json.dumps(meta)
    print(f'{dataset}: {len(names)} channels, rank (average ref) {meta["rank_average_reference"]}, '
          f'scalp projection median {meta["scalp_projection_mm"]["median"]:.1f} mm')
    return meta


def load(dataset):
    with np.load(LIBRARY / f'{dataset}.npz') as z:
        return z['leadfield'], [str(c) for c in z['ch_names']]


def subject_leadfield(dataset, ch_names, reference='average', bridged=None, subject=None):
    """Leadfield rows for one subject's kept channels (its .npz ch_names order), referenced like the data.

    A bridged group is recorded by its first channel; that row is the mean of the group's rows (a bridge records
    about the average potential of its electrodes). Pass `bridged` (qc.json bridged.groups) or `subject`."""
    leadfield, names = load(dataset)
    index = {c: i for i, c in enumerate(names)}
    if bridged is None:
        bridged = bridged_groups(dataset, subject) if subject is not None else []
    members = {g[0]: g for g in bridged}
    rows = np.array([leadfield[[index[m] for m in members.get(c, [c])]].mean(0) for c in ch_names])
    if reference == 'average':
        rows = rows - rows.mean(0)
    elif reference is not None:
        raise ValueError(reference)
    return rows


def compare_with_gain_20k(dataset='gigadb'):
    """Column correlation and scale against the Brainstorm Gain_20k_FS for the channels both share."""
    from Simulation_G2.g2_simulation_core import load_brainstorm_leadfield
    with h5py.File(loaders.DATA_ROOT / 'Anatomy' / 'Chanlocs.mat', 'r') as f:
        refs = f['chanlocs']['labels'][()].ravel()
        old_names = [''.join(map(chr, f[r][()].ravel())) for r in refs]
    old = load_brainstorm_leadfield(loaders.DATA_ROOT / 'Anatomy' / 'Gain_20k_FS.mat', 20484)
    new, names = load(dataset)
    lower = {c.lower(): i for i, c in enumerate(names)}
    shared = [(i, lower[c.lower()]) for i, c in enumerate(old_names) if c.lower() in lower]
    a = old[[i for i, _ in shared]]
    b = new[[j for _, j in shared]]
    a, b = a - a.mean(0), b - b.mean(0)
    r = (a * b).sum(0) / np.linalg.norm(a, axis=0) / np.linalg.norm(b, axis=0)
    ratio = np.linalg.norm(b, axis=0) / np.linalg.norm(a, axis=0)
    return dict(n_shared_channels=len(shared), column_r_median=float(np.median(r)),
                column_r_p05=float(np.percentile(r, 5)), column_r_min=float(r.min()),
                fraction_r_below_0_9=float((r < 0.9).mean()),
                norm_ratio_new_over_old_median=float(np.median(ratio)),
                norm_ratio_p05_p95=[float(x) for x in np.percentile(ratio, [5, 95])])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--datasets', nargs='+', default=['gigadb', 'lemon', 'eegmmidb', 'ssvep', 'ds000117'])
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    mne.set_log_level('ERROR')
    rr, nn, source_meta = cortex_sources()
    index_path = LIBRARY / 'index.json'
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    for dataset in args.datasets:
        index[dataset] = build(dataset, rr, nn, source_meta, overwrite=args.overwrite)
    if 'gigadb' in index:
        index['_check_vs_Gain_20k_FS'] = compare_with_gain_20k('gigadb')
        print('vs Gain_20k_FS:', index['_check_vs_Gain_20k_FS'])
    index_path.write_text(json.dumps(index, indent=1))


if __name__ == '__main__':
    main()
