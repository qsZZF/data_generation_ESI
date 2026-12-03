"""Dataset loaders for WP0: each returns a Subject with native-rate EEG (volts, montage set).

A Recording is a Raw (continuous) or Epochs (SSVEP benchmark is distributed epoched). `windows` lists
2 s analysis windows as (onset_s, label): onset relative to the recording start for Raw, relative to each
epoch's time zero for Epochs (then `epoch_labels` names each epoch). Recordings with output=False
are used only for bad-channel detection and the ICA fit (e.g. GigaDB imagery and eye-movement runs).
"""
from __future__ import annotations

import re
import shutil
import tarfile
from dataclasses import dataclass, field
from pathlib import Path

import mne
import numpy as np
import scipy.io as sio

DATA_ROOT = Path(__file__).resolve().parents[3] / 'Dataset'
REAL_ROOT = DATA_ROOT / 'RealEEG'
WINDOW_S = 2.0
mne.set_log_level('ERROR')


@dataclass
class Recording:
    name: str
    inst: object                     # mne.io.BaseRaw or mne.BaseEpochs, EEG channels only, volts
    windows: list                    # [(onset_s, label)]
    output: bool = True
    epoch_labels: list | None = None
    meta: dict = field(default_factory=dict)


@dataclass
class Subject:
    dataset: str
    subject: str
    recordings: list
    meta: dict = field(default_factory=dict)


def _standard_montage(inst):
    inst.set_montage(mne.channels.make_standard_montage('standard_1005'), match_case=False, on_missing='raise')
    return inst


def _consecutive(duration_s, label, start_s=0.0):
    return [(start_s + k * WINDOW_S, label) for k in range(int((duration_s - start_s) // WINDOW_S))]


# ---------------------------------------------------------------- GigaDB (Cho et al. 2017), Biosemi 64, 512 Hz
# The .mat values are not µV: blinks at Fp1 (1-45 Hz, average reference) peak at 5,000-9,000 units and resting
# channels have SD 140-310 units. Read as BioSemi ADC counts (31.25 nV) this gives 150-280 µV blinks and
# 4-10 µV resting SD, as expected. Inferred, not documented by the dataset.
GIGADB_VOLTS_PER_UNIT = 31.25e-9


def gigadb_subjects():
    return [f'{i:02d}' for i in range(1, 53) if (DATA_ROOT / 'GigaDB' / f's{i:02d}.mat').exists()]


def _gigadb_names():
    rows = (DATA_ROOT / 'GigaDB' / 'mchan.ced').read_text().splitlines()[1:]
    names = {int(r.split('\t')[0]): r.split('\t')[1].strip() for r in rows if r.strip()}
    return [names[i] for i in range(1, 65)]


def load_gigadb(subject):
    eeg = sio.loadmat(DATA_ROOT / 'GigaDB' / f's{subject}.mat', squeeze_me=True, struct_as_record=False)['eeg']
    sfreq = float(eeg.srate)
    info = mne.create_info(_gigadb_names(), sfreq, 'eeg')

    def raw(block):  # Biosemi ADC counts (31.25 nV), no reference (CMS/DRL); rows 65-68 are EMG
        r = mne.io.RawArray(np.asarray(block, float)[:64] * GIGADB_VOLTS_PER_UNIT, info.copy())
        return _standard_montage(r)

    rest = raw(eeg.rest)
    recordings = [Recording('rest', rest, _consecutive(rest.times[-1], 'rest_eo'))]
    for name in ('imagery_left', 'imagery_right'):
        recordings.append(Recording(name, raw(getattr(eeg, name)), [], output=False))
    for k, block in enumerate(np.atleast_1d(eeg.noise)):  # blinks, eye and head movements: helps the eye ICs
        recordings.append(Recording(f'noise{k + 1}', raw(block), [], output=False))
    return Subject('GigaDB', f'sub-{subject}', recordings,
                   dict(native_sfreq=sfreq, reference='none (Biosemi CMS/DRL)', line_freq=60,
                        unit_conversion='31.25 nV per stored unit (inferred from blink and resting amplitudes)',
                        positions='standard_1005 by label (subject digitization in senloc not used)'))


# ---------------------------------------------------------------- MPI LEMON, 61 EEG + VEOG, 2500 Hz, FCz reference
LEMON_CODES = {'S200': 'rest_eo', 'S210': 'rest_ec',  # verified on occipital alpha, see RealEEG/README.md
               'S208': 'rest_ec'}  # sub-032385 only: S210 with bit 1 missing, same block order, higher alpha


def lemon_subjects():
    tars = sorted((REAL_ROOT / 'LEMON' / 'raw' / 'EEG_Raw_BIDS_ID').glob('sub-*.tar.gz'))
    return [t.name[:-7] for t in tars]


def load_lemon(subject, scratch):
    tar = REAL_ROOT / 'LEMON' / 'raw' / 'EEG_Raw_BIDS_ID' / f'{subject}.tar.gz'
    work = Path(scratch) / subject
    shutil.rmtree(work, ignore_errors=True)
    with tarfile.open(tar) as handle:
        handle.extractall(work, filter='data')
    try:
        vhdr = next(work.rglob('*.vhdr'))
        stem = vhdr.stem
        text = re.sub(r'^(DataFile|MarkerFile)=.*?\.(eeg|vmrk)$', lambda m: f'{m.group(1)}={stem}.{m.group(2)}',
                      vhdr.read_text(encoding='utf-8', errors='replace'), flags=re.M)
        vhdr.write_text(text, encoding='utf-8')
        on_disk = mne.io.read_raw_brainvision(vhdr, eog=('VEOG',), preload=True)
        # Detach from the extracted files, which are deleted below (MNE re-checks file names on crop).
        raw = mne.io.RawArray(on_disk.get_data(), on_disk.info, first_samp=on_disk.first_samp)
        raw.set_annotations(on_disk.annotations)
        del on_disk
    finally:
        shutil.rmtree(work, ignore_errors=True)
    raw.pick('eeg')
    mne.add_reference_channels(raw, 'FCz', copy=False)   # online reference restored as a zero channel
    _standard_montage(raw)
    onsets = {}
    for onset, desc in zip(raw.annotations.onset, raw.annotations.description):
        code = desc.split('/')[-1].replace(' ', '')
        if code in LEMON_CODES:
            onsets.setdefault(code, []).append(float(onset))
    windows, previous = [], None
    for onset, code in sorted((t, c) for c, ts in onsets.items() for t in ts):
        if onset + WINDOW_S > raw.times[-1]:
            continue
        label = LEMON_CODES[code] + ('_blockstart' if code != previous else '')
        windows.append((onset, label))
        previous = code
    raw.set_annotations(None)
    if not windows:
        raise ValueError(f'unusable: no eyes-open/closed markers ({raw.times[-1]:.0f} s recorded)')
    return Subject('LEMON', subject, [Recording('rest', raw, windows)],
                   dict(native_sfreq=raw.info['sfreq'], reference='FCz (restored as zero channel)', line_freq=50,
                        reference_channels=['FCz'],
                        positions='standard_1005 by label; digitized positions in EEG_Localizer_BIDS_ID when present'))


# ---------------------------------------------------------------- PhysioNet EEG Motor Movement/Imagery, 64 ch, 160 Hz
EEGMMIDB_EXCLUDED = {88, 89, 92, 100}  # wrong sampling rate or annotation timing
EEGMMIDB_TASKS = {(3, 7, 11): ('exec_left_fist', 'exec_right_fist'),
                  (4, 8, 12): ('imag_left_fist', 'imag_right_fist'),
                  (5, 9, 13): ('exec_both_fists', 'exec_both_feet'),
                  (6, 10, 14): ('imag_both_fists', 'imag_both_feet')}


def eegmmidb_subjects():
    root = REAL_ROOT / 'EEGMMIDB' / 'raw'
    found = sorted({int(p.name[1:4]) for p in root.rglob('S???R01.edf')})
    return [f'{i:03d}' for i in found if i not in EEGMMIDB_EXCLUDED]


def load_eegmmidb(subject):
    root = REAL_ROOT / 'EEGMMIDB' / 'raw'
    recordings = []
    for run in range(1, 15):
        path = next(root.rglob(f'S{subject}R{run:02d}.edf'))
        raw = mne.io.read_raw_edf(path, preload=True)
        mne.datasets.eegbci.standardize(raw)
        _standard_montage(raw)
        if run in (1, 2):
            windows = _consecutive(raw.times[-1], 'rest_eo' if run == 1 else 'rest_ec')
        else:
            names = next(v for k, v in EEGMMIDB_TASKS.items() if run in k)
            mapping = {'T0': 'task_rest', 'T1': names[0], 'T2': names[1]}
            windows = [(float(o), mapping[d]) for o, d in zip(raw.annotations.onset, raw.annotations.description)
                       if d in mapping and o + WINDOW_S <= raw.times[-1]]
        recordings.append(Recording(f'run{run:02d}', raw, windows))
    return Subject('EEGMMIDB', f'sub-{subject}', recordings,
                   dict(native_sfreq=160.0, reference='as recorded (BCI2000)', line_freq=60, positions='standard_1005'))


# ---------------------------------------------------------------- Tsinghua SSVEP benchmark (Wang et al. 2017), 64 ch
SSVEP_LATENCY_S = 0.14


def ssvep_subjects():
    raw = REAL_ROOT / 'SSVEP_Benchmark' / 'raw'
    return [f'{i:02d}' for i in range(1, 36) if (raw / f'S{i}.mat').exists()]


def load_ssvep(subject):
    raw_dir = REAL_ROOT / 'SSVEP_Benchmark' / 'raw'
    data = sio.loadmat(raw_dir / f'S{int(subject)}.mat')['data']          # [64, 1500, 40 targets, 6 blocks], µV
    montage = mne.channels.read_custom_montage(raw_dir / '64-channels.loc')
    # the .loc file spells some 10-20 names in upper case; positions stay those of the .loc file
    montage.rename_channels({'FP1': 'Fp1', 'FPZ': 'Fpz', 'FP2': 'Fp2', 'FZ': 'Fz', 'CPZ': 'CPz', 'PZ': 'Pz'})
    info =mne.create_info(montage.ch_names, 250.0, 'eeg')
    epochs_data = data.transpose(3, 2, 0, 1).reshape(-1, 64, data.shape[1]) * 1e-6   # block-major, target-minor
    freq_phase = sio.loadmat(raw_dir / 'Freq_Phase.mat')
    freqs, phases = np.ravel(freq_phase['freqs']), np.ravel(freq_phase['phases'])
    targets = np.tile(np.arange(data.shape[2]), data.shape[3])
    epochs = mne.EpochsArray(epochs_data, info, tmin=-0.5, baseline=None)
    epochs.set_montage(montage)
    labels = [f'ssvep_{freqs[t]:.1f}Hz_{phases[t]:.2f}pi' for t in targets]
    windows = [(SSVEP_LATENCY_S, 'stim_a'), (SSVEP_LATENCY_S + WINDOW_S, 'stim_b')]
    return Subject('SSVEP_Benchmark', f'sub-{subject}', [Recording('epochs', epochs, windows, epoch_labels=labels,
                   meta=dict(targets=targets.tolist(), stim_freq=freqs[targets].tolist(), blocks=np.repeat(np.arange(data.shape[3]), data.shape[2]).tolist()))],
                   dict(native_sfreq=250.0, reference='Cz (as distributed)', line_freq=50, reference_channels=['Cz'],
                        distributed_preprocessing='downsampled to 250 Hz, 50 Hz notch; epoched -0.5..5.5 s',
                        positions='64-channels.loc'))


# ---------------------------------------------------------------- Wakeman-Henson faces (OpenNeuro ds000117), 70 EEG
DS117_PRE_S = 0.5


def ds000117_subjects():
    root = REAL_ROOT / 'ds000117' / 'raw'
    return sorted(p.name for p in root.glob('sub-*') if list(p.glob('ses-meg/meg/*_meg.fif')))


def load_ds000117(subject):
    meg = REAL_ROOT / 'ds000117' / 'raw' / subject / 'ses-meg' / 'meg'
    recordings = []
    for fif in sorted(meg.glob(f'{subject}_ses-meg_task-facerecognition_run-*_meg.fif')):
        raw = mne.io.read_raw_fif(fif, preload=False, allow_maxshield=True).pick('eeg').load_data()
        raw.set_annotations(None)
        events = __import__('pandas').read_csv(str(fif).replace('_meg.fif', '_events.tsv'), sep='\t')
        windows = [(float(o) - DS117_PRE_S, str(t)) for o, t in zip(events['onset'], events['trial_type'])
                   if not str(t).startswith('btn')            # button presses are responses, not stimuli
                   and o - DS117_PRE_S >= 0 and o - DS117_PRE_S + WINDOW_S <= raw.times[-1]]
        recordings.append(Recording(fif.name.split('_')[3], raw, windows))
    return Subject('ds000117', subject, recordings,
                   dict(native_sfreq=recordings[0].inst.info['sfreq'], reference='nose', line_freq=50,
                        positions='digitized (FIF)', window_event_offset_s=DS117_PRE_S,
                        note='stimulus onsets as in events.tsv; projector delay (~34.5 ms) not corrected'))


LOADERS = dict(gigadb=(gigadb_subjects, load_gigadb), lemon=(lemon_subjects, load_lemon),
               eegmmidb=(eegmmidb_subjects, load_eegmmidb), ssvep=(ssvep_subjects, load_ssvep),
               ds000117=(ds000117_subjects, load_ds000117))
DATASET_DIRS = dict(gigadb='GigaDB', lemon='LEMON', eegmmidb='EEGMMIDB', ssvep='SSVEP_Benchmark', ds000117='ds000117')
