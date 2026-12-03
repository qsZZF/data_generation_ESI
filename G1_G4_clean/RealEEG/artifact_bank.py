"""T1.06: bank of ICA-removed artifact components from CALIBRATION subjects (ongoing datasets).

For each selected calibration subject the final stage of RealEEG.pipeline is rebuilt exactly (native -> 128 Hz ->
1-45 Hz band filter, the subject's bad and bridged channels dropped, average reference). The subject's saved ICA
(`ica.fif`) is then applied twice, with and without each removed component, giving that component's sensor-domain
contribution (µV). The rebuild is checked against the saved cleaned recording (`closure_uv`).

Leakage rule (plan WP1: "ICA 剔除的成分不是纯伪迹真值，用作伪迹残余时要检查目标泄漏"), fixed before the bank is built:
a removed component enters the bank only if
  * its ICLabel brain probability is <= BRAIN_P_MAX, and
  * its contribution has no alpha peak: the 8-13 Hz maximum of the channel-mean spectrum lies at most ALPHA_DB_MAX dB
    above a power-law fit over 2-40 Hz without 7-14 Hz.
Failing components are recorded with their metrics and left out. Windows are the subject's good 2 s windows
(EEGMMIDB: baseline runs 1-2 only, as in the donor bank); up to N_WINDOWS per subject, seeded.

    python -m RealEEG.artifact_bank [--datasets gigadb lemon eegmmidb] [--jobs 12]
Output: Dataset/RealEEG/artifact_bank/<dataset>.npz (one array per subject: windows x channels x 256, µV float32)
        and <dataset>.json (per subject and component: ICLabel class, probabilities, alpha excess, kept or why not).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import traceback
import zlib
from pathlib import Path

import numpy as np

from RealEEG import pipeline as P

ESI_ROOT = Path(__file__).resolve().parents[3]
OUT = ESI_ROOT / 'Dataset' / 'RealEEG' / 'artifact_bank'
DATASETS = ('gigadb', 'lemon', 'eegmmidb')
BRAIN_P_MAX = 0.2
ALPHA_DB_MAX = 3.0
N_WINDOWS = 48
SEED = 20261125
SF = P.TARGET_SFREQ


def alpha_excess_db(x, sfreq=SF):
    """x: windows x channels x time. dB of the 8-13 Hz spectral maximum above a 2-40 Hz power-law fit."""
    f = np.fft.rfftfreq(x.shape[-1], 1 / sfreq)
    p = (np.abs(np.fft.rfft(x * np.hanning(x.shape[-1]), axis=-1)) ** 2).mean(axis=(0, 1))
    fit = (f >= 2) & (f <= 40) & ~((f >= 7) & (f <= 14))
    if p[fit].min() <= 0:
        return None
    b = np.polyfit(np.log(f[fit]), np.log(p[fit]), 1)
    band = (f >= 8) & (f <= 13)
    return float(10 * np.log10(np.max(p[band] / np.exp(np.polyval(b, np.log(f[band]))))))


def _load(dataset, subject):
    from RealEEG import loaders
    load = loaders.LOADERS[dataset][1]
    base = loaders.REAL_ROOT / loaders.DATASET_DIRS[dataset]
    scratch = base / 'derivatives' / '_scratch'
    sub = load(subject, scratch) if dataset == 'lemon' else load(subject.replace('sub-', ''))
    return sub, base / 'derivatives' / P.DERIVATIVE / subject


def subject_bank(dataset, subject):
    import mne
    from mne.preprocessing import read_ica
    mne.set_log_level('ERROR')
    sub, folder = _load(dataset, subject)
    qc = json.loads((folder / 'qc.json').read_text())
    names = sub.recordings[0].inst.ch_names
    # subjects processed before the bridge step (step 3b) have no `bridged` entry: no bridge drops (closure checks it)
    groups = qc.get('bridged', {}).get('groups', [])
    drop = [n for n in names if n in qc['bad_channels']] + [c for g in groups for c in g[1:]]
    ica = read_ica(folder / 'ica.fif')
    removed = list(qc['ica']['removed_indices'])
    if sorted(ica.exclude) != sorted(removed):
        raise ValueError('ica.fif exclude list differs from qc.json')
    ica.exclude = []                          # MNE merges apply(exclude=...) with ica.exclude; set it per call
    probs = np.asarray(qc['ica']['iclabel'])
    classes = qc['ica']['classes']
    n = int(2 * SF)
    per_comp = {k: [] for k in removed}
    closure, ch_names, n_good = 0.0, None, 0
    for rec in sub.recordings:
        if not rec.output or (dataset == 'eegmmidb' and rec.name not in ('run01', 'run02')):
            continue
        f = P.resample(rec.inst.copy(), SF)
        f.filter(*P.BANDS[dataset], phase='zero', fir_design='firwin')
        f.drop_channels(drop)
        f.set_eeg_reference('average', projection=False)

        def cleaned(exclude):
            g = f.copy()
            ica.apply(g, exclude=list(exclude))
            g.set_eeg_reference('average', projection=False)
            return g.get_data() * 1e6

        saved = np.load(folder / f'{rec.name}.npz')
        after = cleaned(removed)
        closure = max(closure, float(np.max(np.abs(after - saved['data']))))
        before = f.get_data() * 1e6
        ch_names = list(f.ch_names)
        starts = [a for a, g in zip(saved['window_start'], saved['window_good']) if g and a + n <= before.shape[1]]
        n_good += len(starts)
        for k in removed:
            contrib = before - cleaned([k])
            per_comp[k].append(np.stack([contrib[:, a:a + n] for a in starts]) if starts else np.zeros((0, len(ch_names), n)))
        rec.inst = None
    comps, keep = [], []
    for k in removed:
        w = np.concatenate(per_comp[k], 0)
        ax = alpha_excess_db(w) if len(w) else None
        cls = classes[int(np.argmax(probs[k]))]
        ok_brain = probs[k][classes.index('brain')] <= BRAIN_P_MAX
        ok_alpha = ax is not None and ax <= ALPHA_DB_MAX
        reason = None if (ok_brain and ok_alpha) else ('brain probability' if not ok_brain else 'alpha peak')
        comps.append(dict(index=int(k), iclabel=cls, p_top=float(probs[k].max()),
                          p_brain=float(probs[k][classes.index('brain')]), alpha_excess_db=ax,
                          rms_uv=float(np.sqrt(np.mean(w ** 2))) if len(w) else None, kept=reason is None,
                          excluded_because=reason))
        if reason is None:
            keep.append(w)
    meta = dict(subject=subject, n_channels=len(ch_names or []), ch_names=ch_names, n_good_windows=n_good,
                closure_uv=closure, n_removed=len(removed), n_kept=len(keep), components=comps)
    if not keep or n_good == 0:
        return meta, None
    residual = np.sum(keep, axis=0)
    rng = np.random.default_rng([SEED, zlib.crc32(dataset.encode()), zlib.crc32(subject.encode())])
    pick = np.sort(rng.choice(len(residual), min(N_WINDOWS, len(residual)), replace=False))
    meta['n_windows'] = int(len(pick))
    meta['residual_alpha_excess_db'] = alpha_excess_db(residual)
    return meta, residual[pick].astype(np.float32)


def _job(args):
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    dataset, subject = args
    try:
        return dataset, subject, *subject_bank(dataset, subject)
    except Exception as error:      # reported per subject
        return dataset, subject, dict(subject=subject, error=f'{type(error).__name__}: {error}',
                                      trace=traceback.format_exc()[-600:]), None


def main(argv=None):
    from stats.real import subjects
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+', default=list(DATASETS))
    parser.add_argument('--jobs', type=int, default=12)
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(d, s) for d in args.datasets for s in subjects(d, splits=('calibration',))]
    banks = {d: {} for d in args.datasets}
    metas = {d: [] for d in args.datasets}
    with cf.ProcessPoolExecutor(args.jobs) as pool:
        for i, (d, s, meta, arr) in enumerate(pool.map(_job, jobs), 1):
            metas[d].append(meta)
            if arr is not None:
                banks[d][s] = arr
            print(f'[{i}/{len(jobs)}] {d} {s} ' + (meta['error'] if 'error' in meta else
                  f"kept {meta['n_kept']}/{meta['n_removed']} closure {meta['closure_uv']:.2e} uV"), flush=True)
    for d in args.datasets:
        np.savez_compressed(OUT / f'{d}.npz', **banks[d])
        (OUT / f'{d}.json').write_text(json.dumps(dict(
            dataset=d, split='calibration', brain_p_max=BRAIN_P_MAX, alpha_db_max=ALPHA_DB_MAX, n_windows=N_WINDOWS,
            seed=SEED, subjects=metas[d]), indent=1, default=float), encoding='utf-8')
        print(d, 'subjects in bank', len(banks[d]), 'of', len(metas[d]), flush=True)


if __name__ == '__main__':
    main()
