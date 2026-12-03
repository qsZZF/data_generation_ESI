"""Real-data statistics per subject, cached (T0.08). Only calibration and validation subjects are read;
asking for a test subject raises (Agent rule 5) unless `allow_test=True` is passed explicitly in P4.

    python -m stats.real --datasets gigadb lemon eegmmidb ssvep ds000117 --jobs 10
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import re
from pathlib import Path

import numpy as np

from . import event, evoked, ongoing

CODE_ROOT = Path(__file__).resolve().parents[1]
REAL = CODE_ROOT.parents[1] / 'Dataset' / 'RealEEG'
CACHE = REAL / 'stats_cache'
DIRS = dict(gigadb='GigaDB', lemon='LEMON', eegmmidb='EEGMMIDB', ssvep='SSVEP_Benchmark', ds000117='ds000117')
SFREQ = 128.0
SSVEP_OCCIPITAL = ('Pz', 'PO5', 'PO3', 'POz', 'PO4', 'PO6', 'O1', 'Oz', 'O2')
SSVEP_SPAN_S = (0.14, 4.14)            # after onset; epochs start at −0.5 s
MMIDB_EXEC, MMIDB_IMAG = ('run03', 'run07', 'run11'), ('run04', 'run08', 'run12')
LEAKAGE_ERROR = 'test-split subject requested before P4'


def split_manifest():
    return json.loads((CODE_ROOT / 'split_manifest.json').read_text(encoding='utf-8'))


def subjects(dataset, splits=('calibration', 'validation'), selected_only=True, allow_test=False):
    if 'test' in splits and not allow_test:
        raise PermissionError(LEAKAGE_ERROR)
    table = split_manifest()['real'][dataset]['subjects']
    return sorted(s for s, v in table.items() if v['split'] in splits and (v['status'] == 'selected' or not selected_only))


def split_of(dataset, subject):
    return split_manifest()['real'][dataset]['subjects'][subject]['split']


def _positions(dataset, names):
    from RealEEG import leadfield as lf
    with np.load(lf.LIBRARY / f'{dataset}.npz') as z:
        pos = dict(zip([str(c) for c in z['ch_names']], z['ch_pos_head']))
    return np.array([pos[c] for c in names])


def _guard(dataset, subject, allow_test=False):
    if split_of(dataset, subject) == 'test' and not allow_test:
        raise PermissionError(f'{LEAKAGE_ERROR}: {dataset} {subject}')


def _ongoing_windows(files, dataset, keep_labels=None):
    rows, labels = [], []
    bins = None
    for f in files:
        with np.load(f) as z:
            x, names = z['data'], [str(c) for c in z['ch_names']]
            starts, good, lab = z['window_start'], z['window_good'], z['window_label']
        if bins is None:
            bins = ongoing.distance_bins(_positions(dataset, names))
        n = int(2 * SFREQ)
        for s, g, l in zip(starts, good, lab):
            if not g or (keep_labels and str(l) not in keep_labels):
                continue
            rows.append([ongoing.window_measures(x[:, s:s + n], SFREQ, bins)[k] for k in ongoing.STAT_NAMES])
            labels.append(str(l))
    return np.array(rows), labels


def subject_stats(dataset, subject, allow_test=False):
    _guard(dataset, subject, allow_test)
    folder = REAL / DIRS[dataset] / 'derivatives' / 'wp0_128hz' / subject
    out = dict(subject=subject, split=split_of(dataset, subject))
    if dataset in ('gigadb', 'lemon'):
        w, labels = _ongoing_windows(sorted(folder.glob('*.npz')), dataset)
    elif dataset == 'eegmmidb':
        w, labels = _ongoing_windows([folder / 'run01.npz', folder / 'run02.npz'], dataset)
        out['erd'] = _mmidb_erd(folder)
    elif dataset == 'ssvep':
        w, labels = np.zeros((0, len(ongoing.STAT_NAMES))), []
        out['ssvep'] = _ssvep(folder)
    else:
        w, labels = np.zeros((0, len(ongoing.STAT_NAMES))), []
        out['evoked'] = _evoked(folder)
    out['window_stats'], out['window_labels'] = w, labels
    if len(w):
        out['median'] = dict(zip(ongoing.STAT_NAMES, np.nanmedian(w, axis=0).tolist()))
        if dataset == 'lemon':
            a = ongoing.STAT_NAMES.index('band_alpha')
            ec = [r[a] for r, l in zip(w, labels) if l.startswith('rest_ec')]
            eo = [r[a] for r, l in zip(w, labels) if l.startswith('rest_eo')]
            out['alpha_fraction_ec_over_eo'] = float(np.median(ec) / np.median(eo))
    return out


def _windows_by_label(path, n=int(2 * SFREQ)):
    with np.load(path) as z:
        x, names = z['data'], [str(c) for c in z['ch_names']]
        groups = {}
        for s, g, l in zip(z['window_start'], z['window_good'], z['window_label']):
            if g and s + n <= x.shape[1]:
                groups.setdefault(str(l), []).append(x[:, s:s + n])
    return {k: np.array(v) for k, v in groups.items()}, names


def _mmidb_erd(folder):
    out = {}
    for mode, runs in (('exec', MMIDB_EXEC), ('imag', MMIDB_IMAG)):
        task = {'left': [], 'right': []}
        rest, names = [], None
        for r in runs:
            groups, names = _windows_by_label(folder / f'{r}.npz')
            rest += list(groups.get('task_rest', []))
            for side in task:
                task[side] += list(groups.get(f'{mode}_{side}_fist', []))
        rest = np.array(rest)
        if any(c not in names for c in MOTOR_CHANNELS):
            out[mode] = None
            continue
        idx = {h: names.index(c) for h, c in event.MOTOR.items()}
        res = {}
        for side, contra_h, ipsi_h in (('left', 'right', 'left'), ('right', 'left', 'right')):
            t = np.array(task[side])
            res[side] = dict(
                mu_erd_contra=event.erd(t, rest, SFREQ, idx[contra_h], event.MU),
                mu_erd_ipsi=event.erd(t, rest, SFREQ, idx[ipsi_h], event.MU),
                beta_erd_contra=event.erd(t, rest, SFREQ, idx[contra_h], event.BETA),
                beta_erd_ipsi=event.erd(t, rest, SFREQ, idx[ipsi_h], event.BETA),
                mu_onset_ms=event.onset_ms(t, rest, SFREQ, idx[contra_h]),
                n_task=len(t))
            res[side]['mu_lateralization'] = res[side]['mu_erd_contra'] - res[side]['mu_erd_ipsi']
            res[side]['beta_lateralization'] = res[side]['beta_erd_contra'] - res[side]['beta_erd_ipsi']
        res['n_rest'] = len(rest)
        out[mode] = res
    return out


MOTOR_CHANNELS = tuple(event.MOTOR.values())


def _ssvep(folder):
    with np.load(folder / 'epochs.npz') as z:
        x, names, labels, tmin = z['data'], [str(c) for c in z['ch_names']], [str(l) for l in z['epoch_labels']], float(z['tmin'])
        good_epochs = sorted(set(int(e) for e, g in zip(z['window_epoch'], z['window_good']) if g))
    occ = [names.index(c) for c in SSVEP_OCCIPITAL if c in names]
    i0, i1 = (int(round((v - tmin) * SFREQ)) for v in SSVEP_SPAN_S)
    freq = np.array([float(re.search(r'_([\d.]+)Hz', l).group(1)) for l in labels])
    # labels print the Freq_Phase.mat phase in radians followed by 'pi' (e.g. 1.57pi = pi/2)
    stim_phase = {f: float(re.search(r'Hz_([\d.]+)pi', l).group(1)) for f, l in zip(freq, labels)}
    snr1, snr2, by_freq = [], [], {}
    for e in good_epochs:
        seg = x[e][:, i0:i1]
        snr1.append(np.mean(event.ssvep_snr(seg[occ], SFREQ, freq[e])))
        snr2.append(np.mean(event.ssvep_snr(seg[occ], SFREQ, 2 * freq[e])))
        by_freq.setdefault(freq[e], []).append(seg)
    phases, freqs, topo = [], [], []
    for f, segs in by_freq.items():
        avg = np.mean(segs, axis=0)
        a = event.regression_amplitude(avg, SFREQ, f, t0=SSVEP_SPAN_S[0])
        phases.append(np.angle(np.mean(a[occ]) * np.exp(-1j * stim_phase[f]))); freqs.append(f)
        topo.append(np.abs(a) / np.linalg.norm(np.abs(a)))
    return dict(snr_f_db=float(10 * np.log10(np.median(snr1))), snr_2f_db=float(10 * np.log10(np.median(snr2))),
                apparent_latency_ms=event.phase_slope(freqs, phases), n_epochs=len(good_epochs),
                occipital_fraction=float(np.mean([np.sum(t[occ] ** 2) for t in topo])),
                topography=dict(zip(names, np.mean(topo, axis=0).tolist())))


def _evoked(folder):
    conds = dict(famous='FF', unfamiliar='UF', scrambled='SF')
    trials = {c: [] for c in conds}
    names = None
    for f in sorted(folder.glob('run-*.npz')):
        groups, names = _windows_by_label(f)
        for c, code in conds.items():
            for label, w in groups.items():
                if label.endswith(code):
                    trials[c] += list(w)
    rng = np.random.default_rng(0)
    return {c: evoked.condition_measures(np.array(t), SFREQ, rng) for c, t in trials.items()}


def _job(args):
    dataset, subject = args
    try:
        return subject_stats(dataset, subject)
    except Exception as error:                            # recorded, not hidden
        return dict(subject=subject, error=f'{type(error).__name__}: {error}')


def build(dataset, jobs=8):
    subs = subjects(dataset)
    CACHE.mkdir(parents=True, exist_ok=True)
    with cf.ProcessPoolExecutor(jobs) as pool:
        results = list(pool.map(_job, [(dataset, s) for s in subs]))
    windows, owner, labels, summary = [], [], [], {}
    for r in results:
        w = r.pop('window_stats', np.zeros((0, len(ongoing.STAT_NAMES))))
        windows.append(w); owner += [r['subject']] * len(w); labels += r.pop('window_labels', [])
        summary[r['subject']] = r
    np.savez_compressed(CACHE / f'{dataset}_windows.npz', stats=np.concatenate(windows) if windows else windows,
                        stat_names=np.array(ongoing.STAT_NAMES), subject=np.array(owner), label=np.array(labels))
    (CACHE / f'{dataset}_subjects.json').write_text(json.dumps(summary, indent=1, default=float), encoding='utf-8')
    errors = [s for s, r in summary.items() if 'error' in r]
    print(f'{dataset}: {len(summary)} subjects (calibration + validation), {len(owner)} windows, errors {errors}')
    return summary


def extend_evoked_cache(keys, split, *, allow_validation=False):
    """Add new evoked statistics (`keys`) to the cached ds000117 condition values of one split, by recomputing
    `_evoked` (same seed). Every value already cached must come out identical, else nothing is written. Validation
    subjects only with allow_validation=True (inside a look: acceptance-v5 computes topo_top2_share for the
    validation subjects in the P2 look). Returns {subject: {condition: {key: value}}} of what was added."""
    if split == 'validation' and not allow_validation:
        raise SystemExit('validation values of a new statistic are computed only inside a look')
    if split not in ('calibration', 'validation'):
        raise SystemExit(f'split {split!r} not allowed')
    path = CACHE / 'ds000117_subjects.json'
    cache = json.loads(path.read_text())
    added = {}
    for s in subjects('ds000117', splits=(split,)):
        folder = REAL / DIRS['ds000117'] / 'derivatives' / 'wp0_128hz' / s
        fresh = _evoked(folder)
        for c, old in cache[s]['evoked'].items():
            for k, v in old.items():
                if k == 'rms_curve':
                    continue
                if not np.isclose(float(fresh[c][k]), float(v), rtol=0, atol=1e-12, equal_nan=True):
                    raise RuntimeError(f'{s}/{c}/{k}: recomputed {fresh[c][k]} != cached {v}; cache not extended')
            for k in keys:
                old[k] = float(fresh[c][k])
                added.setdefault(s, {}).setdefault(c, {})[k] = old[k]
    path.write_text(json.dumps(cache, indent=1, default=float), encoding='utf-8')
    return added


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+', default=list(DIRS))
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args(argv)
    for d in args.datasets:
        build(d, args.jobs)


if __name__ == '__main__':
    main()
