"""T2.05: spectral peak prominence of real ongoing EEG (calibration subjects) and of the NMM time-course libraries.

    python -m wp2.t215_prominence real --jobs 20      # reference: per-subject prominence, calibration only
    python -m wp2.t215_prominence library             # current G3 / G4 library rows against 2 x real p99

Definition (stats.spectral.peak_prominence): largest peak above a robust aperiodic fit on 2-40 Hz, as a linear power
ratio. Real unit = subject: median-channel Welch PSD of every good 2 s window (as stats.ongoing), averaged over the
subject's windows. Simulated unit = one stored library row (one region's recording): Welch PSD with 2 s Hann segments,
50 % overlap, at the library rate (128 Hz). acceptance-v5 sheet threshold: NMM prominence <= 2 x real 99th percentile
(unit subject; T2.05, T2.11). Source rows are compared with scalp spectra on purpose: projection only mixes peaks
into broader scalp spectra, so a row-level limit is the stricter reading.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
OUT = CODE_ROOT / 'reports' / 'wp2' / 't215'
DATASETS = ('gigadb', 'lemon', 'eegmmidb')
SFREQ = 128.0
NSEG = 256


def _subject_spectrum(args):
    dataset, subject = args
    from stats.real import DIRS, REAL, _guard
    from stats.spectral import peak_prominence, psd
    _guard(dataset, subject)
    folder = REAL / DIRS[dataset] / 'derivatives' / 'wp0_128hz' / subject
    files = [folder / 'run01.npz', folder / 'run02.npz'] if dataset == 'eegmmidb' else sorted(folder.glob('*.npz'))
    acc, n, by_label = None, 0, {}
    for path in files:
        with np.load(path) as z:
            x, starts, good, lab = z['data'], z['window_start'], z['window_good'], z['window_label']
        for s, g, l in zip(starts, good, lab):
            if not g:
                continue
            w = x[:, s:s + NSEG].astype(float)
            w = w - w.mean(axis=0, keepdims=True)                 # average reference, as the ongoing statistics
            f, p = psd(w, SFREQ)
            pm = np.median(p, axis=0)
            acc = pm if acc is None else acc + pm
            n += 1
            key = str(l).split('_')[1] if dataset == 'lemon' else 'all'
            by_label.setdefault(key, []).append(pm)
    if not n:
        return dict(dataset=dataset, subject=subject, n_windows=0)
    pf, ratio, expo = peak_prominence(f, acc / n)
    out = dict(dataset=dataset, subject=subject, n_windows=n, peak_hz=pf, prominence=ratio, exponent=expo)
    if dataset == 'lemon':
        out['by_condition'] = {k: dict(zip(('peak_hz', 'prominence', 'exponent'), peak_prominence(f, np.mean(v, 0))))
                               for k, v in by_label.items()}
    return out


def real_reference(jobs):
    from stats.real import subjects
    work = [(d, s) for d in DATASETS for s in subjects(d, splits=('calibration',))]
    with cf.ProcessPoolExecutor(jobs) as ex:
        rows = list(ex.map(_subject_spectrum, work))
    rows = [r for r in rows if r['n_windows']]
    v = np.array([r['prominence'] for r in rows])
    ref = dict(definition=__doc__.split('Definition')[1].split('acceptance-v5')[0].strip(),
               split='calibration', n_subjects=len(rows),
               p50=float(np.percentile(v, 50)), p90=float(np.percentile(v, 90)), p99=float(np.percentile(v, 99)),
               max=float(v.max()), limit=float(2 * np.percentile(v, 99)),
               per_dataset={d: dict(n=int(sum(r['dataset'] == d for r in rows)),
                                    p50=float(np.percentile([r['prominence'] for r in rows if r['dataset'] == d], 50)),
                                    p99=float(np.percentile([r['prominence'] for r in rows if r['dataset'] == d], 99)),
                                    peak_hz_median=float(np.median([r['peak_hz'] for r in rows if r['dataset'] == d])))
                            for d in DATASETS},
               subjects=rows)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'real_prominence.json').write_text(json.dumps(ref, indent=1), encoding='utf-8')
    return ref


def row_prominence(row, srate=SFREQ):
    from stats.spectral import peak_prominence, psd
    f, p = psd(np.asarray(row, float), srate, nperseg=int(2 * srate))
    return peak_prominence(f, p)


def load_reference():
    return json.loads((OUT / 'real_prominence.json').read_text(encoding='utf-8'))


def library_report(cache_dir=None):
    import yaml
    cfg = yaml.safe_load((CODE_ROOT / 'Simulation_Compose' / 'compose.default.yaml').read_text(encoding='utf-8'))
    cache = Path(cache_dir) if cache_dir else CODE_ROOT / cfg['assets']['timecourse_cache_dir']
    ref = load_reference()
    out = {}
    for g in ('G3', 'G4'):
        with np.load(cache / f'{g}.npz') as z:
            data, meta = z['data'], json.loads(str(z['metadata_json']))
        res = np.array([[row_prominence(r) for r in rec] for rec in data])      # recordings x regions x 3
        pr = res[..., 1]
        labels = meta.get('labels', [str(i) for i in range(len(data))])
        out[g] = dict(shape=list(data.shape), prominence_percentiles=dict(zip(
            ('p10', 'p50', 'p90', 'p99', 'max'), np.percentile(pr, [10, 50, 90, 99, 100]).tolist())),
            fraction_over_limit=float(np.mean(pr > ref['limit'])),
            per_recording=[dict(label=l, median=float(np.median(a)), max=float(a.max()),
                                over_limit=int(np.sum(a > ref['limit'])),
                                peak_hz_median=float(np.median(b))) for l, a, b in zip(labels, pr, res[..., 0])])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('part', choices=('real', 'library'))
    ap.add_argument('--jobs', type=int, default=20)
    ap.add_argument('--cache', default=None)
    a = ap.parse_args(argv)
    if a.part == 'real':
        ref = real_reference(a.jobs)
        print(json.dumps({k: v for k, v in ref.items() if k not in ('subjects', 'definition')}, indent=1))
    else:
        res = library_report(a.cache)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / 'library_prominence.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
        for g, r in res.items():
            print(g, r['shape'], {k: round(v, 1) for k, v in r['prominence_percentiles'].items()},
                  'over limit', round(r['fraction_over_limit'], 3))
            for x in r['per_recording']:
                print('   ', x['label'], round(x['median'], 1), round(x['max'], 1), x['over_limit'], x['peak_hz_median'])


if __name__ == '__main__':
    main()
