"""Unified WP0.2 preprocessing for real EEG.

    python -m RealEEG.pipeline --dataset lemon [--subjects sub-032301 ...] [--jobs 8] [--overwrite]

Per subject (all recordings of a subject share one channel set and one ICA):
 1. Line-noise index on the native, median-referenced data (median channel, dB of the line bin over its
    2-5 Hz flanks).
 2. Broad copy for detection and ICA: resampled to min(256 Hz, native), 1-100 Hz (or 0.45 fs), line notch.
 3. Bad channels on median-referenced data (1-45 Hz, 128 Hz): flat, robust amplitude |z| > 5,
    low correlation (max |r| with any channel < 0.4 in > 5% of 1 s windows), high-frequency noise
    (55-100 Hz / 1-45 Hz power: robust z > 5 and ratio > 0.5).
    Bad channels are dropped, never interpolated; the leadfield must drop the same rows.
 3b. Gel bridges among the remaining channels: electrical distance (median over 1 s windows of var(xi - xj),
    reference-free) below 1% of the subject's median over all pairs. Each bridged group keeps its first channel
    in recorded order and drops the rest; the kept channel's leadfield row is the mean of the group's rows
    (RealEEG.leadfield.subject_leadfield).
 4. Average reference. ICA (Picard, extended infomax equivalent, rank-many components) fitted on the
    1 Hz high-passed broad copy; ICLabel; components whose top class is eye or muscle with p >= 0.7 removed.
 5. Final data: native -> 128 Hz -> band filter (1-45 Hz for ongoing and single-trial data, 0.1-45 Hz for
    event-averaged data), bad channels dropped, average reference, ICA unmixing from step 4 applied.
 6. 2 s windows flagged (not deleted): peak-to-peak > 500 µV, a channel > 4x its typical window SD,
    or a channel < 0.05 µV SD. Averaged data are baseline-corrected (-0.2..0 s) before the check only.
Output: µV float32, one .npz per recording, qc.json and ica.fif per subject, under
<dataset>/derivatives/wp0_128hz/<subject>/.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

TARGET_SFREQ = 128.0
ICA_MAX_SFREQ = 256.0
BANDS = dict(gigadb=(1.0, 45.0), lemon=(1.0, 45.0), eegmmidb=(1.0, 45.0), ssvep=(1.0, 45.0), ds000117=(0.1, 45.0))
BASELINE_S = dict(ds000117=(0.3, 0.5))     # window-relative; the event sits 0.5 s into the window
IC_CLASSES = ('brain', 'muscle', 'eye', 'heart', 'line_noise', 'channel_noise', 'other')
IC_REMOVE, IC_THRESHOLD = ('eye', 'muscle'), 0.7
# ICLabel calls the main SSVEP components "muscle" (narrow peaks at the stimulus frequency and harmonics). Removal may
# cost at most this fraction of the stimulus-locked occipital SSVEP; candidates are restored greedily until it does.
LOCKED_MAX_LOSS = 0.10
LOCKED_WINDOW_S = (0.14, 4.0)   # start after onset, length
LOCKED_CHANNELS = ('Pz', 'PO5', 'PO3', 'POz', 'PO4', 'PO6', 'O1', 'Oz', 'O2')   # the benchmark's usual 9
BAD = dict(flat_sd_v=1e-7, deviation_z=5.0, corr_threshold=0.4, corr_window_s=1.0, corr_bad_fraction=0.05, hf_z=5.0,
           hf_min_ratio=0.5)
# Bridged pairs form a separate mode at 0.002-0.005 of the median pair distance; ordinary neighbours (< 40 mm)
# sit at 0.1-0.3, with the trough at 0.01-0.02 in GigaDB, EEGMMIDB and SSVEP (LEMON has no clear gap).
BRIDGE = dict(ed_ratio=0.01, window_s=1.0)
WINDOW = dict(ptp_uv=500.0, sd_ratio=4.0, flat_sd_uv=0.05)   # 200 µV rejected ordinary EEGMMIDB eyes-closed windows
EXTREME_UV = 500.0                           # 1 s segments beyond this are left out of the ICA fit
DERIVATIVE = 'wp0_128hz'


# ---------------------------------------------------------------- small helpers
def as_2d(inst):
    x = inst.get_data()
    return x if x.ndim == 2 else x.transpose(1, 0, 2).reshape(x.shape[1], -1)


def robust_z(values):
    values = np.asarray(values, float)
    median = np.median(values)
    mad = 1.4826 * np.median(np.abs(values - median))
    return (values - median) / max(mad, 1e-12 * max(abs(median), 1e-30))


def resample(inst, sfreq):
    if abs(inst.info['sfreq'] - sfreq) > 1e-6:
        inst.resample(sfreq, method='polyphase')
    return inst


def line_noise_db(inst, line):
    from scipy.signal import welch
    sfreq = inst.info['sfreq']
    if line + 6 >= sfreq / 2:
        return None
    x = as_2d(inst)
    x = x - np.median(x, axis=0)                 # common-mode line pickup cancels on re-referencing
    nper = int(min(4 * sfreq, x.shape[1]))
    freqs, power = welch(x, sfreq, nperseg=nper)
    distance = np.abs(freqs - line)
    live = power.sum(1) > 0                      # skips a restored all-zero reference channel
    peak = power[live][:, distance <= 0.5].mean(1)
    flank = power[live][:, (distance >= 2) & (distance <= 5)].mean(1)
    return float(np.median(10 * np.log10(np.maximum(peak, 1e-40) / np.maximum(flank, 1e-40))))


def band_power_ratio(x, sfreq, num, den):
    from scipy.signal import welch
    freqs, power = welch(x, sfreq, nperseg=int(min(2 * sfreq, x.shape[1])))
    sel = lambda band: (freqs >= band[0]) & (freqs <= band[1])
    return power[:, sel(num)].sum(1) / np.maximum(power[:, sel(den)].sum(1), 1e-40)


def detect_bad_channels(x, sfreq, names, hf_ratio=None, exempt=()):
    """x: as-recorded reference, 1-45 Hz, volts. Returns {name: [reasons]}.
    `exempt` channels (a restored reference, all zero here) are never flagged and take no part in the tests."""
    reasons = {}
    skip = np.isin(names, list(exempt))
    flag = lambda idx, why: [reasons.setdefault(names[i], []).append(why) for i in np.flatnonzero(idx & ~skip)]
    q75, q25 = np.percentile(x, [75, 25], axis=1)
    amplitude = 0.7413 * (q75 - q25)
    flat = (amplitude < BAD['flat_sd_v']) | (x.std(1) < 1e-12)
    flag(flat, 'flat')
    good = np.flatnonzero(~flat & ~skip)
    deviation = np.zeros(len(names))
    deviation[good] = robust_z(amplitude[good])
    flag(np.abs(deviation) > BAD['deviation_z'], 'deviation')
    length = int(BAD['corr_window_s'] * sfreq)
    n_win = x.shape[1] // length
    if n_win >= 10 and len(good) > 2:
        w = x[good, :n_win * length].reshape(len(good), n_win, length)
        w = w - w.mean(2, keepdims=True)
        w /= np.maximum(np.linalg.norm(w, axis=2, keepdims=True), 1e-30)
        low = np.zeros(len(good))
        for start in range(0, n_win, 200):
            corr = np.abs(np.einsum('iwl,jwl->wij', w[:, start:start + 200], w[:, start:start + 200]))
            corr[:, np.arange(len(good)), np.arange(len(good))] = 0
            low += (corr.max(2) < BAD['corr_threshold']).sum(0)
        fraction = np.zeros(len(names))
        fraction[good] = low / n_win
        flag(fraction > BAD['corr_bad_fraction'], 'low_correlation')
    if hf_ratio is not None:
        hf = np.zeros(len(names))
        hf[good] = robust_z(hf_ratio[good])
        # Muscle makes this ratio heavy-tailed at temporal sites; ICA removes muscle, so a channel is dropped only
        # when it is both an outlier and dominated by 55-100 Hz power (ratio > 0.5; EEG median is ~0.02-0.04).
        flag((hf > BAD['hf_z']) & (hf_ratio > BAD['hf_min_ratio']), 'hf_noise')
    return reasons


def detect_bridges(x, sfreq, names, skip=()):
    """Gel bridges. x: channels x samples (any common reference; the electrical distance is reference-free).
    Returns (groups, pairs): connected groups of bridged channels (names, recorded order, each of size >= 2) and
    the bridged pairs with their distance ratio. Channels in `skip` (bad or exempt) take no part."""
    idx = [i for i, n in enumerate(names) if n not in set(skip)]
    length = int(BRIDGE['window_s'] * sfreq)
    n_win = x.shape[1] // length
    if len(idx) < 3 or n_win < 10:
        return [], []
    w = x[idx, :n_win * length].reshape(len(idx), n_win, length)
    w = w - w.mean(2, keepdims=True)
    ed = np.empty((n_win, len(idx), len(idx)), np.float32)
    for start in range(0, n_win, 200):
        chunk = w[:, start:start + 200]
        cov = np.einsum('iwl,jwl->wij', chunk, chunk) / length
        var = np.diagonal(cov, axis1=1, axis2=2)
        ed[start:start + chunk.shape[1]] = var[:, :, None] + var[:, None, :] - 2 * cov
    ed = np.median(ed, axis=0)
    iu = np.triu_indices(len(idx), 1)
    ratio = ed / max(np.median(ed[iu]), 1e-40)
    parent = list(range(len(idx)))
    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    pairs = []
    for a, b in zip(*iu):
        if ratio[a, b] < BRIDGE['ed_ratio']:
            pairs.append([names[idx[a]], names[idx[b]], round(float(ratio[a, b]), 5)])
            parent[root(a)] = root(b)
    groups = {}
    for k in range(len(idx)):
        groups.setdefault(root(k), []).append(names[idx[k]])
    return [g for g in groups.values() if len(g) > 1], pairs


def locked_contributions(sources, mixing, sfreq, tmin, stim_freq, groups):
    """Complex stimulus-locked response of each component at the given channels: channels x components x
    (groups * 2), from the group-averaged (phase-locked) sources at the stimulus frequency and its 2nd harmonic.
    sources: epochs x components x samples; mixing: channels x components."""
    start, length = LOCKED_WINDOW_S
    s0, n = int(round((start - tmin) * sfreq)), int(round(length * sfreq))
    x = sources[:, :, s0:s0 + n]
    fr = np.fft.rfftfreq(n, 1 / sfreq)
    stim_freq, groups = np.asarray(stim_freq), np.asarray(groups)
    coef = []
    for g in np.unique(groups):
        m = groups == g
        spectrum = np.fft.rfft(x[m].mean(0), axis=-1)
        for f in (stim_freq[m][0], 2 * stim_freq[m][0]):
            coef.append(spectrum[:, int(np.argmin(np.abs(fr - f)))])
    return mixing[:, :, None] * np.array(coef).T[None]


def restore_locked(contrib, exclude, max_loss=LOCKED_MAX_LOSS):
    """Greedily take back excluded components until removing the rest costs at most max_loss of the norm of the
    stimulus-locked response. Returns (restored, loss before, loss after)."""
    total = contrib.sum(1)
    norm = np.linalg.norm(total)

    def loss(removed):
        return 1 - np.linalg.norm(total - contrib[:, removed].sum(1)) / norm if removed else 0.0
    removed, restored = list(exclude), []
    before = loss(removed)
    while removed and loss(removed) > max_loss:
        best = min(removed, key=lambda k: loss([j for j in removed if j != k]))
        removed.remove(best); restored.append(best)
    return restored, float(before), float(loss(removed))


def annotate_extreme(raw):
    import mne
    x = raw.get_data()
    step = int(raw.info['sfreq'])
    onsets = [k / raw.info['sfreq'] for k in range(0, x.shape[1] - step + 1, step)
              if np.abs(x[:, k:k + step]).max() > EXTREME_UV * 1e-6]
    if onsets:
        raw.set_annotations(raw.annotations + mne.Annotations(onsets, 1.0, 'BAD_extreme',
                                                              orig_time=raw.annotations.orig_time))
    return len(onsets)


# ---------------------------------------------------------------- per subject
def process_subject(dataset, subject, out_root, scratch, overwrite=False):
    import mne
    from mne.preprocessing import ICA
    from mne_icalabel.iclabel import iclabel_label_components
    from RealEEG import loaders
    mne.set_log_level('ERROR')
    out = Path(out_root) / subject
    if (out / 'qc.json').exists() and not overwrite:
        return dict(subject=subject, status='skipped')
    out.mkdir(parents=True, exist_ok=True)
    for stale in ('error.txt', 'qc.json'):
        (out / stale).unlink(missing_ok=True)
    started = time.time()
    load = loaders.LOADERS[dataset][1]
    sub = load(subject, scratch) if dataset == 'lemon' else load(subject.replace('sub-', '') if dataset in
                                                                   ('gigadb', 'eegmmidb', 'ssvep') else subject)
    line = sub.meta['line_freq']
    band = BANDS[dataset]
    qc = dict(dataset=sub.dataset, subject=sub.subject, meta=sub.meta, band_hz=band, target_sfreq=TARGET_SFREQ,
              n_channels_recorded=len(sub.recordings[0].inst.ch_names), recordings={})
    broad, final = [], []
    for rec in sub.recordings:
        info = dict(native_duration_s=float(rec.inst.times[-1] * (len(rec.inst) if hasattr(rec.inst, 'events') else 1)),
                    line_noise_db=line_noise_db(rec.inst, line), output=rec.output)
        qc['recordings'][rec.name] = info
        b = resample(rec.inst.copy(), min(ICA_MAX_SFREQ, rec.inst.info['sfreq']))
        lowpass = min(100.0, 0.45 * b.info['sfreq'])
        b.filter(1.0, lowpass, phase='zero', fir_design='firwin')
        harmonics = [f for f in np.arange(line, lowpass + 5, line)]
        if harmonics and hasattr(b, 'notch_filter'):
            b.notch_filter(harmonics)
        broad.append(b)
        if rec.output:
            f = resample(rec.inst.copy(), TARGET_SFREQ)
            f.filter(band[0], band[1], phase='zero', fir_design='firwin')
            final.append((rec, f))
        rec.inst = None
    names = broad[0].ch_names
    # bad channels on the as-recorded reference
    lowpass = min(100.0, 0.45 * broad[0].info['sfreq'])
    hf = None
    if lowpass >= 70:
        hf = np.median([band_power_ratio(as_2d(b) - np.median(as_2d(b), axis=0), b.info['sfreq'], (55, lowpass), (1, 45))
                        for b in broad], axis=0)
    detection = np.concatenate([as_2d(resample(b.copy().filter(None, 45.0), TARGET_SFREQ)) for b in broad], axis=1)
    # Median reference: robust to bad channels, and channels next to the recording reference are not penalized
    # for their small as-recorded amplitude and low correlation.
    detection -= np.median(detection, axis=0)
    exempt = sub.meta.get('reference_channels', ())
    reasons = detect_bad_channels(detection, TARGET_SFREQ, names, hf, exempt=exempt)
    bads = [n for n in names if n in reasons]
    qc.update(bad_channels=reasons, n_bad=len(bads), fraction_bad=len(bads) / len(names))
    if len(bads) > 0.5 * len(names):
        kinds = sorted({r for rs in reasons.values() for r in rs})
        raise ValueError(f'unusable: {len(bads)}/{len(names)} channels bad ({", ".join(kinds)})')
    groups, pairs = detect_bridges(detection, TARGET_SFREQ, names, skip=set(bads) | set(exempt))
    del detection
    merged = [c for g in groups for c in g[1:]]               # each group keeps its first channel
    qc.update(bridged=dict(groups=groups, pairs=pairs, n_dropped=len(merged), ed_ratio=BRIDGE['ed_ratio']))
    drop = bads + merged
    # ICA on the 1 Hz high-passed broad copy
    for b in broad:
        b.drop_channels(drop)
        b.set_eeg_reference('average', projection=False)
    if len(broad) > 1:
        fit = mne.concatenate_raws(broad, on_mismatch='ignore')   # EEG only: MEG head position is irrelevant
    else:
        fit = broad[0]
    qc['ica_fit_extreme_segments'] = annotate_extreme(fit) if hasattr(fit, 'annotations') and not hasattr(fit, 'events') else 0
    rank = int(mne.compute_rank(fit, rank=None)['eeg'])
    n_samples = as_2d(fit).shape[1]
    ica = ICA(n_components=rank, method='picard', fit_params=dict(ortho=False, extended=True),
              max_iter=2000, random_state=97)   # 'auto' (500) stopped 3 LEMON fits short; converged fits are unchanged
    ica.fit(fit, decim=max(1, n_samples // 250_000), reject_by_annotation=True)
    probabilities = iclabel_label_components(fit, ica)
    top = probabilities.argmax(1)
    exclude = [int(k) for k in range(len(top))
               if IC_CLASSES[top[k]] in IC_REMOVE and probabilities[k, top[k]] >= IC_THRESHOLD]
    locked, protected = None, []
    stim = sub.recordings[0].meta.get('stim_freq')
    if stim is not None and hasattr(fit, 'events'):
        chans = [fit.ch_names.index(c) for c in LOCKED_CHANNELS if c in fit.ch_names]
        contrib = locked_contributions(ica.get_sources(fit).get_data(), ica.get_components()[chans],
                                       fit.info['sfreq'], fit.tmin, stim, sub.recordings[0].meta['targets'])
        protected, loss_before, loss_after = restore_locked(contrib, exclude)
        exclude = [k for k in exclude if k not in protected]
        locked = dict(loss_if_all_removed=round(loss_before, 3), loss_final=round(loss_after, 3),
                      channels=[fit.ch_names[c] for c in chans], max_loss=LOCKED_MAX_LOSS)
    ica.exclude = exclude
    ica.save(out / 'ica.fif', overwrite=True)
    counts = {c: int(sum(IC_CLASSES[top[k]] == c for k in exclude)) for c in IC_REMOVE}
    qc.update(ica=dict(n_components=rank, n_removed=len(exclude), removed=counts, fit_samples=n_samples,
                       fit_sfreq=fit.info['sfreq'], removed_indices=exclude,
                       iclabel=np.round(probabilities, 4).tolist(), classes=IC_CLASSES, threshold=IC_THRESHOLD,
                       protected_locked=protected,
                       locked_ssvep=locked))
    del broad, fit
    # final data, windows, QC on good windows
    pooled, length = [], int(2 * TARGET_SFREQ)
    for rec, f in final:
        f.drop_channels(drop)
        f.set_eeg_reference('average', projection=False)
        ica.apply(f)
        f.set_eeg_reference('average', projection=False)
        data = f.get_data() * 1e6
        epoched = data.ndim == 3
        zero = int(round(-f.tmin * TARGET_SFREQ)) if epoched else 0
        starts, labels, epochs_idx, segments = [], [], [], []
        units = range(len(data)) if epoched else [None]
        for e in units:
            for onset, label in rec.windows:
                start = zero + int(round(onset * TARGET_SFREQ))
                trace = data[e] if epoched else data
                if start < 0 or start + length > trace.shape[-1]:
                    continue
                segment = trace[:, start:start + length]
                if dataset in BASELINE_S:
                    b0, b1 = (int(v * TARGET_SFREQ) for v in BASELINE_S[dataset])
                    segment = segment - segment[:, b0:b1].mean(1, keepdims=True)
                starts.append(start); epochs_idx.append(-1 if e is None else e)
                labels.append(label if e is None else f'{rec.epoch_labels[e]}_{label}')
                segments.append(segment)
        segments = np.asarray(segments)
        reasons_w = np.full(len(segments), '', dtype=object)
        if len(segments):
            sd = segments.std(2)
            typical = np.median(sd, 0)
            ptp = np.ptp(segments, axis=2).max(1)
            reasons_w[sd.min(1) < WINDOW['flat_sd_uv']] = 'flat'
            reasons_w[(sd / np.maximum(typical, 1e-9)).max(1) > WINDOW['sd_ratio']] = 'burst'
            reasons_w[ptp > WINDOW['ptp_uv']] = 'ptp'
        good = reasons_w == ''
        if good.any():
            pooled.append(segments[good])
        annotations = getattr(f, 'annotations', None)
        np.savez_compressed(
            out / f'{rec.name}.npz', data=data.astype(np.float32), sfreq=TARGET_SFREQ, unit='uV',
            ch_names=np.array(f.ch_names), ch_pos=np.array([f.info['chs'][i]['loc'][:3] for i in range(len(f.ch_names))]),
            tmin=float(f.tmin) if epoched else 0.0, epoch_labels=np.array(rec.epoch_labels or []),
            window_start=np.array(starts, int), window_epoch=np.array(epochs_idx, int),
            window_label=np.array(labels), window_good=good, window_reason=np.array(reasons_w.astype(str)),
            annotation_onset=np.array(annotations.onset if annotations is not None else []),
            annotation_duration=np.array(annotations.duration if annotations is not None else []),
            annotation_description=np.array(annotations.description if annotations is not None else []),
            band_hz=np.array(band), baseline_s=np.array(BASELINE_S.get(dataset, ())))
        info = qc['recordings'][rec.name]
        info.update(n_windows=int(len(good)), n_good_windows=int(good.sum()),
                    rejected={r: int((reasons_w == r).sum()) for r in ('ptp', 'burst', 'flat')},
                    good_by_label={l: int(sum(g for g, m in zip(good, labels) if m == l)) for l in sorted(set(labels))}
                    if not epoched else None)
    n_windows = sum(r.get('n_windows', 0) for r in qc['recordings'].values())
    n_good = sum(r.get('n_good_windows', 0) for r in qc['recordings'].values())
    qc.update(n_windows=n_windows, n_good_windows=n_good, fraction_good_windows=n_good / max(n_windows, 1),
              good_duration_s=n_good * 2.0, n_channels_kept=len(names) - len(drop))
    if pooled:
        x = np.concatenate(pooled, 0).transpose(1, 0, 2).reshape(len(names) - len(drop), -1)
        qc.update(post_median_channel_sd_uv=float(np.median(x.std(1))),
                  post_hf_fraction=float(np.median(band_power_ratio(x, TARGET_SFREQ, (30, 45), (1, 45)))))
    line_values = [r['line_noise_db'] for r in qc['recordings'].values() if r['line_noise_db'] is not None]
    qc.update(line_noise_db=float(np.median(line_values)) if line_values else None,
              runtime_s=round(time.time() - started, 1), status='ok')
    (out / 'qc.json').write_text(json.dumps(qc, indent=1, default=float))
    return dict(subject=subject, status='ok', runtime_s=qc['runtime_s'])


def _worker(args):
    dataset, subject, out_root, scratch, overwrite = args
    try:
        return process_subject(dataset, subject, out_root, scratch, overwrite)
    except Exception as error:  # noqa: BLE001 - reported per subject
        out = Path(out_root) / subject
        out.mkdir(parents=True, exist_ok=True)
        (out / 'error.txt').write_text(traceback.format_exc())
        return dict(subject=subject, status=f'error: {type(error).__name__}: {error}')


def main(argv=None):
    from RealEEG import loaders
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', required=True, choices=sorted(loaders.LOADERS))
    parser.add_argument('--subjects', nargs='*')
    parser.add_argument('--jobs', type=int, default=6)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    base = loaders.REAL_ROOT / loaders.DATASET_DIRS[args.dataset]   # GigaDB sources stay in Dataset/GigaDB
    out_root = base / 'derivatives' / DERIVATIVE
    scratch = base / 'derivatives' / '_scratch'
    subjects = args.subjects or loaders.LOADERS[args.dataset][0]()
    if args.dataset in ('gigadb', 'eegmmidb', 'ssvep'):
        subjects = [s if s.startswith('sub-') else f'sub-{s}' for s in subjects]
    print(f'{args.dataset}: {len(subjects)} subjects -> {out_root}', flush=True)
    jobs = [(args.dataset, s, out_root, scratch, args.overwrite) for s in subjects]
    with cf.ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i, result in enumerate(pool.map(_worker, jobs), 1):
            print(f'[{i}/{len(jobs)}] {result}', flush=True)
    return 0


if __name__ == '__main__':
    for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ.setdefault(var, '2')
    sys.exit(main())
