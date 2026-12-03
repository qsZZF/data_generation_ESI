"""Single-trial event statistics: motor ERD/ERS (EEGMMIDB) and SSVEP (known-frequency regression)."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt

from .spectral import band_power

MU, BETA = (8.0, 13.0), (13.0, 30.0)
MOTOR = dict(left='C3', right='C4')           # electrode over each hemisphere's hand area
ERD_STATS = ('mu_erd_contra', 'mu_erd_ipsi', 'mu_lateralization', 'beta_erd_contra', 'beta_lateralization',
             'mu_onset_ms', 'beta_rebound')


def erd(task_windows, rest_windows, sfreq, ch_index, band):
    """(P_task − P_rest) / P_rest at one channel, powers averaged over windows."""
    pt = band_power(task_windows[:, ch_index], sfreq, band).mean()
    pr = band_power(rest_windows[:, ch_index], sfreq, band).mean()
    return float((pt - pr) / pr)


def onset_ms(task_windows, rest_windows, sfreq, ch_index, band=MU):
    """First time the trial-averaged band envelope falls halfway from the rest level to its minimum."""
    sos = butter(4, band, btype='band', fs=sfreq, output='sos')
    env = lambda w: np.abs(hilbert(sosfiltfilt(sos, w[:, ch_index], axis=-1), axis=-1)) ** 2
    e = env(task_windows).mean(0)
    rest = env(rest_windows).mean()
    smooth = np.convolve(e, np.ones(13) / 13, mode='same')
    lo = int(0.1 * sfreq)
    k_min = lo + int(np.argmin(smooth[lo:-lo]))
    half = rest - 0.5 * (rest - smooth[k_min])
    below = np.nonzero(smooth[:k_min + 1] <= half)[0]
    return float(below[0] / sfreq * 1000) if len(below) and smooth[k_min] < rest else float('nan')


def regression_amplitude(x, sfreq, freq, t0=0.0):
    """Least-squares sin/cos fit at `freq` along the last axis: complex amplitude (phase re t0)."""
    t = np.arange(x.shape[-1]) / sfreq + t0
    design = np.stack([np.cos(2 * np.pi * freq * t), np.sin(2 * np.pi * freq * t)], 1)
    coef, *_ = np.linalg.lstsq(design, np.moveaxis(np.asarray(x, np.float64), -1, 0).reshape(len(t), -1), rcond=None)
    c = coef[0] - 1j * coef[1]
    return c.reshape(x.shape[:-1])


def ssvep_snr(x, sfreq, freq, offsets=(-1.0, -0.8, -0.6, 0.6, 0.8, 1.0)):
    """|A(f)|² over mean |A(f ± δ)|², per channel (δ beyond the 0.2 Hz target spacing at a 4 s window)."""
    a = np.abs(regression_amplitude(x, sfreq, freq)) ** 2
    noise = np.mean([np.abs(regression_amplitude(x, sfreq, freq + d)) ** 2 for d in offsets], axis=0)
    return a / np.maximum(noise, 1e-300)


def phase_slope(freqs, phases):
    """Apparent latency (ms) from the slope of unwrapped phase vs frequency: φ = φ0 − 2π f τ."""
    order = np.argsort(freqs)
    f, ph = np.asarray(freqs)[order], np.unwrap(np.asarray(phases)[order])
    slope = np.polyfit(f, ph, 1)[0]
    return float(-slope / (2 * np.pi) * 1000)


# ------------------------------------------------------------------------------------------------ simulated sets (T2.14)
def erd_measures(task_windows, rest_windows, names, hand, sfreq=128.0):
    """The real-data per-side statistics (stats.real._mmidb_erd) for one hand: ``hand`` 'left' moves the right
    hemisphere (C4 contralateral)."""
    idx = {h: list(names).index(c) for h, c in MOTOR.items()}
    contra_h, ipsi_h = ('right', 'left') if hand == 'left' else ('left', 'right')
    t, rest = np.asarray(task_windows), np.asarray(rest_windows)
    res = dict(mu_erd_contra=erd(t, rest, sfreq, idx[contra_h], MU), mu_erd_ipsi=erd(t, rest, sfreq, idx[ipsi_h], MU),
               beta_erd_contra=erd(t, rest, sfreq, idx[contra_h], BETA),
               beta_erd_ipsi=erd(t, rest, sfreq, idx[ipsi_h], BETA),
               mu_onset_ms=onset_ms(t, rest, sfreq, idx[contra_h]), n_task=len(t))
    res['mu_lateralization'] = res['mu_erd_contra'] - res['mu_erd_ipsi']
    res['beta_lateralization'] = res['beta_erd_contra'] - res['beta_erd_ipsi']
    return res


def ssvep_measures(segments, freqs, stim_phase, names, occipital, t0, sfreq=128.0):
    """The real-data SSVEP statistics (stats.real._ssvep) from analysis segments (channels x T, starting t0 after
    onset), their stimulus frequencies and the stimulus phase of each frequency (dict)."""
    occ = [list(names).index(c) for c in occipital if c in names]
    snr1, snr2, by_freq = [], [], {}
    for seg, f in zip(segments, freqs):
        snr1.append(np.mean(ssvep_snr(seg[occ], sfreq, f)))
        snr2.append(np.mean(ssvep_snr(seg[occ], sfreq, 2 * f)))
        by_freq.setdefault(f, []).append(seg)
    phases, fs, topo = [], [], []
    for f, segs in by_freq.items():
        a = regression_amplitude(np.mean(segs, axis=0), sfreq, f, t0=t0)
        phases.append(np.angle(np.mean(a[occ]) * np.exp(-1j * stim_phase[f])))
        fs.append(f)
        topo.append(np.abs(a) / np.linalg.norm(np.abs(a)))
    return dict(snr_f_db=float(10 * np.log10(np.median(snr1))), snr_2f_db=float(10 * np.log10(np.median(snr2))),
                apparent_latency_ms=phase_slope(fs, phases), n_epochs=len(segments),
                occipital_fraction=float(np.mean([np.sum(t[occ] ** 2) for t in topo])))
