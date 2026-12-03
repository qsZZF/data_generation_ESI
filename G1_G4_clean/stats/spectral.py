"""Spectral building blocks shared by every task's statistics (pure NumPy/SciPy)."""
from __future__ import annotations

import numpy as np
from scipy.signal import welch

BANDS = dict(delta=(1, 4), theta=(4, 8), alpha=(8, 13), beta=(13, 30), gamma_low=(30, 45))
APERIODIC_FIT_HZ = (2.0, 40.0)
APERIODIC_EXCLUDE_HZ = (7.0, 14.0)
ALPHA_SEARCH_HZ = (7.0, 14.0)


def psd(x, sfreq, nperseg=None):
    """Welch PSD along the last axis; a 2 s window at 128 Hz gives one Hann segment (0.5 Hz bins)."""
    x = np.asarray(x, np.float64)
    nperseg = min(x.shape[-1], nperseg or x.shape[-1])
    return welch(x, sfreq, window='hann', nperseg=nperseg, noverlap=nperseg // 2, axis=-1, detrend='constant')


def aperiodic_fit(f, p, fit=APERIODIC_FIT_HZ, exclude=APERIODIC_EXCLUDE_HZ):
    """log10 P = offset − exponent·log10 f by least squares over `fit` minus `exclude`. Returns exponent, offset."""
    m = (f >= fit[0]) & (f <= fit[1]) & ~((f >= exclude[0]) & (f <= exclude[1])) & (p > 0)
    slope, offset = np.polyfit(np.log10(f[m]), np.log10(p[m]), 1)
    return float(-slope), float(offset)


def alpha_peak(f, p, exponent, offset, search=ALPHA_SEARCH_HZ):
    """Peak of the periodic residual (dB above the aperiodic fit) in `search`: frequency, height, FWHM in Hz."""
    m = (f >= search[0]) & (f <= search[1]) & (p > 0)
    resid = 10 * (np.log10(p[m]) - (offset - exponent * np.log10(f[m])))
    k = int(np.argmax(resid))
    height = float(resid[k])
    half = height / 2
    above = resid >= half
    lo = hi = k
    while lo > 0 and above[lo - 1]:
        lo -= 1
    while hi < len(resid) - 1 and above[hi + 1]:
        hi += 1
    width = float(f[m][hi] - f[m][lo]) if height > 0 else 0.0
    return float(f[m][k]), height, width


def band_fractions(f, p, bands=BANDS, total=(1.0, 45.0)):
    df = f[1] - f[0]
    tot = p[(f >= total[0]) & (f < total[1])].sum() * df
    return {k: float(p[(f >= lo) & (f < hi)].sum() * df / tot) for k, (lo, hi) in bands.items()}


def band_power(x, sfreq, band):
    f, p = psd(x, sfreq)
    m = (f >= band[0]) & (f < band[1])
    return p[..., m].sum(-1) * (f[1] - f[0])


PROMINENCE_BAND_HZ = (2.0, 40.0)


def peak_prominence(f, p, band=PROMINENCE_BAND_HZ, threshold_db=2.0, rounds=3, min_keep=0.5):
    """Largest spectral peak above a robust aperiodic fit (T2.05; NMM prominence rule of acceptance-v5).

    log10 P = offset - exponent * log10 f is fitted on `band`; bins more than `threshold_db` above the fit (and their
    neighbours) are dropped and the fit repeated (`rounds` times, keeping >= `min_keep` of the bins), so one strong
    oscillation and its harmonics do not lift the fit. Returns (peak frequency Hz, prominence as a linear power ratio
    P / P_aperiodic at that frequency, exponent). Used identically for real subject spectra and simulated rows."""
    f = np.asarray(f, float)
    p = np.asarray(p, float)
    m = (f >= band[0]) & (f <= band[1]) & (p > 0)
    lf, lp = np.log10(f[m]), np.log10(p[m])
    keep = np.ones(len(lf), bool)
    for _ in range(rounds + 1):
        slope, offset = np.polyfit(lf[keep], lp[keep], 1)
        resid_db = 10 * (lp - (offset + slope * lf))
        high = resid_db > threshold_db
        drop = high | np.r_[high[1:], False] | np.r_[False, high[:-1]]
        if keep.sum() and np.array_equal(~drop, keep) or (~drop).sum() < min_keep * len(lf):
            break
        keep = ~drop
    k = int(np.argmax(resid_db))
    return float(f[m][k]), float(10 ** (resid_db[k] / 10)), float(-slope)
