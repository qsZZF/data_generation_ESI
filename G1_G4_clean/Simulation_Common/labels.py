"""Ongoing-task labels derived on demand from the target source (T1.04; plan: band power and band covariance
labels are derived as needed, at ROI / low-dimensional level, never stored as a full source covariance)."""
from __future__ import annotations

import numpy as np

BANDS = dict(delta=(1, 4), theta=(4, 8), alpha=(8, 13), beta=(13, 30), gamma_low=(30, 45))


def _band_filter(x, sfreq, band):
    spec = np.fft.rfft(x, axis=-1)
    f = np.fft.rfftfreq(x.shape[-1], 1 / sfreq)
    spec[..., (f < band[0]) | (f >= band[1])] = 0
    return np.fft.irfft(spec, n=x.shape[-1], axis=-1)


def band_power(target_source, sfreq, *, averaging=None, bands=BANDS):
    """Per ROI (rows of `averaging`, e.g. Composer.averaging[3]) or per vertex: mean power in each band.
    Power is additive over bands up to the bins outside 1-45 Hz (Parseval)."""
    x = np.asarray(target_source, float)
    x = x - x.mean(axis=-1, keepdims=True)
    if averaging is not None:
        x = averaging @ x
    return {k: np.mean(_band_filter(x, sfreq, b) ** 2, axis=-1) for k, b in bands.items()}


def band_covariance(target_source, sfreq, averaging, *, bands=BANDS):
    """ROI × ROI covariance of the band-limited target (low-dimensional by construction)."""
    x = np.asarray(target_source, float)
    x = averaging @ (x - x.mean(axis=-1, keepdims=True))
    out = {}
    for k, b in bands.items():
        y = _band_filter(x, sfreq, b)
        out[k] = y @ y.T / y.shape[-1]
    return out
