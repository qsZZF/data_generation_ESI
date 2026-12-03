"""Ongoing-activity statistics of one 2 s window (channels × samples, average reference, 1-45 Hz).

Scale-free unless noted (`rms_uv` needs physical units). Statistics compare windows of the same layout only:
eigenvalue and correlation measures depend on the channel set.
"""
from __future__ import annotations

import numpy as np

from .spectral import aperiodic_fit, alpha_peak, band_fractions, psd

EIGEN_RANKS = tuple(range(1, 11))           # λ1–λ10 (shares of the trace)
DISTANCE_BINS_MM = (0, 40, 80, 120, 1000)
STAT_NAMES = (['aperiodic_exponent', 'alpha_peak_hz', 'alpha_peak_db', 'alpha_width_hz']
              + [f'band_{k}' for k in ('delta', 'theta', 'alpha', 'beta', 'gamma_low')]
              + [f'eig_{k}' for k in EIGEN_RANKS] + ['eig_2to5_share', 'participation_ratio']
              + [f'corr_{a}_{b}mm' for a, b in zip(DISTANCE_BINS_MM[:-1], DISTANCE_BINS_MM[1:])]
              + ['rms_uv'])


def distance_bins(pos_m):
    d = np.linalg.norm(pos_m[:, None] - pos_m[None], axis=2) * 1000
    iu = np.triu_indices(len(pos_m), 1)
    return iu, np.digitize(d[iu], DISTANCE_BINS_MM[1:-1])


def window_measures(x, sfreq, bins):
    """x: kept channels × samples (referenced). `bins` from distance_bins of the same channels."""
    x = np.asarray(x, np.float64)
    x = x - x.mean(axis=1, keepdims=True)
    f, p = psd(x, sfreq)
    pm = np.median(p, axis=0)                       # median channel spectrum
    exponent, offset = aperiodic_fit(f, pm)
    peak_hz, peak_db, width = alpha_peak(f, pm, exponent, offset)
    out = dict(aperiodic_exponent=exponent, alpha_peak_hz=peak_hz, alpha_peak_db=peak_db, alpha_width_hz=width)
    out.update({f'band_{k}': v for k, v in band_fractions(f, pm).items()})
    cov = x @ x.T / x.shape[1]
    w = np.sort(np.linalg.eigvalsh(cov))[::-1]
    w = np.clip(w, 0, None) / max(w.sum(), 1e-300)
    out.update({f'eig_{k}': float(w[k - 1]) for k in EIGEN_RANKS})
    out['eig_2to5_share'] = float(w[1:5].sum())                # cumulative share of λ2–λ5
    out['participation_ratio'] = float(1.0 / np.sum(w ** 2))
    sd = np.sqrt(np.diag(cov))
    r = cov / np.outer(sd, sd)
    iu, b = bins
    rv = r[iu]
    for k, (lo, hi) in enumerate(zip(DISTANCE_BINS_MM[:-1], DISTANCE_BINS_MM[1:])):
        out[f'corr_{lo}_{hi}mm'] = float(np.mean(rv[b == k])) if np.any(b == k) else float('nan')
    out['rms_uv'] = float(np.median(sd))
    return out
