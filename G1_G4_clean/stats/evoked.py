"""Trial-averaged (evoked) statistics, ds000117 profile: windows −0.5..1.5 s, baseline −0.2..0 s, 0.1-45 Hz.

Input: trials × channels × samples of one condition (referenced). Scale-free except `*_uv`.
"""
from __future__ import annotations

import numpy as np

from .spectral import aperiodic_fit, psd

T0_S = 0.5                 # event position inside the 2 s window
BASELINE_S = (0.3, 0.5)    # window-relative = −0.2..0 s
PEAK_SEARCH_S = (0.6, 0.75)    # 100-250 ms after onset (N170 range)
RESPONSE_S = (0.5, 1.1)    # 0-600 ms after onset for topographic components
N_GRID = (10, 20, 40, 80)
STAT_NAMES = ('gfp_peak_latency_ms', 'gfp_peak_over_baseline', 'pm_residual_over_evoked', 'rms_vs_n_slope',
              'baseline_ratio_avg_over_single', 'n_topo_components_95', 'pm_residual_exponent', 'gfp_peak_uv',
              'topo_top2_share')
# topo_top2_share (2026-11-30, acceptance-v5): share of the 0-600 ms evoked variance in the top two spatial components
# (SVD of channels x time); the continuous form of n_topo_components_95, which stays as the integer count.


def baseline_correct(trials, sfreq):
    b0, b1 = (int(round(v * sfreq)) for v in BASELINE_S)
    return trials - trials[..., b0:b1].mean(axis=-1, keepdims=True)


def plus_minus(trials):
    """± average: alternate signs cancel the phase-locked part and keep the residual noise level."""
    n = len(trials) - len(trials) % 2
    signs = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    return np.tensordot(signs, trials[:n], axes=1) / n


def gfp(x):
    return np.sqrt(np.mean(x ** 2, axis=0))


def condition_measures(trials, sfreq, rng):
    trials = baseline_correct(np.asarray(trials, np.float64), sfreq)
    n = len(trials)
    evoked = trials.mean(0)
    g = gfp(evoked)
    b0, b1 = (int(round(v * sfreq)) for v in BASELINE_S)
    p0, p1 = (int(round(v * sfreq)) for v in PEAK_SEARCH_S)
    k = p0 + int(np.argmax(g[p0:p1]))
    base = np.sqrt(np.mean(evoked[:, b0:b1] ** 2))
    resid = plus_minus(trials)
    rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
    curve = []
    for m in N_GRID:
        if m * 2 > n:
            break
        vals = [rms(plus_minus(trials[rng.choice(n, m, replace=False)])) for _ in range(10)]
        curve.append((m, float(np.mean(vals))))
    slope = float(np.polyfit(np.log([c[0] for c in curve]), np.log([c[1] for c in curve]), 1)[0]) if len(curve) > 1 else float('nan')
    r0, r1 = (int(round(v * sfreq)) for v in RESPONSE_S)
    s = np.linalg.svd(evoked[:, r0:r1], compute_uv=False) ** 2
    n95 = int(np.searchsorted(np.cumsum(s) / s.sum(), 0.95) + 1)
    single_base = np.sqrt(np.mean(trials[:, :, b0:b1] ** 2))
    f, pr = psd(resid, sfreq)
    exponent, _ = aperiodic_fit(f, np.median(pr, axis=0))
    return dict(gfp_peak_latency_ms=(k / sfreq - T0_S) * 1000, gfp_peak_over_baseline=float(g[k] / max(base, 1e-300)),
                pm_residual_over_evoked=rms(resid) / rms(evoked[:, r0:r1]), rms_vs_n_slope=slope,
                baseline_ratio_avg_over_single=float(base / single_base), n_topo_components_95=n95,
                pm_residual_exponent=exponent, gfp_peak_uv=float(g[k]), topo_top2_share=float(s[:2].sum() / s.sum()),
                n_trials=n, rms_curve=curve)
