"""T1.02: which mechanism drives the ds000117 baseline ratio? CALIBRATION subjects only (diagnostic, not a look).

The real ratio of baseline RMS (average / single trial) is ~0.077 against 1/sqrt(285) = 0.059. Candidates
(owner, 2026-11-28):
  A. phase-locked activity before onset (incl. overlap from a preceding event smeared by a jittered interval):
     it does not average out, so B(N)^2 = a/N + c^2 -> slope -0.5 at small N, a floor at large N, while the
     random-sign ± average P(N) keeps slope -0.5;
  B. correlated residuals between trials (common drift, non-exchangeable trials): B and P are both shallower than
     -0.5 at every N, and alternating signs on consecutive trials differ from random signs.
Measures per subject x condition (same windows, band and baseline correction as stats.real / stats.evoked):
  * B(N): baseline RMS of the plain average of N random trials; P(N): same with random balanced signs;
  * fits of B^2 = a/N + c^2 (floor) and B^2 = a N^(-2 beta) (power), with their residuals;
  * P_alt / P_rand at full N (exchangeability);
  * the pre-onset average over -1.5..0 s from the continuous recording (all conditions), and its dependence on
    the preceding stimulus interval (SOA 3.0-3.4 s): a component locked to a preceding event (the fixation cross,
    400-600 ms before onset in this paradigm) moves with the interval, one locked to the current onset does not.

    python -m wp1.t102_baseline_diag  ->  reports/wp1/t102_baseline_diag.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

from stats import evoked as SE
from stats.real import REAL, SFREQ, _windows_by_label, subjects

CODE_ROOT = Path(__file__).resolve().parents[1]
OUT = CODE_ROOT / 'reports' / 'wp1' / 't102_baseline_diag.json'
CONDS = dict(famous='FF', unfamiliar='UF', scrambled='SF')
N_GRID = (10, 20, 40, 80, 140, 200, 280)
DRAWS = 40
ONSET = 64                          # window_start + 0.5 s
B0, B1 = (int(round(v * SFREQ)) for v in SE.BASELINE_S)


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)))


def curves(trials, rng):
    t = SE.baseline_correct(trials.astype(np.float64), SFREQ)[..., B0:B1]
    n = len(t)
    out = dict(N=[], B=[], P=[])
    for m in N_GRID:
        if m > n:
            break
        b, p = [], []
        for _ in range(DRAWS):
            idx = rng.choice(n, m, replace=False)
            b.append(rms(t[idx].mean(0)))
            s = rng.permutation(np.r_[np.ones((m + 1) // 2), -np.ones(m // 2)])
            p.append(rms(np.tensordot(s, t[idx], axes=1) / m))
        out['N'].append(m), out['B'].append(float(np.mean(b))), out['P'].append(float(np.mean(p)))
    single = rms(t)
    full_b = rms(t.mean(0))
    s = rng.permutation(np.r_[np.ones((n + 1) // 2), -np.ones(n // 2)])
    p_rand = rms(np.tensordot(s, t, axes=1) / n)
    alt = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    p_alt = rms(np.tensordot(alt, t, axes=1) / n)
    N, B = np.array(out['N'], float), np.array(out['B'])
    floor = lambda N, a, c2: a / N + c2
    (a, c2), _ = curve_fit(floor, N, B ** 2, p0=[B[0] ** 2 * N[0], 0.0], bounds=([0, 0], [np.inf, np.inf]))
    r_floor = float(np.sqrt(np.mean((np.sqrt(floor(N, a, c2)) / B - 1) ** 2)))
    beta, loga = np.polyfit(np.log(N), np.log(B), 1)
    r_pow = float(np.sqrt(np.mean((np.exp(np.polyval([beta, loga], np.log(N))) / B - 1) ** 2)))
    return dict(n=n, curve=out, single_rms=single, baseline_ratio=full_b / single, ratio_iid=1 / np.sqrt(n),
                slope_B=float(beta), slope_P=float(np.polyfit(np.log(N), np.log(out['P']), 1)[0]),
                floor_fit=dict(c_over_single=float(np.sqrt(c2)) / single, rel_rmse=r_floor), power_rel_rmse=r_pow,
                p_alt_over_rand=p_alt / p_rand, phase_locked_share=float(c2 / full_b ** 2) if full_b else None)


def pre_onset(folder):
    """Average from -1.5 s to +0.5 s around each good onset, split by the preceding interval (median split)."""
    segs, soas = [], []
    pre = int(1.5 * SFREQ)
    for f in sorted(folder.glob('run-*.npz')):
        with np.load(f) as z:
            x, ws, good = z['data'].astype(np.float64), z['window_start'], z['window_good']
        on = ws + ONSET
        for i in range(1, len(on)):
            a = on[i] - pre
            if good[i] and a >= 0 and on[i] + ONSET <= x.shape[1]:
                seg = x[:, a:on[i] + ONSET]
                segs.append(seg - seg[:, pre + B0 - ONSET:pre].mean(1, keepdims=True))   # baseline -0.2..0
                soas.append((on[i] - on[i - 1]) / SFREQ)
    segs, soas = np.array(segs), np.array(soas)
    t = np.arange(segs.shape[-1]) / SFREQ - 1.5
    gfp = lambda v: np.sqrt(np.mean(v ** 2, 0))
    allavg = segs.mean(0)
    short, long_ = segs[soas <= np.median(soas)].mean(0), segs[soas > np.median(soas)].mean(0)
    win = (t >= -1.0) & (t < 0)
    # lag (ms) that best aligns the long-SOA average onto the short-SOA one over -1..0 s (preceding-event locking
    # predicts a lag near the median SOA difference; onset locking predicts ~0)
    lags = np.arange(-20, 21)
    score = [np.sum(short[:, win] * np.roll(long_, -k, axis=1)[:, win]) for k in lags]
    return dict(n_trials=int(len(segs)), soa_s=np.percentile(soas, [5, 50, 95]).tolist(),
                soa_median_split_diff_ms=float((np.median(soas[soas > np.median(soas)]) -
                                                np.median(soas[soas <= np.median(soas)])) * 1000),
                t_s=t[::4].tolist(), gfp_all=gfp(allavg)[::4].tolist(),
                gfp_pre_peak_t_s=float(t[win][np.argmax(gfp(allavg)[win])]),
                gfp_pre_peak_over_baseline=float(gfp(allavg)[win].max() / gfp(allavg)[(t >= -0.2) & (t < 0)].mean()),
                best_lag_ms=float(lags[int(np.argmax(score))] / SFREQ * 1000))


def main():
    cal = subjects('ds000117', splits=('calibration',))
    rng = np.random.default_rng(20261128)
    out = dict(rule=__doc__, subjects=cal, results={})
    for s in cal:
        folder = REAL / 'ds000117' / 'derivatives' / 'wp0_128hz' / s
        trials = {c: [] for c in CONDS}
        for f in sorted(folder.glob('run-*.npz')):
            groups, _ = _windows_by_label(f)
            for c, code in CONDS.items():
                for label, w in groups.items():
                    if label.endswith(code):
                        trials[c] += list(w)
        res = {c: curves(np.array(v), rng) for c, v in trials.items()}
        res['pre_onset'] = pre_onset(folder)
        out['results'][s] = res
        po = res['pre_onset']
        print(s, ' '.join(f"{c}: ratio {r['baseline_ratio']:.3f} slopeB {r['slope_B']:.3f} slopeP {r['slope_P']:.3f} "
                          f"floor-rmse {r['floor_fit']['rel_rmse']:.3f} pow-rmse {r['power_rel_rmse']:.3f} "
                          f"alt/rand {r['p_alt_over_rand']:.2f} locked {r['phase_locked_share']:.2f}"
                          for c, r in res.items() if c in CONDS),
              f"| pre-peak {po['gfp_pre_peak_t_s']:.2f}s x{po['gfp_pre_peak_over_baseline']:.1f} lag {po['best_lag_ms']:.0f}ms "
              f"(SOA split diff {po['soa_median_split_diff_ms']:.0f}ms)", flush=True)
    OUT.write_text(json.dumps(out, indent=1, default=float), encoding='utf-8')


if __name__ == '__main__':
    main()
