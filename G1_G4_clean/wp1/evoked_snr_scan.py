"""T1.02: choose the evoked single-trial SNR range on Wakeman–Henson CALIBRATION subjects.

Rule (written before the scan results were read):
  * data: one pilot run (wp1.evoked_pilot --snr -25 15, N = 285) with the SNR drawn uniformly over the wide range;
    restricting to samples whose drawn SNR lies in [lo, hi] is an exact uniform draw on that sub-range;
  * candidates: 1 dB grid inside the wide range, width >= MIN_WIDTH_DB, >= MIN_SAMPLES samples in the subset;
  * statistics driven by the SNR: pm_residual_over_evoked, gfp_peak_over_baseline, n_topo_components_95;
  * score = Σ |median_sim − median_real| / IQR_real + coverage shortfall max(0, need − inside) / n_real, with
    need = binom.ppf(0.05, n_real, 0.95) and inside = real values within the simulated 2.5–97.5 % range;
    real = the 7 calibration subjects × 3 conditions;
  * the lowest score wins; ties within 0.02 go to the wider range.

    python -m wp1.evoked_snr_scan  ->  reports/wp1/t102_snr_scan.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import binom

CODE_ROOT = Path(__file__).resolve().parents[1]
RUNS = CODE_ROOT / 'reports' / 'wp1' / 't102_snr_scan_runs.json'
OUT = CODE_ROOT / 'reports' / 'wp1' / 't102_snr_scan.json'
STATS = ('pm_residual_over_evoked', 'gfp_peak_over_baseline', 'n_topo_components_95')
WIDE = (-25.0, 15.0)
MIN_WIDTH_DB = 10.0
MIN_SAMPLES = 200
TIE = 0.02


def main():
    from stats.real import CACHE, subjects
    runs = json.loads(RUNS.read_text())
    rows = runs['rows']
    real_all = json.loads((CACHE / 'ds000117_subjects.json').read_text())
    cal = subjects('ds000117', splits=('calibration',))
    real = {k: np.array([real_all[s]['evoked'][c][k] for s in cal for c in real_all[s]['evoked']], float) for k in STATS}
    snr = np.array([r['params']['single_trial_snr_db_requested'] for r in rows])
    X = {k: np.array([r['stats'][k] for r in rows]) for k in STATS}
    need = int(binom.ppf(0.05, len(real[STATS[0]]), 0.95))
    table = []
    for lo in np.arange(WIDE[0], WIDE[1] + 1e-9, 1.0):
        for hi in np.arange(lo + MIN_WIDTH_DB, WIDE[1] + 1e-9, 1.0):
            m = (snr >= lo) & (snr <= hi)
            if m.sum() < MIN_SAMPLES:
                continue
            score, det = 0.0, {}
            for k in STATS:
                v = X[k][m]
                rv = real[k]
                iqr = max(float(np.subtract(*np.percentile(rv, [75, 25]))), 1e-9)
                a, b = np.nanpercentile(v, [2.5, 97.5])
                inside = int(np.sum((rv >= a) & (rv <= b)))
                pos = abs(float(np.nanmedian(v)) - float(np.median(rv))) / iqr
                short = max(0, need - inside) / len(rv)
                det[k] = dict(sim_median=float(np.nanmedian(v)), real_median=float(np.median(rv)), position_iqr=pos,
                              inside=inside, need=need)
                score += pos + short
            table.append(dict(range=[float(lo), float(hi)], n=int(m.sum()), score=score, detail=det))
    best = min(t['score'] for t in table)
    chosen = max((t for t in table if t['score'] <= best + TIE), key=lambda t: t['range'][1] - t['range'][0])
    OUT.write_text(json.dumps(dict(rule=__doc__, n_runs=len(rows), real_subjects=cal, chosen=chosen,
                                   top=sorted(table, key=lambda t: t['score'])[:15]), indent=1, default=float),
                   encoding='utf-8')
    print('chosen', chosen['range'], 'n', chosen['n'], 'score', round(chosen['score'], 3))
    for k, d in chosen['detail'].items():
        print(f"  {k:28s} sim {d['sim_median']:.3f} real {d['real_median']:.3f} pos {d['position_iqr']:.2f} "
              f"inside {d['inside']}/{len(real[k])} (need {d['need']})")


if __name__ == '__main__':
    main()
