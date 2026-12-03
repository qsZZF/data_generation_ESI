"""P3 watch item (owner, 2026-11-30): narrow the evoked baseline-ratio width by lowering the upper bound of the
pre-event relative amplitude. CALIBRATION ONLY: the calibration pool (`evoked_gate/pool_calibration.json`, views =
the 7 calibration subjects) and the calibration subjects' condition averages. Target: 95 % CI upper of the width < 3.

For each cap U on rel (production range [0.3, 1.3] → [0.3, U]):
  shipped   the production SNR range with rel in [0.3, U], scored against the 7 calibration subjects: width
            IQR_sim / S with its 95 % bootstrap interval over pool rows (2000 resamples), position, coverage, for
            every core and report-only evoked statistic (the S units and classes of acceptance-v4);
  folds     the calibration LOSO of the frozen joint rule with candidates restricted to rel <= U (wp1.evoked_gate
            loso/select unchanged; only the upper end of their candidate range FIT_REL is capped).
No validation pool or subject is read.

    python -m wp1.p3_watch_baseline_ratio
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import binom

from wp1 import evoked_gate as E

OUT = E.OUT_DIR / 'p3_watch_baseline_ratio.json'
CAPS = (1.3, 1.2, 1.1, 1.0, 0.9, 0.8, 0.7, 0.6)
STAT = 'baseline_ratio_avg_over_single'


def shipped_width(rows, real, scale, snr, rel, rng):
    sim = [r for r in rows if snr[0] <= r['snr'] <= snr[1] and rel[0] <= r['rel'] <= rel[1]]
    out = {}
    need = int(binom.ppf(0.05, len(real), 0.95))
    boots = [rng.integers(0, len(sim), len(sim)) for _ in range(E.N_BOOT)]
    for st in E.RESIDUAL + E.SIGNAL + E.REPORT_ONLY:
        v = np.array([r['stats'][st] for r in sim], float)
        v = v[np.isfinite(v)]
        lo, q25, med, q75, hi = np.percentile(v, [2.5, 25, 50, 75, 97.5])
        vals = np.array([np.median(real[s][st]) for s in real])
        bw = [np.subtract(*np.percentile(v[b[b < len(v)]], [75, 25])) / scale[st] for b in boots]
        out[st] = dict(position=float(abs(np.median(vals) - med) / scale[st]), width=float((q75 - q25) / scale[st]),
                       width_ci=[float(np.percentile(bw, 2.5)), float(np.percentile(bw, 97.5))],
                       covered=int(np.sum((vals >= lo) & (vals <= hi))), need=need)
    return dict(n_rows=len(sim), snr=list(snr), rel=list(rel), statistics=out)


def main():
    pool = json.loads(E._pool_path('calibration').read_text())
    rows = pool['rows']
    real = E.real_values(('calibration',))
    scale = E._scale()
    prod = E.production_ranges()
    rng = np.random.default_rng(E.SEED)
    res = dict(scope='calibration pool and the 7 calibration subjects only', production=prod,
               pool_views=pool['views'], n_pool_rows=len(rows), caps={})
    wide = E.FIT_REL
    try:
        for U in CAPS:
            if U - prod['rel'][0] < E.REL_MIN_W - 1e-9:
                continue
            ship = shipped_width(rows, real, scale, prod['snr'], (prod['rel'][0], U), rng)
            E.FIT_REL = (wide[0], U)                      # the joint rule's candidates capped at U
            folds = E.loso(rows, real, scale)
            res['caps'][str(U)] = dict(
                shipped=ship,
                folds=dict(core_failures=folds['core_failures'], t102=folds['t102'],
                           folds={s: dict(rel=f['chosen_rel'], snr=f['chosen_snr'], n=f['n_rows'])
                                  for s, f in folds['folds'].items()},
                           statistics={st: {k: r[k] for k in ('position', 'width', 'width_ci', 'covered', 'need',
                                                              'pass')}
                                       for st, r in folds['statistics'].items()}))
            s, f = ship['statistics'][STAT], folds['statistics'][STAT]
            print(f"U={U}: shipped n={ship['n_rows']} width {s['width']:.2f} [{s['width_ci'][0]:.2f}, "
                  f"{s['width_ci'][1]:.2f}] pos {s['position']:.2f} cov {s['covered']}/7 | folds width "
                  f"{f['width']:.2f} [{f['width_ci'][0]:.2f}, {f['width_ci'][1]:.2f}] core failures "
                  f"{folds['core_failures']}", flush=True)
    finally:
        E.FIT_REL = wide
    OUT.write_text(json.dumps(res, indent=1, default=float), encoding='utf-8')


if __name__ == '__main__':
    main()
