"""T1.02: Wakeman–Henson (ds000117) single-trial residual bank.

Per selected subject: every good 2 s trial window (stimulus at 0.5 s; 0.1-45 Hz, 128 Hz, average reference, cleaned)
minus the mean of its condition (famous / unfamiliar / scrambled, immediate and delayed pooled, as in stats.real).
The run and start sample of each window are kept, so overlapping epochs can be counted.

    python -m wp1.evoked_epoch_bank                 calibration subjects -> ds000117.npz
    python -m wp1.evoked_epoch_bank --look N        validation subjects -> ds000117_validation.npz; only inside the
                                                    evoked gate's validation look (frozen acceptance-v4 required)
Output: Dataset/RealEEG/evoked_donor_bank/<file>.npz  (<subject>/residuals, /run, /start, /condition)
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from Simulation_Common.evoked import EPOCH_BANK_DIR, N_T


def main(argv=None):
    from stats.real import DIRS, REAL, subjects
    from wp0.sim_preprocess import subject_channels
    ap = argparse.ArgumentParser()
    ap.add_argument('--look', type=int, help='validation look number (builds the validation subjects\' bank)')
    args = ap.parse_args(argv)
    split, name = 'calibration', 'ds000117'
    if args.look is not None:
        from wp1.evoked_gate import require_frozen
        require_frozen()
        split, name = 'validation', 'ds000117_validation'
    out = {}
    summary = {}
    for s in subjects('ds000117', splits=(split,)):
        folder = REAL / DIRS['ds000117'] / 'derivatives' / 'wp0_128hz' / s
        wins, runs, starts, conds = [], [], [], []
        for r, f in enumerate(sorted(folder.glob('run-*.npz'))):
            with np.load(f) as z:
                if [str(c) for c in z['ch_names']] != list(subject_channels('ds000117')[s]):
                    raise ValueError(f'{s}: derivative channels differ from the view')
                x = z['data']
                for a, g, lab in zip(z['window_start'], z['window_good'], z['window_label']):
                    if g and a + N_T <= x.shape[1]:
                        wins.append(x[:, a:a + N_T]); runs.append(r); starts.append(int(a)); conds.append(str(lab)[-2:])
        w = np.asarray(wins, np.float64)
        conds = np.array(conds)
        res = np.empty_like(w)
        for c in np.unique(conds):
            m = conds == c
            res[m] = w[m] - w[m].mean(0)
        out[f'{s}/residuals'] = res.astype(np.float32)
        out[f'{s}/run'] = np.array(runs)
        out[f'{s}/start'] = np.array(starts)
        out[f'{s}/condition'] = conds
        summary[s] = dict(n_trials=len(w), per_condition={c: int((conds == c).sum()) for c in np.unique(conds)},
                          n_channels=w.shape[1])
        print(s, summary[s], flush=True)
    EPOCH_BANK_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(EPOCH_BANK_DIR / f'{name}.npz', **out)
    (EPOCH_BANK_DIR / f'{name}.json').write_text(json.dumps(dict(split=split, look=args.look, subjects=summary),
                                                            indent=1))


if __name__ == '__main__':
    main()
