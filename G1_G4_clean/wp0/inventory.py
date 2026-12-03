"""T0.05: data inventory from the processed derivatives, checked against each dataset's published design.

All windows are counted from the saved .npz files (all windows, good or not), per subject. Writes
reports/wp0/data_inventory.json and prints the table used in reports/wp0/data_inventory.md.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

CODE_ROOT = Path(__file__).resolve().parents[1]
REAL = CODE_ROOT.parents[1] / 'Dataset' / 'RealEEG'

# Published designs (number of 2 s windows / trials per subject, all windows before rejection).
EXPECTED = dict(
    gigadb=dict(rest_eo=(30, 34)),                                     # ~1 min eyes-open rest
    lemon={'rest_ec_blockstart': (8, 8), 'rest_eo_blockstart': (8, 8)},   # 16 x 1 min blocks
    eegmmidb=dict(baseline_eo=(30, 31), baseline_ec=(30, 31), task_rest=(180, 182),   # 12 task runs x 15 T0
                  task_events=(180, 182)),                          # 12 x 15 T1/T2
    ssvep=dict(epochs=(240, 240)),                                  # 40 targets x 6 blocks
    ds000117=dict(famous=(280, 300), unfamiliar=(280, 300), scrambled=(280, 300)),   # 6 runs, ~150 stimuli each
)


def _labels(dataset, folder):
    counts = Counter()
    for f in sorted(folder.glob('*.npz')):
        with np.load(f) as z:
            labels = [str(v) for v in z['window_label']]
            if dataset == 'ssvep':
                counts['epochs'] += int(z['data'].shape[0])
            counts.update(labels)
    if dataset == 'eegmmidb':
        counts['task_events'] = sum(v for k, v in counts.items() if k.startswith(('exec_', 'imag_')))
        counts['baseline_eo'] = counts.get('rest_eo', 0)      # run 1
        counts['baseline_ec'] = counts.get('rest_ec', 0)      # run 2
    if dataset == 'ds000117':
        for cond, code in (('famous', 'FF'), ('unfamiliar', 'UF'), ('scrambled', 'SF')):
            counts[cond] = sum(v for k, v in counts.items() if k.endswith(code))
    return counts


def main():
    registry = yaml.safe_load((CODE_ROOT / 'datasets.yaml').read_text(encoding='utf-8'))
    out = {}
    for key, info in registry['datasets'].items():
        der = REAL / info['dir'] / 'derivatives' / 'wp0_128hz'
        rows = {}
        for qc_path in sorted(der.glob('sub-*/qc.json')):
            if not list(qc_path.parent.glob('*.npz')):
                continue
            qc = json.loads(qc_path.read_text())
            counts = _labels(key, qc_path.parent)
            meta = qc['meta'] if isinstance(qc['meta'], dict) else {}
            rows[qc_path.parent.name] = dict(
                n_channels=qc['n_channels_recorded'], kept=qc['n_channels_kept'],
                native_s=sum(r['native_duration_s'] for r in qc['recordings'].values() if r.get('output')),
                counts=dict(counts))
        checks = {}
        for label, (lo, hi) in EXPECTED[key].items():
            values = np.array([r['counts'].get(label, 0) for r in rows.values()])
            outside = sorted(s for s, r in rows.items() if not lo <= r['counts'].get(label, 0) <= hi)
            checks[label] = dict(expected=[lo, hi], median=float(np.median(values)), min=int(values.min()),
                                 max=int(values.max()), n_outside=len(outside), outside=outside)
        out[key] = dict(n_subjects_with_data=len(rows), native_sfreq=info['native_sfreq'],
                        channels=sorted({r['n_channels'] for r in rows.values()}),
                        native_minutes_median=float(np.median([r['native_s'] for r in rows.values()]) / 60),
                        checks=checks, subjects=rows)
        print(f"{key}: {len(rows)} subjects, {info['native_sfreq']} Hz, channels {out[key]['channels']}, "
              f"native {out[key]['native_minutes_median']:.1f} min median")
        for label, c in checks.items():
            print(f"   {label}: expected {c['expected']}, median {c['median']:.0f} (min {c['min']}, max {c['max']}), "
                  f"outside {c['n_outside']} {c['outside'][:8]}")
    (CODE_ROOT / 'reports' / 'wp0' / 'data_inventory.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
