"""Subject-level quality selection after RealEEG.pipeline.

    python -m RealEEG.select_subjects [--datasets gigadb lemon eegmmidb ssvep ds000117]

Writes <dataset>/derivatives/wp0_128hz/{qc_summary.csv, selection.json}.
A subject passes when every rule holds. Absolute rules:
  bad channels <= 10% of recorded channels;
  bad channels + channels merged into a bridged group <= 25% of recorded channels (spatial coverage);
  removed ICs (eye + muscle) <= 30% of components;
  good 2 s windows >= 75% overall and the dataset's content minimum (CONTENT below).
Within-dataset outlier rules (robust z from median and MAD over the dataset's processed subjects):
  line-noise index z > 3.5 and > 6 dB;
  residual 30-45 Hz power fraction after cleaning z > 3.5 (muscle left after ICA);
  median channel SD after cleaning |z| > 3.5 on log scale (abnormal amplitude: poor contact or saturation);
  removed-IC count z > 3.5.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from RealEEG import loaders
from RealEEG.pipeline import DERIVATIVE, robust_z

LIMITS = dict(fraction_bad=0.10, fraction_dropped=0.25, fraction_removed_ics=0.30, fraction_good_windows=0.75, outlier_z=3.5,
              line_noise_min_db=6.0)


def _label_counts(qc, total=False):
    counts = {}
    for rec in qc['recordings'].values():
        for label, n in (rec.get('good_by_label') or {}).items():
            counts[label] = counts.get(label, 0) + n
    return counts


def content_rules(dataset, qc, window_labels):
    """Dataset-specific minimum usable content. Returns a list of failed rule strings."""
    failed = []
    if dataset == 'lemon':
        counts = _label_counts(qc)
        for state in ('rest_ec', 'rest_eo'):
            if counts.get(state, 0) < 120:                       # 4 min of 7.7 min per state
                failed.append(f'{state}_good_windows<120 ({counts.get(state, 0)})')
    elif dataset == 'gigadb':
        if qc['n_good_windows'] < 25:                            # 50 s of the 66 s rest
            failed.append(f'rest_good_windows<25 ({qc["n_good_windows"]})')
    elif dataset == 'eegmmidb':
        counts = _label_counts(qc)
        rest = counts.get('rest_eo', 0) + counts.get('rest_ec', 0)
        if rest < 40:                                            # 80 s of the 2 min baselines
            failed.append(f'baseline_good_windows<40 ({rest})')
        for label, (good, total) in window_labels.items():
            if label not in ('rest_eo', 'rest_ec', 'task_rest') and total and good / total < 0.75:
                failed.append(f'{label}_good<75% ({good}/{total})')
    elif dataset == 'ds000117':
        for kind, tag in (('famous', 'FF'), ('unfamiliar', 'UF'), ('scrambled', 'SF')):
            good = sum(g for label, (g, t) in window_labels.items() if label.endswith(tag))
            total = sum(t for label, (g, t) in window_labels.items() if label.endswith(tag))
            if total and good / total < 0.75:
                failed.append(f'{kind}_good<75% ({good}/{total})')
    elif dataset == 'ssvep':
        pass                                                     # covered by the overall 75% rule
    return failed


def window_label_table(subject_dir):
    table = {}
    for npz in subject_dir.glob('*.npz'):
        with np.load(npz) as z:
            labels, good = z['window_label'], z['window_good']
            if len(z['epoch_labels']):                           # SSVEP: strip the per-epoch prefix
                labels = np.array([l.rsplit('_', 1)[-1] for l in labels])
            for label in np.unique(labels):
                mask = labels == label
                g, t = table.get(str(label), (0, 0))
                table[str(label)] = (g + int(good[mask].sum()), t + int(mask.sum()))
    return table


def select(dataset):
    root = loaders.REAL_ROOT / loaders.DATASET_DIRS[dataset] / 'derivatives' / DERIVATIVE
    rows, errors = [], []
    for subject_dir in sorted(p for p in root.glob('sub-*') if p.is_dir()):
        if (subject_dir / 'error.txt').exists() or not (subject_dir / 'qc.json').exists():
            error = subject_dir / 'error.txt'
            lines = error.read_text(errors='replace').strip().splitlines() if error.exists() else ['no qc.json']
            errors.append(dict(subject=subject_dir.name, error=lines[-1] if lines else ''))
            continue
        qc = json.loads((subject_dir / 'qc.json').read_text())
        labels = window_label_table(subject_dir)
        rows.append(dict(
            subject=qc['subject'], n_channels=qc['n_channels_recorded'], n_bad=qc['n_bad'],
            fraction_bad=qc['fraction_bad'], bad_channels=' '.join(qc['bad_channels']),
            n_bridged_dropped=qc.get('bridged', {}).get('n_dropped', 0),
            bridged_groups=' '.join('+'.join(g) for g in qc.get('bridged', {}).get('groups', [])),
            fraction_dropped=(qc['n_bad'] + qc.get('bridged', {}).get('n_dropped', 0)) / qc['n_channels_recorded'],
            n_components=qc['ica']['n_components'], n_removed_ics=qc['ica']['n_removed'],
            removed_eye=qc['ica']['removed']['eye'], removed_muscle=qc['ica']['removed']['muscle'],
            fraction_removed_ics=qc['ica']['n_removed'] / max(qc['ica']['n_components'], 1),
            line_noise_db=qc['line_noise_db'], n_windows=qc['n_windows'], n_good_windows=qc['n_good_windows'],
            fraction_good_windows=qc['fraction_good_windows'], good_duration_s=qc['good_duration_s'],
            post_median_channel_sd_uv=qc.get('post_median_channel_sd_uv'), post_hf_fraction=qc.get('post_hf_fraction'),
            _content=content_rules(dataset, qc, labels), _labels=labels))
    if not rows:
        return None
    z = {}
    for key, transform in (('line_noise_db', float), ('post_hf_fraction', float),
                           ('post_median_channel_sd_uv', np.log), ('n_removed_ics', float)):
        values = np.array([transform(r[key]) if r[key] is not None else np.nan for r in rows], float)
        finite = np.isfinite(values)
        z[key] = np.full(len(rows), np.nan)
        if finite.sum() >= 5:
            z[key][finite] = robust_z(values[finite])
    selection = {}
    for i, row in enumerate(rows):
        failed = list(row.pop('_content'))
        row.pop('_labels')
        if row['fraction_bad'] > LIMITS['fraction_bad']:
            failed.append(f'bad_channels>{LIMITS["fraction_bad"]:.0%} ({row["n_bad"]})')
        if row['fraction_dropped'] > LIMITS['fraction_dropped']:
            failed.append(f'bad+bridged>{LIMITS["fraction_dropped"]:.0%} ({row["n_bad"]}+{row["n_bridged_dropped"]})')
        if row['fraction_removed_ics'] > LIMITS['fraction_removed_ics']:
            failed.append(f'removed_ICs>{LIMITS["fraction_removed_ics"]:.0%} ({row["n_removed_ics"]})')
        if row['fraction_good_windows'] < LIMITS['fraction_good_windows']:
            failed.append(f'good_windows<{LIMITS["fraction_good_windows"]:.0%} ({row["fraction_good_windows"]:.2f})')
        if z['line_noise_db'][i] > LIMITS['outlier_z'] and (row['line_noise_db'] or 0) > LIMITS['line_noise_min_db']:
            failed.append(f'line_noise_outlier ({row["line_noise_db"]:.1f} dB)')
        if z['post_hf_fraction'][i] > LIMITS['outlier_z']:
            failed.append(f'residual_muscle_outlier ({row["post_hf_fraction"]:.3f})')
        if abs(z['post_median_channel_sd_uv'][i]) > LIMITS['outlier_z']:
            failed.append(f'amplitude_outlier ({row["post_median_channel_sd_uv"]:.1f} uV)')
        if z['n_removed_ics'][i] > LIMITS['outlier_z']:
            failed.append(f'removed_ICs_outlier ({row["n_removed_ics"]})')
        row.update({f'z_{k}': round(float(v[i]), 2) for k, v in z.items()})
        row['passed'] = not failed
        row['reasons'] = '; '.join(failed)
        selection[row['subject']] = dict(passed=not failed, reasons=failed)
    with open(root / 'qc_summary.csv', 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = dict(dataset=dataset, limits=LIMITS, n_processed=len(rows), n_errors=len(errors), errors=errors,
                  n_selected=sum(r['passed'] for r in rows),
                  selected=[r['subject'] for r in rows if r['passed']], subjects=selection)
    (root / 'selection.json').write_text(json.dumps(result, indent=1))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--datasets', nargs='+', default=sorted(loaders.LOADERS))
    args = parser.parse_args(argv)
    for dataset in args.datasets:
        result = select(dataset)
        if result is None:
            print(f'{dataset}: nothing processed')
            continue
        print(f'{dataset}: {result["n_selected"]}/{result["n_processed"]} selected, {result["n_errors"]} errors')
        for error in result['errors']:
            print(f'   {error["subject"]}: ERROR {error["error"]}')
        for subject, info in result['subjects'].items():
            if not info['passed']:
                print(f'   {subject}: {"; ".join(info["reasons"])}')


if __name__ == '__main__':
    main()
