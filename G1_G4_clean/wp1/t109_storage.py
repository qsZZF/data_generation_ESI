"""T1.09 step 1: storage audit of the G-Compose factored format (plan WP6 order: G1 replay → shared geometry and
forward → drop rebuildable fs4/fs3/fs2 dense labels → sharding → float16/low-rank later).

For stored records of `generated_simulation_dataset/compose_dense_validation/factored` (built with the current
compose config; the hash is checked), this measures
  * bytes per sample by field group (labels, background factors, slot factors, sensors, metadata);
  * whether every stored label is rebuilt from the factors (Composer.reconstruct + averaging operators): max
    relative error of the float64 rebuild against the stored float32 label, per label field;
  * the projected bytes per sample when rebuildable labels are dropped (float32 factors kept).
G1-family records reference G1 recipes by index; they are rebuilt from the current recipe cache and reported
separately, since the recipe cache changed after the dataset was written (11-22 fixes; T1.10).

    python -m wp1.t109_storage [--n 40]
"""
from __future__ import annotations

import argparse
import ast
import collections
import json
import re
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
DATA = CODE_ROOT / 'generated_simulation_dataset' / 'compose_dense_validation' / 'factored'
OUT = CODE_ROOT / 'reports' / 'wp1' / 't109_storage_audit.json'
TARGET_MB = 2.5


def group(key):
    rest = key.split('/', 1)[1]
    if rest.startswith('labels/'):
        return 'labels (rebuildable)'
    if rest.startswith('background/'):
        return 'background factors'
    if rest.startswith('slot'):
        return 'slot factors'
    if rest.startswith('sensors/'):
        return 'sensors'
    return 'metadata'


def size_table():
    cat, fields, samples = collections.Counter(), collections.Counter(), set()
    for f in sorted(DATA.glob('shard_*.npz')):
        with np.load(f) as z:
            for k in z.files:
                a = z[k]
                samples.add(k.split('/', 1)[0])
                cat[group(k)] += a.nbytes
                fields[re.sub(r'slot\d+', 'slotN', k.split('/', 1)[1])] += a.nbytes
    n = len(samples)
    return n, {k: v / n / 1e6 for k, v in cat.items()}, {k: v / n / 1e6 for k, v in fields.most_common()}


def rebuild_errors(n_check):
    from Simulation_Compose.compose import Composer
    from Simulation_Compose.config import config_hash, load_config
    from Simulation_Compose.storage import ComposeDataset
    manifest = json.loads((DATA / 'dataset.json').read_text(encoding='utf-8'))
    cfg = load_config()
    if config_hash(cfg) != manifest['config_sha256']:
        raise SystemExit('current compose config differs from the stored dataset; audit not meaningful')
    composer = Composer(cfg)
    ds = ComposeDataset(DATA, composer)
    level = cfg['labels']['component_level']
    rows = []
    for i in ds.indices[:n_check]:
        rec = ds.record(i)
        dense = composer.reconstruct(rec)
        rebuilt = composer.labels(dense['total'])
        rebuilt[f'background_fs{level}'] = composer.averaging[level] @ dense['background']
        rebuilt[f'local_fs{level}'] = composer.averaging[level] @ dense['local']
        stored = dict(rec['labels'])
        if 'background_fs3_modulated' in rec:            # compose.generate: averaging[3] @ ERD-modulated background
            stored['background_fs3_modulated'] = rec['background_fs3_modulated']
            rebuilt['background_fs3_modulated'] = composer.averaging[3] @ dense['background']
            dup = np.asarray(rec['background_fs3_modulated'], np.float64) - np.asarray(rec['labels']['background_fs3'],
                                                                                       np.float64)
        err = {}
        for k, ref in stored.items():
            ref = np.asarray(ref, np.float64)
            scale = max(float(np.max(np.abs(ref))), 1e-300)
            err[k] = float(np.max(np.abs(rebuilt[k] - ref)) / scale) if k in rebuilt else None
        rows.append(dict(index=int(i), family=rec['family'], max_rel_error=err,
                         modulated_equals_background_fs3=(bool(np.max(np.abs(dup)) == 0.0)
                                                          if 'background_fs3_modulated' in rec else None)))
    ds.close()
    return rows


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--n', type=int, default=40)
    args = p.parse_args(argv)
    n, groups, fields = size_table()
    rows = rebuild_errors(args.n)
    non_g1 = [r for r in rows if r['family'] != 'G1']
    g1 = [r for r in rows if r['family'] == 'G1']
    worst = {}
    for r in non_g1:
        for k, e in r['max_rel_error'].items():
            worst[k] = max(worst.get(k, 0.0), e if e is not None else np.inf)
    without = sum(v for k, v in groups.items() if k != 'labels (rebuildable)')
    report = dict(dataset=str(DATA.relative_to(CODE_ROOT)), n_samples=n, mb_per_sample=sum(groups.values()),
                  mb_per_sample_by_group=groups, mb_per_sample_by_field=fields,
                  mb_per_sample_without_rebuildable_labels=without, target_mb=TARGET_MB,
                  rebuild_check=dict(n_checked=len(rows), n_non_g1=len(non_g1), n_g1=len(g1),
                                     worst_max_rel_error_non_g1=worst,
                                     g1=[dict(index=r['index'], max_rel_error=r['max_rel_error']) for r in g1]),
                  modulated_label_duplicates_background_fs3=sorted({r['modulated_equals_background_fs3'] for r in rows
                                                                    if r['modulated_equals_background_fs3'] is not None}))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1, default=float), encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('mb_per_sample', 'mb_per_sample_by_group',
                                             'mb_per_sample_without_rebuildable_labels')}, indent=1, default=float))
    print('worst rel error (non-G1):', json.dumps(worst, default=float))
    print('G1:', json.dumps(report['rebuild_check']['g1'], default=float)[:800])


if __name__ == '__main__':
    main()
