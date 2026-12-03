"""T1.10 step 1: independent check of why the G1 regression references (reports/compose/regression/G1_*.npz,
written 2026-11-20) no longer match, before any reference is replaced.

Known G1 changes after 2026-11-20 (reports/G1_G4_DESIGN_REVIEW.md, reports/wp0/g1_rejection_review.md):
  C1 temporal centering (11-22): event foregrounds are exactly zero outside events instead of demeaned per vertex
     over the window; sensors are L @ source without a temporal demean;
  C2 tie rule (11-22): ACTIVE_WINDOW_TIE_RTOL fixes power-window membership, which can change the SNR gain;
  C3 the G1 recipe cache was rebuilt (11-22); the old set is kept as G1_recipes.pre_zero_baseline_20261122.
For every mismatched array this reports
  rel_max_diff        max |new − ref| / max |ref|
  time_const_share    ||d − mean_t d|| / ||d|| for d = new − ref (0: the change is a per-row constant over time,
                      i.e. C1 explains it)
  scale_fit           best scalar a with new ≈ a·ref and the residual ||new − a·ref|| / ||new|| (residual ≈ 0: a
                      pure re-scaling, e.g. a noise gain set by a different window, C2)
  scale_plus_row_offset  new ≈ a·ref + b_row (C1 and a gain together); residual relative to ||new||
Nothing is written to reports/compose/regression; the references stay as they are.

    python -m wp1.t110_g1_drift
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
REF = CODE_ROOT / 'reports' / 'compose' / 'regression'
OUT = CODE_ROOT / 'reports' / 'wp1' / 't110_g1_drift.json'


def metrics(new, ref):
    new, ref = np.asarray(new, np.float64), np.asarray(ref, np.float64)
    if new.shape != ref.shape:
        return dict(shape_new=list(new.shape), shape_ref=list(ref.shape))
    d = new - ref
    out = dict(identical=bool(np.array_equal(new, ref)),
               rel_max_diff=float(np.max(np.abs(d)) / max(np.max(np.abs(ref)), 1e-300)))
    if d.ndim == 2 and d.shape[1] > 1 and np.any(d):
        out['time_const_share'] = float(np.linalg.norm(d - d.mean(1, keepdims=True)) / np.linalg.norm(d))
    if np.any(ref):
        a = float(np.sum(new * ref) / np.sum(ref * ref))
        out['scale_fit'] = dict(a=a, residual=float(np.linalg.norm(new - a * ref) / max(np.linalg.norm(new), 1e-300)))
    if new.ndim == 2 and new.shape[1] > 1 and np.any(ref):
        # new ≈ a·ref + b_row (C1 offset per row plus a gain): least squares on the time-demeaned arrays
        nc, rc = new - new.mean(1, keepdims=True), ref - ref.mean(1, keepdims=True)
        a = float(np.sum(nc * rc) / max(np.sum(rc * rc), 1e-300))
        out['scale_plus_row_offset'] = dict(a=a, residual=float(np.linalg.norm(nc - a * rc) /
                                                               max(np.linalg.norm(new), 1e-300)))
    return out


def main(argv=None):
    import sys
    sys.path.insert(0, str(CODE_ROOT / 'scripts'))
    import compose_regression as CR
    parser = argparse.ArgumentParser()
    parser.add_argument('--anatomy', type=Path, default=CODE_ROOT.parents[1] / 'Dataset/Anatomy')
    parser.add_argument('--nmm-root', type=Path, default=CODE_ROOT.parents[1] / 'Dataset/nmm_spikes')
    parser.add_argument('--g1-recipes', type=Path, default=CODE_ROOT / 'generated_simulation_dataset/compose_cache/G1_recipes')
    args = parser.parse_args(argv)
    assets = CR.load_assets(args)
    report = {}
    for name in ('G1_plain', 'G1_recipe'):
        arrays = CR.RUNNERS[name](assets)
        with np.load(REF / f'{name}.npz', allow_pickle=False) as ref:
            keys = sorted(set(ref.files) | set(arrays))
            report[name] = {k: (metrics(arrays[k], ref[k]) if k in arrays and k in ref.files
                                else dict(missing_in='ref' if k in arrays else 'new')) for k in keys}
    OUT.write_text(json.dumps(report, indent=1), encoding='utf-8')
    for name, rows in report.items():
        for k, m in rows.items():
            if not m.get('identical', False):
                print(name, k, json.dumps(m))


if __name__ == '__main__':
    main()
