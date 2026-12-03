"""T0.02: replay every recipe of a frozen G1 recipe set with that set's own code snapshot.

Each recipe is generated with G1's quality gate disabled, then the gate is applied separately, so a failing
recipe is diagnosed instead of being replaced. Requested and resolved indices are always identical here
(no substitution). For each failure the selected-SNR check is recomputed several ways to locate the cause:

- `ties`: GFP values within 1e-6 x max(GFP) of the active-window quantile (the 11-22 tie rule) and exact ties
- `mask_*`: active window from the exported float32 clean sensors vs. from float64 re-summed components
- `snr_*`: selected SNR from those masks; which one reproduces the recorded value within 0.002 dB

    python -m wp0.g1_replay --set generated_simulation_dataset/compose_cache/G1_recipes.pre_tie_fix_20261122
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
ESI_ROOT = CODE_ROOT.parents[1]


def _import_snapshot(recipe_set):
    """Put the set's generator snapshot first on sys.path so `Simulation_G1` resolves to the frozen code."""
    snapshot = Path(recipe_set) / 'generator_snapshot'
    if not (snapshot / 'Simulation_G1').is_dir():
        raise FileNotFoundError(f'no generator snapshot in {recipe_set}')
    sys.path[:0] = [str(snapshot), str(CODE_ROOT)]
    import Simulation_G1.training_recipes as recipes       # namespace package: snapshot portion is searched first
    origin = Path(recipes.__file__).resolve().parent
    if origin != (snapshot / 'Simulation_G1').resolve():
        raise RuntimeError(f'Simulation_G1 imported from {origin}, not the snapshot')
    return origin


def _snr_db(signal, noise):
    return float(10 / np.log(10) * (np.log(signal) - np.log(noise)))


def diagnose(sample, quantile, recorded):
    """Selected (active_rms) SNR recomputed from the exported arrays with growing tie tolerances on the
    reference GFP. The reference is the foreground when the manifest says so (QC does the same)."""
    meta = sample['manifest']
    noise = sample['sensor_noise'].astype(float)
    clean = sample['clean_sensor'].astype(float)
    reference = clean - sample['background_sensor'].astype(float) if meta.get('sensor_snr_reference') == 'foreground' else clean
    noise_power = float(np.mean(noise ** 2))
    g = np.sqrt(np.mean(reference ** 2, axis=0))
    q = float(np.clip(quantile, .5, .999))
    threshold = float(np.quantile(g, q))
    out = dict(reference=meta.get('sensor_snr_reference', 'clean'), n_times=int(g.size), threshold=threshold,
               exact_ties=int(np.sum(g == threshold)), tolerances={})
    for rtol in (0.0, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
        mask = g >= threshold - rtol * float(g.max(initial=0.))
        snr = _snr_db(float(np.mean(reference[:, mask] ** 2)), noise_power)
        out['tolerances'][str(rtol)] = dict(n=int(mask.sum()), snr_db=snr,
                                            matches_recorded=bool(recorded is not None and abs(snr - recorded) <= .002))
    matching = [float(k) for k, v in out['tolerances'].items() if v['matches_recorded']]
    out['smallest_matching_rtol'] = min(matching) if matching else None
    # plateau: GFP values sharing the threshold to float32 precision (what export rounding can split or merge)
    out['near_threshold_f32'] = int(np.sum(np.abs(g - threshold) <= 2 * np.finfo(np.float32).eps * g.max()))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--set', required=True, type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--indices', type=int, nargs='+', help='replay only these recipe indices')
    args = parser.parse_args(argv)
    recipe_set = (CODE_ROOT / args.set).resolve() if not args.set.is_absolute() else args.set
    origin = _import_snapshot(recipe_set)

    import Simulation_G1.quality as quality
    from Simulation_G1.g1_simulation_core import G1SourceSimulator
    from Simulation_G1.training_recipes import RecipeDataset
    from Simulation_G2.g2_simulation_core import load_brainstorm_cortex, load_brainstorm_leadfield

    anatomy = ESI_ROOT / 'Dataset' / 'Anatomy'
    cortex = load_brainstorm_cortex(str(anatomy / 'Cortex_FS_20k.mat'))
    leadfield = load_brainstorm_leadfield(str(anatomy / 'Gain_20k_FS.mat'), 20484)
    simulator = G1SourceSimulator.from_brainstorm_cortex(leadfield, cortex)
    dataset = RecipeDataset(recipe_set, simulator, split=None)

    gate = quality.require_sample_quality
    quality.require_sample_quality = lambda *a, **k: None       # generate first, judge afterwards
    rows, t0 = [], time.time()
    n = len(dataset) if args.limit is None else min(args.limit, len(dataset))
    for index in (args.indices if args.indices else range(n)):
        row = dict(requested_index=index, resolved_index=index)
        try:
            sample = dataset[index]
        except Exception as error:                                # generation error, not QC
            row.update(status='generation_error', error=f'{type(error).__name__}: {error}')
            rows.append(row)
            continue
        meta = sample['manifest']
        config = meta.get('config', {})
        report = quality.assess_sample(sample, cortex_mask=getattr(simulator, 'cortex_mask', None), full_source=False)
        errors = list(report.get('errors', []))
        row.update(status='passed' if not errors else 'rejected', errors=errors,
                   failed_checks=[k for k, v in report.get('checks', {}).items() if v.get('status') == 'failed'],
                   requested_sensor_snr_db=meta.get('requested_sensor_snr_db'),
                   recorded_selected_snr_db=meta.get('realized_sensor_snr_reference_db'),
                   qc_selected_snr_db=report.get('metrics', {}).get('selected_sensor_snr_db'),
                   noise_peak_limit_scale=meta.get('noise_peak_limit_scale'),
                   family=meta.get('waveform', config.get('waveform')), difficulty=meta.get('difficulty'),
                   support_id=meta.get('support_id'), split=meta.get('split'))
        if errors:
            row['diagnosis'] = diagnose(sample, float(config.get('sensor_snr_clip_quantile', .95)),
                                       meta.get('realized_sensor_snr_reference_db'))
        rows.append(row)
        if (index + 1) % 100 == 0:
            print(f'{index + 1}/{n} {time.time() - t0:.0f} s, rejected so far '
                  f'{sum(r["status"] != "passed" for r in rows)}', flush=True)
    quality.require_sample_quality = gate
    summary = dict(recipe_set=str(recipe_set), schema=dataset.manifest['schema'], code=str(origin), n=n,
                   n_passed=sum(r['status'] == 'passed' for r in rows),
                   n_rejected=sum(r['status'] == 'rejected' for r in rows),
                   n_generation_error=sum(r['status'] == 'generation_error' for r in rows),
                   substitution='none (requested_index == resolved_index for every row)', rows=rows)
    out = args.out or CODE_ROOT / 'reports' / 'wp0' / f'g1_replay_{recipe_set.name}.json'
    out.write_text(json.dumps(summary, indent=1, default=float), encoding='utf-8')
    print(f"{recipe_set.name}: passed {summary['n_passed']}, rejected {summary['n_rejected']}, "
          f"generation errors {summary['n_generation_error']} of {n} -> {out}")


if __name__ == '__main__':
    main()
