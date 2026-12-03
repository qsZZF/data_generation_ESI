"""T1.08: calibrate the G-Compose background block for the ongoing path on calibration subjects only.

Fit data: GigaDB and LEMON calibration subjects (sheet T1.08 input). EEGMMIDB and every validation subject are
not read here. Objective per candidate (ongoing path, production mix, 40 samples per family): for the four v2
core statistics and both datasets, the position |median_sim − median_cal| / S plus a width penalty
max(0, 0.75 − IQR_sim/S) + max(0, IQR_sim/S − 3). Candidates are searched in two stages (temporal exponent ×
alpha, then the LBO spatial range); T0.12 rules out steepening the exponent to compensate noise.

    python -m wp1.calibrate_background --n 40 --jobs 16
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from wp0 import realism_v2 as R
from wp1.ongoing_sims import COMPOSE_FAMILIES, run

CODE_ROOT = Path(__file__).resolve().parents[1]
OUT = CODE_ROOT / 'reports' / 'wp1' / 't108_calibration.json'
FIT_DATASETS = ('gigadb', 'lemon')
CURRENT = dict(temporal_alpha=[0.5, 2.0], alpha_peak=dict(probability=0.7, height_db=[0.0, 10.0]),
               beta=[1.0, 4.0], ell0_mm=[20.0, 80.0])
STAGE1 = [dict(temporal_alpha=t, alpha_peak=a)
          for t in ([0.5, 2.0], [0.3, 1.6], [0.1, 1.3], [0.0, 1.0])
          for a in (dict(probability=0.7, height_db=[0.0, 10.0]), dict(probability=0.9, height_db=[3.0, 12.0]))]
STAGE2_SPATIAL = [dict(beta=[1.0, 4.0], ell0_mm=[20.0, 80.0]), dict(beta=[0.5, 2.5], ell0_mm=[20.0, 80.0]),
                  dict(beta=[0.5, 2.5], ell0_mm=[10.0, 40.0]), dict(beta=[0.25, 1.5], ell0_mm=[10.0, 40.0])]


def objective(doc, shares):
    names = doc['stat_names']
    rows = {d: {} for d in FIT_DATASETS}
    for s in doc['samples']:
        if 'error' in s:
            continue
        for d in FIT_DATASETS:
            rows[d].setdefault(s['family'], []).append(s['rows'][d]['stats'])
    scale = R.pooled_scale(R.CORE)
    out, total = {}, 0.0
    for d in FIT_DATASETS:
        real = R.real_summary(d, R.CORE)['calibration']['stats']
        fams = [f for f in rows[d] if shares.get(f, 0) > 0]
        tot = sum(shares[f] for f in fams)
        X = np.vstack([np.array(rows[d][f]) for f in fams])
        w = np.concatenate([np.full(len(rows[d][f]), shares[f] / tot / len(rows[d][f])) for f in fams])
        res = {}
        for n in R.CORE:
            v = X[:, names.index(n)]
            ok = np.isfinite(v)
            med = float(R.D.weighted_quantile(v[ok], w[ok] / w[ok].sum(), .5))
            iqr = R.weighted_iqr(v, weights=w)
            S = scale[n]['S']
            pos = abs(med - real[n]['median_of_subject_medians']) / S
            ratio = iqr / S
            pen = max(0.0, R.WIDTH_LOW - ratio) + max(0.0, ratio - R.WIDTH_HIGH)
            res[n] = dict(sim_median=med, cal_median=real[n]['median_of_subject_medians'], position=pos,
                          width_ratio=ratio, score=pos + pen)
            total += pos + pen
        out[d] = res
    return total, out


def evaluate(candidate, n, jobs, tag, shares, noise=None):
    bg = {k: v for k, v in candidate.items()}
    doc = run(n, ['G1', *COMPOSE_FAMILIES], jobs, f't108/{tag}', datasets=FIT_DATASETS, background=bg, quiet=True,
              noise=noise)
    score, detail = objective(doc, shares)
    errors = sum('error' in s for s in doc['samples'])
    print(f'{tag}: noise {json.dumps(noise)} score {score:.3f} errors {errors} ' + ' '.join(
        f"{d[:4]}:{n[:6]}={v['sim_median']:.3f}/{v['cal_median']:.3f}" for d, r in detail.items() for n, v in r.items()),
        flush=True)
    return dict(tag=tag, background=bg, noise=noise, score=score, detail=detail, errors=errors)


# Stage 3 (added after stages 1-2 showed corr 0-40 mm and the λ2-5 share do not respond to the LBO spatial range):
# channel-independent instrument noise, level × spectral exponent, jointly with the temporal exponent range.
STAGE3 = [(t, dict(instrument_noise_rel_db=r, instrument_noise_exponent=e))
          for t in ([0.3, 1.6], [0.5, 2.0])
          for e, r in ((0.0, -20.0), (1.0, [-15.0, -5.0]), (1.0, [-12.0, -2.0]), (1.5, [-12.0, -2.0]), (2.0, [-12.0, -2.0]))]


# Stage 4 (added after stage 3 showed λ1 is inflated by local-dominated samples: G1 0.78, local_only 0.82,
# compose_full at R_bl < −3 dB 0.75, background_only 0.37 vs real 0.31-0.46): the ongoing local contrast range.
STAGE4 = [(r, noise) for r in ([-10.0, 10.0], [-3.0, 10.0], [0.0, 12.0], [3.0, 15.0])
          for noise in (dict(instrument_noise_rel_db=[-12.0, -2.0], instrument_noise_exponent=2.0),
                        dict(instrument_noise_rel_db=[-12.0, -2.0], instrument_noise_exponent=1.5))]


def stage4(args, shares):
    base = json.loads(OUT.read_text(encoding='utf-8'))
    results = base['results']
    bg = {k: v for k, v in base['best']['background'].items() if not k.startswith('_')}
    for k, (r_bl, noise) in enumerate(STAGE4):
        results.append(evaluate(dict(bg, _background_to_local_db=r_bl), args.n, args.jobs, f's4_{k}', shares, noise=noise))
    best = min(results, key=lambda r: r['score'])
    base.update(results=results, best=best, stage4_note=(
        'stage 4: ongoing local contrast (composition.background_to_local_db) after λ1 was traced to local-dominated '
        'samples'))
    OUT.write_text(json.dumps(base, indent=1, default=float), encoding='utf-8')
    print('best', best['tag'], json.dumps(best['background']), json.dumps(best.get('noise')), round(best['score'], 3))


def stage5(args, shares):
    """Two local-contrast ranges beyond the stage-4 grid edge (stage 4's best was at the edge)."""
    base = json.loads(OUT.read_text(encoding='utf-8'))
    bg = {k: v for k, v in base['best']['background'].items() if not k.startswith('_')}
    noise = base['best']['noise']
    for k, r in enumerate(([6.0, 18.0], [10.0, 22.0])):
        base['results'].append(evaluate(dict(bg, _background_to_local_db=r), args.n, args.jobs, f's5_{k}', shares, noise=noise))
    base['best'] = min(base['results'], key=lambda x: x['score'])
    base['stage5_note'] = 'stage 5: two local-contrast ranges beyond the stage-4 grid edge'
    OUT.write_text(json.dumps(base, indent=1, default=float), encoding='utf-8')
    b = base['best']
    print('best', b['tag'], json.dumps(b['background']), json.dumps(b['noise']), round(b['score'], 3))


def stage3(args, shares):
    base = json.loads(OUT.read_text(encoding='utf-8'))
    results = base['results']
    best12 = base['best']['background']
    for k, (t, noise) in enumerate(STAGE3):
        cand = dict(best12, temporal_alpha=t)
        results.append(evaluate(cand, args.n, args.jobs, f's3_{k}', shares, noise=noise))
    best = min(results, key=lambda r: r['score'])
    base.update(results=results, best=best, stage3_note=(
        'stage 3 added after stages 1-2: corr_0_40mm and eig_2to5_share did not respond to the LBO spatial range; '
        'T0.12 A1 showed channel-independent sensor noise is what lowers them'))
    OUT.write_text(json.dumps(base, indent=1, default=float), encoding='utf-8')
    print('best', best['tag'], json.dumps(best['background']), json.dumps(best.get('noise')), round(best['score'], 3))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=40)
    parser.add_argument('--jobs', type=int, default=16)
    parser.add_argument('--stage3', action='store_true')
    parser.add_argument('--stage4', action='store_true')
    parser.add_argument('--stage5', action='store_true')
    args = parser.parse_args(argv)
    if args.stage5:
        shares = yaml.safe_load((CODE_ROOT / 'Simulation_Compose' / 'compose.default.yaml').read_text(encoding='utf-8'))['families']
        return stage5(args, shares)
    if args.stage4:
        shares = yaml.safe_load((CODE_ROOT / 'Simulation_Compose' / 'compose.default.yaml').read_text(encoding='utf-8'))['families']
        return stage4(args, shares)
    if args.stage3:
        shares = yaml.safe_load((CODE_ROOT / 'Simulation_Compose' / 'compose.default.yaml').read_text(encoding='utf-8'))['families']
        return stage3(args, shares)
    shares = yaml.safe_load((CODE_ROOT / 'Simulation_Compose' / 'compose.default.yaml').read_text(encoding='utf-8'))['families']
    OUT.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for k, cand in enumerate(STAGE1):
        results.append(evaluate(dict(cand, beta=CURRENT['beta'], ell0_mm=CURRENT['ell0_mm']), args.n, args.jobs,
                                f's1_{k}', shares))
    best1 = min(results, key=lambda r: r['score'])
    for k, sp in enumerate(STAGE2_SPATIAL[1:], 1):
        cand = dict(temporal_alpha=best1['background']['temporal_alpha'],
                    alpha_peak=best1['background']['alpha_peak'], **sp)
        results.append(evaluate(cand, args.n, args.jobs, f's2_{k}', shares))
    best = min(results, key=lambda r: r['score'])
    OUT.write_text(json.dumps(dict(fit_datasets=FIT_DATASETS, fit_split='calibration', n_per_family=args.n,
                                   current=CURRENT, results=results, best=best), indent=1, default=float),
                   encoding='utf-8')
    print('best', best['tag'], json.dumps(best['background']), round(best['score'], 3))


if __name__ == '__main__':
    main()
