"""T1.08 round 2 (requested 2026-11-25 after the first P1 gate failed): per-montage instrument-noise level and a
wider alpha-height range, fitted on GigaDB + LEMON calibration subjects only (sheet T1.08 input).

Rules, declared before any round-2 run (written to the output under `declared_rules`):
  1. Everything else stays at the round-1 winner (background_field.yaml, noise exponent 2.0).
  2. For each alpha option, one run of `--n` samples per family with the noise level drawn uniformly over
     WIDE_RANGE. Restricting those samples to a sub-range [lo, hi] is an exact draw from uniform[lo, hi], so
     every candidate range is scored on the subset whose drawn level falls inside it (family shares re-weighted
     within the subset).
  3. Candidate ranges: 2 dB grid inside WIDE_RANGE, width ≥ MIN_WIDTH_DB, and ≥ MIN_PER_FAMILY samples of every
     family in the subset.
  4. Score per dataset = Σ over the four v2 core statistics of position + width penalty (as round 1) +
     coverage shortfall max(0, need − covered) / n_cal, with calibration subjects' medians and the
     binom.ppf(0.05, n_cal, 0.95) threshold.
  5. Alpha option = argmin over options of Σ_dataset (best range score); each dataset gets its best range for
     that option. Ties within 0.02 go to the earlier (narrower) option.
  6. Montages with no fitted range (EEGMMIDB and any other) use `default` = the hull [min lo, max hi] of the
     fitted ranges. EEGMMIDB data are not read.
  7. A confirmation run through the per-montage config path (`--confirm`) re-scores the chosen setting.
Historical record: `--confirm` used per-montage ranges, which tasks.ongoing now rejects (round 3 design rule).
The validation subjects are not read here. The next gate evaluation on validation is counted in the gate report.

    python -m wp1.calibrate_round2 --n 120 --jobs 16       # scan
    python -m wp1.calibrate_round2 --confirm --n 60        # confirmation of the chosen setting
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import yaml

from wp0 import realism_v2 as R
from wp1.ongoing_sims import COMPOSE_FAMILIES, calibrated_background, run

CODE_ROOT = Path(__file__).resolve().parents[1]
OUT = CODE_ROOT / 'reports' / 'wp1' / 't108_round2.json'
FIT_DATASETS = ('gigadb', 'lemon')
WIDE_RANGE = (-26.0, 12.0)
MIN_WIDTH_DB = 10.0
MIN_PER_FAMILY = 15
NOISE_EXPONENT = 2.0
TIE = 0.02
ALPHA_OPTIONS = [dict(probability=0.7, height_db=[0.0, 10.0]),     # round-1 value
                 dict(probability=0.7, height_db=[0.0, 16.0]),
                 dict(probability=0.8, height_db=[0.0, 20.0]),
                 dict(probability=0.9, height_db=[0.0, 24.0])]


def shares():
    return yaml.safe_load((CODE_ROOT / 'Simulation_Compose' / 'compose.default.yaml').read_text(encoding='utf-8'))['families']


def _rows(doc, d):
    names = doc['stat_names']
    fam, lvl, X = [], [], []
    for s in doc['samples']:
        if 'error' in s:
            continue
        fam.append(s['family'])
        lvl.append(s['rows'][d]['noise_rel_db'])
        X.append(s['rows'][d]['stats'])
    return np.array(fam), np.array(lvl, float), np.array(X, float), names


def score(fam, X, names, d, sh, scale, real):
    fams = [f for f in np.unique(fam) if sh.get(f, 0) > 0]
    tot = sum(sh[f] for f in fams)
    keep = np.isin(fam, fams)
    fam, X = fam[keep], X[keep]
    w = np.array([sh[f] / tot / np.sum(fam == f) for f in fam])
    res, total = {}, 0.0
    for n in R.CORE:
        v = X[:, names.index(n)]
        ok = np.isfinite(v)
        ww = w[ok] / w[ok].sum()
        q = {p: float(R.D.weighted_quantile(v[ok], ww, p)) for p in (.025, .25, .5, .75, .975)}
        S = scale[n]['S']
        r = real[n]
        meds = np.asarray(r['subject_medians'], float)
        pos = abs(q[.5] - r['median_of_subject_medians']) / S
        ratio = (q[.75] - q[.25]) / S
        pen = max(0.0, R.WIDTH_LOW - ratio) + max(0.0, ratio - R.WIDTH_HIGH)
        covered = int(np.sum((meds >= q[.025]) & (meds <= q[.975])))
        need = R.coverage_threshold(len(meds))
        short = max(0, need - covered) / len(meds)
        res[n] = dict(sim_median=q[.5], cal_median=r['median_of_subject_medians'], position=pos, width_ratio=ratio,
                      covered=covered, n_cal=len(meds), need=need, score=pos + pen + short)
        total += pos + pen + short
    return total, res


def scan_ranges(doc, d, sh, scale):
    fam, lvl, X, names = _rows(doc, d)
    real = R.real_summary(d, R.CORE)['calibration']['stats']
    grid = np.arange(WIDE_RANGE[0], WIDE_RANGE[1] + 1e-9, 2.0)
    best, table = None, []
    for lo in grid:
        for hi in grid:
            if hi - lo < MIN_WIDTH_DB:
                continue
            m = (lvl >= lo) & (lvl <= hi)
            counts = {f: int(np.sum(fam[m] == f)) for f in np.unique(fam)}
            if min(counts.values()) < MIN_PER_FAMILY:
                continue
            s, det = score(fam[m], X[m], names, d, sh, scale, real)
            row = dict(range=[float(lo), float(hi)], score=s, n=int(m.sum()), detail=det)
            table.append(dict(range=row['range'], score=s, n=row['n']))
            if best is None or s < best['score']:
                best = row
    return best, table


def run_option(k, alpha, n, jobs):
    bg = dict(calibrated_background(), alpha_peak=alpha)
    noise = dict(instrument_noise_rel_db=list(WIDE_RANGE), instrument_noise_exponent=NOISE_EXPONENT)
    return run(n, ['G1', *COMPOSE_FAMILIES], jobs, f't108r2/a{k}', datasets=FIT_DATASETS, background=bg, quiet=True,
               noise=noise), bg, noise


def declared():
    return dict(fit_datasets=FIT_DATASETS, fit_split='calibration', wide_range=WIDE_RANGE, min_width_db=MIN_WIDTH_DB,
                min_per_family=MIN_PER_FAMILY, noise_exponent=NOISE_EXPONENT, alpha_options=ALPHA_OPTIONS, tie=TIE,
                default_rule='hull of fitted ranges', objective='Σ core (position + width penalty + coverage shortfall)',
                text=__doc__)


def scan(args):
    sh, scale = shares(), R.pooled_scale(R.CORE)
    out = dict(declared_rules=declared(), declared_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
               n_per_family=args.n, options=[])
    OUT.write_text(json.dumps(out, indent=1, default=float), encoding='utf-8')
    for k, alpha in enumerate(ALPHA_OPTIONS):
        doc, bg, noise = run_option(k, alpha, args.n, args.jobs)
        errors = sum('error' in s for s in doc['samples'])
        per = {}
        for d in FIT_DATASETS:
            best, table = scan_ranges(doc, d, sh, scale)
            per[d] = dict(best=best, n_candidates=len(table), table=table)
        total = sum(per[d]['best']['score'] for d in FIT_DATASETS)
        out['options'].append(dict(k=k, alpha_peak=alpha, errors=errors, total=total, datasets=per))
        print(f'a{k} {json.dumps(alpha)} errors {errors} total {total:.3f} ' + ' '.join(
            f"{d}:{per[d]['best']['range']}={per[d]['best']['score']:.3f}" for d in FIT_DATASETS), flush=True)
        OUT.write_text(json.dumps(out, indent=1, default=float), encoding='utf-8')
    lowest = min(o['total'] for o in out['options'])
    chosen = next(o for o in out['options'] if o['total'] <= lowest + TIE)
    ranges = {d: chosen['datasets'][d]['best']['range'] for d in FIT_DATASETS}
    ranges['default'] = [min(r[0] for r in ranges.values()), max(r[1] for r in ranges.values())]
    out['chosen'] = dict(k=chosen['k'], alpha_peak=chosen['alpha_peak'], instrument_noise_rel_db=ranges,
                         total=chosen['total'])
    OUT.write_text(json.dumps(out, indent=1, default=float), encoding='utf-8')
    print('chosen', json.dumps(out['chosen']))


def confirm(args):
    sh, scale = shares(), R.pooled_scale(R.CORE)
    out = json.loads(OUT.read_text(encoding='utf-8'))
    ch = out['chosen']
    bg = dict(calibrated_background(), alpha_peak=ch['alpha_peak'])
    noise = dict(instrument_noise_rel_db=ch['instrument_noise_rel_db'], instrument_noise_exponent=NOISE_EXPONENT)
    doc = run(args.n, ['G1', *COMPOSE_FAMILIES], args.jobs, 't108r2/confirm', datasets=FIT_DATASETS, background=bg,
              quiet=True, noise=noise)
    res = {}
    for d in FIT_DATASETS:
        fam, lvl, X, names = _rows(doc, d)
        prof = {s['rows'][d].get('noise_profile') for s in doc['samples'] if 'rows' in s}
        lo, hi = ch['instrument_noise_rel_db'][d]
        s, det = score(fam, X, names, d, sh, scale, R.real_summary(d, R.CORE)['calibration']['stats'])
        res[d] = dict(score=s, detail=det, levels_in_range=bool(np.all((lvl >= lo) & (lvl <= hi))),
                      profiles=sorted(p for p in prof if p))
        print(d, round(s, 3), {n: (round(v['position'], 2), round(v['width_ratio'], 2), f"{v['covered']}/{v['n_cal']}")
                               for n, v in det.items()}, 'levels in range', res[d]['levels_in_range'])
    out['confirmation'] = dict(n_per_family=args.n, errors=sum('error' in s for s in doc['samples']), datasets=res)
    OUT.write_text(json.dumps(out, indent=1, default=float), encoding='utf-8')


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--n', type=int, default=120)
    p.add_argument('--jobs', type=int, default=16)
    p.add_argument('--confirm', action='store_true')
    args = p.parse_args(argv)
    return confirm(args) if args.confirm else scan(args)


if __name__ == '__main__':
    main()
