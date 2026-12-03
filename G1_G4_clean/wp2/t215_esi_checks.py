"""T2.05 numerical checks of the G4 ESI mode: integration-step convergence, nominal and rate-scaled.

    python -m wp2.t215_esi_checks dt --draws 40 --jobs 20
    python -m wp2.t215_esi_checks ensemble --draws 40 --jobs 16     # post-hoc distributional check (see below)

Each draw (latent u uniform, wp2.t210_g4.parameters) is simulated for 10 s with the same seed at dt 0.5, 0.25 and
0.125 ms (the drive is held on its own 256 Hz grid, so every step size sees the same input), and once more at
dt 0.5 with a different seed. Per region: mean |log10 PSD difference| over 1-45 Hz (Welch, 2 s segments, 128 Hz)
against the finest step, and the change of the T2.05 prominence and of its peak frequency. The step effect is
judged against the seed effect (a new noise realisation at the production step):
* converged if, over all rows, the median step difference (0.5 vs 0.125 ms) <= 0.5 x the median seed difference and
  the peak frequency moves by <= 0.5 Hz in >= 95 % of rows.
Rate-scaled rows (k = 3, beta / low gamma) are checked the same way: their effective step is dt / k.

Ensemble check (added 2026-12-02 AFTER the per-trajectory rule above failed on its peak-frequency part; post hoc,
diagnostic): near a bifurcation a smaller step perturbs a stochastic trajectory like a partial new noise draw, so
per-trajectory spectra need not converge while their distribution does. Per draw and region, the log PSD (1-45 Hz)
and log10 prominence are averaged over SEEDS noise realisations at dt 0.5 and 0.125 ms; z = difference of the two
ensemble means / its standard error (from the seed spread). Distributional convergence: |z| behaves like N(0, 1)
(median |z| <= 0.8, i.e. not above the 0.67 of a standard normal by much, and |z| > 3 in <= 2 % of rows).
Owner decision 2026-12-02: this ensemble check is the T2.05 dt-convergence criterion; the per-trajectory rule
above is kept as a reported diagnostic (it failed on peak frequency, 91.7 % / 90.8 % within 0.5 Hz).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
OUT = CODE_ROOT / 'reports' / 'wp2' / 't215'
DTS = (0.5, 0.25, 0.125)


def _rows(u, seed, dt, k, C):
    from Simulation_G4 import esi_mode as E
    from wp2.t210_g4 import parameters
    rng = np.random.default_rng(seed)
    p = parameters(u, rng, len(C))
    rows, meta = E.rate_scaled(p, C, k, duration_s=10.0, warmup_s=1.0, target_hz=128.0, dt_ms=dt,
                               seed=int(rng.integers(2 ** 31)))
    return rows, meta


def _job(args):
    i, u, seed, k = args
    from stats.spectral import peak_prominence, psd
    from wp2 import t210_g4 as T
    if not T._S:
        T._init()
    C = T._S['C']
    spec, prom = {}, {}
    runs = [(dt, seed) for dt in DTS] + [(DTS[0], seed + 7)]
    for dt, s in runs:
        rows, meta = _rows(u, s, dt, k, C)
        f, p = psd(rows, 128.0, nperseg=256)
        band = (f >= 1) & (f <= 45)
        spec[(dt, s)] = np.log10(p[:, band])
        prom[(dt, s)] = np.array([peak_prominence(f, q)[:2] for q in p])
    ref = spec[(DTS[-1], seed)]
    out = dict(i=i, k=k, step={str(dt): np.mean(np.abs(spec[(dt, seed)] - ref), axis=1).tolist() for dt in DTS[:-1]},
               seed_diff=np.mean(np.abs(spec[(DTS[0], seed + 7)] - spec[(DTS[0], seed)]), axis=1).tolist(),
               peak_shift=np.abs(prom[(DTS[0], seed)][:, 0] - prom[(DTS[-1], seed)][:, 0]).tolist(),
               log_prom_shift=np.abs(np.log10(prom[(DTS[0], seed)][:, 1] / prom[(DTS[-1], seed)][:, 1])).tolist(),
               prominence=prom[(DTS[0], seed)][:, 1].tolist(), effective_dt_ms=meta['effective_dt_ms'])
    return out


def dt_check(draws, jobs, seed=20261204):
    from wp2.t210_g4 import LATENTS, _init
    rng = np.random.default_rng(seed)
    work = [(i, rng.random(len(LATENTS)), int(rng.integers(2 ** 31)), k) for k in (1.0, 3.0) for i in range(draws)]
    with cf.ProcessPoolExecutor(jobs, initializer=_init) as ex:
        res = list(ex.map(_job, work))
    summary = {}
    for k in (1.0, 3.0):
        r = [x for x in res if x['k'] == k]
        step = {dt: np.concatenate([x['step'][dt] for x in r]) for dt in r[0]['step']}
        seedd = np.concatenate([x['seed_diff'] for x in r])
        shift = np.concatenate([x['peak_shift'] for x in r])
        lps = np.concatenate([x['log_prom_shift'] for x in r])
        med_step, med_seed = float(np.median(step['0.5'])), float(np.median(seedd))
        summary[f'k{k:g}'] = dict(
            rows=int(len(seedd)), median_step_diff={dt: float(np.median(v)) for dt, v in step.items()},
            p95_step_diff={dt: float(np.percentile(v, 95)) for dt, v in step.items()},
            median_seed_diff=med_seed, ratio=med_step / med_seed,
            peak_within_0p5hz=float(np.mean(shift <= 0.5)), median_log10_prominence_shift=float(np.median(lps)),
            effective_dt_ms=r[0]['effective_dt_ms'],
            converged=bool(med_step <= 0.5 * med_seed and np.mean(shift <= 0.5) >= 0.95))
    return dict(rule=__doc__.split('judged against')[1].strip(), summary=summary, draws=res)


SEEDS = 6


def _ens_job(args):
    i, u, seed, k = args
    from stats.spectral import peak_prominence, psd
    from wp2 import t210_g4 as T
    if not T._S:
        T._init()
    out = {}
    for dt in (0.5, 0.125):
        specs, proms = [], []
        for s in range(SEEDS):
            rows, _ = _rows(u, seed + 1000 * s, dt, k, T._S['C'])
            f, p = psd(rows, 128.0, nperseg=256)
            band = (f >= 1) & (f <= 45)
            specs.append(np.log10(p[:, band]))
            proms.append([np.log10(peak_prominence(f, q)[1]) for q in p])
        out[dt] = (np.array(specs), np.array(proms))                     # seeds x regions x bins, seeds x regions
    (a, pa), (b, pb) = out[0.5], out[0.125]
    se = np.sqrt(a.var(0, ddof=1) / SEEDS + b.var(0, ddof=1) / SEEDS) + 1e-12
    z = (a.mean(0) - b.mean(0)) / se                                     # regions x bins
    sep = np.sqrt(pa.var(0, ddof=1) / SEEDS + pb.var(0, ddof=1) / SEEDS) + 1e-12
    return dict(i=i, k=k, z_spec_median=np.median(np.abs(z), axis=1).tolist(),
                z_spec_over3=np.mean(np.abs(z) > 3, axis=1).tolist(),
                z_prom=((pa.mean(0) - pb.mean(0)) / sep).tolist(), prominence=(10 ** pa.mean(0)).tolist())


def ensemble(draws, jobs, seed=20261206):
    from wp2.t210_g4 import LATENTS, _init
    rng = np.random.default_rng(seed)
    work = [(i, rng.random(len(LATENTS)), int(rng.integers(2 ** 31)), k) for k in (1.0, 3.0) for i in range(draws)]
    with cf.ProcessPoolExecutor(jobs, initializer=_init) as ex:
        res = list(ex.map(_ens_job, work))
    summary = {}
    for k in (1.0, 3.0):
        r = [x for x in res if x['k'] == k]
        zm = np.concatenate([x['z_spec_median'] for x in r])
        zo = np.concatenate([x['z_spec_over3'] for x in r])
        zp = np.abs(np.concatenate([x['z_prom'] for x in r]))
        summary[f'k{k:g}'] = dict(rows=int(len(zm)), median_abs_z_spectrum=float(np.median(zm)),
                                  fraction_bins_abs_z_over3=float(np.mean(zo)),
                                  median_abs_z_prominence=float(np.median(zp)),
                                  fraction_prominence_abs_z_over3=float(np.mean(zp > 3)),
                                  converged=bool(np.median(zm) <= 0.8 and np.mean(zo) <= 0.02
                                                 and np.median(zp) <= 0.8 and np.mean(zp > 3) <= 0.02))
    return dict(seeds=SEEDS, summary=summary, draws=res)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('part', choices=('dt', 'ensemble'))
    ap.add_argument('--draws', type=int, default=40)
    ap.add_argument('--jobs', type=int, default=20)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.part == 'dt':
        res = dt_check(a.draws, a.jobs)
        (OUT / 'dt_convergence.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
    else:
        res = ensemble(a.draws, a.jobs)
        (OUT / 'dt_ensemble.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
    print(json.dumps(res['summary'], indent=1))


if __name__ == '__main__':
    main()
