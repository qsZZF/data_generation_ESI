"""T2.10 / T2.11: G4 sensor-level resting statistics as a function of low-dimensional latent parameters.

    python -m wp2.t210_g4 morris --r 40 --jobs 20        # Morris screening (T2.10)
    python -m wp2.t210_g4 table --n 6000 --jobs 20       # prior reference table (predictive matching, T2.11 NPE)

Latent space (plan WP7: explicit map from independent latents to the correlated physiological parameters)
* u in [0, 1]^12, independent uniform. For the nine G4 parameters other than tau_i (names as Simulation_G4.simulator
  PARAMETER_BOUNDS) u sets the GLOBAL mean m = low + u (high - low); regional values are drawn around it exactly as the
  G4 prior's second level (truncated normal, sd = span / 12 for time constants, span / 6 for C, span / 8 otherwise).
* tau_i1, tau_i2: u sets the global inhibitory/excitatory ratio rho = 1 + 1.4 u (the prior's joint bound
  tau_e <= tau_i <= 2.4 tau_e); regional tau_i = clip(rho_r tau_e,r) to [max(tau_e,r, low), min(2.4 tau_e,r, high)],
  rho_r ~ truncated normal(rho, 1.4 / 12) on [1, 2.4]. So tau_i is a function of (u_tau_e, u_rho), not independent.
* delay_ms = 10 u (scalar, as in the prior).
Drive: the paper's independent Gaussian drive (220 +/- 22 s^-1). The G4 prior draws the global means from centred
truncated normals; the uniform latent prior is wider on purpose (calibration may move toward the bounds).

Observation: 20 s (+ 1 s warm-up) at 256 Hz, resampled to 128 Hz; regional PSP projected by the G4 ESI view (AAL78
membership diffused 10 mm on the cortex, T2.07 'smooth') and the view of a random CALIBRATION subject (gigadb, lemon,
eegmmidb in turn; average-referenced leadfield rows); ongoing instrument noise (tasks.yaml ongoing: level uniform
[-22, 4] dB re the brain signal, power law f^-2; no artifact residual); 'ongoing' band-pass; ten 2 s windows ->
stats.ongoing.window_measures -> median over windows (the real per-subject value is the median over its windows), plus
the T2.05 prominence of the window-averaged median-channel PSD.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import time
import traceback
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
OUT = CODE_ROOT / 'reports' / 'wp2' / 't210'
DATASETS = ('gigadb', 'lemon', 'eegmmidb')
STATS = ('aperiodic_exponent', 'alpha_peak_hz', 'alpha_peak_db', 'alpha_width_hz', 'band_delta', 'band_theta',
         'band_alpha', 'band_beta', 'band_gamma_low', 'eig_1', 'eig_2to5_share', 'participation_ratio', 'corr_0_40mm',
         'corr_40_80mm', 'corr_80_120mm', 'corr_120_1000mm', 'log10_prominence', 'peak_hz')
CORE = ('aperiodic_exponent', 'alpha_peak_db', 'eig_2to5_share', 'corr_0_40mm')
DURATION_S, WARMUP_S, SFREQ = 20.0, 1.0, 128.0
SMOOTH_MM = 10.0
_S = {}


# ------------------------------------------------------------------------------------------------ latent -> G4
from Simulation_G4.esi_mode import LATENTS, latent_parameters as parameters      # noqa: E402  (map lives with G4)


# ------------------------------------------------------------------------------------------------ worker state
def _init():
    import yaml
    from Simulation_G4.atlas import load_atlas
    from Simulation_G4.resources import load_cortical_connectivity
    from stats.real import subjects
    cfg = yaml.safe_load((CODE_ROOT / 'Simulation_Compose' / 'compose.default.yaml').read_text(encoding='utf-8'))
    g4 = (CODE_ROOT / cfg['assets']['g4_connectivity']).resolve()
    atlas = load_atlas(g4.parents[1] / 'G4_AAL_cortical')
    _S['C'] = load_cortical_connectivity(g4.parent, atlas['aal_roi_numbers'])
    _S['P'] = smooth_projection(atlas)
    _S['views'] = {d: subjects(d, splits=('calibration',)) for d in DATASETS}
    _S['L'], _S['bins'] = {}, {}
    from Simulation_Common.tasks import tasks_config
    _S['noise'] = tasks_config()['ongoing']


def smooth_projection(atlas):
    """AAL78 membership diffused 10 mm (the T2.07 G4 ESI view), dense vertices x 78; cached on disk."""
    cache = OUT / 'g4_smooth_projection.npz'
    if cache.exists():
        with np.load(cache) as z:
            return z['P']
    from Simulation_Compose.compose import Composer
    from Simulation_Compose.config import load_config
    from Simulation_Compose.geodesic import diffuse
    from Simulation_G4.atlas import parcel_projection
    g = Composer(load_config(), load_g1=False).geometry
    member, _ = parcel_projection(atlas['labels_vertex'], atlas['region_ids'], atlas['vertex_area_mm2'],
                                  mode='membership')
    P = diffuse(member, g.vertices, g.data['faces'], g.mask, SMOOTH_MM)
    P[np.abs(P) < 1e-6] = 0.0
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, P=np.asarray(P, np.float32))
    return np.asarray(P, np.float32)


def _view(dataset, subject):
    key = (dataset, subject)
    if key not in _S['L']:
        from RealEEG import leadfield as lf
        from stats import ongoing
        from wp0.sim_preprocess import view_operator
        A, chans = view_operator(dataset, subject)
        _S['L'][key] = np.asarray(A @ _S['P'], float)
        with np.load(lf.LIBRARY / f'{dataset}.npz') as z:
            pos = dict(zip([str(c) for c in z['ch_names']], z['ch_pos_head']))
        _S['bins'][key] = ongoing.distance_bins(np.array([pos[c] for c in chans]))
    return _S['L'][key], _S['bins'][key]


def observe(psp, dataset, subject, rng, rel_db=None):
    """Regional PSP (78 x T at 128 Hz) -> statistics dict through one calibration view (module docstring)."""
    from Simulation_Common.tasks import coloured, scale_to
    from stats import ongoing
    from stats.spectral import peak_prominence, psd
    from wp0.sim_preprocess import bandpass
    L, bins = _view(dataset, subject)
    y = L @ psp
    y = y - y.mean(0, keepdims=True)
    cfg = _S['noise']
    rel_db = float(rng.uniform(*cfg['instrument_noise_rel_db'])) if rel_db is None else float(rel_db)
    noise = coloured(y.shape, rng, float(cfg['instrument_noise_exponent']))
    y = bandpass(y + scale_to(noise, np.mean(noise ** 2), np.mean(y ** 2), rel_db) * noise, 'ongoing')
    n = int(2 * SFREQ)
    rows, acc = [], 0
    for s in range(0, y.shape[1] - n + 1, n):
        w = y[:, s:s + n]
        rows.append(ongoing.window_measures(w, SFREQ, bins))
        f, p = psd(w - w.mean(0, keepdims=True), SFREQ)
        acc = acc + np.median(p, axis=0)
    out = {k: float(np.nanmedian([r[k] for r in rows])) for k in STATS if k in rows[0]}
    pf, ratio, _ = peak_prominence(f, acc / len(rows))
    out.update(log10_prominence=float(np.log10(ratio)), peak_hz=pf, noise_rel_db=rel_db)
    return out


def simulate_stats(u, seed, dataset, subject, rate_factor=1.0, drive_fn=None):
    from Simulation_G4 import esi_mode as E
    rng = np.random.default_rng(seed)
    p = parameters(u, rng, len(_S['C']))
    psp, _ = E.rate_scaled(p, _S['C'], rate_factor, duration_s=DURATION_S, warmup_s=WARMUP_S, target_hz=SFREQ,
                           seed=int(rng.integers(2 ** 31)), drive_fn=drive_fn)
    return observe(psp, dataset, subject, rng)


def _job(args):
    key, u, seed, dataset, subject = args
    if not _S:
        _init()
    try:
        t0 = time.time()
        return dict(key=key, u=list(map(float, u)), seed=int(seed), dataset=dataset, subject=subject,
                    stats=simulate_stats(u, seed, dataset, subject), seconds=time.time() - t0)
    except Exception as error:
        return dict(key=key, u=list(map(float, u)), seed=int(seed), dataset=dataset, subject=subject,
                    error=f'{type(error).__name__}: {error}', trace=traceback.format_exc()[-600:])


def run(work, jobs, log_every=200):
    out = []
    with cf.ProcessPoolExecutor(jobs, initializer=_init) as ex:
        for k, r in enumerate(ex.map(_job, work, chunksize=4)):
            out.append(r)
            if (k + 1) % log_every == 0:
                print(f'{k + 1}/{len(work)} errors {sum("error" in x for x in out)}', flush=True)
    return out


def _views(rng):
    from stats.real import subjects
    return {d: subjects(d, splits=('calibration',)) for d in DATASETS}


# ------------------------------------------------------------------------------------------------ real reference
def real_table():
    """Calibration subjects' median statistics (cached) plus the T2.05 prominence; {dataset: {stat: array}}."""
    from stats.real import CACHE, subjects
    prom = {(r['dataset'], r['subject']): r for r in
            json.loads((OUT.parent / 't215' / 'real_prominence.json').read_text(encoding='utf-8'))['subjects']}
    out = {}
    for d in DATASETS:
        cache = json.loads((CACHE / f'{d}_subjects.json').read_text())
        rows = []
        for s in subjects(d, splits=('calibration',)):
            if 'median' not in cache.get(s, {}) or (d, s) not in prom:
                continue
            m = dict(cache[s]['median'])
            m.update(log10_prominence=float(np.log10(prom[(d, s)]['prominence'])), peak_hz=prom[(d, s)]['peak_hz'])
            rows.append([m[k] for k in STATS])
        out[d] = np.array(rows, float)
    return out


def scales(real):
    """Per statistic: v5 pooled S for the core four, else the IQR of the pooled calibration subject values."""
    v5 = json.loads((CODE_ROOT / 'acceptance-v5.json').read_text(encoding='utf-8'))['pooled_scale']
    allv = np.concatenate(list(real.values()))
    out = {}
    for j, k in enumerate(STATS):
        q = np.nanpercentile(allv[:, j], [25, 75])
        out[k] = float(v5[k]['S']) if k in CORE else float(max(q[1] - q[0], 1e-9))
    return out


# ------------------------------------------------------------------------------------------------ Morris (T2.10)
def morris_design(r, rng, levels=4):
    delta = levels / (2 * (levels - 1))                                     # = 2/3 for 4 levels
    k = len(LATENTS)
    trajectories = []
    for _ in range(r):
        base = rng.choice(np.arange(levels // 2) / (levels - 1), k)          # {0, 1/3}
        up = rng.random(k) < 0.5                                              # start low and go up, or high and down
        x = np.where(up, base, base + delta)
        pts, order = [x.copy()], rng.permutation(k)
        for j in order:
            x = x.copy()
            x[j] += delta if up[j] else -delta
            pts.append(x)
        trajectories.append((np.array(pts), order, up))
    return trajectories, delta


def morris(r, jobs, seed=20261202):
    rng = np.random.default_rng(seed)
    traj, delta = morris_design(r, rng)
    work, views = [], _views(rng)
    for t, (pts, order, up) in enumerate(traj):
        d = DATASETS[t % 3]
        subject = views[d][int(rng.integers(len(views[d])))]
        s = int(rng.integers(2 ** 31))                                        # common random numbers per trajectory
        work += [((t, i), p, s, d, subject) for i, p in enumerate(pts)]
        work.append(((t, 'replicate'), pts[0], s + 1, d, subject))            # same point, new seed: noise level
    rows = run(work, jobs)
    res = {(tuple(r['key']) if isinstance(r['key'], (list, tuple)) else r['key']): r for r in rows}
    real = real_table()
    S = scales(real)
    ee = {k: np.full((r, len(LATENTS)), np.nan) for k in STATS}
    noise = {k: [] for k in STATS}
    for t, (pts, order, up) in enumerate(traj):
        seq = [res.get((t, i)) for i in range(len(pts))]
        rep = res.get((t, 'replicate'))
        for k in STATS:
            if rep and seq[0] and 'stats' in rep and 'stats' in seq[0]:
                noise[k].append((rep['stats'][k] - seq[0]['stats'][k]) / S[k])
            for step, j in enumerate(order):
                a, b = seq[step], seq[step + 1]
                if a and b and 'stats' in a and 'stats' in b:
                    sign = 1.0 if up[j] else -1.0
                    ee[k][t, j] = sign * (b['stats'][k] - a['stats'][k]) / S[k] / delta
    summary = {}
    for k in STATS:
        nsd = float(np.nanstd(noise[k]) / np.sqrt(2)) if noise[k] else float('nan')   # sd of one run (difference/sqrt2)
        summary[k] = dict(scale=S[k], run_noise_sd=nsd,
                          mu_star=dict(zip(LATENTS, np.nanmean(np.abs(ee[k]), 0).tolist())),
                          mu=dict(zip(LATENTS, np.nanmean(ee[k], 0).tolist())),
                          sigma=dict(zip(LATENTS, np.nanstd(ee[k], 0).tolist())))
    return dict(r=r, delta=delta, n_runs=len(rows), errors=[x for x in rows if 'error' in x][:5],
                n_errors=sum('error' in x for x in rows), summary=summary,
                seconds_median=float(np.median([x['seconds'] for x in rows if 'seconds' in x])))


# ------------------------------------------------------------------------------------------------ reference table
def table(n, jobs, seed=20261203, start=0):
    rng = np.random.default_rng([seed, start]) if start else np.random.default_rng(seed)
    views = _views(rng)
    work = []
    for i in range(start, start + n):
        d = DATASETS[i % 3]
        work.append((i, rng.random(len(LATENTS)), int(rng.integers(2 ** 31)), d,
                     views[d][int(rng.integers(len(views[d])))]))
    return run(work, jobs)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('part', choices=('morris', 'table'))
    ap.add_argument('--r', type=int, default=40)
    ap.add_argument('--n', type=int, default=6000)
    ap.add_argument('--jobs', type=int, default=20)
    ap.add_argument('--start', type=int, default=0)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.part == 'morris':
        res = morris(a.r, a.jobs)
        (OUT / 'morris.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
        print('runs', res['n_runs'], 'errors', res['n_errors'], 'sec/run', round(res['seconds_median'], 2))
        print('mu* / S (rows: statistics; run-noise sd in S)')
        print(' ' * 20 + ' '.join(f'{x[:7]:>7s}' for x in LATENTS) + '   noise')
        for k, v in res['summary'].items():
            print(f'{k[:19]:19s} ' + ' '.join(f'{v["mu_star"][x]:7.2f}' for x in LATENTS) + f'   {v["run_noise_sd"]:.2f}')
    else:
        rows = table(a.n, a.jobs, start=a.start)
        name = 'table.json' if not a.start else f'table_{a.start}.json'
        (OUT / name).write_text(json.dumps(dict(latents=LATENTS, stats=STATS, rows=rows)), encoding='utf-8')
        print('rows', len(rows), 'errors', sum('error' in x for x in rows))


if __name__ == '__main__':
    main()
