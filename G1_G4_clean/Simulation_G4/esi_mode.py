"""G4 ESI mode (T2.05): regime labels, prominence gate and exact rate scaling for ESI-training time courses.

The inversion bank (bank.py) is untouched; this module only calls ``simulator.simulate`` (default drive, or a
``drive_fn`` override) and post-processes its output.

Regimes, per region row of one draw:
* ``limit_cycle``: the same draw under the constant mean drive (no noise) keeps a steady oscillation in that region
  (std over the last half of the deterministic run > ``cycle_std_mv``);
* ``near_bifurcation``: deterministic fixed point, but the noise-driven row has a resonant peak (prominence above
  the real-data median);
* ``noise_driven``: fixed point and prominence at or below the real-data median.
A row is admitted to an ESI library only if its prominence is <= the limit (2 x real 99th percentile, acceptance-v5
sheet threshold); limit cycles are not banned as such.

Rate scaling (``rate_scaled``): a draw is simulated at nominal parameters for k times the duration and its time axis
is divided by k (native rate relabelled from fs to k*fs, then resampled to the library rate). This is exactly the
system with every rate constant multiplied by k at fixed static (DC) gains: 1/tau -> k/tau for all four kinetics,
branch-1 gain 0.0325/tau follows automatically and the fixed branch-0 gains scale by k as well, conduction delay ->
delay/k, the zero-order-hold drive grid -> k x 256 Hz with the same per-sample rate distribution, and the Heun step
-> dt/k. Fixed points, bifurcation structure, amplitudes and prominence are therefore unchanged and only frequencies
move (x k). Scaling the time constants alone (the former ``g4_fast_variants`` at the prior's lower bounds) changes
the static gains and with them the regime.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly

from .simulator import PARAMETER_BOUNDS, simulate

DRIVE_MEAN_HZ = 220.0
# Latent space of the WP7 calibration (wp2.t210_g4 docstring): u in [0, 1]^12 -> global means / ratios / delay.
LATENTS = ('tau_e1_ms', 'tau_i1_ratio', 'tau_e2_ms', 'tau_i2_ratio', 'theta', 'beta', 'rmax', 'C1', 'C2', 'C3', 'C4',
           'delay_ms')


def latent_parameters(u, rng, n_regions):
    """Regional G4 parameters for latent u (global means set by u; regional spread as the G4 prior's second level;
    tau_i from the inhibitory/excitatory ratio latent within the joint bound; delay 10 u)."""
    from scipy.special import ndtr, ndtri
    B = PARAMETER_BOUNDS

    def tn(low, high, mean, sd, size):
        a, b = ndtr((low - mean) / sd), ndtr((high - mean) / sd)
        return np.clip(mean + sd * ndtri(rng.uniform(a, b, size)), low, high)

    u = dict(zip(LATENTS, np.clip(np.asarray(u, float), 0.0, 1.0)))
    p = {}
    for name in ('tau_e1_ms', 'tau_e2_ms', 'theta', 'beta', 'rmax', 'C1', 'C2', 'C3', 'C4'):
        low, high = B[name]
        frac = 1 / 12 if name.startswith('tau_') else 1 / 6 if name.startswith('C') else 1 / 8
        p[name] = tn(low, high, low + u[name] * (high - low), (high - low) * frac, n_regions)
    for branch in (1, 2):
        e = p[f'tau_e{branch}_ms']
        low, high = B[f'tau_i{branch}_ms']
        rho = tn(1.0, 2.4, 1.0 + 1.4 * u[f'tau_i{branch}_ratio'], 1.4 / 12, n_regions)
        p[f'tau_i{branch}_ms'] = np.clip(rho * e, np.maximum(e, low), np.minimum(2.4 * e, high))
    p['delay_ms'] = 10.0 * u['delay_ms']
    return {k: p[k] for k in list(B) + ['delay_ms']}


class ConstantDrive:
    name = 'constant'

    def __init__(self, mean=DRIVE_MEAN_HZ):
        self.mean = float(mean)
        self.name = f'constant{self.mean:g}'

    def __call__(self, n, n_regions, drive_hz):
        return np.full((n, n_regions), self.mean)


class GaussianDrive:
    """Independent Gaussian rates on the drive grid with chosen mean and std (the default drive is 220 / 22)."""

    def __init__(self, mean, std, seed):
        self.mean, self.std, self.seed = float(mean), float(std), int(seed)
        self.name = f'gaussian{self.mean:g}sd{self.std:g}'

    def __call__(self, n, n_regions, drive_hz):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 1]))
        return self.mean + self.std * rng.standard_normal((n, n_regions))


def relabel(series, native_hz, k, target_hz):
    """Divide the time axis by k (native fs -> k*fs) and resample to target_hz (polyphase, whole recording)."""
    ratio = Fraction(float(target_hz) / (float(native_hz) * float(k))).limit_denominator(10_000)
    if not np.isclose(float(ratio), target_hz / (native_hz * k), rtol=1e-12):
        raise ValueError(f'rate factor {k} gives no exact rational resampling ratio')
    return resample_poly(series, ratio.numerator, ratio.denominator, axis=-1, padtype='line')


def rate_scaled(parameters, connectivity, k, *, duration_s, warmup_s, target_hz=128.0, native_hz=256.0,
                dt_ms=0.5, seed=0, drive_mode='independent', drive_fn=None):
    """Rows (regions x duration_s*target_hz) of the draw with all rates x k (see module docstring)."""
    source, _, meta = simulate(parameters, connectivity, duration_s=duration_s * k, warmup_s=warmup_s * k,
                               sampling_rate_hz=native_hz, dt_ms=dt_ms, seed=seed, drive_mode=drive_mode,
                               drive_fn=drive_fn)
    out = relabel(source, native_hz, k, target_hz)[:, :int(round(duration_s * target_hz))]
    meta = dict(meta, rate_factor=float(k), effective_dt_ms=meta['dt_ms_actual'] / k,
                effective_delay_ms=meta['delay_ms'] / k, effective_drive_grid_hz=meta['drive_sampling_hz'] * k)
    return out, meta


def deterministic_std(parameters, connectivity, *, duration_s=4.0, warmup_s=2.0, native_hz=256.0, dt_ms=0.5,
                      mean=DRIVE_MEAN_HZ):
    """Per-region std (mV) of the noise-free run over its last half: > 0 at a limit cycle, ~0 at a fixed point."""
    source, _, _ = simulate(parameters, connectivity, duration_s=duration_s, warmup_s=warmup_s,
                            sampling_rate_hz=native_hz, dt_ms=dt_ms, seed=0, drive_fn=ConstantDrive(mean))
    return source[:, source.shape[1] // 2:].std(axis=1)


def regimes(prominence, det_std, median_ref, cycle_std_mv):
    det = np.asarray(det_std) > cycle_std_mv
    lab = np.where(det, 'limit_cycle', np.where(np.asarray(prominence) > median_ref, 'near_bifurcation',
                                               'noise_driven'))
    return lab


def draw_latents(prior, rng, n):
    """n latent vectors from an empirical proposal distribution (wp2.t211_npe g4_prior_v1.npz): a dataset uniformly,
    then a calibration subject of it, then one of its posterior draws (screened-out latents are prior draws)."""
    datasets = sorted(k[:-2] for k in prior.files if k.endswith('_u'))
    out = []
    for _ in range(n):
        u = prior[f'{datasets[int(rng.integers(len(datasets)))]}_u']          # subjects x draws x 12
        out.append(u[int(rng.integers(u.shape[0])), int(rng.integers(u.shape[1]))])
    return np.array(out)


def esi_recording(u, connectivity, k, rng, *, duration_s, warmup_s, target_hz, limit, median_ref, cycle_std_mv,
                  prominence_fn):
    """One ESI-mode recording: rows (regions x T), per-row prominence, regime and validity, and its metadata."""
    p = latent_parameters(u, rng, len(connectivity))
    rows, meta = rate_scaled(p, connectivity, k, duration_s=duration_s, warmup_s=warmup_s, target_hz=target_hz,
                             seed=int(rng.integers(2 ** 31)))
    det = deterministic_std(p, connectivity)
    prom = np.array([prominence_fn(r) for r in rows])
    lab = regimes(prom, det, median_ref, cycle_std_mv)
    return rows, dict(prominence=prom.tolist(), regime=lab.tolist(), valid=(prom <= limit).tolist(),
                      deterministic_std_mv=det.tolist(), rate_factor=float(k), u=list(map(float, u)),
                      effective_dt_ms=meta['effective_dt_ms'], delay_ms=meta['delay_ms'])
