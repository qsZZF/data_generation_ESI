"""Event families for P2 (T2.02, T2.03), built outside G1 (G1 generator files are not edited).

Families (tasks.yaml `event_families`):
- transient_event: 1-3 Gaussian cortical patches whose waveform is a Gaussian pulse (`gaussian_pulse`, restored), an
  interictal-like spike with an after-going slow wave (`spike_wave`), or an oscillatory burst with a true off state
  (`burst`: exactly zero outside its interval). Successive patches lag by 5-50 ms (propagation). Analytic waveforms
  are evaluated at t - lag, so the lag is exact at any sampling rate (never rounded to the 128 Hz grid); sampled
  series are shifted by `fractional_delay` (band-limited, frequency-domain).
- motor_erd: one mu/beta generator per hemisphere at the hand area (pre/postcentral; chosen through the view's C3/C4
  gain when the montage has them). In a task window the contralateral source loses a fraction eta_c of its mu power
  and the ipsilateral one rho * eta_c (ERD), with an onset after the cue; rest windows carry no ERD.
- ssvep: bilateral early-visual patches (pericalcarine, cuneus, lingual) driven at the stimulus frequency f with
  two harmonics (2f, 3f), phase = h (stimulus phase - 2 pi f tau) + offset, a slow phase drift, and an optional
  secondary patch (lateral occipital / superior parietal) lagging by 5-50 ms.

Interference follows the production event contract (Simulation_Common.tasks.event): one branch per sample, then a
common gain sets the contract SNR. The nuisance background is the calibrated G-Compose background
(background_field.yaml), as in the ongoing task.

`SensorPath` is the same generator evaluated directly in the sensor domain for the gate pools: background factors
projected through the view once per parent, fresh time courses per window. tests/test_t214_event_families.py
checks it against the dense source path.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

SRATE = 128.0
WAVEFORMS = ('gaussian_pulse', 'spike_wave', 'burst')
SSVEP_HARMONICS = 3                 # fundamental + 2 harmonics
DESIKAN = 'Desikan-Killiany'
MOTOR_LABELS = ('precentral', 'postcentral')
SECONDARY_VISUAL_LABELS = ('lateraloccipital', 'superiorparietal')
HAND_CHANNEL = {0: 'C3', 1: 'C4'}   # hemisphere 0 = left


# ------------------------------------------------------------------------------------------------ waveforms
def gaussian_pulse(t, t0, width_s):
    """Unit-peak Gaussian pulse, exactly zero beyond 5 SD."""
    z = (t - t0) / width_s
    return np.where(np.abs(z) <= 5.0, np.exp(-0.5 * z * z), 0.0)


def _half_gauss(t, t0, rise_s, decay_s):
    z = np.where(t < t0, (t - t0) / rise_s, (t - t0) / decay_s)
    return np.where(np.abs(z) <= 5.0, np.exp(-0.5 * z * z), 0.0)


def spike_wave(t, t0, spike_ms, wave_delay_ms, wave_ms, wave_ratio):
    """Interictal-like discharge: an asymmetric sharp spike (rise = spike_ms / 4, decay = spike_ms / 2) and an
    after-going slow wave of the same polarity (Gaussian SD wave_ms / 2.355, peak wave_ratio of the spike) peaking
    wave_delay_ms after it. Unit spike peak; zero outside the event."""
    spike = _half_gauss(t, t0, spike_ms / 4000.0, spike_ms / 2000.0)
    wave = gaussian_pulse(t, t0 + wave_delay_ms / 1000.0, wave_ms / 1000.0 / 2.355)
    return spike + wave_ratio * wave


def burst(t, onset_s, duration_s, freq_hz, ramp_s, phase):
    """Oscillation with raised-cosine edges, exactly zero outside [onset, onset + duration] (a true off state)."""
    u = t - onset_s
    env = np.zeros_like(t, dtype=float)
    on = (u >= 0) & (u <= duration_s)
    ramp = min(ramp_s, duration_s / 2)
    rise = on & (u < ramp)
    fall = on & (u > duration_s - ramp)
    env[on] = 1.0
    env[rise] = 0.5 - 0.5 * np.cos(np.pi * u[rise] / ramp)
    env[fall] = 0.5 - 0.5 * np.cos(np.pi * (duration_s - u[fall]) / ramp)
    return env * np.cos(2 * np.pi * freq_hz * u + phase)


def ssvep_waveform(t, freq_hz, stim_phase, latency_s, amps, offsets, drift=None):
    """sum_h a_h cos(h (2 pi f (t - tau) + stim_phase + drift(t)) + offset_h), h = 1..len(amps)."""
    base = 2 * np.pi * freq_hz * (t - latency_s) + stim_phase + (0.0 if drift is None else drift)
    return sum(a * np.cos(h * base + o) for h, (a, o) in enumerate(zip(amps, offsets), start=1))


def fractional_delay(x, delay_s, srate=SRATE, pad=None):
    """Delay sampled series (last axis) by any real delay: zero-padded frequency-domain phase shift (exact for a
    band-limited signal that starts and ends at zero)."""
    n = x.shape[-1]
    pad = n if pad is None else pad
    xp = np.concatenate([x, np.zeros(x.shape[:-1] + (pad,))], axis=-1)
    f = np.fft.rfftfreq(xp.shape[-1], 1.0 / srate)
    y = np.fft.irfft(np.fft.rfft(xp, axis=-1) * np.exp(-2j * np.pi * f * delay_s), n=xp.shape[-1], axis=-1)
    return y[..., :n]


def erd_envelope(t, onset_s, ramp_s, depth):
    """Power multiplier sqrt-ready: 1 before onset, falling to (1 - depth) over a raised-cosine ramp."""
    u = np.clip((t - onset_s) / max(ramp_s, 1e-9), 0.0, 1.0)
    frac = 0.5 - 0.5 * np.cos(np.pi * u)
    return 1.0 - depth * frac


def drift_walk(rng, n_t, srate, rate):
    """Phase random walk with SD rate * sqrt(seconds)."""
    return np.cumsum(rng.standard_normal(n_t)) * rate / np.sqrt(srate)


# ------------------------------------------------------------------------------------------------ anatomy
@lru_cache(maxsize=2)
def desikan_regions(cortex_path):
    """{label name: vertex indices} of the Desikan-Killiany atlas embedded in the cortex file."""
    import h5py

    def text(f, ref):
        return ''.join(chr(int(c)) for c in np.asarray(f[ref]).flat)
    out = {}
    with h5py.File(cortex_path, 'r') as f:
        atlas = f['Cortex_FS_20k/Atlas']
        names = [text(f, r) for r in np.asarray(atlas['Name']).flat]
        scouts = f[np.asarray(atlas['Scouts']).flat[names.index(DESIKAN)]]
        for lab, ver in zip(np.asarray(scouts['Label']).flat, np.asarray(scouts['Vertices']).flat):
            out[text(f, lab)] = np.asarray(f[ver], int).ravel() - 1
    return out


def region_vertices(composer, labels, hemisphere):
    regions = desikan_regions(composer.cfg['assets']['cortex'])
    g = composer.geometry
    picked = [v for name, v in regions.items() if any(name.lower().startswith(l) for l in labels)]
    v = np.unique(np.concatenate(picked)) if picked else np.zeros(0, int)
    return v[(g.hemisphere[v] == hemisphere) & g.mask[v]]


def _patch(composer, centre, sigma_mm):
    from Simulation_Compose.slots import gaussian_footprint
    idx, w = gaussian_footprint(composer.geometry, int(centre), float(sigma_mm), 3.0)
    return idx.astype(np.int64), w


def loguniform(rng, lo_hi):
    return float(np.exp(rng.uniform(*np.log(lo_hi))))


# ------------------------------------------------------------------------------------------------ source draws
def draw_transient(rng, composer, cfg, n_t, srate=SRATE):
    """Patches and their waveforms: list of dict(indices, weights, timecourse, info)."""
    c = cfg['transient_event']
    t = np.arange(n_t) / srate
    n = int(rng.integers(c['n_patches'][0], c['n_patches'][1] + 1))
    kinds = list(c['waveform_probabilities'])
    kind = kinds[int(rng.choice(len(kinds), p=np.array([c['waveform_probabilities'][k] for k in kinds], float)))]
    t0 = float(rng.uniform(*c['onset_s']))
    w = c[kind]
    if kind == 'gaussian_pulse':
        shape = dict(width_s=float(rng.uniform(*w['width_ms'])) / 1000.0)
        fn = lambda tt, s=shape: gaussian_pulse(tt, t0, s['width_s'])
    elif kind == 'spike_wave':
        shape = dict(spike_ms=float(rng.uniform(*w['spike_ms'])), wave_delay_ms=float(rng.uniform(*w['wave_delay_ms'])),
                     wave_ms=float(rng.uniform(*w['wave_ms'])), wave_ratio=float(rng.uniform(*w['wave_ratio'])))
        fn = lambda tt, s=shape: spike_wave(tt, t0, **s)
    else:
        shape = dict(duration_s=float(rng.uniform(*w['duration_s'])), freq_hz=float(rng.uniform(*w['freq_hz'])),
                     ramp_s=float(rng.uniform(*w['ramp_s'])), phase=float(rng.uniform(0, 2 * np.pi)))
        fn = lambda tt, s=shape: burst(tt, t0, **s)
    patches, lag = [], 0.0
    for p in range(n):
        if p:
            lag += float(rng.uniform(*c['propagation_lag_ms'])) / 1000.0
        stratum = int(rng.integers(len(composer.strata)))
        centre = int(rng.choice(composer.strata[stratum]))
        sigma = loguniform(rng, c['sigma_mm'])
        idx, wts = _patch(composer, centre, sigma)
        sign = 1.0 if rng.random() < 0.5 else -1.0
        amp = 1.0 if p == 0 else float(rng.uniform(*c['secondary_amplitude']))
        patches.append(dict(indices=idx, weights=wts, timecourse=sign * amp * fn(t - lag),
                            info=dict(centre=centre, sigma_mm=sigma, lag_ms=lag * 1000.0, sign=sign, amplitude=amp)))
    return patches, dict(waveform=kind, onset_s=t0, **shape)


def motor_centres(rng, composer, A=None, chans=None):
    """Hand-area centre per hemisphere: pre/postcentral vertices in the top decile of |gain| at C3 (left) / C4 (right)
    under the view when available, else any pre/postcentral vertex."""
    out = []
    for h in (0, 1):
        cand = region_vertices(composer, MOTOR_LABELS, h)
        ch = HAND_CHANNEL[h]
        if A is not None and chans is not None and ch in chans:
            gain = np.abs(A[list(chans).index(ch), cand])
            cand = cand[gain >= np.quantile(gain, 0.9)]
        out.append(int(rng.choice(cand)))
    return out


def draw_motor(rng, composer, cfg, A=None, chans=None, fitted=None):
    """Parent-level draw of the motor generator: centres, footprints, rhythm and ERD parameters."""
    c = cfg['motor_erd']
    fitted = fitted or {}
    centres = motor_centres(rng, composer, A, chans)
    sig = [loguniform(rng, c['sigma_mm']) for _ in centres]
    patches = [_patch(composer, cc, s) for cc, s in zip(centres, sig)]
    p = dict(centres=centres, sigma_mm=sig,
             mu_hz=float(rng.uniform(*c['mu_hz'])), mu_width_hz=float(rng.uniform(*c['mu_width_hz'])),
             beta_hz=float(rng.uniform(*c['beta_hz'])), beta_width_hz=float(rng.uniform(*c['beta_width_hz'])),
             beta_rel=float(rng.uniform(*c['beta_rel_power'])),
             eta_contra=float(rng.uniform(*fitted.get('erd_depth', c['erd_depth']))),
             rho_ipsi=float(rng.uniform(*fitted.get('ipsi_ratio', c['ipsi_ratio']))),
             beta_depth_ratio=float(rng.uniform(*c['beta_depth_ratio'])),
             onset_s=float(rng.uniform(*c['erd_onset_s'])), ramp_s=float(rng.uniform(*c['erd_ramp_s'])),
             snr_db=float(rng.uniform(*fitted.get('snr_db', c['snr_db']))))
    return patches, p


def motor_timecourses(rng, p, n_t, hand, task, srate=SRATE, cue_s=0.0):
    """(2 x n_t) source time courses (left, right hemisphere) for one window. ``hand`` = 'left'/'right' moves the
    contralateral hemisphere (right hand -> left hemisphere); ``task`` False = rest window (no ERD)."""
    from Simulation_Compose.timecourses import bump_amplitude, spectral_process
    t = np.arange(n_t) / srate
    mu = spectral_process(rng, 2, bump_amplitude(n_t, srate, p['mu_hz'], p['mu_width_hz']), n_t)
    beta = spectral_process(rng, 2, bump_amplitude(n_t, srate, p['beta_hz'], p['beta_width_hz']), n_t)
    if task:
        contra = 0 if hand == 'right' else 1
        for hemi in (0, 1):
            depth = p['eta_contra'] * (1.0 if hemi == contra else p['rho_ipsi'])
            mu[hemi] *= np.sqrt(erd_envelope(t, cue_s + p['onset_s'], p['ramp_s'], depth))
            bdepth = min(depth * p['beta_depth_ratio'], 0.95)
            beta[hemi] *= np.sqrt(erd_envelope(t, cue_s + p['onset_s'], p['ramp_s'], bdepth))
    return mu + np.sqrt(p['beta_rel']) * beta


def ssvep_design(cfg):
    """Benchmark-style frequencies and stimulus phases (phase index k mod 4 times pi/2), for the gate."""
    g = cfg['ssvep']['gate_design']
    f = np.round(np.arange(g['freq_hz'][0], g['freq_hz'][1] + 1e-9, g['step_hz']), 4)
    return f, (np.arange(len(f)) % 4) * np.pi / 2


def visual_centres(rng, composer, cfg, A=None, chans=None):
    """Primary SSVEP centre per hemisphere (2026-12-01 fix): vertices of ssvep.primary_labels in the top decile of the
    gain energy at ssvep.gain_channels (the occipital channels the SSVEP statistics use) under the view, as
    motor_centres does for C3/C4; without a view (or none of the channels in it) any vertex of the regions."""
    c = cfg['ssvep']
    out = []
    for h in (0, 1):
        cand = region_vertices(composer, tuple(c['primary_labels']), h)
        occ = [list(chans).index(ch) for ch in c['gain_channels'] if chans is not None and ch in chans]
        if A is not None and occ:
            g = np.sum(np.asarray(A)[occ][:, cand] ** 2, axis=0)
            cand = cand[g >= np.quantile(g, float(c['gain_quantile']))]
        out.append(int(rng.choice(cand)))
    return out


def draw_ssvep(rng, composer, cfg, fitted=None, A=None, chans=None):
    c = cfg['ssvep']
    fitted = fitted or {}
    patches, info = [], []
    for h, centre in zip((0, 1), visual_centres(rng, composer, cfg, A, chans)):
        s = loguniform(rng, c['sigma_mm'])
        patches.append(_patch(composer, centre, s))
        info.append(dict(centre=centre, sigma_mm=s, lag_ms=float(rng.uniform(*c['interhemispheric_lag_ms'])),
                         amplitude=1.0 if h == 0 else float(rng.uniform(*c['hemisphere_ratio']))))
    if rng.random() < c['secondary_probability']:
        h = int(rng.integers(2))
        cand = region_vertices(composer, SECONDARY_VISUAL_LABELS, h)
        centre = int(rng.choice(cand))
        s = loguniform(rng, c['sigma_mm'])
        patches.append(_patch(composer, centre, s))
        info.append(dict(centre=centre, sigma_mm=s, lag_ms=float(rng.uniform(*c['propagation_lag_ms'])),
                         amplitude=float(rng.uniform(*c['secondary_amplitude']))))
    amps = [1.0, float(rng.uniform(*c['harmonic_amplitude'][0])), float(rng.uniform(*c['harmonic_amplitude'][1]))]
    p = dict(patches=info, amps=amps, offsets=[float(x) for x in rng.uniform(0, 2 * np.pi, SSVEP_HARMONICS)],
             latency_s=float(rng.uniform(*fitted.get('latency_ms', c['latency_ms']))) / 1000.0,
             drift_rate=float(rng.uniform(*c['phase_drift_rad_per_sqrt_s'])),
             snr_db=float(rng.uniform(*fitted.get('snr_db', c['snr_db']))))
    return patches, p


def ssvep_timecourses(rng, p, freq_hz, stim_phase, n_t, srate=SRATE, t0=0.0):
    """(n_patches x n_t) time courses of one epoch; t0 = time of the first sample after stimulus onset."""
    t = t0 + np.arange(n_t) / srate
    drift = drift_walk(rng, n_t, srate, p['drift_rate'])
    return np.array([q['amplitude'] * ssvep_waveform(t - q['lag_ms'] / 1000.0, freq_hz, stim_phase, p['latency_s'],
                                                     p['amps'], p['offsets'], drift) for q in p['patches']])


def dense(patches, timecourses, n_vertices):
    x = np.zeros((n_vertices, timecourses.shape[-1]))
    for (idx, w), tc in zip(patches, timecourses):
        x[idx] += w[:, None] * tc[None, :]
    return x


# ------------------------------------------------------------------------------------------------ sensor path
class SensorPath:
    """One parent through one view, in the sensor domain: background factors projected once, time courses per window.

    Background = the G-Compose LBO background with the parent's spatial spectrum, temporal exponent, alpha peak and
    alpha topography fixed (one subject state); per window fresh aperiodic and alpha processes and a fresh
    slow-modulation phase; residual white on cortex at `residual_db` re the expected cortex power, projected
    through the view as a Gaussian with covariance A_c A_c^T. Overall scale is irrelevant: the contract gain sets
    the SNR."""

    def __init__(self, composer, A, rng):
        from Simulation_Compose.fields import alpha_topography, draw_temporal_parameters, spatial_spectrum
        cfg, g = composer.cfg, composer.geometry
        bg = cfg['background']
        self.composer, self.A, self.cfg = composer, np.asarray(A, float), cfg
        self.params = dict(beta=float(rng.uniform(*bg['beta'])), ell0_mm=float(np.exp(rng.uniform(*np.log(bg['ell0_mm'])))))
        self.params.update(draw_temporal_parameters(rng, cfg))
        sqrt_p = np.sqrt(spatial_spectrum(g.eigenvalues, self.params['beta'], self.params['ell0_mm']))
        self.sqrt_p = sqrt_p
        self.AP = (self.A @ g.phi) * sqrt_p[None, :]
        mean_sq = np.mean(g.phi[g.mask] ** 2, axis=0)
        power = float(np.sum(sqrt_p ** 2 * mean_sq))
        self.alpha = None
        if self.params['alpha_present']:
            topo = alpha_topography(g, sqrt_p * rng.standard_normal(len(sqrt_p)))
            self.alpha = ((self.A * topo[None, :]) @ g.phi) * sqrt_p[None, :]
            self._alpha_power = float(np.sum(sqrt_p ** 2 * np.mean((topo[:, None] * g.phi)[g.mask] ** 2, axis=0)))
        self._base_power = power
        Ac = self.A[:, g.mask]
        val, vec = np.linalg.eigh(Ac @ Ac.T)
        self.res_root = vec * np.sqrt(np.maximum(val, 0.0))[None, :]
        self.residual_db = float(cfg['composition']['residual_db'])
        self._amps = {}

    def _temporal(self, n_t):
        if n_t not in self._amps:
            from Simulation_Compose.fields import temporal_amplitudes
            self._amps[n_t] = temporal_amplitudes(self.params, n_t, SRATE, self.cfg)
        return self._amps[n_t]

    def window(self, rng, n_t):
        from Simulation_Compose.fields import slow_modulation
        from Simulation_Compose.timecourses import spectral_process
        aperiodic, bump, gain = self._temporal(n_t)
        K = self.AP.shape[1]
        x = self.AP @ spectral_process(rng, K, aperiodic, n_t)
        power = self._base_power
        if self.alpha is not None:
            x = x + gain * (self.alpha @ spectral_process(rng, K, bump, n_t))
            power += gain ** 2 * self._alpha_power
        p = dict(self.params, slow_phase=float(rng.uniform(0, 2 * np.pi)))
        slow = slow_modulation(p, n_t, SRATE)
        x = x * slow[None, :]
        power *= float(np.mean(slow ** 2))
        std = np.sqrt(10 ** (self.residual_db / 10) * power)
        return x + std * (self.res_root @ rng.standard_normal((self.res_root.shape[1], n_t)))


def contract_gain(target_windows, interference_windows, snr_db, quantile):
    """Common interference gain k for a set of windows: mean P(target, W) / mean P(k * interference, W) = SNR,
    W = the contract power window of each target window (Simulation_Common.tasks.event, applied jointly)."""
    from wp0 import contract as C
    pt, pi = [], []
    for tw, iw in zip(target_windows, interference_windows):
        w = C.power_window(tw, quantile)
        pt.append(C.power(tw, w))
        pi.append(C.power(iw, w))
    return float(np.sqrt(np.mean(pt) / (np.mean(pi) * 10 ** (snr_db / 10))))


def interference(rng, path, n_t, branch, bnr_db, donor=None):
    """One interference window for a branch: brain + instrument at the BNR, donor + instrument, or instrument."""
    from Simulation_Common.tasks import white
    from wp0 import contract as C
    C_ = path.A.shape[0]
    inst = white((C_, n_t), rng)
    if branch == 'simulated_brain':
        brain = path.window(rng, n_t)
        return brain + inst * np.sqrt(C.power(brain) / C.power(inst) * 10 ** (-bnr_db / 10))
    if branch == 'measured_sensor_donor':
        d = donor - donor.mean(0, keepdims=True)
        return d + inst * np.sqrt(C.power(d) / C.power(inst) * 10 ** (-bnr_db / 10))
    return inst


# ------------------------------------------------------------------------------------------------ production
def event_components(family, rng, composer, view, *, chans=None, cfg=None, version, parent, seed, n_t=None,
                     nuisance=None, hand=None, freq_hz=None, stim_phase=0.0):
    """Target source components and the family's interference config for Simulation_Common.tasks.event.
    ``nuisance``: G-Compose `background_only` dense output (generate(..., dense=True)) for the simulated-brain branch.
    Returns (targets, nuisances, event_cfg, meta)."""
    import copy

    from .adapters import _component, compose_components
    from .tasks import tasks_config
    full = copy.deepcopy(cfg or tasks_config())
    fam = full['event_families']
    n_t = n_t or composer.n_t
    t = np.arange(n_t) / SRATE
    pid = view['view_id']
    if family == 'transient_event':
        patches, meta = draw_transient(rng, composer, fam, n_t)
        x = dense([(p['indices'], p['weights']) for p in patches], np.array([p['timecourse'] for p in patches]),
                  composer.geometry.n_vertices)
        meta['patches'] = [p['info'] for p in patches]
    elif family == 'motor_erd':
        patches, meta = draw_motor(rng, composer, fam, view['A'], chans)
        hand = hand or ('left' if rng.random() < 0.5 else 'right')
        cue = float(fam['motor_erd']['cue_s'])
        x = dense(patches, motor_timecourses(rng, meta, n_t, hand, True, cue_s=cue), composer.geometry.n_vertices)
        meta.update(hand=hand, cue_s=cue)
    elif family == 'ssvep':
        patches, meta = draw_ssvep(rng, composer, fam, A=view['A'], chans=chans)
        f = float(freq_hz if freq_hz is not None else rng.uniform(*fam['ssvep']['freq_hz']))
        onset = float(fam['ssvep']['onset_s'])
        tc = ssvep_timecourses(rng, meta, f, stim_phase, n_t, t0=-onset)
        tc[:, t < onset] = 0.0
        x = dense(patches, tc, composer.geometry.n_vertices)
        meta.update(stimulus_hz=f, stimulus_phase=float(stim_phase), onset_s=onset)
    else:
        raise ValueError(f'unknown event family {family}')
    targets = [_component(f'{family}_target', 'target_source', x, version=version, parent=parent, seed=seed,
                          projection_id=pid, requested=dict(family=family),
                          applied={k: v for k, v in meta.items() if isinstance(v, (int, float, str))})]
    nuis = []
    if nuisance is not None:
        nuis = [c for c in compose_components(nuisance, 'event', projection_id=pid, version=version, parent=parent,
                                              seed=seed) if c.role == 'simulated_brain_nuisance']
    ev = copy.deepcopy(full['event'])
    spec = fam[family]
    ev['interference'] = dict(spec.get('interference', ev['interference']))
    if 'snr_db' in spec:
        ev['snr_db'] = list(spec['snr_db'])
    full['event'] = ev
    return targets, nuis, full, meta
