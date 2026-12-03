"""T1.02: trial-averaged (evoked_avg) samples. Plan WP1 / section 3.1 `roles.evoked_avg`, docs/contracts.md §1, §4.

Target      the evoked source actually realized by averaging N trials: each trial is the phase-locked source shifted
            by its own latency (jitter) and scaled by its own amplitude; the average is formed exactly in the
            frequency domain (mean of the trials' phasors), so jitter widens the target and is not counted again
            as interference.
Residual    one route per sample (probabilities in tasks.yaml):
              donor_epoch_mean   N distinct real single-trial residuals of the view subject (Wakeman–Henson
                                 calibration subjects; trial minus its condition mean) with random balanced
                                 signs, averaged (= a ± average of the drawn epochs); role measured_sensor_nuisance
              simulated_trials   N independent draws of the G-Compose LBO background process (one parameter set
                                 per sample); the averaged source is Φ·mean(coefficients), exact;
                                 role simulated_brain_nuisance (source domain, through A_true)
              sensor_colored     N channel-independent power-law noise trials, averaged; role instrument_noise
            plus white instrument noise per trial on the two simulated routes, averaged (not on the donor route:
            measured residuals already contain sensor noise; 2026-11-28).
Pre-event   overlap of a preceding event's response (2026-11-28, wp1/t102_baseline_diag: the real baseline excess is a
            floor locked to a preceding event, not correlated residuals): its own ERP source at a lead L before the
            stimulus, per-trial lead jittered uniformly, averaged exactly; role simulated_brain_nuisance (brain
            activity, but not the response to this stimulus, so not in the loss); level relative to the target.
Level       single-trial SNR: mean over trials of P(target trial, W) / mean of P(interference trial, W), W the contract
            power window of the clean averaged target (q = 0.95, within support).
Cov(mean)   general form N⁻² Σᵢ Σⱼ Cov(nᵢ, nⱼ), estimated from the realized trials (equals the covariance of the mean);
            reported beside the iid value C/N with their trace ratio. Donor epochs that overlap in time are counted.
The per-trial sensor data are returned for the statistics (stats.evoked) but not stored; the stored sample is the
average, and its sensor array equals the mean of the trials exactly.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from wp0 import contract as C

from .roles import Component, SampleV2, condition_inputs
from .tasks import coloured, scale_to, tasks_config, white

ESI_ROOT = Path(__file__).resolve().parents[3]
EPOCH_BANK_DIR = ESI_ROOT / 'Dataset' / 'RealEEG' / 'evoked_donor_bank'
SFREQ = 128.0
N_T = 256
PAD = 64


# ------------------------------------------------------------------------------------------------ target source
def _erp_timecourse(rng, cfg, onset_s, delay_s, n_t=N_T, sfreq=SFREQ):
    t = np.arange(n_t) / sfreq
    x = np.zeros(n_t)
    for _ in range(int(rng.integers(cfg['n_components'][0], cfg['n_components'][1] + 1))):
        lat = onset_s + delay_s + rng.uniform(*cfg['latency_ms']) / 1000.0
        sd = rng.uniform(*cfg['width_ms']) / 1000.0
        amp = rng.uniform(0.3, 1.0) * (1.0 if rng.random() < 0.5 else -1.0)
        env = np.exp(-0.5 * ((t - lat) / sd) ** 2)
        if rng.random() < cfg['gabor_probability']:
            env = env * np.cos(2 * np.pi * rng.uniform(*cfg['gabor_frequency_hz']) * (t - lat))
        x += amp * env
    x[t < onset_s] = 0.0                                  # phase-locked response starts at the stimulus
    peak = np.max(np.abs(x))
    return x / peak if peak > 0 else x


def draw_erp_source(rng, composer, cfg, onset_s):
    """1-4 Gaussian cortical patches (G-Compose footprints) with ERP time courses; returns (n_vertices × T, info)."""
    from Simulation_Compose.slots import draw_centre, gaussian_footprint
    g = composer.geometry
    src = np.zeros((g.n_vertices, N_T))
    patches = []
    delay = 0.0
    for p in range(int(rng.integers(cfg['n_patches'][0], cfg['n_patches'][1] + 1))):
        if p:
            delay += rng.uniform(*cfg['inter_patch_delay_ms']) / 1000.0
        centre, stratum = draw_centre(rng, composer.strata)
        sigma = float(np.exp(rng.uniform(*np.log(cfg['sigma_mm']))))
        idx, w = gaussian_footprint(g, centre, sigma, 3.0)
        tc = _erp_timecourse(rng, cfg, onset_s, delay)
        src[idx] += w[:, None] * tc[None, :]
        patches.append(dict(centre=int(centre), depth_stratum=int(stratum), sigma_mm=sigma, delay_ms=delay * 1000,
                            n_vertices=int(len(idx))))
    return src, dict(patches=patches)


def realized_average(x, shifts_s, amps, sfreq=SFREQ, pad=PAD):
    """mean_k a_k · x(t − d_k) along the last axis, exact (zero-padded frequency-domain shift; |d_k| <= pad)."""
    n = x.shape[-1] + 2 * pad
    xp = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(pad, pad)])
    f = np.fft.rfftfreq(n, 1 / sfreq)
    phasor = np.mean(np.asarray(amps)[:, None] * np.exp(-2j * np.pi * f[None, :] * np.asarray(shifts_s)[:, None]), 0)
    return np.fft.irfft(np.fft.rfft(xp, axis=-1) * phasor, n=n, axis=-1)[..., pad:pad + x.shape[-1]]


def trial_copies(x, shifts_s, amps, sfreq=SFREQ, pad=PAD):
    """Per-trial a_k · x(t − d_k) for a small array (sensor domain): trials × ... × T."""
    n = x.shape[-1] + 2 * pad
    xp = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(pad, pad)])
    f = np.fft.rfftfreq(n, 1 / sfreq)
    X = np.fft.rfft(xp, axis=-1)
    out = []
    for d, a in zip(shifts_s, amps):
        out.append(a * np.fft.irfft(X * np.exp(-2j * np.pi * f * d), n=n, axis=-1)[..., pad:pad + x.shape[-1]])
    return np.stack(out)


def gfp_peak(x):
    return float(np.sqrt(np.mean(x ** 2, axis=0)).max())


def pre_event(rng, composer, cfg, A, onset_s, n, amp_cv, target_sensor):
    """Preceding-event overlap. An ERP source is drawn with its onset at the stimulus position, then shifted per
    trial by −(L + u_k), u_k ~ U(−w/2, w/2), and scaled so that the GFP peak of its single (unjittered) response is
    `rel_amplitude` times that of the target. Returns (averaged source, per-trial sensor data, params)."""
    src, info = draw_erp_source(rng, composer, cfg['erp_source'], onset_s)
    pe = cfg['pre_event']
    lead = float(rng.uniform(*pe['lead_s']))
    width = float(rng.uniform(*pe['jitter_width_s']))
    rel = float(rng.uniform(*pe['rel_amplitude']))
    shifts = -(lead + rng.uniform(-width / 2, width / 2, n))
    amps = np.maximum(0.0, 1.0 + amp_cv * rng.standard_normal(n))
    single = A @ src
    scale = rel * gfp_peak(target_sensor) / max(gfp_peak(single), 1e-300)
    pad = PAD + int(np.ceil((lead + width / 2) * SFREQ))
    avg = scale * realized_average(src, shifts, amps, pad=pad)
    trials = scale * trial_copies(single, shifts, amps, pad=pad)
    return avg, trials, dict(lead_s=lead, jitter_width_s=width, rel_amplitude=rel, erp_source=info)


# ------------------------------------------------------------------------------------------------ residuals
class EpochBank:
    """Single-trial residuals (trial − its condition mean) of Wakeman–Henson CALIBRATION subjects only."""

    def __init__(self, dataset='ds000117', directory=EPOCH_BANK_DIR, allow_validation=False):
        """`allow_validation` is set only by the evoked gate's validation look (wp1.evoked_gate --look), which
        also loads <dataset>_validation.npz; test subjects are refused always."""
        from stats.real import split_of
        files = [Path(directory) / f'{dataset}.npz']
        if allow_validation:
            files.append(Path(directory) / f'{dataset}_validation.npz')
        self.data = {}
        for f in files:
            with np.load(f) as z:
                self.data.update({k: z[k] for k in z.files})
        self.subjects = sorted({k.split('/')[0] for k in self.data})
        allowed = ('calibration', 'validation') if allow_validation else ('calibration',)
        bad = [s for s in self.subjects if split_of(dataset, s) not in allowed]
        if bad:
            raise PermissionError(f'epoch bank {dataset} holds subjects outside {allowed}: {bad[:3]}')
        self.dataset = dataset

    def has(self, subject):
        return f'{subject}/residuals' in self.data

    def draw(self, subject, n, rng, exclude=None):
        """N distinct epochs (no repetition); overlap = pairs from the same run whose 2 s windows overlap.
        `exclude`: epoch indices that may not be drawn (the window's epochs, when drawing its baseline)."""
        res = self.data[f'{subject}/residuals']
        pool = np.setdiff1d(np.arange(len(res)), np.asarray(exclude if exclude is not None else [], int))
        if n > len(pool):
            raise ValueError(f'{subject}: {n} trials requested, {len(pool)} available')
        pick = np.sort(rng.choice(len(res), n, replace=False)) if exclude is None else np.sort(rng.choice(pool, n, replace=False))
        run, start = self.data[f'{subject}/run'][pick], self.data[f'{subject}/start'][pick]
        same = (run[:, None] == run[None, :]) & (np.abs(start[:, None] - start[None, :]) < N_T)
        np.fill_diagonal(same, False)
        return np.asarray(res[pick], np.float64), dict(epoch_indices=pick.tolist(),
                                                     n_overlapping_pairs=int(same.sum() // 2))


def _simulated_trials(rng, composer, A, n, state=None):
    """N independent draws of the LBO background process (one parameter set); returns per-trial sensor arrays,
    the exact averaged source and the parameters. `state` (the parameters of an earlier call, `params['_state']`)
    draws N fresh trials of that same process instead of a new parameter set (the evoked baseline, T1.05)."""
    from Simulation_Compose.fields import alpha_topography, draw_temporal_parameters, spatial_spectrum, temporal_amplitudes
    from Simulation_Compose.timecourses import spectral_process
    g, cfg = composer.geometry, composer.cfg
    if state is None:
        bg = cfg['background']
        params = dict(beta=float(rng.uniform(*bg['beta'])), ell0_mm=float(np.exp(rng.uniform(*np.log(bg['ell0_mm'])))))
        params.update(draw_temporal_parameters(rng, cfg))
    else:
        params = {k: v for k, v in state.items() if k != '_state'}
    sqrt_p = np.sqrt(spatial_spectrum(g.eigenvalues, params['beta'], params['ell0_mm']))
    aperiodic, bump, gain = temporal_amplitudes(params, N_T, SFREQ, cfg)
    K = len(sqrt_p)
    G = A @ g.phi                                       # sensors × modes (view of this sample)
    if state is None:
        topo = alpha_topography(g, sqrt_p * rng.standard_normal(K)) if bump is not None else None
    else:
        topo = state['_state']['topo']
    Ga = (A * topo[None, :]) @ g.phi if topo is not None else None    # = A·diag(topo)·Φ without a 20484×K copy
    trials, mean_c, mean_a = [], np.zeros((K, N_T)), np.zeros((K, N_T))
    for _ in range(n):
        c = sqrt_p[:, None] * spectral_process(rng, K, aperiodic, N_T)
        x = G @ c
        mean_c += c / n
        if topo is not None:
            ca = gain * sqrt_p[:, None] * spectral_process(rng, K, bump, N_T)
            x = x + Ga @ ca
            mean_a += ca / n
        trials.append(x)
    src = g.phi @ mean_c
    if topo is not None:
        src = src + topo[:, None] * (g.phi @ mean_a)
    params['_state'] = dict(topo=topo)
    return np.stack(trials), src, params


# ------------------------------------------------------------------------------------------------ sample
def generate(rng, composer, view, *, sample_id, split, ancestors, index, version, epoch_bank=None, cfg=None,
             route=None, n_trials=None, baseline_rng=None, covariance=None):
    """One evoked_avg sample. Returns (SampleV2, trials) with trials = per-trial sensor data (N × ch × T).

    With `baseline_rng` the sample also gets its 2 s baseline (T1.05): N fresh trials of every residual and noise
    mechanism of the window (donor: N other epochs of the view subject; simulated trials: the same LBO process;
    sensor-coloured: the same exponent), same signs rule and gains, averaged over the same N. The target and the
    stimulus-locked preceding-event overlap are not in it: the baseline stands for a rest or inter-block segment, not
    for the trials' pre-stimulus intervals (protocol assumption, Simulation_Common/baseline.py). The window is
    identical with or without a baseline."""
    cfg = (cfg or tasks_config())['evoked_avg']
    A = view['A']
    onset = float(cfg['onset_s'])
    n = int(n_trials or round(np.exp(rng.uniform(*np.log(cfg['n_trials'])))))
    src, src_info = draw_erp_source(rng, composer, cfg['erp_source'], onset)
    jitter_sd = rng.uniform(*cfg['latency_jitter_ms']) / 1000.0
    amp_cv = float(rng.uniform(*cfg['amp_cv']))
    shifts = rng.normal(0.0, jitter_sd, n) if jitter_sd > 0 else np.zeros(n)
    amps = np.maximum(0.0, 1.0 + amp_cv * rng.standard_normal(n))
    target_src = realized_average(src, shifts, amps)
    target_trials = trial_copies(A @ src, shifts, amps)                  # = A·(trial sources); commutes with A
    pre_src, pre_trials, pre_info = (pre_event(rng, composer, cfg, A, onset, n, amp_cv, A @ src)
                                     if cfg.get('pre_event') else (None, 0.0, None))
    window = C.power_window(A @ target_src, cfg['window_quantile'])
    probs = cfg['residual']
    names = list(probs)
    if route is None:
        route = names[int(rng.choice(len(names), p=np.array([probs[k] for k in names], float)))]
    if route == 'donor_epoch_mean' and (epoch_bank is None or not epoch_bank.has(view['subject'])):
        raise ValueError(f'donor_epoch_mean needs an epoch bank entry for {view["subject"]}')
    params = dict(route=route, n_trials=n, latency_jitter_sd_ms=jitter_sd * 1000, amp_cv=amp_cv,
                  onset_s=onset, erp_source=src_info, pre_event=pre_info)
    if route == 'donor_epoch_mean':
        res_trials, info = epoch_bank.draw(view['subject'], n, rng)
        # Residuals are trial − condition mean, so they share the subtracted mean and their plain average is
        # finite-population deflated (trace ≈ 1 − N/M of iid). Random balanced signs make the average a ± average
        # of the drawn epochs (the real-data residual standard) without letting the evoked response back in.
        signs = rng.permutation(np.r_[np.ones((n + 1) // 2), -np.ones(n // 2)])
        res_trials = signs[:, None, None] * res_trials
        params.update(info, donor_signs='random balanced ±')
    elif route == 'simulated_trials':
        res_trials, res_src, info = _simulated_trials(rng, composer, A, n)
        params['lbo_params'] = {k: v for k, v in info.items() if np.isscalar(v)}
    else:
        info = None
        e = cfg['sensor_colored_exponent']
        expo = float(rng.uniform(*e)) if isinstance(e, (list, tuple)) else float(e)
        params['sensor_colored_exponent'] = expo
        res_trials = np.stack([coloured(target_trials.shape[1:], rng, expo) for _ in range(n)])
    res_trials = res_trials - res_trials.mean(1, keepdims=True)
    donor = route == 'donor_epoch_mean'          # measured residuals already contain sensor noise
    ratio = None if donor else float(rng.uniform(*cfg['residual_to_instrument_db']))
    p_res = np.mean([C.power(r) for r in res_trials])
    inst = np.stack([white(target_trials.shape[1:], rng) for _ in range(n)])
    g_inst = 0.0 if donor else np.sqrt(p_res * 10 ** (-ratio / 10) / np.mean([C.power(x) for x in inst]))
    interf = res_trials + g_inst * inst
    snr = float(rng.uniform(*cfg['single_trial_snr_db']))
    p_t = np.mean([C.power(x, window) for x in target_trials])
    p_i = np.mean([C.power(x, window) for x in interf])
    k = scale_to(np.ones(1), p_i, p_t, -snr)                             # common interference gain
    trials = target_trials + pre_trials + k * interf
    comps = [Component('evoked_target', 'target_source', 'source', target_src, version, f'{sample_id}:erp', 0,
                       'relative', view['view_id'], requested=dict(n_trials=n),
                       applied=dict(latency_jitter_sd_ms=jitter_sd * 1000, amp_cv=amp_cv))]
    if route == 'donor_epoch_mean':
        comps.append(Component('residual_donor_mean', 'measured_sensor_nuisance', 'sensor', res_trials.mean(0),
                               'real:' + epoch_bank.dataset, f'{epoch_bank.dataset}:{view["subject"]}:epochs', 0, 'uV',
                               'none', gain=k, preprocessing_id='evoked_avg'))
    elif route == 'simulated_trials':
        comps.append(Component('residual_simulated_mean', 'simulated_brain_nuisance', 'source', res_src, version,
                               f'{sample_id}:lbo_trials', 0, 'relative', view['view_id'], gain=k))
    else:
        comps.append(Component('residual_colored_mean', 'instrument_noise', 'sensor', res_trials.mean(0), version,
                               f'{sample_id}:colored', 0, 'projected_relative_model_units', 'none', gain=k))
    if not donor:
        comps.append(Component('instrument_white_mean', 'instrument_noise', 'sensor', inst.mean(0), version,
                               f'{sample_id}:instrument', 0, 'projected_relative_model_units', 'none', gain=k * g_inst))
    if pre_src is not None:
        comps.append(Component('pre_event_overlap', 'simulated_brain_nuisance', 'source', pre_src, version,
                               f'{sample_id}:pre_event', 0, 'relative', view['view_id']))
    noise = k * interf
    single_cov = np.mean([x @ x.T / N_T for x in noise], 0)
    m = noise.mean(0)
    cov_mean = m @ m.T / N_T                                             # = N⁻² Σᵢ Σⱼ nᵢ nⱼᵀ / T
    params.update(single_trial_snr_db_requested=snr,
                  single_trial_snr_db_realized=C.db(p_t / np.mean([C.power(x, window) for x in noise])),
                  residual_to_instrument_db=ratio,
                  evoked_snr_db=C.db(C.power(A @ target_src, window) / C.power(m, window)),
                  n_effective=float(np.mean([C.power(x) for x in noise]) / C.power(m)),
                  cov_mean_trace_over_iid=float(np.trace(cov_mean) / (np.trace(single_cov) / n)))
    s = SampleV2(sample_id=sample_id, task_type='evoked_avg',
                 condition_inputs=condition_inputs('evoked_avg', view['montage'], n), observation_view_id=view['view_id'],
                 projection_id=view['view_id'], split=split, ancestors=ancestors,
                 units=dict(source='relative', sensor='projected_relative_model_units'),
                 sampling=dict(sfreq_hz=128, window_s=2.0), preprocessing_id='evoked_avg', requested_index=index,
                 resolved_index=index, components=comps, extra=dict(task_params=params))
    s.assemble(A)
    if not np.allclose(s.sensor, trials.mean(0), rtol=1e-9, atol=1e-12 * np.max(np.abs(trials))):
        raise RuntimeError('stored average differs from the mean of the trials')
    if baseline_rng is not None:
        _baseline(s, baseline_rng, composer, view, route, n, k, g_inst, epoch_bank, info, params, covariance)
    return s, trials


def _baseline(s, rng, composer, view, route, n, k, g_inst, epoch_bank, lbo_state, params, covariance):
    """The evoked_avg baseline: N fresh trials of each window mechanism, averaged (see `generate`)."""
    from . import baseline as B
    A, shape = view['A'], s.sensor.shape
    window = {c.component_id: c for c in s.components}
    if route == 'donor_epoch_mean':
        res, info = epoch_bank.draw(view['subject'], n, rng, exclude=params['epoch_indices'])
        signs = rng.permutation(np.r_[np.ones((n + 1) // 2), -np.ones(n // 2)])
        res = signs[:, None, None] * res
        detail = dict(epoch_indices=info['epoch_indices'], n_overlapping_pairs=info['n_overlapping_pairs'],
                      shared_with_window=0)
    elif route == 'simulated_trials':
        res, res_src, _ = _simulated_trials(rng, composer, A, n, state=lbo_state)
        detail = dict(lbo_process='same parameters and alpha topography as the window')
    else:
        res = np.stack([coloured(shape, rng, params['sensor_colored_exponent']) for _ in range(n)])
        detail = dict(sensor_colored_exponent=params['sensor_colored_exponent'])
    res = res - res.mean(1, keepdims=True)
    comps = []
    if route == 'simulated_trials':
        # the per-trial channel demean is the average reference, which A already carries: A·src stays exact
        comps.append(B.fresh_like(window['residual_simulated_mean'], res_src, rng))
    else:
        name = 'residual_donor_mean' if route == 'donor_epoch_mean' else 'residual_colored_mean'
        comps.append(B.fresh_like(window[name], res.mean(0), rng))
    if 'instrument_white_mean' in window:
        inst = np.stack([white(shape, rng) for _ in range(n)])
        comps.append(B.fresh_like(window['instrument_white_mean'], inst.mean(0), rng))
    locked = ('pre_event_overlap',) if 'pre_event_overlap' in window else ()
    B.attach_baseline(s, comps, A, intervals=B.SIBLING_INTERVALS, n_trials=n, pairing='averaged_trials',
                      event_locked=locked)
    s.extra['baseline'].update(trials=detail)
    if covariance:
        B.attach_covariance(s, covariance)
    return s
