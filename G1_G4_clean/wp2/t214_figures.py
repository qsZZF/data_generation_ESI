"""Example figures for the T2.02 / T2.03 event families (sheet: one example figure per family).

    python -m wp2.t214_figures
Writes reports/wp2/t214_event/figures/*.png. Source-space waveforms plus one sensor-space example per family through
a calibration view (MMIDB / SSVEP); no validation data.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
OUT = CODE_ROOT / 'reports' / 'wp2' / 't214_event' / 'figures'


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    from Simulation_Common import event_families as EF
    from Simulation_Common.tasks import tasks_config
    from Simulation_Compose.compose import Composer
    from Simulation_Compose.config import load_config
    from stats.real import subjects
    from wp0.sim_preprocess import view_operator
    from wp1.ongoing_sims import calibrated_background, ongoing_overrides
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = tasks_config()
    comp = Composer(load_config(overrides=ongoing_overrides(calibrated_background())), load_g1=False)
    sr = EF.SRATE
    t = np.arange(256) / sr
    tf = np.arange(2048) / 1024.0                          # fine grid for shapes

    # 1. transient waveforms
    fig, ax = plt.subplots(1, 3, figsize=(12, 3))
    ax[0].plot(tf, EF.gaussian_pulse(tf, 1.0, 0.03))
    ax[0].set_title('gaussian_pulse (SD 30 ms)')
    ax[1].plot(tf, EF.spike_wave(tf, 0.8, 40.0, 150.0, 300.0, 0.6))
    ax[1].set_title('spike_wave (spike 40 ms, slow wave +150 ms)')
    ax[2].plot(tf, EF.burst(tf, 0.6, 0.6, 18.0, 0.06, 0.0))
    ax[2].set_title('burst (18 Hz, 0.6 s, zero outside)')
    for a in ax:
        a.set_xlabel('time (s)')
    fig.tight_layout()
    fig.savefig(OUT / 'transient_waveforms.png', dpi=110)
    plt.close(fig)

    # 2. propagation: 3 patches with exact sub-sample lags, sampled at 128 Hz
    fig, ax = plt.subplots(figsize=(7, 3))
    for k, lag in enumerate((0.0, 0.0137, 0.0411)):
        ax.plot(t, EF.spike_wave(t - lag, 0.8, 40.0, 150.0, 300.0, 0.6), 'o-', ms=3, label=f'patch {k}: lag {lag * 1000:.1f} ms')
    ax.set_xlim(0.7, 1.15)
    ax.set_xlabel('time (s)')
    ax.set_title('propagation lags at 128 Hz (not rounded to the 7.8 ms grid)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / 'propagation_lags.png', dpi=110)
    plt.close(fig)

    # 3. motor ERD: one calibration MMIDB view, sensor C3/C4 mu power in task vs rest windows
    rng = np.random.default_rng(1)
    subj = subjects('eegmmidb', splits=('calibration',))[0]
    A, chans = view_operator('eegmmidb', subj)
    patches, p = EF.draw_motor(rng, comp, cfg['event_families'], A, chans)
    p.update(eta_contra=0.6, rho_ipsi=0.3, onset_s=0.3, ramp_s=0.3)
    topo = np.array([A[:, i] @ w for i, w in patches]).T
    from scipy.signal import butter, hilbert, sosfiltfilt
    sos = butter(4, (8, 13), btype='band', fs=sr, output='sos')
    env = lambda x: np.abs(hilbert(sosfiltfilt(sos, x, axis=-1), axis=-1)) ** 2
    ci = [chans.index('C3'), chans.index('C4')]
    task = np.mean([env((topo @ EF.motor_timecourses(rng, p, 256, 'right', True))[ci]) for _ in range(200)], 0)
    rest = np.mean([env((topo @ EF.motor_timecourses(rng, p, 256, 'right', False))[ci]) for _ in range(200)], 0)
    fig, ax = plt.subplots(figsize=(7, 3))
    for k, name in enumerate(('C3 (contralateral)', 'C4 (ipsilateral)')):
        ax.plot(t, task[k] / rest[k].mean(), label=name)
    ax.axvline(p['onset_s'], ls=':', c='k')
    ax.set_xlim(0.15, 1.85)                                # Hilbert / filter edges trimmed
    ax.set_xlabel('time after cue (s)')
    ax.set_ylabel('mu power / rest')
    ax.set_title(f'motor_erd, right hand (eta_c 0.6, ipsi 0.3x); view {subj}, motor generator only')
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / 'motor_erd.png', dpi=110)
    plt.close(fig)

    # 4. SSVEP: waveform and spectrum at an occipital channel with background, 4 s span
    rng = np.random.default_rng(2)
    subj = subjects('ssvep', splits=('calibration',))[0]
    A, chans = view_operator('ssvep', subj)
    patches, p = EF.draw_ssvep(rng, comp, cfg['event_families'], A=A, chans=chans)
    p['snr_db'] = -12.0
    topo = np.array([A[:, i] @ w for i, w in patches]).T
    path = EF.SensorPath(comp, A, rng)
    n = 512
    tgt = topo @ EF.ssvep_timecourses(rng, p, 12.0, 0.0, n, t0=0.14)
    noise = EF.interference(rng, path, n, 'simulated_brain', 10.0)
    k = EF.contract_gain([tgt], [noise], p['snr_db'], 0.95)
    x = tgt + k * noise
    oz = chans.index('Oz')
    f = np.fft.rfftfreq(n, 1 / sr)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3))
    ax[0].plot(0.14 + np.arange(n) / sr, x[oz], lw=0.7, label='Oz, SSVEP + background')
    ax[0].plot(0.14 + np.arange(n) / sr, tgt[oz], lw=0.7, label='SSVEP alone')
    ax[0].set_xlim(0.14, 1.14)
    ax[0].legend()
    ax[0].set_xlabel('time after onset (s)')
    ax[1].semilogy(f, np.abs(np.fft.rfft(x[oz])) ** 2)
    for h in (1, 2, 3):
        ax[1].axvline(12.0 * h, ls=':', c='r')
    ax[1].set_xlim(1, 45)
    ax[1].set_xlabel('Hz')
    ax[1].set_title('12 Hz stimulus: f, 2f, 3f (contract SNR -12 dB)')
    fig.tight_layout()
    fig.savefig(OUT / 'ssvep.png', dpi=110)
    plt.close(fig)
    print('written', sorted(p.name for p in OUT.glob('*.png')))


if __name__ == '__main__':
    main()
