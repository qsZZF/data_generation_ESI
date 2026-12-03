"""T2.02 / T2.03 event families: waveforms, exact propagation lags, ERD, SSVEP phase, the sensor path, production
samples through the event contract, and the simulated-set statistics against the real-data code."""
import copy
import unittest

import numpy as np

from Simulation_Common import event_families as EF

SR = 128.0


def lag_estimate(a, b, srate=SR, up=64):
    """Delay of b relative to a: cross-correlation of the band-limited signals upsampled by FFT."""
    n = len(a) * up
    fa, fb = np.fft.rfft(a, 2 * len(a)), np.fft.rfft(b, 2 * len(a))
    xc = np.fft.irfft(np.conj(fa) * fb, n=2 * len(a) * up)
    k = int(np.argmax(xc))
    if k > len(xc) // 2:
        k -= len(xc)
    return k / (srate * up)


class WaveformTest(unittest.TestCase):
    t = np.arange(256) / SR

    def test_gaussian_pulse_and_spike_wave(self):
        g = EF.gaussian_pulse(self.t, 1.0, 0.02)
        self.assertAlmostEqual(g.max(), 1.0, places=2)
        self.assertTrue(np.all(g[np.abs(self.t - 1.0) > 0.1] == 0.0))          # zero beyond 5 SD
        sw = EF.spike_wave(np.arange(2048) / 1024.0, 0.5, 40.0, 150.0, 300.0, 0.5)
        tt = np.arange(2048) / 1024.0
        self.assertAlmostEqual(tt[np.argmax(sw)], 0.5, delta=0.003)
        late = tt > 0.58
        self.assertAlmostEqual(tt[late][np.argmax(sw[late])], 0.65, delta=0.01)   # after-going slow wave
        self.assertEqual(sw[tt > 1.5].max(), 0.0)

    def test_burst_off_state(self):
        b = EF.burst(self.t, 0.5, 0.6, 20.0, 0.05, 0.3)
        self.assertTrue(np.all(b[(self.t < 0.5) | (self.t > 1.1)] == 0.0))
        self.assertGreater(np.abs(b[(self.t > 0.6) & (self.t < 1.0)]).max(), 0.9)

    def test_propagation_lag_is_exact(self):
        """Lag error below the 128 Hz integration step (7.8 ms) — in fact below 0.2 ms — for analytic waveforms
        evaluated at t - lag and for sampled series shifted by fractional_delay."""
        x = EF.gaussian_pulse(self.t, 0.8, 0.015)
        for lag in (0.005, 0.0137, 0.0291, 0.05):
            analytic = EF.gaussian_pulse(self.t - lag, 0.8, 0.015)
            self.assertLess(abs(lag_estimate(x, analytic) - lag), 2e-4)
            shifted = EF.fractional_delay(x, lag)
            self.assertLess(abs(lag_estimate(x, shifted) - lag), 2e-4)
            self.assertLess(np.max(np.abs(shifted - analytic)), 1e-3)

    def test_ssvep_phase_and_harmonics(self):
        t = 0.14 + np.arange(512) / SR
        f, tau, stim = 11.4, 0.137, np.pi / 2
        x = EF.ssvep_waveform(t, f, stim, tau, [1.0, 0.5, 0.25], [0.3, 0.0, 0.0])
        from stats.event import regression_amplitude
        a = regression_amplitude(x[None], SR, f, t0=0.14)[0]
        self.assertAlmostEqual(np.angle(a * np.exp(-1j * stim) * np.exp(1j * 2 * np.pi * f * tau)), 0.3, delta=0.005)   # finite-window harmonic leakage
        for h, amp in ((2, 0.5), (3, 0.25)):
            self.assertAlmostEqual(abs(regression_amplitude(x[None], SR, h * f, t0=0.14)[0]), amp, delta=0.02)

    def test_erd_envelope(self):
        e = EF.erd_envelope(self.t, 0.5, 0.2, 0.6)
        self.assertTrue(np.allclose(e[self.t < 0.5], 1.0))
        self.assertTrue(np.allclose(e[self.t > 0.7], 0.4))


class ComposerFamiliesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from Simulation_Common.tasks import tasks_config
        from Simulation_Compose.compose import Composer
        from Simulation_Compose.config import load_config
        from wp1.ongoing_sims import calibrated_background, ongoing_overrides
        cls.c = Composer(load_config(overrides=ongoing_overrides(calibrated_background())), load_g1=False)
        cls.cfg = tasks_config()

    def test_transient_lags_recorded_and_realized(self):
        rng = np.random.default_rng(3)
        for _ in range(20):
            patches, meta = EF.draw_transient(rng, self.c, self.cfg['event_families'], 256)
            for p in patches[1:]:
                lag = (p['info']['lag_ms'] - patches[0]['info']['lag_ms']) / 1000.0
                self.assertTrue(0.005 - 1e-9 <= lag <= 0.1 + 1e-9)
                if meta['waveform'] != 'burst':                  # bursts: periodic, xcorr ambiguous
                    est = lag_estimate(np.abs(patches[0]['timecourse']), np.abs(p['timecourse']))
                    self.assertLess(abs(est - lag), 1.0 / SR)

    def test_motor_erd_power(self):
        rng = np.random.default_rng(4)
        _, p = EF.draw_motor(rng, self.c, self.cfg['event_families'])
        p.update(eta_contra=0.6, rho_ipsi=0.25, onset_s=0.0, ramp_s=0.01)
        rest = np.mean([np.mean(EF.motor_timecourses(rng, p, 256, 'right', False) ** 2, 1) for _ in range(300)], 0)
        task = np.mean([np.mean(EF.motor_timecourses(rng, p, 256, 'right', True)[:, 10:] ** 2, 1) for _ in range(300)], 0)
        ratio = task / rest                                      # right hand: left hemisphere (0) is contralateral
        self.assertLess(ratio[0], ratio[1])
        b, bd = p['beta_rel'], min(0.6 * p['beta_depth_ratio'], 0.95)
        self.assertAlmostEqual(ratio[0], (0.4 + b * (1 - bd)) / (1 + b), delta=0.06)
        bd_i = min(0.15 * p['beta_depth_ratio'], 0.95)
        self.assertAlmostEqual(ratio[1], (0.85 + b * (1 - bd_i)) / (1 + b), delta=0.06)

    def test_ssvep_centres_gain_weighted(self):
        """Primary SSVEP centres: inside primary_labels, in the top decile of the occipital gain energy of the view;
        gain channels are the statistics' occipital set; without a view any vertex of the regions."""
        from stats.real import SSVEP_OCCIPITAL, subjects
        from wp0.sim_preprocess import view_operator
        c = self.cfg['event_families']['ssvep']
        self.assertEqual(tuple(c['gain_channels']), SSVEP_OCCIPITAL)
        A, chans = view_operator('ssvep', subjects('ssvep', splits=('calibration',))[0])
        occ = [list(chans).index(ch) for ch in SSVEP_OCCIPITAL if ch in chans]
        rng = np.random.default_rng(6)
        for _ in range(10):
            for h, v in enumerate(EF.visual_centres(rng, self.c, self.cfg['event_families'], A, chans)):
                cand = EF.region_vertices(self.c, tuple(c['primary_labels']), h)
                self.assertIn(v, cand)
                g = np.sum(A[occ][:, cand] ** 2, axis=0)
                self.assertGreaterEqual(np.sum(A[occ, v] ** 2), np.quantile(g, c['gain_quantile']))
        for h, v in enumerate(EF.visual_centres(rng, self.c, self.cfg['event_families'])):
            self.assertIn(v, EF.region_vertices(self.c, tuple(c['primary_labels']), h))

    def test_sensor_path_matches_dense(self):
        from Simulation_Compose.fields import alpha_topography, slow_modulation, temporal_amplitudes
        from Simulation_Compose.timecourses import spectral_process
        from wp0.sim_preprocess import view_operator
        from stats.real import subjects
        A, _ = view_operator('eegmmidb', subjects('eegmmidb', splits=('calibration',))[0])
        path = EF.SensorPath(self.c, A, np.random.default_rng(5))
        path.residual_db = -300.0
        g, n_t = self.c.geometry, 256
        r1, r2 = np.random.default_rng(6), np.random.default_rng(6)
        x = path.window(r1, n_t)
        aperiodic, bump, gain = temporal_amplitudes(path.params, n_t, SR, self.c.cfg)
        K = len(path.sqrt_p)
        src = g.phi @ (path.sqrt_p[:, None] * spectral_process(r2, K, aperiodic, n_t))
        if path.alpha is not None:
            topo = None
            # alpha: compare in sensor space through the stored projection (topography is internal)
            alpha_sensor = gain * (path.alpha @ spectral_process(r2, K, bump, n_t))
        else:
            alpha_sensor = 0.0
        p = dict(path.params, slow_phase=float(r2.uniform(0, 2 * np.pi)))
        ref = (A @ src + alpha_sensor) * slow_modulation(p, n_t, SR)[None, :]
        np.testing.assert_allclose(x, ref, rtol=1e-8, atol=1e-10 * np.abs(ref).max())

    def test_production_samples(self):
        from Simulation_Common import tasks
        from Simulation_Common.tasks import DonorBank
        from stats.real import subjects
        from wp0.sim_preprocess import view_operator
        for fam, ds in (('transient_event', 'eegmmidb'), ('motor_erd', 'eegmmidb'), ('ssvep', 'ssvep')):
            subject = subjects(ds, splits=('calibration',))[0]
            A, chans = view_operator(ds, subject)
            view = dict(A=A, view_id=f'{ds}:{subject}', montage=ds, subject=subject, profile='event_erd')
            rng = np.random.default_rng(7)
            nuis = self.c.generate(7, 1, family='background_only', dense=True)
            tgt, nz, cfg, meta = EF.event_components(fam, rng, self.c, view, chans=chans, cfg=copy.deepcopy(self.cfg),
                                                     version='test', parent=f'{fam}:7', seed=7, nuisance=nuis)
            cfg.pop('artifact_residual', None)
            s = tasks.event(tgt, nz, view=view, rng=rng, sample_id=f'{fam}:test', split='calibration', ancestors={},
                            index=0, version='test', donor_bank=DonorBank(ds) if ds == 'eegmmidb' else None, cfg=cfg)
            p = s.extra['task_params']
            self.assertAlmostEqual(p['snr_db_realized'], p['snr_db_requested'], delta=0.01)
            self.assertEqual(s.sensor.shape, (A.shape[0], 256))
            if fam == 'ssvep':
                self.assertNotEqual(p['branch'], 'measured_sensor_donor')


class StatisticsEqualityTest(unittest.TestCase):
    """The simulated-set statistics are the real-data code (stats.real) on the same windows."""

    def test_ssvep_and_erd(self):
        import re
        from stats import event, real
        s = real.subjects('ssvep', splits=('calibration',))[0]
        folder = real.REAL / real.DIRS['ssvep'] / 'derivatives' / 'wp0_128hz' / s
        ref = real._ssvep(folder)
        with np.load(folder / 'epochs.npz') as z:
            x, names, labels, tmin = z['data'], [str(c) for c in z['ch_names']], [str(l) for l in z['epoch_labels']], \
                float(z['tmin'])
            good = sorted(set(int(e) for e, g in zip(z['window_epoch'], z['window_good']) if g))
        i0, i1 = (int(round((v - tmin) * real.SFREQ)) for v in real.SSVEP_SPAN_S)
        freq = np.array([float(re.search(r'_([\d.]+)Hz', l).group(1)) for l in labels])
        ph = {f: float(re.search(r'Hz_([\d.]+)pi', l).group(1)) for f, l in zip(freq, labels)}
        new = event.ssvep_measures([x[e][:, i0:i1] for e in good], [freq[e] for e in good], ph, names,
                                   real.SSVEP_OCCIPITAL, real.SSVEP_SPAN_S[0])
        for k in ('snr_f_db', 'snr_2f_db', 'apparent_latency_ms', 'occipital_fraction'):
            self.assertAlmostEqual(new[k], ref[k], places=9)
        m = real.subjects('eegmmidb', splits=('calibration',))[0]
        folder = real.REAL / real.DIRS['eegmmidb'] / 'derivatives' / 'wp0_128hz' / m
        ref = real._mmidb_erd(folder)
        task, rest = {'left': [], 'right': []}, []
        for r in real.MMIDB_EXEC:
            gr, names = real._windows_by_label(folder / f'{r}.npz')
            rest += list(gr.get('task_rest', []))
            for side in task:
                task[side] += list(gr.get(f'exec_{side}_fist', []))
        for side in task:
            new = event.erd_measures(task[side], rest, names, side)
            for k, v in new.items():
                self.assertTrue(np.isclose(v, ref['exec'][side][k], equal_nan=True), k)

    def test_ssvep_design_matches_benchmark(self):
        from Simulation_Common.tasks import tasks_config
        f, ph = EF.ssvep_design(tasks_config()['event_families'])
        self.assertEqual(len(f), 40)
        self.assertAlmostEqual(f[5], 9.0)
        self.assertAlmostEqual(ph[5], np.pi / 2)


class MixTest(unittest.TestCase):
    def test_event_families_added(self):
        from Simulation_Common import task_mix as TM
        from Simulation_Common.tasks import tasks_config
        mix = TM.resolve_mix()
        ev = mix['family_mix']['event']
        self.assertAlmostEqual(sum(ev.values()), 1.0)
        self.assertEqual((ev['transient_event'], ev['motor_erd'], ev['ssvep']), (0.15, 0.10, 0.10))
        cfg = copy.deepcopy(tasks_config())
        cfg['family_mix']['event']['add'] = {'compose_full': 0.1}
        with self.assertRaises(ValueError):
            TM.resolve_mix(cfg)


if __name__ == '__main__':
    unittest.main()
