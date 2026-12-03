"""T0.08/T0.09 unit tests: statistics recover known synthetic values; divergences point the right way."""
import unittest

import numpy as np

from divergence import metrics as D
from stats import event, evoked, ongoing, spectral

FS = 128.0


def powerlaw_noise(rng, exponent, n, channels=1):
    f = np.fft.rfftfreq(n, 1 / FS)
    amp = np.zeros_like(f)
    amp[1:] = f[1:] ** (-exponent / 2)
    spec = amp * (rng.normal(size=(channels, len(f))) + 1j * rng.normal(size=(channels, len(f))))
    return np.fft.irfft(spec, n=n, axis=-1)


class TestStats(unittest.TestCase):
    def test_aperiodic_exponent(self):
        rng = np.random.default_rng(1)
        for chi in (1.0, 2.0):
            x = powerlaw_noise(rng, chi, 256 * 40, 8)
            f, p = spectral.psd(x.reshape(8, 40, 256).transpose(1, 0, 2), FS)
            est = spectral.aperiodic_fit(f, np.median(p.mean(0), 0))[0]
            self.assertAlmostEqual(est, chi, delta=0.1)

    def test_alpha_peak(self):
        rng = np.random.default_rng(2)
        t = np.arange(256 * 20) / FS
        x = powerlaw_noise(rng, 1.0, len(t), 4) + 0.5 * np.sin(2 * np.pi * 10 * t) * np.std(powerlaw_noise(rng, 1.0, len(t)))
        f, p = spectral.psd(x.reshape(4, 20, 256).transpose(1, 0, 2), FS)
        pm = np.median(p.mean(0), 0)
        e, o = spectral.aperiodic_fit(f, pm)
        hz, db, _ = spectral.alpha_peak(f, pm, e, o)
        self.assertEqual(hz, 10.0)
        self.assertGreater(db, 3.0)

    def test_window_measures_eigen(self):
        rng = np.random.default_rng(3)
        pos = rng.normal(size=(16, 3)) * 0.05
        x = rng.normal(size=(16, 256))
        m = ongoing.window_measures(x, FS, ongoing.distance_bins(pos))
        self.assertLessEqual(sum(m[f'eig_{k}'] for k in ongoing.EIGEN_RANKS), 1.0)
        self.assertTrue(set(ongoing.STAT_NAMES) <= set(m))

    def test_ssvep_regression_and_latency(self):
        t = np.arange(512) / FS
        tau = 0.140
        freqs = np.arange(8, 16, 0.2)
        phases = []
        for f in freqs:
            x = np.cos(2 * np.pi * f * (t - tau))[None]
            a = event.regression_amplitude(x, FS, f)
            self.assertAlmostEqual(abs(a[0]), 1.0, places=2)
            phases.append(np.angle(a[0]))
        self.assertAlmostEqual(event.phase_slope(freqs, phases), tau * 1000, delta=1.0)
        rng = np.random.default_rng(4)
        noisy = np.cos(2 * np.pi * 10 * t)[None] + 0.5 * rng.normal(size=(1, len(t)))
        self.assertGreater(10 * np.log10(event.ssvep_snr(noisy, FS, 10.0)[0]), 10)

    def test_erd_sign(self):
        rng = np.random.default_rng(5)
        t = np.arange(256) / FS
        rest = rng.normal(size=(20, 2, 256)) + 2 * np.sin(2 * np.pi * 10 * t)
        task = rng.normal(size=(20, 2, 256)) + 0.5 * np.sin(2 * np.pi * 10 * t)
        self.assertLess(event.erd(task, rest, FS, 0, event.MU), -0.5)

    def test_evoked_residual_scaling(self):
        rng = np.random.default_rng(6)
        trials = rng.normal(size=(200, 8, 256))
        trials[:, :, 85:95] += 3.0                   # event ~165 ms after the 0.5 s onset
        out = evoked.condition_measures(trials, FS, rng)
        self.assertAlmostEqual(out['rms_vs_n_slope'], -0.5, delta=0.08)
        self.assertTrue(100 <= out['gfp_peak_latency_ms'] <= 250)


class TestDivergence(unittest.TestCase):
    def test_w1_direction(self):
        rng = np.random.default_rng(7)
        real = rng.normal(size=500); groups = np.repeat(np.arange(50), 10)
        d0 = D.w1_scaled(real, rng.normal(size=500), real_groups=groups, floor=0.05)[0]
        d1 = D.w1_scaled(real, rng.normal(0.5, 1, 500), real_groups=groups, floor=0.05)[0]
        d2 = D.w1_scaled(real, rng.normal(1.5, 1, 500), real_groups=groups, floor=0.05)[0]
        self.assertLess(d0, d1); self.assertLess(d1, d2)
        self.assertGreater(D.w1_scaled(np.zeros(10), np.ones(10), floor=0.25)[0], 3.9)   # floor used

    def test_mmd_energy(self):
        rng = np.random.default_rng(8)
        x, y, z = rng.normal(size=(300, 4)), rng.normal(size=(300, 4)), rng.normal(0.7, 1, (300, 4))
        h = D.median_bandwidth(x)
        self.assertLess(abs(D.mmd_rbf(x, y, h)), D.mmd_rbf(x, z, h))
        self.assertLess(D.energy_distance(x, y), D.energy_distance(x, z))

    def test_spd(self):
        rng = np.random.default_rng(9)
        mix = rng.normal(size=(8, 8))
        same = [mix @ rng.normal(size=(8, 256)) for _ in range(30)]
        same2 = [mix @ rng.normal(size=(8, 256)) for _ in range(30)]
        other = [rng.normal(size=(8, 8)) @ rng.normal(size=(8, 256)) for _ in range(30)]
        a = D.covariance_divergence(same, same2, 256)['spd_shape']
        b = D.covariance_divergence(same, other, 256)['spd_shape']
        self.assertLess(a, b)
        scaled = D.covariance_divergence(same, [3 * s for s in same2], 256)
        self.assertAlmostEqual(scaled['log_power_ratio'], np.log(9), delta=0.2)
        self.assertAlmostEqual(scaled['spd_shape'], a, delta=0.05)

    def test_c2st(self):
        rng = np.random.default_rng(10)
        xr = rng.normal(size=(400, 5)); gr = np.repeat(np.arange(40), 10)
        xs = rng.normal(size=(400, 5)); gs = np.arange(400)
        same = D.c2st_grouped(xr, gr, xs, gs, n_boot=50)
        self.assertLess(abs(same['auc'] - 0.5), 0.08)
        xs2 = rng.normal(size=(400, 5)); xs2[:, 2] += 1.0
        diff = D.c2st_grouped(xr, gr, xs2, gs, n_boot=50, feature_names=list('abcde'))
        self.assertGreater(diff['auc'], 0.7)
        self.assertEqual(diff['top_features'][0][0], 'c')


if __name__ == '__main__':
    unittest.main()
