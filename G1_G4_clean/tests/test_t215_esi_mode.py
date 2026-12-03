"""T2.05 / T2.10: prominence statistic, G4 ESI-mode helpers, library row mask, latent parameter map."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from Simulation_G4 import esi_mode as E
from Simulation_G4 import simulator
from stats.spectral import peak_prominence, psd


class ProminenceTest(unittest.TestCase):
    def test_sine_vs_noise(self):
        rng = np.random.default_rng(0)
        t = np.arange(1280) / 128.0
        x = rng.standard_normal(1280)
        f, p = psd(x, 128.0, 256)
        self.assertLess(peak_prominence(f, p)[1], 5.0)
        f, p = psd(x + np.sin(2 * np.pi * 10 * t), 128.0, 256)
        hz, ratio, _ = peak_prominence(f, p)
        self.assertEqual(hz, 10.0)
        self.assertGreater(ratio, 30.0)


class EsiModeTest(unittest.TestCase):
    def test_relabel_multiplies_frequency(self):
        t = np.arange(2560) / 256.0
        y = E.relabel(np.sin(2 * np.pi * 10 * t), 256.0, 2.0, 128.0)
        self.assertEqual(len(y), 640)                                 # 10 s nominal -> 5 s at 128 Hz
        f = np.fft.rfftfreq(len(y), 1 / 128.0)
        self.assertAlmostEqual(f[np.argmax(np.abs(np.fft.rfft(y)))], 20.0, places=6)
        with self.assertRaises(ValueError):
            E.relabel(y, 256.0, np.pi, 128.0)

    def test_constant_drive_is_noise_free_and_hook_is_recorded(self):
        p = simulator.sample_parameters(np.random.default_rng(1), 3)
        C = np.full((3, 3), 0.05)
        a, _, meta = simulator.simulate(p, C, duration_s=0.5, warmup_s=0.25, seed=1, drive_fn=E.ConstantDrive())
        b, _, _ = simulator.simulate(p, C, duration_s=0.5, warmup_s=0.25, seed=2, drive_fn=E.ConstantDrive())
        np.testing.assert_array_equal(a, b)                          # seed only feeds the default drive
        self.assertEqual(meta['drive'], 'override:constant220')
        c, _, m2 = simulator.simulate(p, C, duration_s=0.5, warmup_s=0.25, seed=1)
        self.assertNotIn('override', m2['drive'])
        with self.assertRaises(ValueError):
            simulator.simulate(p, C, duration_s=0.5, warmup_s=0.25, drive_fn=lambda n, r, hz: np.zeros((n + 1, r)))

    def test_rate_scaled_metadata(self):
        p = simulator.sample_parameters(np.random.default_rng(2), 3)
        rows, meta = E.rate_scaled(p, np.full((3, 3), 0.05), 2.0, duration_s=1.0, warmup_s=0.5, seed=3)
        self.assertEqual(rows.shape, (3, 128))
        self.assertAlmostEqual(meta['effective_dt_ms'], meta['dt_ms_actual'] / 2)
        self.assertAlmostEqual(meta['effective_drive_grid_hz'], 512.0)

    def test_regimes(self):
        lab = E.regimes([2.0, 50.0, 50.0], [0.0, 0.0, 1.0], median_ref=8.0, cycle_std_mv=0.1)
        self.assertEqual(list(lab), ['noise_driven', 'near_bifurcation', 'limit_cycle'])


class LibraryMaskTest(unittest.TestCase):
    def _library(self, valid=None):
        from Simulation_Compose.timecourses import TimecourseLibrary
        d = Path(tempfile.mkdtemp())
        data = np.arange(3 * 4 * 300, dtype=np.float32).reshape(3, 4, 300)
        info = dict(srate_hz=128.0, labels=['a', 'b', 'c'], dominant_hz=[[2, 5, 10, 20]] * 3)
        if valid is not None:
            info['row_valid'] = valid
        np.savez_compressed(d / 'G4.npz', data=data, metadata_json=json.dumps(info))
        return TimecourseLibrary(d, ['G4'], 128.0)

    def test_unmasked_draw_order_unchanged(self):
        lib = self._library()
        rng, ref = np.random.default_rng(5), np.random.default_rng(5)
        _, info = lib.sample('G4', rng, 256, 0.1)
        self.assertEqual((info['recording'], info['region']), (int(ref.integers(3)), int(ref.integers(4))))

    def test_invalid_rows_never_drawn(self):
        valid = np.ones((3, 4), bool)
        valid[:, 2] = False
        valid[1] = False
        lib = self._library(valid.tolist())
        rng = np.random.default_rng(6)
        for edges in (None, [1.0, 4.0, 8.0, 13.0, 30.0]):
            seen = {(i['recording'], i['region']) for i in
                    (lib.sample('G4', rng, 256, 0.1, band_edges=edges)[1] for _ in range(300))}
            self.assertTrue(all(valid[r, c] for r, c in seen))
            self.assertGreater(len(seen), 3)


class LatentMapTest(unittest.TestCase):
    def test_bounds_and_joint_tau(self):
        from wp2.t210_g4 import LATENTS, parameters
        rng = np.random.default_rng(7)
        for u in (np.zeros(len(LATENTS)), np.ones(len(LATENTS)), rng.random(len(LATENTS))):
            p = parameters(u, rng, 78)
            for name, (low, high) in simulator.PARAMETER_BOUNDS.items():
                self.assertTrue(np.all((p[name] >= low) & (p[name] <= high)), name)
            for b in (1, 2):
                e, i = p[f'tau_e{b}_ms'], p[f'tau_i{b}_ms']
                self.assertTrue(np.all((i >= e - 1e-12) & (i <= 2.4 * e + 1e-12)))
            self.assertTrue(0.0 <= p['delay_ms'] <= 10.0)
        hi = parameters(np.r_[np.zeros(6), 1.0, np.zeros(5)], rng, 500)
        lo = parameters(np.zeros(len(LATENTS)), rng, 500)
        self.assertGreater(hi['rmax'].mean(), lo['rmax'].mean() + 3.0)   # u moves the global mean


class DrawLatentsTest(unittest.TestCase):
    def test_draws_come_from_the_proposal(self):
        from Simulation_G4.esi_mode import LATENTS, draw_latents
        prior = {'a_u': np.full((2, 5, len(LATENTS)), 0.1), 'b_u': np.full((3, 5, len(LATENTS)), 0.9),
                 'a_subjects': np.array(['s1', 's2'])}

        class P(dict):
            files = property(lambda self: list(self))

        u = draw_latents(P(prior), np.random.default_rng(3), 400)
        self.assertEqual(u.shape, (400, len(LATENTS)))
        self.assertTrue(set(np.unique(u.round(6))) <= {0.1, 0.9})
        self.assertTrue(0.4 < np.mean(u[:, 0] == 0.1) < 0.6)                # dataset first, uniformly

    def test_production_prior_matches_provenance(self):
        import hashlib
        import json
        root = Path(__file__).resolve().parents[1] / 'Simulation_G4' / 'priors'
        if not (root / 'g4_prior_v1.npz').exists():
            self.skipTest('g4_prior_v1 not present')
        meta = json.loads((root / 'g4_prior_v1.json').read_text(encoding='utf-8'))
        self.assertEqual(hashlib.sha256((root / 'g4_prior_v1.npz').read_bytes()).hexdigest(), meta['sha256'])


if __name__ == '__main__':
    unittest.main()
