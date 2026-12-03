"""T2.06: explicit bounded sigma-frequency joint, categorical slot count, ERD per carrier band, PAC requested/applied."""
import unittest

import numpy as np

from Simulation_Compose.slots import FrequencyReference, copula_sigma
from Simulation_Compose.timecourses import modulation_depth, pac_measures

SIGMA = (3.0, 40.0)


def ks_uniform(u):
    u = np.sort(np.asarray(u))
    return float(np.max(np.abs(u - (np.arange(1, len(u) + 1) - 0.5) / len(u))))


class CopulaTest(unittest.TestCase):
    def test_reference_pit_is_uniform(self):
        rng = np.random.default_rng(0)
        f = rng.choice([1.0, 2.0, 3.0, 5.0, 10.0, 20.0], 20000, p=[.3, .2, .2, .1, .1, .1])
        ref = FrequencyReference(f)
        u = [ref.u(x, v) for x, v in zip(f, rng.random(len(f)))]
        self.assertLess(ks_uniform(u), 0.015)
        self.assertGreater(ref.u(100.0, 0.5), 0.999)               # outside the support: the CDF, no own mass
        self.assertLess(ref.u(0.5, 0.5), 1e-6)

    def test_marginal_log_uniform_for_every_rho_and_no_bound_mass(self):
        rng = np.random.default_rng(1)
        u_f = rng.random(20000)
        for rho in (-0.9, -0.5, 0.0, 0.6):
            eps = rng.standard_normal(20000)
            s = np.array([copula_sigma(e, u, rho, SIGMA)[0] for e, u in zip(eps, u_f)])
            self.assertTrue(np.all((s > SIGMA[0]) & (s < SIGMA[1])))
            lu = np.log(s / SIGMA[0]) / np.log(SIGMA[1] / SIGMA[0])
            self.assertLess(ks_uniform(lu), 0.015, rho)
            near = np.mean(np.abs(np.log(s) - np.log(SIGMA[0])) <= np.log(1.01)) + \
                np.mean(np.abs(np.log(s) - np.log(SIGMA[1])) <= np.log(1.01))
            self.assertLess(near, 0.015, rho)                        # log-uniform: 0.0077
            if rho:
                self.assertEqual(np.sign(np.corrcoef(u_f, lu)[0, 1]), np.sign(rho))

    def test_rho_zero_is_the_uncoupled_draw(self):
        for e in (-1.2, 0.0, 0.7):
            self.assertEqual(copula_sigma(e, 0.9, 0.0, SIGMA), copula_sigma(e, 0.1, 0.0, SIGMA))


class PacMeasureTest(unittest.TestCase):
    def test_depth(self):
        t = np.arange(256) / 128.0
        phase = np.angle(np.exp(1j * 2 * np.pi * 4 * t))
        carrier = np.sin(2 * np.pi * 30 * t)
        for mu in (0.2, 0.5):
            self.assertAlmostEqual(modulation_depth(carrier * (1 + mu * np.cos(phase)), phase), mu, delta=0.06)
        m = pac_measures(np.cos(2 * np.pi * 4 * t), carrier, carrier * 1.4, phase, 128.0, (2.0, 8.0))
        self.assertGreater(m['phase_band_power_fraction'], 0.95)
        self.assertLess(m['depth_null'], 0.1)


class FiniteGuardTest(unittest.TestCase):
    def test_closure_refuses_non_finite(self):
        from Simulation_Common.roles import RoleError, check_closure

        class S:
            def __init__(self, sensor, parts):
                self.sensor, self.components, self._p = sensor, list(range(len(parts))), parts

            def sensor_component(self, c, leadfield):
                return self._p[c]

        x = np.ones((3, 4))
        self.assertEqual(check_closure(S(x, [x]), None), 0.0)
        bad = x.copy()
        bad[0, 0] = np.nan
        for s in (S(bad, [x]), S(x, [bad]), S(bad, [bad])):          # NaN must not pass `err > rtol`
            with self.assertRaises(RoleError):
                check_closure(s, None)


class ComposerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from Simulation_Compose.compose import Composer
        from Simulation_Compose.config import load_config
        cls.c = Composer(load_config(), load_g1=False)

    def test_slot_count(self):
        from Simulation_Compose.compose import stream
        c = self.c
        p = c.cfg['slots']['n_slots']['probabilities']
        self.assertAlmostEqual(sum(p), 1.0, places=9)
        m = [c.slot_count(stream(3, i, 'slots'), 'compose_full')[0] for i in range(4000)]
        self.assertAlmostEqual(np.mean(np.array(m) == 0), p[0], delta=0.02)
        lo = [c.slot_count(stream(3, i, 'slots'), 'local_only')[0] for i in range(4000)]
        self.assertEqual(min(lo), 1)
        self.assertAlmostEqual(np.mean(np.array(lo) == 1), p[1] / (1 - p[0]), delta=0.02)   # M | M >= 1
        self.assertEqual(min(c.slot_count(stream(3, i, 'slots'), 'compose_full', 1)[0] for i in range(500)), 1)

    def test_records(self):
        seen_erd = seen_pac = False
        for i in range(40):
            r = self.c.generate(5, i, family='compose_full', min_slots=1)['record']
            p = r['params']
            self.assertGreaterEqual(p['n_slots'], 1)
            self.assertEqual(p['n_slots_min'], 1)
            for s in r['slots']:
                self.assertTrue(3.0 < s['sigma_mm'] < 40.0)
                self.assertEqual(s['rho'] is None, not p['scale_frequency_coupling'])
            cp = p['coupling']
            if 'erd_bands' not in cp:
                continue
            a, b = cp['erd_bands']['alpha'], cp['erd_bands']['beta']
            self.assertFalse(b['applied'])                          # no beta rhythm in the background
            self.assertEqual(a['applied'], a['requested'] and bool(p['alpha_present'])
                             and p['alpha_height_db'] >= 3.0)
            self.assertEqual(cp['erd'], a['applied'])
            if cp['erd']:
                seen_erd = True
                self.assertTrue(0.0 < cp['erd_suppression_realized'] < 1.0)
            if cp['pac']:
                seen_pac = True
                self.assertEqual(set(cp['pac_realized']), {'phase_band_power_fraction', 'depth_realized', 'depth_null'})
        self.assertTrue(seen_erd and seen_pac)


if __name__ == '__main__':
    unittest.main()
