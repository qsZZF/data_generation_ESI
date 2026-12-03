"""T1.02: evoked_avg path — realized average, epoch bank guards, and (real assets) all three residual routes."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from Simulation_Common import evoked as E


class AveragingTest(unittest.TestCase):
    def test_realized_average_equals_mean_of_trials(self):
        rng = np.random.default_rng(0)
        t = np.arange(256) / 128
        x = np.exp(-0.5 * ((t - 0.8) / 0.03) ** 2)[None, :] * rng.normal(size=(5, 1))
        shifts, amps = rng.normal(0, 0.015, 50), 1 + 0.2 * rng.standard_normal(50)
        avg = E.realized_average(x, shifts, amps)
        np.testing.assert_allclose(avg, E.trial_copies(x, shifts, amps).mean(0), atol=1e-12)
        # jitter widens and lowers the averaged peak; no jitter, unit amplitudes = the source itself
        self.assertLess(np.abs(E.realized_average(x[:1], rng.normal(0, 0.02, 200), np.ones(200))).max(), np.abs(x[0]).max())
        np.testing.assert_allclose(E.realized_average(x, np.zeros(3), np.ones(3)), x, atol=1e-12)

    def test_fractional_shift(self):
        t = np.arange(256) / 128
        x = np.exp(-0.5 * ((t - 0.8) / 0.05) ** 2)[None, :]
        y = E.trial_copies(x, [0.1], [1.0])[0, 0]
        self.assertAlmostEqual(t[np.argmax(y)], 0.9, delta=1 / 128)


class EpochBankTest(unittest.TestCase):
    def _bank(self, subject, n=20):
        d = tempfile.mkdtemp()
        rng = np.random.default_rng(1)
        np.savez(Path(d) / 'ds000117.npz', **{f'{subject}/residuals': rng.normal(size=(n, 4, 256)).astype(np.float32),
                                             f'{subject}/run': np.r_[np.zeros(n // 2), np.ones(n - n // 2)].astype(int),
                                             f'{subject}/start': np.r_[np.arange(n // 2) * 100, np.arange(n - n // 2) * 400],
                                             f'{subject}/condition': np.array(['FF'] * n)})
        return d

    def test_guards_and_overlap(self):
        from stats.real import subjects
        cal = subjects('ds000117', splits=('calibration',))[0]
        val = subjects('ds000117', splits=('validation',))[0]
        with self.assertRaises(PermissionError):
            E.EpochBank(directory=self._bank(val))
        b = E.EpochBank(directory=self._bank(cal))
        x, info = b.draw(cal, 20, np.random.default_rng(0))
        self.assertEqual(len(set(info['epoch_indices'])), 20)            # no repetition
        # run 0: starts 0,100,...,900 with 256-sample windows -> pairs closer than 256 overlap; run 1 spaced 400
        expect = sum(1 for i in range(10) for j in range(i + 1, 10) if abs(i - j) * 100 < 256)
        self.assertEqual(info['n_overlapping_pairs'], expect)
        with self.assertRaises(ValueError):
            b.draw(cal, 21, np.random.default_rng(0))


try:
    from Simulation_Compose.config import load_config
    _CFG = load_config()
    ASSETS = all(Path(_CFG['assets'][k]).exists() for k in ('geometry_cache', 'leadfield', 'cortex')) and \
        (E.EPOCH_BANK_DIR / 'ds000117.npz').exists()
except Exception:
    ASSETS = False


@unittest.skipUnless(ASSETS, 'G-Compose geometry or the ds000117 epoch bank missing')
class EvokedRoutesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from Simulation_Compose.compose import Composer
        from wp0.sim_preprocess import view_operator
        cls.comp = Composer(_CFG, load_g1=False)
        cls.bank = E.EpochBank()
        s = cls.bank.subjects[0]
        A, _ = view_operator('ds000117', s)
        cls.view = dict(A=A, view_id=f'ds000117:{s}', montage='ds000117', subject=s, profile='evoked_avg')

    def test_routes(self):
        from Simulation_Common.roles import loss_target
        roles = dict(donor_epoch_mean='measured_sensor_nuisance', simulated_trials='simulated_brain_nuisance',
                     sensor_colored='instrument_noise')
        for route, role in roles.items():
            s, trials = E.generate(np.random.default_rng(3), self.comp, self.view, sample_id='t', split='calibration',
                                   ancestors={}, index=0, version='t', epoch_bank=self.bank, route=route, n_trials=60)
            p = s.extra['task_params']
            self.assertEqual(trials.shape[0], 60)
            np.testing.assert_allclose(s.sensor, trials.mean(0), rtol=1e-9, atol=1e-9 * np.abs(trials).max())
            self.assertAlmostEqual(p['single_trial_snr_db_realized'], p['single_trial_snr_db_requested'], places=6)
            self.assertAlmostEqual(s.condition_inputs['log_n_trials'], np.log(60))
            self.assertEqual(s.components[1].role, role)
            self.assertEqual([c.role for c in s.components if c.role == 'target_source'], ['target_source'])
            self.assertEqual(loss_target(s).shape[0], self.comp.geometry.n_vertices)
            ids = [c.component_id for c in s.components]
            # 2026-11-28: no added instrument noise on measured residuals; the simulated routes keep it
            self.assertEqual('instrument_white_mean' in ids, route != 'donor_epoch_mean')
            self.assertIn('pre_event_overlap', ids)
            pre = next(c for c in s.components if c.component_id == 'pre_event_overlap')
            self.assertEqual(pre.role, 'simulated_brain_nuisance')         # never in the loss target
            if route == 'sensor_colored':
                self.assertTrue(1.24 <= p['sensor_colored_exponent'] <= 1.70)

    def test_pre_event_overlap(self):
        """The preceding response is averaged exactly (no wrap-around with long leads), appears before onset and
        has the requested level relative to the target."""
        import copy
        from Simulation_Common.tasks import tasks_config
        cfg = copy.deepcopy(tasks_config())
        cfg['evoked_avg']['pre_event'].update(lead_s=[1.1, 1.1], jitter_width_s=[0.3, 0.3], rel_amplitude=[0.8, 0.8])
        rng = np.random.default_rng(5)
        A = self.view['A']
        src, _ = E.draw_erp_source(rng, self.comp, cfg['evoked_avg']['erp_source'], 0.5)
        avg, trials, info = E.pre_event(rng, self.comp, cfg['evoked_avg'], A, 0.5, 40, 0.1, A @ src)
        np.testing.assert_allclose(A @ avg, trials.mean(0), atol=1e-9 * np.abs(trials).max())
        self.assertAlmostEqual(info['rel_amplitude'], 0.8)
        # single unjittered copy at the lead equals the source shifted by -L (exact long shift, nothing wrapped)
        one = E.trial_copies(A @ src, [-1.125], [1.0], pad=E.PAD + 150)[0]   # whole-sample shift
        t = np.arange(E.N_T) / E.SFREQ
        late = t >= 2.0 - 1.125                   # content that would only appear by wrap-around
        self.assertLess(np.abs(one[:, late]).max(), 1e-9 * np.abs(A @ src).max() + 1e-12)
        _, tr = E.generate(np.random.default_rng(4), self.comp, self.view, sample_id='p', split='calibration',
                           ancestors={}, index=0, version='t', epoch_bank=self.bank, cfg=cfg, n_trials=40)
        self.assertGreater(np.abs(trials.mean(0)[:, t < 0.5]).max(), 0.0)  # activity before the stimulus


if __name__ == '__main__':
    unittest.main()
