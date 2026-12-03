"""T1.03 / T1.04: task paths with roles (synthetic leadfield; the donor bank is mocked)."""
import unittest

import numpy as np

from Simulation_Common import tasks
from Simulation_Common.roles import Component, loss_target
from wp0 import contract as C


def _src(name, data, role='target_source'):
    return Component(name, role, 'source', data, 'test', 'p', 0, 'relative', 'view0')


class _Donor:
    dataset = 'mock'

    def __init__(self, n_ch, n_t, seed=0):
        self.x = np.random.default_rng(seed).normal(size=(5, n_ch, n_t)) * 30

    def draw(self, subject, rng):
        return self.x[int(rng.integers(5))].copy(), f'mock:{subject}'


class TasksTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        A = rng.normal(size=(16, 60))
        self.view = dict(A=A - A.mean(0, keepdims=True), view_id='view0', montage='test_16', subject='sub-x', profile='ongoing')
        t = np.arange(256) / 128
        self.event_src = np.zeros((60, 256))
        self.event_src[:5, 100:140] = np.sin(2 * np.pi * 10 * t[100:140])
        self.brain = rng.normal(size=(60, 256))

    def _event(self, branch, seed):
        return tasks.event([_src('ev', self.event_src.copy())], [_src('bg', self.brain.copy())], view=self.view,
                           rng=np.random.default_rng(seed), sample_id='e', split='calibration', ancestors={},
                           index=0, version='test', donor_bank=_Donor(16, 256), branch=branch)

    def test_event_snr_recomputes(self):
        for branch in ('simulated_brain', 'measured_sensor_donor', 'none'):
            for seed in range(3):
                s = self._event(branch, seed)
                p = s.extra['task_params']
                self.assertEqual(p['branch'], branch)
                target = self.view['A'] @ loss_target(s)
                interf = s.sensor - target
                rep = C.snr_report(target, {'all': interf})
                self.assertLess(abs(rep['snr_db'] - p['snr_db_requested']), C.SNR_CLOSURE_DB)
                self.assertLess(abs(p['snr_db_realized'] - p['snr_db_requested']), C.SNR_CLOSURE_DB)

    def test_event_bnr_and_donor_ratio(self):
        s = self._event('simulated_brain', 1)
        p = s.extra['task_params']
        self.assertLess(abs(p['bnr_db_realized'] - p['bnr_db_requested']), 1e-6)
        self.assertEqual([c.role for c in s.components],
                         ['target_source', 'simulated_brain_nuisance', 'instrument_noise'])
        s = self._event('measured_sensor_donor', 1)
        p = s.extra['task_params']
        self.assertNotIn('bnr_db_realized', p)
        self.assertLess(abs(p['donor_to_added_db_realized'] - p['donor_to_added_db_requested']), 1e-6)

    def test_ongoing_roles_and_noise(self):
        s = tasks.ongoing([_src('bg', self.brain.copy(), 'simulated_brain_nuisance'), _src('loc', self.event_src.copy())],
                          view=self.view, rng=np.random.default_rng(0), sample_id='o', split='calibration',
                          ancestors={}, index=0, version='test')
        self.assertEqual({c.role for c in s.components}, {'target_source', 'instrument_noise'})
        noise = s.by_role('instrument_noise')[0]
        lo, hi = tasks.tasks_config()['ongoing']['instrument_noise_rel_db']
        self.assertTrue(lo <= noise.requested['rel_db'] <= hi)
        self.assertAlmostEqual(noise.applied['rel_db'], noise.requested['rel_db'], places=6)
        np.testing.assert_allclose(loss_target(s), self.brain + self.event_src)

    def test_ongoing_rejects_per_montage_noise(self):
        import copy
        cfg = copy.deepcopy(tasks.tasks_config())
        self.assertIsInstance(cfg['ongoing']['instrument_noise_rel_db'], list)     # shipped config: one range
        cfg['ongoing']['instrument_noise_rel_db'] = {'test_16': [-30.0, -29.0], 'default': [5.0, 6.0]}
        with self.assertRaises(ValueError):
            tasks.ongoing([_src('bg', self.brain.copy())], view=self.view, rng=np.random.default_rng(1), sample_id='o',
                          split='calibration', ancestors={}, index=0, version='test', cfg=cfg)

    def test_ongoing_rejects_donor(self):
        s = tasks.ongoing([_src('bg', self.brain.copy())], view=self.view, rng=np.random.default_rng(0),
                          sample_id='o', split='calibration', ancestors={}, index=0, version='test')
        s.components.append(Component('donor', 'measured_sensor_nuisance', 'sensor', np.zeros((16, 256)),
                                      'real', 'd', 0, 'uV', 'none'))
        with self.assertRaises(Exception):
            s.validate()


class LabelsTest(unittest.TestCase):
    def test_band_labels_derivable(self):
        from Simulation_Common.labels import band_covariance, band_power
        t = np.arange(256) / 128
        x = np.zeros((6, 256))
        x[0] = np.sin(2 * np.pi * 10 * t)            # alpha only
        x[1] = np.sin(2 * np.pi * 20 * t)            # beta only
        p = band_power(x, 128.0)
        self.assertAlmostEqual(p['alpha'][0], 0.5, places=6)
        self.assertAlmostEqual(p['beta'][1], 0.5, places=6)
        self.assertAlmostEqual(p['alpha'][1], 0.0, places=6)
        avg = np.array([[0.5, 0.5, 0, 0, 0, 0], [0, 0, 1 / 4, 1 / 4, 1 / 4, 1 / 4]])
        c = band_covariance(x, 128.0, avg)
        self.assertEqual(c['alpha'].shape, (2, 2))
        self.assertAlmostEqual(c['alpha'][0, 0], 0.125, places=6)


if __name__ == '__main__':
    unittest.main()
