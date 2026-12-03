"""T1.05: baseline and covariance rules (synthetic leadfield)."""
import unittest

import numpy as np

from Simulation_Common import baseline as B
from Simulation_Common.roles import Component, RoleError, SampleV2, condition_inputs

SF = 128.0


def _comp(name, role, data, gain=1.0):
    domain = 'source' if role in ('target_source', 'simulated_brain_nuisance') else 'sensor'
    return Component(name, role, domain, data, 'test', 'p', 0, 'relative', 'view0' if domain == 'source' else 'none',
                     gain=gain)


class BaselineTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        A = rng.normal(size=(16, 40))
        self.A = A - A.mean(0, keepdims=True)
        self.rng = rng
        n = int((2 + 0.5 + 2) * SF)
        self.brain_long = rng.normal(size=(40, n))
        self.event_long = np.zeros((40, n))
        self.event_long[:3, -150:-100] = 1.0                      # event inside the window only
        self.inst = rng.normal(size=(16, 256))

    def _sample(self, task, comps, n_trials=None):
        s = SampleV2('s', task, condition_inputs(task, 'test_16', n_trials), 'view0', 'view0', 'calibration', {},
                     {}, dict(sfreq_hz=128, window_s=2.0), task, 0, 0, comps)
        s.assemble(self.A)
        return s

    def _event(self, gain=2.0):
        bb, bw, iv = B.split_continuous(self.brain_long, SF)
        eb, ew, _ = B.split_continuous(self.event_long, SF)
        self.assertFalse(np.any(eb))
        s = self._sample('event', [_comp('ev', 'target_source', ew), _comp('bg', 'simulated_brain_nuisance', bw, gain),
                                   _comp('inst', 'instrument_noise', self.inst, 0.1)])
        return s, bb, iv

    def test_split_and_guard(self):
        b, w, iv = B.split_continuous(self.brain_long, SF)
        self.assertEqual((b.shape[-1], w.shape[-1]), (256, 256))
        self.assertAlmostEqual(iv['window'][0] - iv['baseline'][1], B.GUARD_S)
        with self.assertRaises(ValueError):
            B.split_continuous(self.brain_long[:, :-1], SF)
        s, bb, iv = self._event()
        bad = dict(baseline=iv['baseline'], window=[iv['baseline'][1] + 0.1, iv['baseline'][1] + 2.1])
        with self.assertRaises(RoleError):
            B.attach_baseline(s, [_comp('bg', 'simulated_brain_nuisance', bb, 2.0),
                                  _comp('inst', 'instrument_noise', self.rng.normal(size=(16, 256)), 0.1)],
                              self.A, intervals=bad)

    def test_event_rules(self):
        s, bb, iv = self._event()
        inst_b = _comp('inst', 'instrument_noise', self.rng.normal(size=(16, 256)), 0.1)
        ok = B.attach_baseline(s, [_comp('bg', 'simulated_brain_nuisance', bb, 2.0), inst_b], self.A, intervals=iv)
        self.assertEqual(ok.shape, (16, 256))
        self.assertIn('baseline', s.extra)
        for comps in ([_comp('bg', 'simulated_brain_nuisance', bb, 2.0), inst_b, _comp('ev', 'target_source', bb)],  # target
                      [_comp('bg', 'simulated_brain_nuisance', bb, 2.0)],                                          # mechanism missing
                      [_comp('bg', 'simulated_brain_nuisance', bb, 3.0), inst_b]):                                # gain differs
            with self.assertRaises(RoleError):
                B.attach_baseline(s, comps, self.A, intervals=iv)

    def test_no_looping(self):
        s, bb, iv = self._event()
        looped = np.tile(bb[:, :32], 8)
        with self.assertRaises(RoleError):
            B.attach_baseline(s, [_comp('bg', 'simulated_brain_nuisance', looped, 2.0),
                                  _comp('inst', 'instrument_noise', self.rng.normal(size=(16, 256)), 0.1)],
                              self.A, intervals=iv)

    def test_ongoing_needs_target_and_gives_data_covariance(self):
        bb, bw, iv = B.split_continuous(self.brain_long, SF)
        s = self._sample('ongoing', [_comp('bg', 'target_source', bw), _comp('inst', 'instrument_noise', self.inst, 0.1)])
        with self.assertRaises(RoleError):
            B.attach_baseline(s, [_comp('inst', 'instrument_noise', self.inst, 0.1)], self.A, intervals=iv)
        sensor = B.attach_baseline(s, [_comp('bg', 'target_source', bb), _comp('inst', 'instrument_noise', self.inst, 0.1)],
                                   self.A, intervals=iv)
        cov = B.derive_covariance(sensor, 'ongoing')
        self.assertEqual(cov['covariance_role'], 'data')
        self.assertTrue(cov['model_usable'])

    def test_evoked_trials_must_match(self):
        bb, bw, iv = B.split_continuous(self.brain_long, SF)
        s = self._sample('evoked_avg', [_comp('ev', 'target_source', np.zeros_like(bw)),
                                        _comp('inst', 'instrument_noise', self.inst, 0.1)], n_trials=40)
        comps = [_comp('inst', 'instrument_noise', self.rng.normal(size=(16, 256)), 0.1)]
        with self.assertRaises(RoleError):
            B.attach_baseline(s, comps, self.A, intervals=iv, n_trials=20)
        B.attach_baseline(s, comps, self.A, intervals=iv, n_trials=40)

    def test_covariance_estimators(self):
        x = self.rng.normal(size=(16, 256))
        x -= x.mean(0, keepdims=True)
        emp = B.derive_covariance(x, 'event', estimator='empirical')
        self.assertEqual(emp['covariance_role'], 'noise')
        self.assertEqual(emp['effective_rank'], 15)                       # average reference: n_ch − 1
        np.testing.assert_allclose(emp['matrix'] @ np.ones(16), 0, atol=1e-10)
        xc = x - x.mean(1, keepdims=True)
        np.testing.assert_allclose(emp['matrix'], xc @ xc.T / 256, atol=1e-10)
        oas = B.derive_covariance(x, 'event')
        self.assertTrue(0 < oas['regularization'] <= 1)
        self.assertAlmostEqual(np.trace(oas['matrix']), np.trace(emp['matrix']))
        with self.assertRaises(ValueError):
            B.derive_covariance(x, 'event', estimator='shrinkage')

    def test_oracle_not_model_usable(self):
        s, _, _ = self._event()
        o = B.oracle_covariance(s, self.A)
        self.assertEqual(o['covariance_role'], 'oracle_diagnostic')
        self.assertFalse(o['model_usable'])


if __name__ == '__main__':
    unittest.main()
