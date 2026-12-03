"""T1.07: condition inputs are written and validated; the shuffle ablation keeps marginals and detects use."""
import unittest
from collections import Counter

import numpy as np

from eval.shuffle_condition import ablation, encode, shuffle
from Simulation_Common.roles import Component, RoleError, SampleV2, condition_inputs


class ConditionInputsTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.conds = [condition_inputs(t, m, n) for t, m, n in
                      [('ongoing', 'gigadb', None), ('event', 'lemon', None), ('evoked_avg', 'eegmmidb', 60)] * 30]
        self.rng = rng

    def test_written_and_validated(self):
        c = Component('x', 'target_source', 'source', np.zeros((4, 8)), 't', 'p', 0, 'relative', 'v')
        s = SampleV2('s', 'evoked_avg', condition_inputs('evoked_avg', 'lemon', 60), 'v', 'v', 'calibration', {}, {},
                     {}, 'p', 0, 0, [c])
        s.validate()
        self.assertAlmostEqual(s.condition_inputs['log_n_trials'], np.log(60))
        s.condition_inputs = dict(s.condition_inputs, task_type='event')
        with self.assertRaises(RoleError):
            s.validate()

    def test_shuffle_keeps_marginals_and_copies(self):
        sh = shuffle(self.conds, ('task_type', 'montage'), self.rng)
        for f in ('task_type', 'montage', 'log_n_trials'):
            self.assertEqual(Counter(c[f] for c in sh), Counter(c[f] for c in self.conds))
        self.assertEqual(self.conds[0]['task_type'], 'ongoing')          # originals untouched
        self.assertEqual([c['log_n_trials'] for c in sh], [c['log_n_trials'] for c in self.conds])
        with self.assertRaises(ValueError):
            shuffle(self.conds, ('snr',), self.rng)

    def test_encode(self):
        X = encode(self.conds[:3], ['gigadb', 'lemon'])
        self.assertEqual(X.shape, (3, 3 + 1 + 2))
        self.assertEqual(X[2, -2:].sum(), 0)                             # unseen montage → zero block
        self.assertAlmostEqual(float(X[2, 3]), np.log(60), places=5)

    def test_ablation_detects_dependence(self):
        uses = lambda cs: np.array([1.0 if c['task_type'] == t else 0.0 for c, t in
                                    zip(cs, [c['task_type'] for c in self.conds])])
        ignores = lambda cs: np.ones(len(cs))
        r = ablation(uses, self.conds, fields=('task_type',), n_repeats=10, n_boot=500)
        self.assertLess(r['ci95'][1], 0)
        self.assertGreater(r['share_changed'], 0.5)
        r0 = ablation(ignores, self.conds, fields=('task_type',), n_repeats=5, n_boot=200)
        self.assertEqual(r0['mean_change'], 0.0)


if __name__ == '__main__':
    unittest.main()
