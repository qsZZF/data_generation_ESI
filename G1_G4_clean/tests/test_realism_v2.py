"""acceptance-v2 rule logic on synthetic cases (wp0.realism_v2.evaluate_stratum)."""
import unittest

import numpy as np

from wp0 import realism_v2 as R


def _eval(sim, real_meds, S=1.0, n_parents=None, seed=0):
    rng = np.random.default_rng(seed)
    sim = np.asarray(sim, float)
    w = np.full(len(sim), 1 / len(sim))
    fam = np.array(['f'] * len(sim))
    R.N_BOOT, old = 300, R.N_BOOT
    try:
        return R.evaluate_stratum(sim, w, fam, np.asarray(real_meds, float), float(np.median(real_meds)), S, rng,
                                  n_parents or len(sim))
    finally:
        R.N_BOOT = old


class RealismV2Test(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)
        self.real = self.rng.normal(0, 1, 40)          # IQR ≈ 1.35

    def test_matching_distribution_passes(self):
        r = _eval(self.rng.normal(0, 1, 2000), self.real, S=1.35)
        self.assertTrue(r['position_pass'] and r['width_pass'] and r['coverage_pass'])
        self.assertEqual(r['status'], 'pass')

    def test_shift_fails_position(self):
        r = _eval(self.rng.normal(1.5, 1, 2000), self.real, S=1.35)
        self.assertFalse(r['position_pass'])

    def test_too_narrow_and_too_wide(self):
        narrow = _eval(self.rng.normal(0, 0.1, 2000), self.real, S=1.35)
        self.assertFalse(narrow['width_pass'])
        wide = _eval(self.rng.normal(0, 10, 2000), self.real, S=1.35)
        self.assertFalse(wide['width_pass'])
        self.assertTrue(wide['coverage_pass'])      # wide covers everything; width catches it

    def test_moderately_wider_passes_width(self):
        self.assertTrue(_eval(self.rng.normal(0, 2, 2000), self.real, S=1.35)['width_pass'])

    def test_small_n_is_report_only(self):
        r = _eval(self.rng.normal(0, 1, 500), self.real, S=1.35)
        self.assertFalse(r['evaluable'])
        self.assertIsNone(r['pass'])

    def test_coverage_threshold(self):
        self.assertEqual([R.coverage_threshold(n) for n in (13, 26, 54)], [11, 23, 48])


class HeterogeneousPositionTest(unittest.TestCase):
    """Amendment 2026-11-25: pooled-validation position for heterogeneous statistics; width/coverage untouched."""

    def test_pooled_position(self):
        meds = {'gigadb': [0.55, 0.57, 0.59], 'lemon': [0.79, 0.80, 0.81, 0.82, 0.83, 0.84], 'eegmmidb': [0.63, 0.65, 0.67]}
        fake = {d: {'validation': dict(n_subjects=len(m), stats={'c': dict(subject_medians=m)})} for d, m in meds.items()}
        old = R.real_summary
        R.real_summary = lambda d, names: fake[d]
        try:
            sim = {d: {'f': np.full((100, 1), v)} for d, v in (('gigadb', 0.6), ('lemon', 0.8), ('eegmmidb', 0.7))}
            base = dict(position=9.0, real_median=0.0, evaluable=True, width_pass=True, coverage_pass=True,
                        pass_=False)
            out = {'datasets': {d: {'strata': {'production_mix': {'stats': {'c': dict(base)}}}} for d in R.DATASETS}}
            R._pool_position(out, sim, ['c'], {'f': 1.0}, 'c', S=0.15)
        finally:
            R.real_summary = old
        pooled_real = float(np.median(sum(meds.values(), [])))
        # each dataset weighted by its share of pooled validation subjects: 3/12, 6/12, 3/12
        expect = float(R.D.weighted_quantile(np.array([0.6, 0.8, 0.7]), np.array([0.25, 0.5, 0.25]), .5))
        for d in R.DATASETS:
            r = out['datasets'][d]['strata']['production_mix']['stats']['c']
            self.assertAlmostEqual(r['real_median'], pooled_real)
            self.assertAlmostEqual(r['sim_median_pooled'], expect)
            self.assertAlmostEqual(r['position'], abs(expect - pooled_real) / 0.15)
            self.assertEqual(r['position_dataset'], 9.0)
            self.assertTrue(r['pass'])

    def test_pooled_position_equal_dataset_weights(self):
        """acceptance-v3: each dataset counts 1/3 whatever its subject count."""
        meds = {'gigadb': [0.55, 0.57, 0.59], 'lemon': [0.80] * 30, 'eegmmidb': [0.63, 0.65, 0.67]}
        fake = {d: {'validation': dict(n_subjects=len(m), stats={'c': dict(subject_medians=m)})} for d, m in meds.items()}
        old = R.real_summary
        R.real_summary = lambda d, names: fake[d]
        try:
            sim = {d: {'f': np.full((100, 1), v)} for d, v in (('gigadb', 0.57), ('lemon', 0.80), ('eegmmidb', 0.65))}
            base = dict(position=9.0, real_median=0.0, evaluable=True, width_pass=True, coverage_pass=True)
            outs = {}
            for w in ('subjects', 'datasets'):
                out = {'datasets': {d: {'strata': {'production_mix': {'stats': {'c': dict(base)}}}} for d in R.DATASETS}}
                R._pool_position(out, sim, ['c'], {'f': 1.0}, 'c', S=0.15, weighting=w)
                outs[w] = out['datasets']['gigadb']['strata']['production_mix']['stats']['c']
        finally:
            R.real_summary = old
        self.assertAlmostEqual(outs['subjects']['real_median'], 0.80)          # LEMON's 30 subjects dominate
        v = np.array(sum(meds.values(), []))
        w = np.concatenate([np.full(len(m), 1 / (3 * len(m))) for m in meds.values()])
        self.assertAlmostEqual(outs['datasets']['real_median'], float(R.D.weighted_quantile(v, w, .5)))
        self.assertLess(outs['datasets']['real_median'], 0.70)
        with self.assertRaises(ValueError):
            R._pool_position({'datasets': {}}, sim, ['c'], {'f': 1.0}, 'c', S=0.15, weighting='x')


if __name__ == '__main__':
    unittest.main()
