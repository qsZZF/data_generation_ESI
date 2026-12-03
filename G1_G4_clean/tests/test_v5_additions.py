"""acceptance-v5 additions: the continuous topography statistic, the validation guard of the evoked cache extension,
and the opposing-move flag of the per-dataset spatial diagnostics."""
import unittest

import numpy as np

from stats import evoked


class TopographyShareTest(unittest.TestCase):
    def _trials(self, n_sources, seed=0, n=40, ch=20, sfreq=128.0):
        rng = np.random.default_rng(seed)
        t = np.arange(int(2 * sfreq)) / sfreq
        x = np.zeros((n, ch, len(t)))
        for k in range(n_sources):                     # independent spatial patterns with different time courses
            pattern = rng.standard_normal(ch)
            wave = np.exp(-((t - 0.6 - 0.12 * k) / 0.03) ** 2)
            x += pattern[None, :, None] * wave[None, None, :]
        return x + 1e-3 * rng.standard_normal(x.shape)

    def test_share(self):
        rng = np.random.default_rng(1)
        one = evoked.condition_measures(self._trials(1), 128.0, rng)['topo_top2_share']
        four = evoked.condition_measures(self._trials(4), 128.0, rng)['topo_top2_share']
        self.assertGreater(one, 0.999)                 # one topography: all variance in the top two
        self.assertLess(four, one)                     # more topographies: less in the top two
        self.assertTrue(0.0 < four <= 1.0)
        self.assertIn('topo_top2_share', evoked.STAT_NAMES)


class CacheGuardTest(unittest.TestCase):
    def test_validation_needs_explicit_flag(self):
        from stats.real import extend_evoked_cache
        with self.assertRaises(SystemExit):
            extend_evoked_cache(['topo_top2_share'], 'validation')
        with self.assertRaises(SystemExit):
            extend_evoked_cache(['topo_top2_share'], 'test', allow_validation=True)


class SpatialDiagnosticsTest(unittest.TestCase):
    def test_opposing_flag(self):
        from wp1 import spatial_diagnostics as S
        def run(d):
            return dict(datasets={ds: dict(stats={n: dict(d=d[ds]) for n in S.STATS}) for ds in S.DATASETS})
        ref = run(dict(gigadb=1.0, lemon=-1.0, eegmmidb=0.5))
        both = run(dict(gigadb=0.5, lemon=-1.5, eegmmidb=0.5))      # GigaDB better, LEMON worse
        self.assertEqual(S.compare(both, ref)['opposing'], list(S.STATS))
        fine = run(dict(gigadb=0.5, lemon=-0.8, eegmmidb=0.45))
        self.assertEqual(S.compare(fine, ref)['opposing'], [])


if __name__ == '__main__':
    unittest.main()
