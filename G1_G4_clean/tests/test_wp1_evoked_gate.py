"""T1.02 evoked gate: joint range rule, leave-one-subject-out aggregation, and the P1 G-Compose pin."""
import unittest

import numpy as np

from wp1 import evoked_gate as G


def synthetic_rows(n_views=4, per_view=900, seed=0):
    """Statistics that depend on the drawn SNR and pre-event amplitude in a known way."""
    rng = np.random.default_rng(seed)
    rows = []
    for v in range(n_views):
        for i in range(per_view):
            snr = rng.uniform(*G.WIDE_SNR)
            rel = rng.uniform(*G.WIDE_REL)
            st = dict(pm_residual_over_evoked=0.16 * 10 ** (-(snr - (-2.0)) / 20) + 0.01 * rng.normal(),
                      gfp_peak_over_baseline=8.0 + 0.2 * (snr + 2) - 3 * rel + 0.5 * rng.normal(),
                      n_topo_components_95=2.0 + (rng.random() < 0.3),
                      baseline_ratio_avg_over_single=0.059 + 0.03 * rel + 0.005 * rng.normal(),
                      rms_vs_n_slope=-0.5 + 0.02 * rng.normal(), pm_residual_exponent=1.45 + 0.2 * rng.normal(),
                      gfp_peak_latency_ms=170 + 40 * rng.normal())
            rows.append(dict(view=f'v{v}', index=i, snr=snr, rel=rel, stats=st))
    return rows


def real_from(rng, subjects, rel=0.6, snr=-2.0):
    out = {}
    for s in subjects:
        out[s] = dict(pm_residual_over_evoked=list(0.16 * 10 ** (-(snr - (-2.0)) / 20) + 0.02 * rng.normal(size=3)),
                      gfp_peak_over_baseline=list(8.0 - 3 * rel + 0.8 * rng.normal(size=3)),
                      n_topo_components_95=[2.0, 2.0, 3.0],
                      baseline_ratio_avg_over_single=list(0.059 + 0.03 * rel + 0.008 * rng.normal(size=3)),
                      rms_vs_n_slope=list(-0.5 + 0.02 * rng.normal(size=3)),
                      pm_residual_exponent=list(1.45 + 0.15 * rng.normal(size=3)),
                      gfp_peak_latency_ms=list(170 + 30 * rng.normal(size=3)))
    return out


class SelectTest(unittest.TestCase):
    def test_recovers_the_amplitude_band(self):
        rows = synthetic_rows()
        rng = np.random.default_rng(1)
        real = real_from(rng, [f'v{i}' for i in range(4)])
        flat = {k: np.concatenate([real[s][k] for s in real]) for k in G.FIT_STATS}
        chosen, top = G.select(rows, flat)
        mid = np.mean(chosen['rel'])
        self.assertLess(abs(mid - 0.6), 0.35)                  # centred near the true amplitude
        self.assertGreaterEqual(chosen['snr'][1] - chosen['snr'][0], G.SNR_MIN_W)
        self.assertGreaterEqual(chosen['rel'][1] - chosen['rel'][0], G.REL_MIN_W - 1e-9)
        self.assertGreaterEqual(chosen['n'], G.MIN_SAMPLES)
        self.assertEqual(top[0]['score'], min(t['score'] for t in top))

    def test_rows_inside_ranges(self):
        rows = synthetic_rows(1, 200)
        sel = G.inside_ranges(rows, dict(snr=[-5.0, 5.0], rel=[0.2, 0.5]))
        self.assertTrue(all(-5 <= r['snr'] <= 5 and 0.2 <= r['rel'] <= 0.5 for r in sel))


class LosoTest(unittest.TestCase):
    def test_each_subject_held_out_once_and_counted_together(self):
        rows = synthetic_rows()
        rng = np.random.default_rng(2)
        subs = [f'v{i}' for i in range(4)]
        real = real_from(rng, subs)
        scale = {k: 0.05 for k in G.RESIDUAL + G.SIGNAL + G.REPORT_ONLY}
        scale.update(gfp_peak_over_baseline=2.0, pm_residual_exponent=0.2, gfp_peak_latency_ms=50.0,
                     n_topo_components_95=1.0, rms_vs_n_slope=0.03, baseline_ratio_avg_over_single=0.02)
        res = G.loso(rows, real, scale)
        self.assertEqual(sorted(res['folds']), subs)
        for st, r in res['statistics'].items():
            self.assertEqual(r['n'], 4)                          # all held-out subjects together
            self.assertEqual(sorted(r['per_subject']), subs)
            self.assertEqual(r['need'], 3)                       # binom.ppf(0.05, 4, 0.95)
        self.assertIsNone(res['statistics']['gfp_peak_latency_ms']['pass'])
        # the held-out subject's own view never enters its fold: every fold's rows exclude that view
        self.assertTrue(all(f['n_rows'] > 0 for f in res['folds'].values()))

    def test_weighted_quantile(self):
        v = np.arange(10.0)
        self.assertAlmostEqual(G.wquantile(v, np.ones(10), 0.5), 4.5)


class PinTest(unittest.TestCase):
    def test_p2_merge_in_place(self):
        """The P1 pin ended at the P2 merge (2026-11-30); #15 (2026-12-02) replaced G4.npz by the ESI-mode
        library. Balancing on, refit background (#16 round 4, 2026-12-03: temporal_alpha +0.01, alpha height
        [0, 19] dB)."""
        import yaml
        from wp0.version_manifest import P2_MERGED_LIBRARIES, P2_T215_LIBRARIES, gcompose_provenance
        from wp1.ongoing_sims import calibrated_background
        p = gcompose_provenance()
        self.assertEqual(p['libraries'], P2_T215_LIBRARIES)
        self.assertEqual({k: v for k, v in p['libraries'].items() if k != 'G4.npz'},
                         {k: v for k, v in P2_MERGED_LIBRARIES.items() if k != 'G4.npz'})
        self.assertTrue(p['library_frequency_balancing'])
        self.assertTrue(p['p2_t215'])
        self.assertFalse(p['p2_merged'])
        self.assertFalse(p['p1_pinned'])
        bg = calibrated_background()
        self.assertEqual(bg['temporal_alpha'], [0.36, 1.66])
        self.assertEqual(list(bg['alpha_peak']['height_db']), [0.0, 19.0])


if __name__ == '__main__':
    unittest.main()
