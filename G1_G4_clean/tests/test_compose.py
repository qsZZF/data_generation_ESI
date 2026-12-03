"""G-Compose tests: synthetic checks always run; section 5.1 checks need the real assets and caches."""
import copy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Simulation_Compose.config import FAMILIES, load_config
from Simulation_Compose.storage import flatten_record, unflatten_record
from Simulation_Compose.timecourses import (aperiodic_amplitude, alpha_scale, bump_amplitude, gabor,
                                            spectral_process)

CFG = load_config()
ASSETS = all(Path(CFG['assets'][key]).exists() for key in
             ('geometry_cache', 'leadfield', 'cortex', 'timecourse_cache_dir', 'g1_recipes'))


class SyntheticTests(unittest.TestCase):
    def test_config_shares_and_families(self):
        self.assertEqual(set(CFG['families']), set(FAMILIES))
        self.assertAlmostEqual(sum(CFG['families'].values()), 1.0)
        with self.assertRaises(ValueError):
            load_config(overrides={'families': {'compose_full': 0.9}})

    def test_spectral_process_unit_variance_and_exponent(self):
        rng = np.random.default_rng(0)
        amplitude = aperiodic_amplitude(256, 128.0, 1.5, 0.5)
        series = spectral_process(rng, 4000, amplitude, 256)
        self.assertAlmostEqual(float(series.var(axis=1).mean()), 1.0, delta=0.03)

    def test_alpha_peak_height(self):
        aperiodic = aperiodic_amplitude(256, 128.0, 1.0, 0.5)
        bump = bump_amplitude(256, 128.0, 10.0, 1.5)
        gain = alpha_scale(256, 128.0, aperiodic, bump, 10.0, 6.0)
        index = 20  # 10 Hz at 0.5 Hz resolution
        ratio = (aperiodic[index] ** 2 + (gain * bump[index]) ** 2) / aperiodic[index] ** 2
        self.assertAlmostEqual(10 * np.log10(ratio), 6.0, places=9)

    def test_gabor_respects_ranges(self):
        series, info = gabor(np.random.default_rng(1), 256, 128.0, (2.0, 60.0), (50.0, 500.0))
        self.assertEqual(series.shape, (256,))
        self.assertTrue(2.0 <= info['frequency_hz'] <= 60.0 and 50.0 <= info['duration_ms'] <= 500.0)

    def test_storage_round_trip(self):
        rng = np.random.default_rng(2)
        record = dict(family='compose_full', params=dict(index=3, beta=2.0), residual=dict(seed=5, std=0.1),
                      observability={'eeg': {'total': 0.1}},
                      background=dict(kind='lbo', gain=1.5, coeff=rng.normal(size=(4, 8))),
                      slots=[dict(centre=7, sigma_mm=5.0, source={'source': 'G2'}, indices=np.arange(3),
                                  weights=np.ones(3), timecourse=rng.normal(size=8))],
                      labels={'fs3': rng.normal(size=(5, 8))},
                      sensors={'eeg': dict(clean=rng.normal(size=(2, 8)), noisy=rng.normal(size=(2, 8)))})
        back = unflatten_record(flatten_record(record, CFG['storage']))
        self.assertEqual(back['params'], record['params'])
        np.testing.assert_allclose(back['background']['coeff'], record['background']['coeff'], rtol=1e-6)
        np.testing.assert_array_equal(back['slots'][0]['indices'], np.arange(3))
        self.assertEqual(back['slots'][0]['source'], {'source': 'G2'})

    def test_g1_rejection_is_not_substituted(self):
        from Simulation_Compose.compose import Composer, G1RecipeRejected

        class Failing:
            manifest = {}

            def __len__(self):
                return 10

            def __getitem__(self, i):
                raise ValueError('Sample quality failed: test')

        stub = type('Stub', (), dict(g1=Failing(), cfg=CFG, n_t=256))()
        with self.assertRaises(G1RecipeRejected) as ctx:
            Composer._generate_g1(stub, 7, 3, False)
        self.assertIn('index 3', str(ctx.exception))

    def test_storage_without_labels(self):
        rng = np.random.default_rng(3)
        record = dict(family='compose_full', params={}, residual=dict(seed=1, std=0.0), observability={},
                      background=dict(kind='lbo', gain=1.0, coeff=rng.normal(size=(4, 8))), slots=[],
                      labels={'fs3': rng.normal(size=(5, 8))}, background_fs3_modulated=rng.normal(size=(5, 8)),
                      sensors={'eeg': dict(clean=rng.normal(size=(2, 8)), noisy=rng.normal(size=(2, 8)))})
        full = flatten_record(record, CFG['storage'])
        slim = flatten_record(record, dict(CFG['storage'], store_labels=False))
        self.assertTrue(any(k.startswith('labels/') for k in full))
        self.assertFalse(any(k.startswith('labels/') for k in slim))
        self.assertEqual(set(full) - set(slim), {'labels/fs3', 'labels/background_fs3_modulated'})
        self.assertEqual(unflatten_record(slim)['labels'], {})


@unittest.skipUnless(ASSETS, 'G-Compose caches/assets missing (scripts/prepare_compose_geometry.py, '
                             'prepare_compose_timecourses.py, G1 recipe cache)')
class RealGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from Simulation_Compose.compose import Composer
        cls.composer = Composer(CFG)

    def test_lbo_orthogonality_and_eigenvalues(self):
        from Simulation_Compose import checks
        self.assertTrue(checks.lbo_orthogonality(self.composer.geometry)['passed'])
        self.assertTrue(checks.lbo_eigenvalues(self.composer.geometry)['passed'])

    def test_medial_wall_is_zero(self):
        g = self.composer.geometry
        self.assertEqual(float(np.abs(g.phi[~g.mask]).max()), 0.0)

    def test_background_spectra(self):
        from Simulation_Compose import checks
        result = checks.background_spatial_spectrum(self.composer, 2.5, 40.0, CFG['diagnostics']['spectrum_draws'], 0)
        self.assertTrue(result['passed'], result)
        for exponent in (0.5, 2.0):
            result = checks.background_temporal_spectrum(self.composer, exponent, CFG['diagnostics']['spectrum_draws'],
                                                         CFG['diagnostics']['spectrum_fit_band_hz'], 0)
            self.assertTrue(result['passed'], result)

    def test_footprint_width(self):
        from Simulation_Compose import checks
        result = checks.footprint_width(self.composer, 20.0, 20, 0)
        self.assertTrue(result['passed'], result)

    def test_hierarchy(self):
        from Simulation_Compose import checks
        result = checks.hierarchy(self.composer.geometry)
        self.assertTrue(result['passed'])
        self.assertTrue(all(result['nested'].values()))

    def test_reproducible_reconstructable_forward_consistent(self):
        from Simulation_Compose import checks
        families = FAMILIES
        indices = list(range(len(families)))
        self.assertTrue(checks.reproducibility(self.composer, 9, indices, families)['passed'])
        reconstruction, forward = checks.reconstruction_and_forward(self.composer, 10, indices, families)
        self.assertTrue(reconstruction['passed'], reconstruction)
        self.assertTrue(forward['passed'], forward)

    def test_no_area_weighting_and_ranges(self):
        cfg = self.composer.cfg
        for index in range(6):
            result = self.composer.generate(21, index, family='compose_indep', dense=True)
            record = result['record']
            self.assertLess(record['params']['n_slots'], len(cfg['slots']['n_slots']['probabilities']))
            local = np.zeros_like(result['dense']['local'])
            for slot in record['slots']:
                low, high = cfg['slots']['sigma_mm']
                self.assertTrue(low <= slot['sigma_mm'] <= high)
                centre = int(np.flatnonzero(slot['indices'] == slot['centre'])[0])
                # Peak footprint weight is exactly the sign: no vertex-area factor at generation.
                self.assertAlmostEqual(abs(float(slot['weights'][centre])), 1.0, places=6)
                local[slot['indices']] += slot['weights'][:, None] * slot['timecourse'][None, :]
            np.testing.assert_allclose(local, result['dense']['local'], rtol=0, atol=1e-12)
            if record['params']['R_bl_db'] is not None:
                low, high = cfg['composition']['background_to_local_db']
                self.assertTrue(low <= record['params']['R_bl_db'] <= high)
                self.assertAlmostEqual(record['params']['R_bl_db_sensor_realized'], record['params']['R_bl_db'], places=4)

    def test_family_labels_and_params(self):
        for index, family in enumerate(FAMILIES):
            record = self.composer.generate(33, index, family=family)['record']
            self.assertEqual(record['params']['family'], family)
            for key in ('fs4', 'fs3', 'fs2', 'background_fs3', 'local_fs3'):
                self.assertIn(key, record['labels'])
            self.assertEqual(record['labels']['fs2'].shape, (324, self.composer.n_t))


if __name__ == '__main__':
    unittest.main()
