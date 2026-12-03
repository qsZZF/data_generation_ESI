"""Opt-in G1 diversity: unchanged defaults, new spatial options, sampler and recipes."""
from dataclasses import replace
from pathlib import Path
import json
import tempfile
import unittest

import numpy as np
from scipy import sparse

from Simulation_G1 import diversity
from Simulation_G1.g1_simulation_core import G1SimulationConfig, G1SourceSimulator
from Simulation_G1.geometry import compute_basis, save_basis
from Simulation_G1.network_recipes import build_network_recipes
from Simulation_G1.spectral import _settings, generate_coefficients
from Simulation_G1.training_recipes import RecipeDataset


def two_hemisphere_simulator(n=7, spacing=5.):
    """Two disjoint flat grids, standing in for left/right hemispheres."""
    vertices, faces = [], []
    for hemi in range(2):
        offset = hemi*n*n
        vertices += [[100 + spacing*x + hemi*80, 100 + spacing*y, 0] for y in range(n) for x in range(n)]
        for y in range(n-1):
            for x in range(n-1):
                i = offset + y*n + x
                faces += [[i, i+1, i+n], [i+1, i+n+1, i+n]]
    vertices, faces = np.asarray(vertices, float), np.asarray(faces)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    count = len(vertices)
    conn = sparse.coo_matrix((np.ones(len(edges)*2), (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
                             shape=(count, count)).tocsc()
    return G1SourceSimulator(np.random.default_rng(0).normal(size=(4, count)), vertices, faces, conn)


class Fixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.sim = two_hemisphere_simulator()
        coords = self.sim.vertices*self.sim.coord_to_mm
        self.bundle = compute_basis(coords, self.sim.faces, 24)
        save_basis(self.path/'basis.npz', self.bundle)
        centers = ((110, 112), (122, 118), (195, 112), (205, 120))  # two maps per hemisphere
        maps = np.column_stack([np.exp(-np.sum((coords[:, :2]-c)**2, axis=1)/150) for c in centers])
        maps[:, :2] += .6*maps[:, 2:]  # bilateral maps so lateralization has something to move
        self.maps = maps
        np.savez(self.path/'maps.npz', source_prior_weights=maps, source_prior_raw_values=maps,
                 vertices_brainstorm_mm=coords, faces=self.sim.faces)
        from Simulation_G1.geometry import project_maps
        self.coefficients = project_maps(self.bundle, maps)
        self.hemi_modes = self.bundle['component_labels'][np.argmax(np.abs(self.bundle['basis']), axis=0)]

    def coefficients_for(self, settings, seed=3):
        return generate_coefficients(self.bundle, {'scenario': 'rest', **settings}, srate=100, time_window=(0, 2),
                                     baseline_duration_s=1, rng=np.random.default_rng(seed),
                                     network_coefficients=self.coefficients)


class UnchangedDefaultsTests(Fixture):
    def test_neutral_option_values_reproduce_existing_draws(self):
        base = dict(network_indices=[0, 1], network_fraction=.4, alpha_power_ratio=.5, beta_power_ratio=.2)
        reference = self.coefficients_for(base)['foreground']
        for extra in ({'erp_polarity_mode': 'fixed'}, {'network_lateralization': [0., 0.]},
                      {'rhythm_network_indices': [0, 1], 'rhythm_network_fraction': .4}):
            with self.subTest(extra=extra):
                np.testing.assert_array_equal(self.coefficients_for({**base, **extra})['foreground'], reference)


class SpatialOptionTests(Fixture):
    def test_full_lateralization_removes_the_other_hemisphere(self):
        for value, empty in ((1., 1), (-1., 0)):
            out = self.coefficients_for(dict(network_indices=[0], network_fraction=1., alpha_power_ratio=0.,
                                             network_lateralization=[value]))['foreground']
            labels = np.unique(self.bundle['component_labels'])
            self.assertEqual(np.abs(out[self.hemi_modes == labels[empty]]).max(), 0)
            self.assertGreater(np.abs(out[self.hemi_modes != labels[empty]]).max(), 0)

    def test_rhythm_networks_move_alpha_power(self):
        def alpha_share(settings):
            out = self.coefficients_for({'network_indices': [0], 'network_fraction': 0., 'alpha_power_ratio': 4.,
                                         'alpha_width_hz': .5, **settings}, seed=11)['foreground']
            spectrum = np.fft.rfft(out, axis=1)
            band = np.abs(np.fft.rfftfreq(out.shape[1], 1/100) - 10) < 1.5
            direction = self.coefficients[:24, 3]/np.linalg.norm(self.coefficients[:24, 3])
            power = np.abs(spectrum[:, band])**2
            return float(np.sum(np.abs(direction @ spectrum[:, band])**2)/power.sum())
        self.assertGreater(alpha_share({'rhythm_network_indices': [3], 'rhythm_network_fraction': 1.}),
                           5*alpha_share({}))

    def test_invalid_options_are_rejected(self):
        bad = ({'erp_polarity_mode': 'flip'}, {'rhythm_network_fraction': 1.5},
               {'rhythm_network_indices': [1, 1]}, {'network_indices': [0, 1], 'network_lateralization': [.2]},
               {'network_indices': [0], 'network_lateralization': [1.2]}, {'network_lateralization': [.1]})
        for settings in bad:
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                _settings(settings)
        with self.assertRaisesRegex(ValueError, 'outside'):
            self.coefficients_for({'rhythm_network_indices': [9]})
        with self.assertRaisesRegex(ValueError, 'network_coefficients'):
            generate_coefficients(self.bundle, {'rhythm_network_indices': [0]}, srate=100, time_window=(0, 1),
                                  baseline_duration_s=1, rng=np.random.default_rng(0))
        one = compute_basis(self.sim.vertices[:49]*self.sim.coord_to_mm, self.sim.faces[:72], 8)
        with self.assertRaisesRegex(ValueError, 'two-hemisphere'):
            generate_coefficients(one, {'network_indices': [0], 'network_lateralization': [.5]}, srate=100,
                                  time_window=(0, 1), baseline_duration_s=1, rng=np.random.default_rng(0),
                                  network_coefficients=self.coefficients[:8])


class NetworkERPOptionTests(Fixture):
    def config(self, **spectral):
        settings = dict(basis_path=str(self.path/'basis.npz'), network_path=str(self.path/'maps.npz'),
                        scenario='erp', erp_spatial_mode='geodesic', spatial_length_mm=6, erp_local_width_mm=8,
                        event_onset_s=0., erp_latency_s=.15, erp_width_s=.05, erp_component_interval_s=.15,
                        erp_roi_power_ratio=3., network_indices=[0, 1])
        settings.update(spectral)
        return G1SimulationConfig(source_model='lbo_network', srate=100, time_window=(-.2, 1.), random_seed=1,
            normalize_source=False, spectral=settings,
            component_seeds=dict(spatial=10, waveform=20, background=30, gain=40, sensor=50))

    def test_random_polarity_is_reproducible_and_keeps_roi_ratio(self):
        config = self.config(erp_polarity_mode='random')
        one, meta = self.sim._generate_source_components(config)[:2]
        again = self.sim._generate_source_components(config)[0]
        np.testing.assert_array_equal(one, again)
        erp = meta['network_erp']
        self.assertEqual(abs(erp['polarity'][0]), 1)
        self.assertAlmostEqual(erp['roi_power_ratio_realized'], 3., places=5)
        other = replace(config, component_seeds={**config.component_seeds, 'waveform': 21})
        self.assertNotEqual(self.sim._generate_source_components(other)[1]['network_erp']['polarity'], erp['polarity'])
        fixed = self.sim._generate_source_components(self.config())[1]['network_erp']['polarity']
        self.assertEqual(fixed, [1., -.7, 1.]*2)

    def test_lateralized_erp_stays_in_one_hemisphere(self):
        source, meta, background, _ = self.sim._generate_source_components(self.config(network_lateralization=[1., 1.]))
        foreground = source - background
        labels = self.bundle['component_labels']
        second = labels == np.unique(labels)[1]
        self.assertLess(np.abs(foreground[second]).max(), 1e-6*np.abs(foreground).max())
        self.assertEqual(meta['network_erp']['network_lateralization'], [1., 1.])


class SamplerTests(unittest.TestCase):
    def test_draws_are_deterministic_and_in_range(self):
        ranges = diversity.resolve_ranges()
        for seed in range(30):
            group = diversity.sample_group(np.random.default_rng(seed), 15)
            self.assertEqual(group, diversity.sample_group(np.random.default_rng(seed), 15))
            low, high = ranges['n_networks']
            self.assertTrue(low <= len(group['network_indices']) <= high)
            self.assertEqual(len(set(group['network_indices'])), len(group['network_indices']))
            self.assertLessEqual(group['n_erp_networks'], len(group['network_indices']))
            self.assertTrue(12 <= group['spatial_length_mm'] <= 48)
            variant = diversity.sample_variant(np.random.default_rng(seed))
            self.assertTrue(8 <= variant['alpha_hz'] <= 12.5 and 1 <= variant['temporal_exponent'] <= 2)
            for preset in ('rest_calibrated', 'rest_lbo', 'erp_network'):
                spectral = diversity.spectral_overrides(preset, group, variant)
                _settings(spectral)
                if preset == 'rest_lbo':
                    self.assertFalse({'network_indices', 'rhythm_network_indices', 'network_lateralization'} & set(spectral))
                if preset == 'erp_network':
                    self.assertEqual(spectral['network_indices'], group['network_indices'][:group['n_erp_networks']])
                    self.assertEqual(spectral['erp_polarity_mode'], 'random')

    def test_config_helper_shares_group_choices(self):
        with tempfile.TemporaryDirectory() as root:
            library = Path(root)/diversity.LIBRARIES['neuro_motifs']
            library.parent.mkdir(parents=True)
            np.savez(library, source_prior_weights=np.ones((4, 15)))
            one = diversity.make_diverse_g1_config('rest_calibrated', seed=1, group_seed=7, resource_root=root)
            two = diversity.make_diverse_g1_config('erp_network', seed=2, group_seed=7, resource_root=root)
            self.assertEqual(one.random_seed, 1)
            self.assertEqual(two.spectral['network_indices'], one.spectral['network_indices'][:len(two.spectral['network_indices'])])
            self.assertNotEqual(one.spectral['temporal_exponent'], two.spectral['temporal_exponent'])
            pinned = diversity.make_diverse_g1_config('rest_calibrated', seed=1, group_seed=7, resource_root=root,
                                                      spectral={'alpha_hz': 9.})
            self.assertEqual(pinned.spectral['alpha_hz'], 9.)

    def test_range_validation(self):
        for ranges in ({'unknown': 1}, {'alpha_hz': ('normal', 8, 12)}, {'n_networks': (0, 2)},
                       {'beta_probability': 1.5}, {'lateralization': ('uniform', -2, 1)}, {'spatial_length_mm': ('log', 0, 5)}):
            with self.subTest(ranges=ranges), self.assertRaises(ValueError):
                diversity.resolve_ranges(ranges)
        with self.assertRaises(ValueError):
            diversity.sample_group(np.random.default_rng(0), 0)


class DiverseRecipeTests(Fixture):
    def build(self, name='recipes', **kwargs):
        options = dict(n_groups=3, variants_per_group=2, split_fractions=(1/3, 1/3, 1/3), presets=('rest_calibrated', 'erp_network'),
                       config_overrides=dict(spectral=dict(basis_path=str(self.path/'basis.npz'), network_path=str(self.path/'maps.npz'), n_modes=24)),
                       diversity='broad', diversity_ranges=dict(spatial_length_mm=('log', 4., 10.), erp_local_width_mm=('uniform', 6., 10.),
                                                                erp_latency_s=('uniform', .06, .2), erp_component_interval_s=('uniform', .1, .2)))
        options.update(kwargs)
        return build_network_recipes(self.path/name, self.sim, **options)

    def test_group_choices_variant_spectra_and_replay(self):
        manifest = self.build()
        self.assertEqual(manifest['diversity']['mode'], 'broad')
        dataset = RecipeDataset(self.path/'recipes', self.sim, split=None)
        groups = {}
        for index in range(len(dataset)):
            config, row = dataset.recipe(index)
            groups.setdefault(row['support_id'], []).append((config, row))
        exponents = set()
        for rows in groups.values():
            self.assertEqual(len({r['split'] for _, r in rows}), 1)
            self.assertEqual(len({c.spectral['spatial_length_mm'] for c, _ in rows}), 1)
            rest = [c.spectral['network_indices'] for c, r in rows if r['preset'] == 'rest_calibrated']
            erp = [c.spectral['network_indices'] for c, r in rows if r['preset'] == 'erp_network']
            self.assertEqual(len({tuple(n) for n in rest}), 1)
            self.assertTrue(all(n == rest[0][:len(n)] for n in erp))
            exponents.update(c.spectral['temporal_exponent'] for c, _ in rows)
        self.assertEqual(len(exponents), len(dataset))
        for index in range(len(dataset)):
            sample = dataset[index]
            self.assertTrue(np.isfinite(sample['sensor']).all())
        np.testing.assert_array_equal(dataset[2]['sensor'], dataset[2]['sensor'])

    def test_deterministic_and_rejects_bad_options(self):
        self.build('one')
        self.build('two')
        self.assertEqual((self.path/'one/recipes-00000.jsonl').read_bytes(), (self.path/'two/recipes-00000.jsonl').read_bytes())
        rows = [json.loads(line) for line in (self.path/'one/recipes-00000.jsonl').read_text().splitlines()]
        self.assertTrue(all(r['config']['spectral']['n_modes'] == 24 for r in rows))
        for kwargs in ({'diversity': 'wide'}, {'diversity': None}, {'network_library': 'unknown'}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.build('bad', **kwargs)
        self.assertFalse((self.path/'bad').exists())


if __name__ == '__main__':
    unittest.main()
