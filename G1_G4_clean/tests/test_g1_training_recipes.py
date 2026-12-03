"""Configuration-only generation, frozen assets and deterministic indexed replay."""
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from Simulation_G1.training_recipes import (RecipeDataset, build_recipe_dataset, generator_identity,
                                           _counts, LEVELS, PROFILES, TEMPORAL_JITTER)
from test_spatial_patches import grid_simulator


class TrainingRecipeTests(unittest.TestCase):
    def test_physical_recipe_keeps_fixed_noise_and_geometry(self):
        amplitude = dict(amplitude_mode='physical', foreground_peak_am=1e-9,
                         leadfield_source_unit='A*m', sensor_units='V', sensor_noise_std=1e-6)
        self.build(amplitude_settings=amplitude, record_observability=True, patch_geometry='legacy_bfs')
        dataset = RecipeDataset(self.root/'set', self.sim, split=None)
        for index in (0, len(dataset)-1):
            config, _ = dataset.recipe(index)
            self.assertEqual(config.patch_geometry, 'legacy_bfs')
            self.assertIsNone(config.sensor_snr_db)
            self.assertFalse(config.normalize_source)
            self.assertIsNone(config.sensor_noise_peak_ratio)
            config.validate_recipe()
        sample = dataset[0]
        source, meta = sample['source_total'], sample['manifest']
        self.assertEqual(meta['amplitude_unit'], 'A*m')
        self.assertIn('observability', meta)
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.sim = grid_simulator(25)
        # Keep many small supports feasible while covering all requested area bands.
        self.levels = tuple((name, fraction, counts, (.10, .25), sensor, source, 2.)
                           for name, fraction, counts, areas, sensor, source, spacing in LEVELS)

    def build(self, name='set', **kwargs):
        with patch('Simulation_G1.training_recipes.LEVELS', self.levels):
            return build_recipe_dataset(self.sim, self.root/name, n_supports=20,
                variants_per_support=10, eval_variants_per_support=5, shard_size=13,
                srate=100, duration_s=1, **kwargs)

    def test_generation_does_not_compute_signals_and_split_grouping_is_fixed(self):
        with patch.object(self.sim, 'generate_source', side_effect=AssertionError('waveform generation')):
            manifest = self.build()
        self.assertEqual(manifest['split_support_counts'], {'train':16,'val':2,'test':2})
        self.assertEqual(manifest['n_samples'], 180)
        self.assertEqual(set(manifest['counts']['spatial_profile']), set(PROFILES))
        dataset = RecipeDataset(self.root/'set', self.sim, split=None)
        seen = {}
        for index in range(len(dataset)):
            config, row = dataset.recipe(index)
            self.assertEqual(len(config.patch_vertices), config.n_patch)
            self.assertIsNotNone(config.component_seeds)
            self.assertNotEqual(config.sensor_noise_type, 'real')
            if row['support_id'] in seen:
                self.assertEqual(row['split'], seen[row['support_id']])
            seen[row['support_id']] = row['split']
        self.assertEqual(len(seen), 20)
        train = RecipeDataset(self.root/'set', self.sim)
        self.assertEqual(len(train), 160)
        self.assertTrue(all(train.recipe(i)[1]['split']=='train' for i in range(len(train))))
        for label in ('val','test'):
            subset=RecipeDataset(self.root/'set',self.sim,split=label)
            self.assertEqual(len(subset),10)
            self.assertTrue(all(subset.recipe(i)[1]['split']==label for i in range(len(subset))))

    def test_short_evaluation_variants_can_include_causal(self):
        from Simulation_G1.training_recipes import _variant
        from Simulation_G1.g1_simulation_core import G1ScenarioSampler
        row = _variant(dict(index=2, support_id='test', split='val',difficulty='hard',seed_vertices=[1,2]),
                       0, {'time_window':[0,2]}, 42, G1ScenarioSampler().waveforms)
        self.assertEqual(row['config']['connectivity_mode'], 'causal')

    def test_build_is_deterministic_and_indexed_replay_is_order_independent(self):
        self.build('one'); self.build('two')
        for path in (self.root/'one').rglob('*'):
            if path.is_file():
                self.assertEqual(path.read_bytes(), (self.root/'two'/path.relative_to(self.root/'one')).read_bytes())
        dataset = RecipeDataset(self.root/'one', self.sim, split=None)
        first = dataset[0]
        dataset[1]
        repeated = dataset[0]
        for key in ('sensor', 'clean_sensor', 'sensor_noise', 'source_foreground', 'source_background', 'source_total',
                    'baseline_sensor', 'noise_covariance'):
            np.testing.assert_array_equal(first[key], repeated[key])
        self.assertEqual(first['manifest'], repeated['manifest'])
        self.assertNotIn('source_psd_summary', first['manifest'])
        self.assertTrue(np.isfinite(first['sensor']).all())
        np.testing.assert_allclose(first['source_foreground']+first['source_background'], first['source_total'])
        for invalid in (-1, len(dataset), True, 1.5):
            with self.assertRaises(IndexError):
                dataset.recipe(invalid)

    def test_temporal_group_shares_design_but_not_realization(self):
        self.build()
        dataset = RecipeDataset(self.root/'set', self.sim, split=None)
        duration = 1.
        for start in range(0, len(dataset), 5):
            rows = [dataset.recipe(i) for i in range(start, start+5)]
            if len({row['temporal_group'] for _, row in rows}) != 1 or len({row['support_index'] for _, row in rows}) != 1:
                continue
            configs = [config for config, _ in rows]
            first = configs[0]
            if start == 0:
                self.assertEqual([c.spatial['mode'] for c in configs], ['static','static','diffuse','contract','pulse'])
                self.assertEqual(first.decay_mm, [0.]*first.n_patch)
            for config in configs[1:]:
                # Shared design: families, connectivity, coupling, background difficulty and geometry seed.
                self.assertEqual([kind for kind, _ in config.waveform_params], [kind for kind, _ in first.waveform_params])
                for name in ('connectivity_mode', 'coupling', 'source_snr_db', 'source_background_type'):
                    self.assertEqual(getattr(config, name), getattr(first, name))
                self.assertEqual(config.component_seeds['spatial'], first.component_seeds['spatial'])
                # Separate realization: stochastic streams differ and parameters are jittered within bounds.
                for stream in ('waveform', 'gain', 'background', 'sensor'):
                    self.assertNotEqual(config.component_seeds[stream], first.component_seeds[stream])
                for (kind, params), (_, reference) in zip(config.waveform_params, first.waveform_params):
                    self.assertNotEqual(params['amplitude'], reference['amplitude'])
                    self.assertLessEqual(abs(np.log(params['amplitude']/reference['amplitude'])), 2*TEMPORAL_JITTER['log_amplitude']+1e-12)
                    if kind == 'spike':
                        self.assertLessEqual(abs(params['latency_s']-reference['latency_s']),
                                             2*TEMPORAL_JITTER['latency_fraction']*duration+1e-12)
                    if kind == 'ersp':
                        self.assertNotEqual(params['base_phase_rad'], reference['base_phase_rad'])
                if first.n_patch > 1 and first.connectivity_mode != 'synchronous':
                    self.assertNotEqual(config.patch_gains, first.patch_gains)
        # Event times stay inside the window after jitter.
        for index in range(len(dataset)):
            for kind, params in dataset.recipe(index)[0].waveform_params:
                times = ([c['latency_s'] for c in params['components']] if kind == 'erp'
                         else [params['latency_s']] if kind == 'spike' else [])
                self.assertTrue(all(.2*duration-1e-12 <= t <= .7*duration+1e-12 for t in times))

    def test_changed_assets_code_and_corrupt_shard_are_rejected(self):
        self.build()
        other = grid_simulator(25)
        other.leadfield[0,0] += 1
        with self.assertRaisesRegex(ValueError,'mesh/leadfield'):
            RecipeDataset(self.root/'set', other)
        with patch('Simulation_G1.training_recipes.generator_identity', return_value={}):
            with self.assertRaisesRegex(ValueError,'version'):
                RecipeDataset(self.root/'set', self.sim)
        dataset = RecipeDataset(self.root/'set', self.sim, split=None)
        path = self.root/'set'/dataset.manifest['shards'][0]['file']
        path.write_text('corrupt',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'checksum'):
            dataset.recipe(0)

    def test_existing_dataset_is_not_overwritten(self):
        self.build()
        before=(self.root/'set/dataset.json').read_bytes()
        with self.assertRaises(FileExistsError):
            self.build()
        self.assertEqual(before,(self.root/'set/dataset.json').read_bytes())

    def test_plan_counts_and_invalid_settings(self):
        self.assertEqual(_counts(25000,[.8,.1,.1]).tolist(), [20000,2500,2500])
        self.assertEqual(20000*32+5000*16,720000)
        with self.assertRaisesRegex(ValueError, 'srate'):
            build_recipe_dataset(self.sim,self.root/'bad',srate=50)
        self.assertFalse((self.root/'bad').exists())

    def test_new_schema_active_snr_and_explicit_legacy_modes(self):
        manifest = self.build('current')
        self.assertEqual(manifest['schema'], 'g1-recipes-v4')
        self.assertEqual(manifest['base_config']['sensor_snr_mode'], 'active_rms')
        for schema in ('g1-recipes-v1', 'g1-recipes-v2', 'g1-recipes-v3'):
            manifest = self.build(schema, sensor_snr_mode='global_rms')
            # Simulate an existing-version manifest while retaining current
            # frozen code identity; readers must respect its stored SNR mode.
            manifest['schema'] = schema
            (self.root/schema/'dataset.json').write_text(json.dumps(manifest), encoding='utf-8')
            self.assertEqual(manifest['base_config']['sensor_snr_mode'], 'global_rms')
            config, _ = RecipeDataset(self.root/schema, self.sim).recipe(0)
            self.assertEqual(config.sensor_snr_mode, 'global_rms')
        self.assertIn('sample_io.py', generator_identity()['files'])


if __name__ == '__main__':
    unittest.main()
