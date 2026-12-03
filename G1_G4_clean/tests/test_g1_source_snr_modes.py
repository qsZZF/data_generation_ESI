"""Active-window source SNR (local and summed) and the smooth whole-cortex background."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from Simulation_G1.geometry import compute_basis, load_basis, save_basis
from Simulation_G1.g1_simulation_core import G1SimulationConfig
from Simulation_G1.quality import assess_sample
from Simulation_G1.training_recipes import (LEVELS, SUMMED_ACTIVE_SNR, WHOLE_CORTEX_SNR, RecipeDataset,
                                            build_recipe_dataset)
from test_spatial_patches import grid_simulator

SEEDS = dict(spatial=1, waveform=2, gain=3, background=4, sensor=5)


class SourceSnrModeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.sim = grid_simulator(15)
        self.basis_path = self.root/'basis.npz'
        save_basis(self.basis_path, compute_basis(self.sim.vertices*self.sim.coord_to_mm, self.sim.faces, n_modes=40))
        self.config = G1SimulationConfig(srate=128, time_window=(0, 2), baseline_duration_s=1, n_patch=1,
            patch_area_mm2=30., component_seeds=SEEDS, source_snr_db=6., source_background_type='spectral_rest',
            source_background_spectral=dict(basis_path=str(self.basis_path), scenario='rest', n_modes=40),
            waveform_params=[('spike', {'latency_s': 1., 'duration_s': .07, 'amplitude': 1.})],
            roi_normalization='rms', source_snr_mode='local_active')

    def region_snr(self, source, meta, background):
        """Recompute the local SNR from exported arrays and the recorded supports."""
        foreground = np.asarray(source, float) - np.asarray(background, float)
        vertices = np.unique(np.concatenate([patch['vertices'] for patch in meta['patches']]))
        area = self.sim.vertex_area_coord2[vertices]
        power = area @ foreground[vertices]**2 / area.sum()
        smooth = np.convolve(power, np.ones(6)/6, mode='same')
        active = smooth >= .1*smooth.max()
        ratio = lambda x: float(area @ np.mean(x[vertices][:, active]**2, axis=1) / area.sum())
        return 10*np.log10(ratio(foreground)/ratio(np.asarray(background, float))), active

    def test_local_snr_is_set_on_the_patch_during_activity(self):
        # Without the smooth global field the exported background is exactly the calibrated one.
        source, meta, background, _ = self.sim._generate_source_components(
            replace(self.config, source_global_background={}))
        self.assertEqual(meta['source_snr_metric'], 'local_active')
        self.assertAlmostEqual(meta['realized_source_snr_db'], 6., places=5)
        snr, active = self.region_snr(source, meta, background)
        self.assertAlmostEqual(snr, 6., places=3)
        # A 70 ms spike is active for a small part of the 2 s epoch.
        self.assertLess(active.mean(), .2)
        self.assertEqual(meta['local_source_snr_region']['active_samples'], int(active.sum()))
        # Whole-mesh power dilutes a small, brief source, so its legacy SNR is far lower for the same mix.
        self.assertLess(meta['local_source_snr_region']['whole_mesh_snr_db'], 6.-15.)

    def test_local_snr_does_not_depend_on_patch_size(self):
        realized = []
        for area in (10., 120.):
            meta = self.sim._generate_source_components(replace(self.config, patch_area_mm2=area))[1]
            realized.append((meta['realized_source_snr_db'], meta['local_source_snr_region']['whole_mesh_snr_db']))
        np.testing.assert_allclose([r[0] for r in realized], 6., atol=1e-5)
        # Under the legacy whole-mesh definition the two patch sizes would get very different backgrounds.
        self.assertGreater(abs(realized[0][1]-realized[1][1]), 5.)

    def test_summed_snr_compares_patch_with_whole_cortex(self):
        summed = replace(self.config, source_snr_mode='summed_active')
        # The main background already uses the summed definition, so no second field by default.
        self.assertIsNone(summed.resolved_global_background())
        source, meta, background, _ = self.sim._generate_source_components(summed)
        self.assertNotIn('source_global_background_metadata', meta)
        self.assertEqual(meta['source_snr_metric'], 'summed_active')
        self.assertAlmostEqual(meta['realized_source_snr_db'], 6., places=5)
        local, active = self.region_snr(source, meta, background)
        foreground = np.asarray(source, float) - np.asarray(background, float)
        cortex = np.flatnonzero(self.sim.cortex_mask)
        area = self.sim.vertex_area_coord2[cortex]
        energy = lambda x: float(area @ np.mean(np.asarray(x, float)[cortex][:, active]**2, axis=1))
        self.assertAlmostEqual(10*np.log10(energy(foreground)/energy(background)), 6., delta=.01)
        # A 30 mm2 patch on the whole mesh: the background is far weaker on the patch than the request.
        region = meta['local_source_snr_region']
        self.assertAlmostEqual(region['local_contrast_db'], local, delta=.01)
        self.assertGreater(region['local_contrast_db'], 6.+10.)
        # The summed ratio is held fixed, so the local contrast now changes with patch size.
        contrast = [self.sim._generate_source_components(replace(summed, patch_area_mm2=area_mm2))[1]
                    for area_mm2 in (10., 120.)]
        np.testing.assert_allclose([m['realized_source_snr_db'] for m in contrast], 6., atol=1e-5)
        self.assertGreater(contrast[0]['local_source_snr_region']['local_contrast_db']
                           - contrast[1]['local_source_snr_region']['local_contrast_db'], 5.)
        # An explicit field is still possible and binds to the same value.
        self.assertEqual(replace(summed, source_global_background=dict(n_modes=4)).resolved_global_background(),
                         dict(snr_db=6., n_modes=4, bound_to_source_snr=True))
        sample = self.sim.generate_sample(summed, compute_diagnostics=False)
        quality = assess_sample(sample, cortex_mask=self.sim.cortex_mask, full_source=True, full_covariance=True)
        self.assertNotEqual(quality['status'], 'failed', quality.get('errors'))

    def test_sensor_snr_uses_true_activity_not_background(self):
        config = replace(self.config, sensor_snr_db=10., source_global_background={})
        self.assertEqual(config.sensor_snr_reference, 'foreground')
        db = lambda signal, noise: 10*np.log10(np.mean(signal**2)/np.mean(noise**2))
        active = lambda x: x[:, np.sqrt(np.mean(x**2, axis=0)) >= np.quantile(np.sqrt(np.mean(x**2, axis=0)), .95)]
        sample = self.sim.generate_sample(config, compute_diagnostics=False)
        fg, noise = sample['foreground_sensor'].astype(float), sample['sensor_noise'].astype(float)
        self.assertGreater(np.mean(sample['background_sensor'].astype(float)**2), 0)
        self.assertAlmostEqual(db(active(fg), noise), 10., delta=.01)
        self.assertAlmostEqual(sample['manifest']['realized_sensor_snr_reference_db'], 10., delta=.01)
        self.assertEqual(sample['manifest']['sensor_snr_reference'], 'foreground')
        quality = assess_sample(sample, cortex_mask=self.sim.cortex_mask, full_source=True, full_covariance=True)
        self.assertNotEqual(quality['status'], 'failed', quality.get('errors'))
        self.assertAlmostEqual(quality['metrics']['selected_sensor_snr_db'], 10., delta=.01)
        # Legacy: the projected background counted as signal, so the true activity sits below the request.
        legacy = self.sim.generate_sample(replace(config, sensor_snr_reference='total'), compute_diagnostics=False)
        clean = legacy['clean_sensor'].astype(float)
        self.assertAlmostEqual(db(active(clean), legacy['sensor_noise'].astype(float)), 10., delta=.01)
        with self.assertRaises(ValueError):
            replace(config, sensor_snr_reference='background').validate_recipe()

    def test_global_mode_is_unchanged(self):
        legacy = replace(self.config, source_snr_mode='global')
        meta = self.sim._generate_source_components(legacy)[1]
        self.assertAlmostEqual(meta['realized_source_snr_db'], 6., places=5)
        self.assertNotIn('local_source_snr_region', meta)

    def test_global_background_binds_to_local_snr_by_default(self):
        settings = self.config.resolved_global_background()
        self.assertEqual(settings, dict(snr_db=6., n_modes=16, bound_to_source_snr=True))
        self.assertIsNone(replace(self.config, source_global_background={}).resolved_global_background())
        self.assertIsNone(replace(self.config, source_snr_mode='global').resolved_global_background())
        self.assertEqual(replace(self.config, source_global_background=dict(snr_db=9.)).resolved_global_background(),
                         dict(snr_db=9., n_modes=16, bound_to_source_snr=False))
        meta = self.sim._generate_source_components(self.config)[1]
        details = meta['source_global_background_metadata']
        self.assertTrue(details['bound_to_source_snr'])
        self.assertAlmostEqual(details['snr_db_realized'], 6., places=6)

    def test_global_background_is_smooth_and_uses_summed_power(self):
        # Unnormalized, so both runs share one export scale and their difference is the global field.
        plain = replace(self.config, normalize_source=False, source_global_background={})
        config = replace(plain, source_global_background=dict(n_modes=6))
        source, meta, background, baseline = self.sim._generate_source_components(config)
        _, _, without, without_baseline = self.sim._generate_source_components(plain)
        # The calibrated local background is unchanged; the difference is the global field.
        self.assertAlmostEqual(meta['realized_source_snr_db'], 6., places=5)
        field = np.asarray(background, float) - np.asarray(without, float)
        self.assertAlmostEqual(meta['source_global_background_metadata']['snr_db_realized'], 6., places=6)
        foreground = np.asarray(source, float) - np.asarray(background, float)
        # SNR = area-summed activated power on the patch / area-summed field power over the cortex.
        _, active = self.region_snr(source, meta, without)
        patch = np.asarray(meta['patches'][0]['vertices'])
        area = self.sim.vertex_area_coord2
        activated = area[patch] @ np.mean(foreground[patch][:, active]**2, axis=1)
        spread = area @ np.mean(field[:, active]**2, axis=1)
        self.assertAlmostEqual(10*np.log10(activated/spread), 6., delta=.05)  # float32 exports
        self.assertGreater(np.abs(np.asarray(baseline, float)-np.asarray(without_baseline, float)).max(), 0)
        # Spatially it lies in the span of the six lowest LBO modes.
        bundle = load_basis(self.basis_path, vertices_mm=self.sim.vertices*self.sim.coord_to_mm, faces=self.sim.faces)
        low = np.asarray(bundle['basis'])[:, :6]
        residual = field - low @ np.linalg.lstsq(low, field, rcond=None)[0]
        self.assertLess(np.linalg.norm(residual)/np.linalg.norm(field), 1e-4)  # float32 export rounding
        # Spread over the whole cortex it is far weaker per vertex than the patch, and QC accepts it.
        self.assertGreater(np.mean(foreground[patch][:, active]**2)/np.mean(field[:, active]**2), 100)
        sample = self.sim.generate_sample(config, compute_diagnostics=False)
        quality = assess_sample(sample, cortex_mask=self.sim.cortex_mask)
        self.assertNotEqual(quality['status'], 'failed', quality.get('errors'))

    def test_invalid_settings_fail(self):
        for changes in (dict(source_snr_mode='peak'),
                        dict(source_snr_db=4.),
                        dict(source_snr_mode='summed_active', source_snr_db=4.),
                        dict(source_global_background=dict(snr_db=10., n_modes=0)),
                        dict(source_global_background=dict(snr_db=10., width=3)),
                        dict(source_global_background=[]),
                        dict(source_global_background=dict(snr_db=10.), source_background_type='pink',
                             source_background_spectral={})):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(self.config, **changes).validate_recipe()
        # The floor applies to the local definition only; legacy global mode keeps its old ranges.
        replace(self.config, source_snr_mode='global', source_snr_db=4.).validate_recipe()
        for mode in ('local_active', 'summed_active'):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                G1SimulationConfig(source_model='lbo', source_snr_mode=mode,
                                   spectral=dict(basis_path=str(self.basis_path))).validate_recipe()

    def test_recipes_use_local_snr_and_global_background(self):
        sim = grid_simulator(25)
        basis = self.root/'recipe_basis.npz'
        save_basis(basis, compute_basis(sim.vertices*sim.coord_to_mm, sim.faces, n_modes=24))
        levels = tuple((name, fraction, counts, (.10, .25), sensor, source, 2.)
                       for name, fraction, counts, areas, sensor, source, spacing in LEVELS)
        with patch('Simulation_G1.training_recipes.LEVELS', levels):
            build_recipe_dataset(sim, self.root/'set', n_supports=20, variants_per_support=10,
                eval_variants_per_support=5, srate=100, duration_s=1, global_background_modes=8,
                source_snr_mode='local_active',
                source_background_spectral=dict(basis_path=str(basis), scenario='rest', n_modes=24))
            build_recipe_dataset(sim, self.root/'summed', n_supports=20, variants_per_support=10,
                eval_variants_per_support=5, srate=100, duration_s=1,
                source_background_spectral=dict(basis_path=str(basis), scenario='rest', n_modes=24))
            build_recipe_dataset(sim, self.root/'off', n_supports=20, variants_per_support=10,
                eval_variants_per_support=5, srate=100, duration_s=1, global_background_modes=0,
                source_snr_mode='global',
                source_background_spectral=dict(basis_path=str(basis), scenario='rest', n_modes=24))
        dataset = RecipeDataset(self.root/'set', sim, split=None)
        enabled = 0
        for index in range(len(dataset)):
            config, row = dataset.recipe(index)
            self.assertEqual(config.source_snr_mode, 'local_active')
            level = next(item for item in LEVELS if item[0] == row['difficulty'])
            if config.source_background_type == 'spectral_rest':
                enabled += 1
                self.assertTrue(level[5][0] <= config.source_snr_db <= level[5][1])
                self.assertGreaterEqual(config.source_snr_db, 5.)
                self.assertEqual(config.source_global_background, {'n_modes': 8})
                self.assertEqual(config.resolved_global_background(),
                                 dict(snr_db=config.source_snr_db, n_modes=8, bound_to_source_snr=True))
            else:
                self.assertIsNone(config.resolved_global_background())
        self.assertGreater(enabled, 0)
        index = next(i for i in range(len(dataset)) if dataset.recipe(i)[0].source_global_background)
        sample = dataset[index]
        self.assertAlmostEqual(sample['manifest']['realized_source_snr_db'], dataset.recipe(index)[0].source_snr_db, places=4)
        # Default: summed_active with the whole-cortex ranges and no second field.
        summed = RecipeDataset(self.root/'summed', sim, split=None)
        enabled = []
        for index in range(len(summed)):
            config, row = summed.recipe(index)
            self.assertEqual(config.source_snr_mode, 'summed_active')
            self.assertIsNone(config.resolved_global_background())
            if config.source_snr_db is not None:
                enabled.append(index)
                low, high = SUMMED_ACTIVE_SNR[row['difficulty']]
                self.assertTrue(low <= config.source_snr_db <= high)
                self.assertEqual(config.source_global_background, {})
        self.assertTrue(enabled)
        sample = summed[enabled[0]]
        self.assertAlmostEqual(sample['manifest']['realized_source_snr_db'], summed.recipe(enabled[0])[0].source_snr_db, places=4)
        self.assertEqual(sample['manifest']['source_snr_metric'], 'summed_active')
        legacy = RecipeDataset(self.root/'off', sim, split=None)
        for index in range(len(legacy)):
            config, row = legacy.recipe(index)
            self.assertEqual(config.source_snr_mode, 'global')
            self.assertIsNone(config.resolved_global_background())
            if config.source_snr_db is not None:
                low, high = WHOLE_CORTEX_SNR[row['difficulty']]
                self.assertTrue(low <= config.source_snr_db <= high)


if __name__ == '__main__':
    unittest.main()
