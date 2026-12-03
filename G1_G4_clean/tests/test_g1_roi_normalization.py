"""Relative patch strength must come from amplitude and patch_gains, not from the waveform family."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from Simulation_G1.g1_simulation_core import (G1ScenarioSampler, G1SimulationConfig,
                                              TimeSeriesGenerator)
from Simulation_G1.training_recipes import LEVELS, RecipeDataset, build_recipe_dataset
from test_spatial_patches import grid_simulator

WAVEFORMS = [('ar', {'freq': 10., 'amplitude': 1.}), ('resting', {'band': 'alpha', 'amplitude': 2.}),
             ('spike', {'latency_s': .5, 'duration_s': .07, 'amplitude': .5})]


class RoiNormalizationTests(unittest.TestCase):
    def setUp(self):
        self.sim = grid_simulator(9)

    def signals(self, **settings):
        config = G1SimulationConfig(srate=256., time_window=(0., 2.), n_patch=3, waveform_params=WAVEFORMS,
            component_seeds=dict(spatial=1, waveform=2, gain=3, background=4, sensor=5), **settings)
        config.validate_recipe()
        ts = TimeSeriesGenerator(256., (0., 2.), np.random.default_rng(0))
        return self.sim._build_roi_signals(config, ts, np.random.default_rng(0), 3)

    def test_rms_mode_sets_each_roi_to_its_amplitude(self):
        legacy = self.signals()
        self.assertGreater(legacy.std(axis=1).max()/legacy.std(axis=1).min(), 30)
        normalized = self.signals(roi_normalization='rms')
        np.testing.assert_allclose(normalized.std(axis=1), [1., 2., .5], rtol=1e-12)
        # Scale only: waveform shape and the spike's pre-onset zeros are preserved.
        np.testing.assert_allclose(normalized/normalized.std(axis=1, keepdims=True),
                                   legacy/legacy.std(axis=1, keepdims=True), atol=1e-9)
        np.testing.assert_array_equal(normalized[2, :64], 0)

    def test_causal_innovations_are_balanced_and_bad_inputs_fail(self):
        causal = self.signals(roi_normalization='rms', connectivity_mode='causal', coupling=.05)
        self.assertLess(causal.std(axis=1).max()/causal.std(axis=1).min(), 10)
        with self.assertRaises(ValueError):
            self.signals(roi_normalization='peak')
        with patch.object(TimeSeriesGenerator, 'waveform', return_value=np.zeros(512)), self.assertRaises(ValueError):
            self.signals(roi_normalization='rms')

    def test_patch_recipes_enable_rms_normalization(self):
        sim = grid_simulator(25)
        levels = tuple((name, fraction, counts, (.10, .25), sensor, source, 2.)
                       for name, fraction, counts, areas, sensor, source, spacing in LEVELS)
        with tempfile.TemporaryDirectory() as temp, patch('Simulation_G1.training_recipes.LEVELS', levels):
            build_recipe_dataset(sim, Path(temp)/'set', n_supports=20, variants_per_support=10,
                                 eval_variants_per_support=5, srate=100, duration_s=1)
            dataset = RecipeDataset(Path(temp)/'set', sim, split=None)
            self.assertEqual({dataset.recipe(i)[0].roi_normalization for i in range(len(dataset))}, {'rms'})

    def test_white_floor_is_relative_and_keeps_the_nominal_slope(self):
        import scipy.signal
        def slope(make):
            spectra = []
            for seed in range(40):
                ts = TimeSeriesGenerator(256., (0., 8.), np.random.default_rng(seed))
                freqs, power = scipy.signal.welch(make(ts), 256., nperseg=512)
                spectra.append(power)
            band = (freqs >= 2) & (freqs <= 40)
            return -np.polyfit(np.log10(freqs[band]), np.log10(np.mean(spectra, axis=0)[band]), 1)[0]
        # As raw power these floors gave fitted exponents of about 0.3-0.5.
        self.assertAlmostEqual(slope(lambda ts: ts.powerlaw_noise(exponent=1.8, white_floor=.1)), 1.8, delta=.1)
        self.assertAlmostEqual(slope(lambda ts: ts.specparam_signal(exponent=1.5, white_floor=.02)), 1.5, delta=.1)
        self.assertAlmostEqual(slope(lambda ts: ts.aperiodic_noise(exponent=1., white_floor=.08, envelope_depth=0)), 1., delta=.15)
        # A larger ratio still flattens the spectrum, and zero is an exact power law.
        self.assertLess(slope(lambda ts: ts.powerlaw_noise(exponent=1.8, white_floor=5.)),
                        slope(lambda ts: ts.powerlaw_noise(exponent=1.8, white_floor=0.))-.3)

    def test_sampled_ersp_carriers_are_not_phase_locked(self):
        phases, waves = [], []
        for seed in range(6):
            kind, params = G1ScenarioSampler(random_seed=seed)._sample_waveform('ersp')
            params = {**params, 'base_frequency_band_Hz': 10., 'modulation': {'type': 'burst', 'latency_s': 1., 'width_s': .4}}
            phases.append(params['base_phase_rad'])
            waves.append(TimeSeriesGenerator(256., (0., 2.), np.random.default_rng(0)).waveform(kind, params)/params['amplitude'])
        self.assertTrue(all(0 <= phase < 2*np.pi for phase in phases))
        self.assertEqual(len(set(phases)), 6)
        self.assertLess(np.abs(np.corrcoef(waves)[np.triu_indices(6, 1)]).min(), .9)


if __name__ == '__main__':
    unittest.main()
