"""Split ancestry of shared noise streams and non-periodic NMM resampling."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.signal import resample

from Simulation_G2.g2_simulation_core import prepare_nmm_clip
from Simulation_G2.nmm_bank import initialize_bank, noise_stream_ids, parent_group_ids, save_bank_sample
from Simulation_G2.period_index import build_period_index
from Simulation_G3.g3_tvb_core import TVBSourceGenerator


def _entry(seed, model_class='JansenRit'):
    return dict(manifest=dict(random_seed=seed, model={'class': model_class}))


class NoiseStreamIdentityTests(unittest.TestCase):
    def test_identity_uses_seed_and_model_only(self):
        self.assertEqual(noise_stream_ids(_entry(7)), noise_stream_ids(_entry(7)))
        self.assertNotEqual(noise_stream_ids(_entry(7)), noise_stream_ids(_entry(8)))
        self.assertNotEqual(noise_stream_ids(_entry(7)), noise_stream_ids(_entry(7, 'DualTimescaleJansenRit')))

    def test_provenance_seed_is_a_fallback(self):
        entry = dict(manifest={}, provenance=dict(config=dict(random_seed=7)))
        self.assertEqual(noise_stream_ids(entry), ['noise_stream:unspecified:7'])

    def test_unknown_seed_declares_no_shared_stream(self):
        for seed in (None, True, -1, 1.5):
            self.assertEqual(noise_stream_ids(_entry(seed)), [])

    def test_old_period_parent_identity_is_unchanged(self):
        entry = {**_entry(7), 'simulation_group_id': 'a' * 64}
        self.assertEqual(parent_group_ids(entry), ['a' * 64])


class SameSeedSplitTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.bank = self.root / 'bank'
        initialize_bank(self.bank, atlas_id='test', n_regions=3, projection_sha256='a' * 64)
        rng = np.random.default_rng(0)
        self.count = 30
        for seed in range(self.count):
            for name, kind, active, gain in (('rest', 'resting_jr', [], 3.25), ('spike', 'spike_jr', [1], 3.6)):
                config = dict(signal_type=kind, active_regions=active, jr_active_A=gain, random_seed=seed, sample_id='x')
                manifest = dict(output_srate_hz=500., signal_type=kind, active_regions=active, normalize=False,
                                random_seed=seed, source_unit='mV_PSP', model={'class': 'JansenRit'})
                save_bank_sample(self.bank, f'{name}_{seed}', rng.normal(size=(3, 100)).astype(np.float32),
                                 np.arange(100) * 2., manifest, dict(config=config))

    def test_same_seed_presets_keep_distinct_groups_but_share_one_split(self):
        result = build_period_index([self.bank], self.root / 'index', period_s=.1, seed=1)
        samples = json.loads((self.bank / 'bank.json').read_text())['samples']
        splits = result['parent_splits']
        self.assertEqual(len({entry['simulation_group_id'] for entry in samples.values()}), 2 * self.count)
        for seed in range(self.count):
            rest, spike = samples[f'rest_{seed}'], samples[f'spike_{seed}']
            self.assertEqual(splits[rest['simulation_group_id']], splits[spike['simulation_group_id']])
        self.assertEqual({'train', 'val', 'test'}, set(splits.values()))


class NonPeriodicResamplingTests(unittest.TestCase):
    @staticmethod
    def ramp(n):
        # Endpoints differ strongly, as a PSP window ending inside a spike does.
        return np.linspace(0., 10., n)[None, :]

    def test_tvb_resampling_does_not_ring_on_a_ramp(self):
        times = np.arange(2000) * .5
        signal = self.ramp(2000)
        output_time, output = TVBSourceGenerator._resample(times, signal, 500)
        expected = np.interp(output_time, times, signal[0])
        fft_error = np.max(np.abs(resample(signal, 500, axis=1)[0] - expected))
        self.assertLess(np.max(np.abs(output[0] - expected)), 0.02)
        self.assertGreater(fft_error, 1.)

    def test_tvb_equal_rate_returns_an_independent_copy(self):
        times, signal = np.arange(100) * 2., self.ramp(100)
        _, output = TVBSourceGenerator._resample(times, signal, 500)
        np.testing.assert_array_equal(output, signal)
        self.assertFalse(np.shares_memory(output, signal))

    def test_tvb_interior_frequency_is_preserved(self):
        times = np.arange(4000) * .5
        signal = np.sin(2 * np.pi * 10 * times / 1000)[None, :]
        output_time, output = TVBSourceGenerator._resample(times, signal, 500)
        expected = np.sin(2 * np.pi * 10 * output_time / 1000)
        np.testing.assert_allclose(output[0][50:-50], expected[50:-50], atol=1e-3)

    def test_legacy_clip_does_not_ring_on_a_ramp(self):
        clip = self.ramp(500)
        output = prepare_nmm_clip(clip, 256, (0, 1))
        expected = np.interp(np.arange(256) / 256, np.arange(500) / 500, clip[0])
        self.assertEqual(output.shape, (1, 256))
        self.assertLess(np.max(np.abs(output[0] - expected)), 0.05)


if __name__ == '__main__':
    unittest.main()
