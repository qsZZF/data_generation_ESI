"""T1.05: baselines produced by the task paths (tasks.ongoing / tasks.event / evoked.generate) and the generator
pairings (G-Compose sibling realization, G1 joint background)."""
import copy
import unittest
from pathlib import Path

import numpy as np

from Simulation_Common import adapters
from Simulation_Common import baseline as B
from Simulation_Common import tasks
from Simulation_Common.roles import Component, RoleError

N_CH, N_V, N_T = 16, 40, 256


def _src(name, rng):
    return Component(name, 'target_source', 'source', rng.normal(size=(N_V, N_T)), 'test', 'p', 0, 'relative', 'v')


class _Bank:
    def __init__(self, subject, n=6, seed=0):
        rng = np.random.default_rng(seed)
        self.windows = {subject: rng.normal(size=(n, N_CH, N_T))}
        self.dataset = 'test'

    def has(self, subject):
        return subject in self.windows

    def draw(self, subject, rng):
        k = int(rng.integers(len(self.windows[subject])))
        return self.windows[subject][k], f'test:{subject}:w{k}'


def _cfg():
    cfg = copy.deepcopy(tasks.tasks_config())
    cfg['artifact_residual'] = dict(cfg['artifact_residual'], probability=1.0)
    return cfg


class TaskBaselineTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        A = rng.normal(size=(N_CH, N_V))
        self.view = dict(A=A - A.mean(0, keepdims=True), view_id='v', montage='test', subject='s1', profile='p')
        self.bank = _Bank('s1')
        self.art = _Bank('s1', seed=1)

    def _kw(self, **extra):
        return dict(view=self.view, sample_id='x', split='calibration', ancestors={}, index=0, version='t', **extra)

    def test_ongoing_window_unchanged_and_data_covariance(self):
        cfg = _cfg()
        make = lambda: [_src('compose_background', np.random.default_rng(1)), _src('compose_local', np.random.default_rng(2))]
        plain = tasks.ongoing(make(), rng=np.random.default_rng(7), cfg=cfg, artifact_bank=self.art, **self._kw())
        base = [_src('compose_background', np.random.default_rng(11)), _src('compose_local', np.random.default_rng(12))]
        s = tasks.ongoing(make(), rng=np.random.default_rng(7), cfg=cfg, artifact_bank=self.art, baseline_sources=base,
                          baseline_rng=np.random.default_rng(8), covariance='oas', **self._kw())
        np.testing.assert_array_equal(s.sensor, plain.sensor)                       # window untouched
        b = s.extra['baseline']
        self.assertEqual(b['pairing'], 'sibling_realization')
        self.assertEqual(sorted(c['component_id'] for c in b['components']),
                         sorted(c.component_id for c in s.components))              # every mechanism, same ids
        win_art = next(c for c in s.components if c.role == 'artifact_residual')
        base_art = next(c for c in b['components'] if c['role'] == 'artifact_residual')
        self.assertNotEqual(base_art['parent_record_id'], win_art.parent_record_id)  # a different window
        self.assertAlmostEqual(base_art['gain'], win_art.gain)
        self.assertEqual(s.extra['covariance']['covariance_role'], 'data')
        with self.assertRaises(RoleError):                                          # a target component left out
            tasks.ongoing(make(), rng=np.random.default_rng(7), cfg=cfg, artifact_bank=self.art,
                          baseline_sources=base[:1], baseline_rng=np.random.default_rng(8), **self._kw())
        s = tasks.ongoing(make(), rng=np.random.default_rng(7), cfg=cfg, artifact_bank=self.art,  # independent draw
                          baseline_sources=base, baseline_rng=np.random.default_rng(8),
                          baseline_pairing='fresh_realization', **self._kw())
        self.assertEqual((s.extra['baseline']['pairing'], s.extra['baseline']['guard_s']), ('fresh_realization', None))
        with self.assertRaises(RoleError):                       # an independent draw has no shared time axis
            B.attach_baseline(s, [], self.view['A'], intervals=B.SIBLING_INTERVALS, pairing='fresh_realization')

    def test_event_branches(self):
        cfg = _cfg()
        for branch in ('simulated_brain', 'measured_sensor_donor', 'none'):
            def parts():
                t = _src('compose_local', np.random.default_rng(3))
                t.data[:, :200] = 0.0
                n = _src('compose_background', np.random.default_rng(4))
                n.role = 'simulated_brain_nuisance'
                return [t], [n]
            kw = self._kw(donor_bank=self.bank, branch=branch, cfg=cfg, artifact_bank=self.art)
            plain = tasks.event(*parts(), rng=np.random.default_rng(5), **kw)
            nuis = [_src('compose_background', np.random.default_rng(9))]
            s = tasks.event(*parts(), rng=np.random.default_rng(5), baseline_nuisance=nuis,
                            baseline_rng=np.random.default_rng(6), covariance='oas', **kw)
            np.testing.assert_array_equal(s.sensor, plain.sensor)
            b = s.extra['baseline']
            self.assertFalse(any(c['role'] == 'target_source' for c in b['components']))
            window = {c.component_id: c for c in s.components if c.role != 'target_source'}
            self.assertEqual(sorted(window), sorted(c['component_id'] for c in b['components']))
            for c in b['components']:
                self.assertAlmostEqual(c['gain'], window[c['component_id']].gain, places=12)
            if branch == 'measured_sensor_donor':
                donor = next(c for c in b['components'] if c['component_id'] == 'donor')
                self.assertNotEqual(donor['parent_record_id'], window['donor'].parent_record_id)
            self.assertEqual(s.extra['covariance']['covariance_role'], 'noise')

    def test_waiver_and_locked_rules(self):
        cfg = _cfg()
        t = _src('compose_local', np.random.default_rng(3))
        s = tasks.event([t], [], rng=np.random.default_rng(5), branch='none', cfg=cfg, **self._kw())
        inst = [tasks.baseline_sensor_component(c, np.random.default_rng(1), self.view) for c in s.components
                if c.domain == 'sensor']
        with self.assertRaises(RoleError):                       # waiver outside the G1 pairing
            B.attach_baseline(s, inst, self.view['A'], intervals=B.G1_INTERVALS, guard_waiver='x')
        with self.assertRaises(RoleError):                       # G1 intervals without a waiver: no guard
            B.attach_baseline(s, inst, self.view['A'], intervals=B.G1_INTERVALS, pairing='g1_joint_background')
        with self.assertRaises(RoleError):                       # no time axis only for an independent draw
            B.attach_baseline(s, inst, self.view['A'], intervals=None)
        with self.assertRaises(RoleError):                       # only brain nuisance can be event-locked
            B.attach_baseline(s, inst, self.view['A'], intervals=B.SIBLING_INTERVALS,
                              event_locked=('instrument_white',))
        B.attach_baseline(s, inst, self.view['A'], intervals=B.G1_INTERVALS, pairing='g1_joint_background',
                          guard_waiver=B.G1_GUARD_WAIVER)


class SiblingCheckTest(unittest.TestCase):
    def _out(self, **slot):
        base = dict(centre=5, indices=np.arange(4), weights=np.ones(4), sigma0_mm=10.0, sigma_mm=12.0, rho=-0.5,
                    sigma_eps=0.3, freq_v=0.4, shape=dict(kind='lobes', lobe_centres=[5, 9]), sign=1.0, gain=0.2, gain_stratum=1,
                    source=dict(source='G4', recording=1, region=2, start_sample=10), dominant_hz=10.0)
        base.update(slot)
        return dict(record=dict(params=dict(beta=1.0, R_bl_db=5.0, R_bl_db_source=7.0, seconds=0.1), slots=[base]),
                    dense={})

    def test_coupled_footprint_is_realized(self):
        a = self._out()
        adapters.compose_sibling_check(a, self._out(indices=np.arange(6), weights=np.ones(6), sigma_mm=14.0,
                                                    shape=dict(kind='lobes', lobe_centres=[5, 12]),
                                                    dominant_hz=8.0, source=dict(source='G4', recording=1, region=2,
                                                                                 start_sample=90)))
        with self.assertRaises(ValueError):                                     # the shape kind is drawn
            adapters.compose_sibling_check(a, self._out(shape=dict(kind='anisotropic', lobe_centres=[5, 9])))
        with self.assertRaises(ValueError):                                     # uncoupled: footprint is drawn
            adapters.compose_sibling_check(self._out(rho=None), self._out(rho=None, sigma_mm=14.0))
        for change in (dict(centre=6), dict(sigma0_mm=11.0), dict(sigma_eps=0.4), dict(freq_v=0.5),
                       dict(source=dict(source='G4', recording=2, region=2))):
            with self.assertRaises(ValueError):
                adapters.compose_sibling_check(a, self._out(**change))
        b = self._out()
        b['record']['params']['beta'] = 1.1
        with self.assertRaises(ValueError):
            adapters.compose_sibling_check(a, b)
        b = self._out()
        b['record']['params']['R_bl_db_source'] = 9.0                         # realized: allowed
        adapters.compose_sibling_check(a, b)


try:
    from Simulation_Common import evoked as E
    from Simulation_Compose.config import load_config
    _CFG = load_config()
    ASSETS = all(Path(_CFG['assets'][k]).exists() for k in ('geometry_cache', 'leadfield', 'cortex')) and \
        (E.EPOCH_BANK_DIR / 'ds000117.npz').exists()
except Exception:
    ASSETS = False


@unittest.skipUnless(ASSETS, 'G-Compose geometry or the ds000117 epoch bank missing')
class GeneratorBaselineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from Simulation_Compose.compose import Composer
        from wp0.sim_preprocess import view_operator
        cls.comp = Composer(_CFG)
        cls.bank = E.EpochBank()
        s = cls.bank.subjects[0]
        A, _ = view_operator('ds000117', s)
        cls.view = dict(A=A, view_id=f'ds000117:{s}', montage='ds000117', subject=s, profile='evoked_avg')

    def test_evoked_baseline_is_averaged_over_the_same_n(self):
        for route in ('donor_epoch_mean', 'simulated_trials', 'sensor_colored'):
            kw = dict(sample_id='t', split='calibration', ancestors={}, index=0, version='t', epoch_bank=self.bank,
                      route=route, n_trials=60)
            plain, _ = E.generate(np.random.default_rng(3), self.comp, self.view, **kw)
            s, trials = E.generate(np.random.default_rng(3), self.comp, self.view,
                                   baseline_rng=np.random.default_rng(4), covariance='oas', **kw)
            np.testing.assert_array_equal(s.sensor, plain.sensor)
            b = s.extra['baseline']
            self.assertEqual((b['n_trials'], b['pairing'], b['event_locked_excluded']),
                             (60, 'averaged_trials', ['pre_event_overlap']))
            self.assertFalse(any(c['role'] in ('target_source',) for c in b['components']))
            # averaged like the window: its power is that of the window's non-target average, not of one trial
            A = self.view['A']
            noise = sum(s.sensor_component(c, A) for c in s.components
                        if c.role != 'target_source' and c.component_id != 'pre_event_overlap')
            ratio = np.mean(b['sensor'] ** 2) / np.mean(noise ** 2)
            self.assertTrue(0.5 < ratio < 2.0, (route, ratio))
            if route == 'donor_epoch_mean':
                self.assertFalse(set(b['trials']['epoch_indices']) & set(s.extra['task_params']['epoch_indices']))
            self.assertEqual(s.extra['covariance']['covariance_role'], 'noise')

    def test_g1_fresh_realization_changes_only_random_streams(self):
        from wp1.ongoing_sims import g1_ongoing_indices
        ds = self.comp.g1
        eligible = g1_ongoing_indices()
        with_bg = next(i for i in eligible if ds.recipe(i)[0].source_background_type is not None)
        without = next(i for i in eligible if ds.recipe(i)[0].source_background_type is None)
        ref = ds[with_bg]
        fresh, detail = adapters.g1_fresh_realization(ds, with_bg, ref)
        self.assertEqual(detail['streams_changed'], ['waveform', 'background', 'sensor'])
        self.assertFalse(np.array_equal(fresh['source_foreground'], ref['source_foreground']))   # new realization
        support = lambda x: np.flatnonzero(np.abs(x['source_foreground']).sum(1))
        np.testing.assert_array_equal(support(fresh), support(ref))                              # same patches
        again, _ = adapters.g1_fresh_realization(ds, with_bg, ref)                               # reproducible
        np.testing.assert_array_equal(again['source_total'], fresh['source_total'])
        with self.assertRaises(ValueError):                                                      # refused (owner)
            adapters.g1_fresh_realization(ds, without, ds[without])
        tampered = copy.deepcopy(ref)
        tampered['manifest']['sensor_snr_db'] = 99.0                                              # a drawn field
        with self.assertRaises(ValueError):
            adapters.g1_fresh_realization(ds, with_bg, tampered)

    def test_g1_replay_with_baseline_is_output_neutral(self):
        ds = self.comp.g1
        ref = ds[3]
        sample, base = adapters.g1_replay_with_baseline(ds, 3)
        for k, v in ref.items():
            if isinstance(v, np.ndarray):
                np.testing.assert_array_equal(sample[k], v)
        self.assertEqual(base.shape, ref['source_total'].shape)
        self.assertGreater(np.abs(base).max(), 0)

    def test_compose_sibling_matches_drawn_parameters(self):
        from Simulation_Compose.compose import Composer
        sib_cfg = copy.deepcopy(_CFG)
        sib_cfg['sampling']['duration_s'] = B.SIBLING_DURATION_S
        sibling = Composer(sib_cfg, load_g1=False)
        for family in ('compose_full', 'irregular_local'):
            out = self.comp.generate(7, 1, family=family, dense=True)
            sib = sibling.generate(7, 1, family=family, dense=True)
            comps = adapters.compose_baseline_components(out, sib, 'ongoing', projection_id='v', version='t',
                                                         parent='p', seed=1)
            window = adapters.compose_components(out, 'ongoing', projection_id='v', version='t', parent='p', seed=1)
            self.assertEqual([c.component_id for c in comps], [c.component_id for c in window])
            self.assertTrue(all(c.data.shape == (w.data.shape[0], 256) for c, w in zip(comps, window)))


if __name__ == '__main__':
    unittest.main()
