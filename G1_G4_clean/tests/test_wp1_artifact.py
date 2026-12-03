"""T1.06: artifact residual in ongoing and event samples (mock bank) and the bank's loading guards."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from Simulation_Common import artifact_residual as AR
from Simulation_Common import tasks
from Simulation_Common.roles import Component, loss_target
from wp0 import contract as C


def _src(name, data, role='target_source'):
    return Component(name, role, 'source', data, 'test', 'p', 0, 'relative', 'view0')


class _Bank:
    dataset = 'mock'

    def __init__(self, n_ch, subjects=('sub-x',)):
        rng = np.random.default_rng(5)
        self.w = {s: rng.normal(size=(4, n_ch, 256)) * 20 for s in subjects}

    def has(self, s):
        return s in self.w

    def draw(self, s, rng):
        k = int(rng.integers(4))
        return self.w[s][k].copy(), f'mock:{s}:artifact_w{k}'


class ArtifactTaskTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        A = rng.normal(size=(16, 60))
        self.view = dict(A=A - A.mean(0, keepdims=True), view_id='view0', montage='test_16', subject='sub-x',
                         profile='ongoing')
        self.brain = rng.normal(size=(60, 256))
        self.cfg = copy.deepcopy(tasks.tasks_config())
        self.cfg['artifact_residual']['probability'] = 1.0

    def test_ongoing_artifact_level_and_not_in_target(self):
        for seed in range(4):
            s = tasks.ongoing([_src('bg', self.brain.copy())], view=self.view, rng=np.random.default_rng(seed),
                              sample_id='o', split='calibration', ancestors={}, index=0, version='t', cfg=self.cfg,
                              artifact_bank=_Bank(16))
            art = s.by_role('artifact_residual')
            self.assertEqual(len(art), 1)
            lo, hi = self.cfg['artifact_residual']['rel_db']
            self.assertTrue(lo <= art[0].requested['rel_db'] <= hi)
            self.assertAlmostEqual(art[0].applied['rel_db'], art[0].requested['rel_db'], places=6)
            np.testing.assert_allclose(loss_target(s), self.brain)
            self.assertEqual(s.extra['task_params']['artifact_reason'], 'applied')

    def test_separate_stream_keeps_runs_paired(self):
        cfg0 = copy.deepcopy(self.cfg)
        cfg0.pop('artifact_residual')
        kw = dict(view=self.view, sample_id='o', split='calibration', ancestors={}, index=0, version='t')
        r_on, r_off = np.random.default_rng(9), np.random.default_rng(9)
        on = tasks.ongoing([_src('bg', self.brain.copy())], rng=r_on, cfg=self.cfg, artifact_bank=_Bank(16),
                           artifact_rng=np.random.default_rng(1), **kw)
        off = tasks.ongoing([_src('bg', self.brain.copy())], rng=r_off, cfg=cfg0, **kw)
        self.assertEqual(r_on.random(), r_off.random())            # main stream consumed identically
        art = on.sensor_component(on.by_role('artifact_residual')[0], self.view['A'])
        np.testing.assert_allclose(on.sensor - art, off.sensor, atol=1e-12)

    def test_missing_subject_is_recorded_not_replaced(self):
        s = tasks.ongoing([_src('bg', self.brain.copy())], view=self.view, rng=np.random.default_rng(0),
                          sample_id='o', split='calibration', ancestors={}, index=0, version='t', cfg=self.cfg,
                          artifact_bank=_Bank(16, subjects=('sub-other',)))
        self.assertEqual(s.by_role('artifact_residual'), [])
        self.assertIn('no leak-free', s.extra['task_params']['artifact_reason'])

    def test_probability_zero_and_channel_mismatch(self):
        cfg = copy.deepcopy(self.cfg)
        cfg['artifact_residual']['probability'] = 0.0
        s = tasks.ongoing([_src('bg', self.brain.copy())], view=self.view, rng=np.random.default_rng(0),
                          sample_id='o', split='calibration', ancestors={}, index=0, version='t', cfg=cfg,
                          artifact_bank=_Bank(16))
        self.assertEqual(s.by_role('artifact_residual'), [])
        with self.assertRaises(ValueError):
            tasks.ongoing([_src('bg', self.brain.copy())], view=self.view, rng=np.random.default_rng(0),
                          sample_id='o', split='calibration', ancestors={}, index=0, version='t', cfg=self.cfg,
                          artifact_bank=_Bank(15))

    def test_event_snr_includes_artifact(self):
        ev = np.zeros((60, 256))
        ev[:5, 100:140] = 1.0
        for branch in ('simulated_brain', 'none'):
            s = tasks.event([_src('ev', ev.copy())], [_src('bg', self.brain.copy())], view=self.view,
                            rng=np.random.default_rng(2), sample_id='e', split='calibration', ancestors={}, index=0,
                            version='t', cfg=self.cfg, branch=branch, artifact_bank=_Bank(16))
            p = s.extra['task_params']
            self.assertEqual(p['artifact_reason'], 'applied')
            target = self.view['A'] @ loss_target(s)
            rep = C.snr_report(target, {'all': s.sensor - target})
            self.assertLess(abs(rep['snr_db'] - p['snr_db_requested']), C.SNR_CLOSURE_DB)


class ArtifactBankGuardTest(unittest.TestCase):
    def _bank(self, subject, comp):
        d = tempfile.mkdtemp()
        np.savez(Path(d) / 'gigadb.npz', **{subject: np.zeros((2, 3, 256), np.float32)})
        (Path(d) / 'gigadb.json').write_text(json.dumps(dict(brain_p_max=0.2, alpha_db_max=3.0, subjects=[
            dict(subject=subject, components=[comp])])))
        return d

    def test_guards(self):
        from stats.real import subjects
        cal = subjects('gigadb', splits=('calibration',))[0]
        val = subjects('gigadb', splits=('validation',))[0]
        good = dict(kept=True, p_brain=0.01, alpha_excess_db=-2.0)
        self.assertTrue(AR.ArtifactBank('gigadb', self._bank(cal, good)).has(cal))
        with self.assertRaises(PermissionError):
            AR.ArtifactBank('gigadb', self._bank(val, good))
        with self.assertRaises(ValueError):
            AR.ArtifactBank('gigadb', self._bank(cal, dict(kept=True, p_brain=0.5, alpha_excess_db=-2.0)))


if __name__ == '__main__':
    unittest.main()
