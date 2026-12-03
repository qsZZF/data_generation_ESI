"""#16 look tooling (synthetic data only; no validation value is read)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


def _rows(n, views, rng, shift=0.0):
    out = []
    for i in range(n):
        out.append(dict(view=views[i % len(views)], index=i, snr_db=float(rng.uniform(-15, 15)),
                        erd_depth=float(rng.uniform(0, 0.9)), ipsi_ratio=float(rng.uniform(0, 1)),
                        stats=dict(mu_erd_contra=float(rng.normal(0.3 + shift, 0.2)),
                                   mu_lateralization=float(rng.normal(0.1, 0.2)),
                                   mu_erd_ipsi=float(rng.normal(0.2, 0.2)), beta_erd_contra=float(rng.normal(0.2, 0.2)),
                                   beta_lateralization=float(rng.normal(0.0, 0.2)),
                                   mu_onset_ms=float(rng.normal(300, 40)))))
    return out


class EventLookTest(unittest.TestCase):
    def test_score_fixed(self):
        from wp2 import t214_event_gate as T
        rng = np.random.default_rng(1)
        rows = _rows(3000, ['c1', 'c2'], rng)
        real = {f'v{i}': {k: [float(rng.normal(0.3, 0.2))] * 4 for k in T.CORE['eegmmidb'] + T.REPORT['eegmmidb']}
                for i in range(18)}
        ranges = {'snr_db': [-15.0, 15.0], 'erd_depth': [0.0, 0.9], 'ipsi_ratio': [0.0, 1.0]}
        res = T.score_fixed(rows, real, 'eegmmidb', ranges)
        self.assertEqual(res['n_rows'], 3000)
        r = res['statistics']['mu_erd_contra']
        self.assertEqual((r['n'], r['need']), (18, 15))
        x = np.median([v['mu_erd_contra'][0] for v in real.values()])
        sim = np.median([q['stats']['mu_erd_contra'] for q in rows])
        self.assertAlmostEqual(r['position'], abs(x - sim) / T.scale('eegmmidb')['mu_erd_contra'], places=9)
        self.assertEqual(r['cls'], 'signal')
        self.assertIsNone(res['statistics']['mu_onset_ms']['pass'])

    def test_kfold_never_uses_held_out_views(self):
        from wp2 import t214_event_gate as T
        rng = np.random.default_rng(2)
        subs = [f's{i:02d}' for i in range(20)]
        rows = _rows(4000, subs[:12], rng)                   # 12 'calibration' views, 8 subjects without views
        real = {s: {k: list(rng.normal(0.3, 0.2, 4)) for k in T.CORE['eegmmidb'] + T.REPORT['eegmmidb']} for s in subs}
        seen = []
        orig = T.select

        def spy(train, rtrain, dataset):
            seen.append({r['view'] for r in train})
            return orig(train, rtrain, dataset)

        with mock.patch.object(T, 'select', spy):
            res = T.kfold(rows, real, 'eegmmidb', k=5)
        for fold, views in zip(res['folds'], seen):
            self.assertFalse(set(fold['held_out']) & views)
        self.assertEqual(res['statistics']['mu_erd_contra']['n'], 20)

    def test_non_evaluable_subjects_are_excluded(self):
        """2026-12-03 (after look 5): a subject without a finite value is left out of n, need, position and coverage
        (score_fixed, kfold, loso, in_sample) and listed; scores equal those without the subject."""
        from wp2 import t214_event_gate as T
        stats = T.CORE['eegmmidb'] + T.REPORT['eegmmidb']
        rng = np.random.default_rng(3)
        subs = [f's{i:02d}' for i in range(18)]
        rows = _rows(3000, ['c1', 'c2'], rng)
        good = {s: {k: list(rng.normal(0.3, 0.2, 4)) for k in stats} for s in subs}
        empty = {'x1': {k: [float('nan')] * 4 for k in stats}, 'x2': {k: [] for k in stats}}
        partial = dict(good, s00={k: [float('nan')] + good['s00'][k][1:] for k in stats})
        ranges = {'snr_db': [-15.0, 15.0], 'erd_depth': [0.0, 0.9], 'ipsi_ratio': [0.0, 1.0]}
        ref = T.score_fixed(rows, partial, 'eegmmidb', ranges)['statistics']['mu_erd_contra']
        got = T.score_fixed(rows, dict(partial, **empty), 'eegmmidb', ranges)['statistics']['mu_erd_contra']
        self.assertTrue(np.isfinite(got['position']))
        self.assertEqual((got['n'], got['need'], got['excluded_non_evaluable']), (18, 15, ['x1', 'x2']))
        for key in ('position', 'covered', 'real_median', 'width'):
            self.assertEqual(got[key], ref[key])
        self.assertEqual(T.subject_value([float('nan'), 1.0, 3.0]), 2.0)
        self.assertTrue(np.isnan(T.subject_value([])))
        ins = T.in_sample(rows, dict(partial, **empty), ranges, 'eegmmidb')['statistics']['mu_erd_contra']
        self.assertEqual((ins['n'], ins['excluded_non_evaluable']), (18, ['x1', 'x2']))
        kf = T.kfold(rows, dict(good, **empty), 'eegmmidb', k=5)['statistics']['mu_erd_contra']
        self.assertTrue(np.isfinite(kf['position']))
        self.assertEqual((kf['n'], kf['excluded_non_evaluable']), (18, ['x1', 'x2']))

    def test_loso_excludes_non_evaluable_subjects(self):
        from wp2 import t214_event_gate as T
        stats = T.CORE['eegmmidb'] + T.REPORT['eegmmidb']
        rng = np.random.default_rng(4)
        subs = [f'v{i}' for i in range(5)]
        rows = _rows(6000, subs, rng)
        real = {s: {k: list(rng.normal(0.3, 0.2, 4)) for k in stats} for s in subs}
        real['v4'] = {k: [float('nan')] * 4 for k in stats}
        res = T.loso(rows, real, 'eegmmidb')
        r = res['statistics']['mu_erd_contra']
        self.assertTrue(np.isfinite(r['position']))
        self.assertEqual((r['n'], r['excluded_non_evaluable']), (4, ['v4']))
        self.assertNotIn('v4', r['per_subject'])

    def test_validation_views_only_inside_the_look(self):
        from wp2 import t214_event_gate as T
        with self.assertRaises(SystemExit):
            T.main(['fit', '--dataset', 'ssvep', '--views', 'validation'])
        with self.assertRaises(SystemExit):
            T.main(['pool', '--dataset', 'ssvep', '--views', 'validation'])
        with self.assertRaises(SystemExit):
            T.main(['look', '--dataset', 'ssvep'])


class EvokedV5Test(unittest.TestCase):
    def test_v5_scale_and_topography_class(self):
        from wp1 import evoked_gate as E
        S = E._scale(True)
        self.assertAlmostEqual(S['topo_top2_share'], 0.03064051162078696)
        self.assertTrue(E.require_frozen(E.V5)['frozen'])
        self.assertEqual(E.TOPO, ('topo_top2_share',))


class PoolHashTest(unittest.TestCase):
    """2026-12-03: evoked pools record the generating evoked_avg config; event pools ignore evoked_avg."""

    def _cfg(self, **erp):
        from Simulation_Common.tasks import tasks_config
        import copy
        cfg = copy.deepcopy(tasks_config())
        cfg['evoked_avg']['erp_source'].update(erp)
        return cfg

    def test_evoked_hash_follows_erp_source_not_fitted_ranges(self):
        from wp1 import evoked_gate as G
        base = self._cfg()
        with mock.patch('Simulation_Common.tasks.tasks_config', return_value=base):
            h0 = G._evoked_sha()
        fitted = self._cfg()
        fitted['evoked_avg']['single_trial_snr_db'] = [-3.0, 7.0]
        fitted['evoked_avg']['pre_event']['rel_amplitude'] = [0.5, 0.9]
        with mock.patch('Simulation_Common.tasks.tasks_config', return_value=fitted):
            self.assertEqual(G._evoked_sha(), h0)
        with mock.patch('Simulation_Common.tasks.tasks_config', return_value=self._cfg(n_patches=[2, 9])):
            h1 = G._evoked_sha()
            self.assertNotEqual(h1, h0)
            with self.assertRaises(SystemExit):
                G._check_pool(dict(evoked_sha256=h0), 'calibration')
            G._check_pool(dict(evoked_sha256=h1), 'calibration')

    def test_event_hash_ignores_evoked_avg(self):
        from wp2 import t214_event_gate as T
        with mock.patch('Simulation_Common.tasks.tasks_config', return_value=self._cfg()):
            h0 = T._tasks_sha()
        with mock.patch('Simulation_Common.tasks.tasks_config', return_value=self._cfg(n_patches=[2, 9])):
            self.assertEqual(T._tasks_sha(), h0)


class VerdictTest(unittest.TestCase):
    def _write(self, root, ongoing_ok, evoked_pos, event_fails, topo_pass):
        from wp2 import p2_look as P
        v5 = json.loads(P.V5.read_text(encoding='utf-8'))
        (root / 'look9_ongoing.json').write_text(json.dumps(dict(no_worsening=dict(passed=ongoing_ok))))
        stats = {st: dict(cls='residual', position=v5['p1_reference']['evoked'][st] + evoked_pos)
                 for st in v5['p1_reference']['evoked']}
        stats['topo_top2_share'] = dict(cls='topography', position=0.2, width=1.0, width_ci=[0.8, 1.2], covered=11,
                                        n=11, **{'pass': topo_pass})
        (root / 'look9.json').write_text(json.dumps(dict(statistics=stats, core_failures=[])))
        for d in ('eegmmidb', 'ssvep'):
            (root / f'look9_{d}.json').write_text(json.dumps(dict(gate=dict(core_failures=event_fails.get(d, []),
                                                                            folds_below_min=[]))))

    def _verdict(self, **kw):
        from wp2 import p2_look as P
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            self._write(root, **kw)
            with mock.patch.multiple(P, OUT=root, EVOKED_LOOK=root, EVENT_LOOK=root), \
                    mock.patch.object(P, '_plan', lambda look: {}):
                P.verdict(9)
            return json.loads((root / 'look9_verdict.json').read_text())

    def test_rules(self):
        ok = dict(ongoing_ok=True, evoked_pos=0.05, event_fails={}, topo_pass=True)
        self.assertEqual(self._verdict(**ok)['p2_gate'], 'PASS')
        self.assertEqual(self._verdict(**dict(ok, ongoing_ok=False))['p2_gate'], 'FAIL')
        self.assertEqual(self._verdict(**dict(ok, evoked_pos=0.11))['p2_gate'], 'FAIL')
        self.assertEqual(self._verdict(**dict(ok, topo_pass=False))['p2_gate'], 'FAIL')
        one = self._verdict(**dict(ok, event_fails={'ssvep': ['snr_f_db']}))
        self.assertEqual(one['p2_gate'], 'PASS pending the written diagnosis of one event failure')
        two = self._verdict(**dict(ok, event_fails={'ssvep': ['snr_f_db'], 'eegmmidb': ['mu_erd_contra']}))
        self.assertEqual(two['p2_gate'], 'FAIL')


if __name__ == '__main__':
    unittest.main()
