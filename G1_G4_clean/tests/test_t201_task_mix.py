"""T2.01: task mix by quota (Simulation_Common.task_mix) and the quota-aware epoch of the store."""
import unittest

import numpy as np

from Simulation_Common import task_mix as TM

COMPOSE = dict(compose_full=0.35, compose_indep=0.15, background_only=0.05, local_only=0.05, sharp_background=0.10,
               irregular_local=0.10, inverted_scale=0.10, G1=0.10)


def cfg(**family):
    fm = dict(evoked_avg=dict(weights=dict(erp_source=1.0)),
              event=dict(base='compose.families', exclude=['background_only'], renormalize=True),
              ongoing=dict(base='compose.families', exclude=['G1'], renormalize=True))
    fm.update(family)
    from Simulation_Common.tasks import tasks_config
    return dict(task_mix=dict(evoked_avg=0.30, event=0.25, ongoing=0.45), quota_tolerance=0.02, family_mix=fm,
                spatial=tasks_config()['spatial'])          # T2.07 registry is required by resolve_mix


class MixTest(unittest.TestCase):
    def test_production_config(self):
        mix = TM.resolve_mix()
        self.assertEqual(mix['task_mix'], dict(evoked_avg=0.30, event=0.25, ongoing=0.45))
        self.assertNotIn('G1', mix['family_mix']['ongoing'])
        self.assertIn('G1', mix['family_mix']['event'])
        self.assertNotIn('background_only', mix['family_mix']['event'])
        for w in mix['family_mix'].values():
            self.assertAlmostEqual(sum(w.values()), 1.0, places=12)

    def test_explicit_renormalization(self):
        mix = TM.resolve_mix(cfg(), COMPOSE)
        note = mix['family_notes']['ongoing']
        self.assertAlmostEqual(note['excluded_share'], 0.10)
        self.assertAlmostEqual(note['renormalized_by'], 1 / 0.9)
        self.assertAlmostEqual(mix['family_mix']['ongoing']['compose_full'], 0.35 / 0.9)

    def test_refusals(self):
        with self.assertRaises(ValueError):           # G1 is event-only
            TM.resolve_mix(cfg(ongoing=dict(base='compose.families', renormalize=True)), COMPOSE)
        with self.assertRaises(ValueError):           # no event target without a local slot
            TM.resolve_mix(cfg(event=dict(base='compose.families', renormalize=True)), COMPOSE)
        with self.assertRaises(ValueError):           # an exclusion without explicit renormalization
            TM.resolve_mix(cfg(ongoing=dict(base='compose.families', exclude=['G1'])), COMPOSE)
        with self.assertRaises(ValueError):
            TM.resolve_mix(dict(cfg(), task_mix=dict(evoked_avg=0.3, event=0.3, ongoing=0.3)), COMPOSE)


class QuotaTest(unittest.TestCase):
    def setUp(self):
        self.mix = TM.resolve_mix(cfg(), COMPOSE)

    def test_quota_and_blocks(self):
        for n in (50, 51, 77, 100, 1000):
            q = TM.quota(n, self.mix['task_mix'])
            self.assertEqual(sum(q.values()), n)
            for t, k in q.items():
                self.assertLess(abs(k / n - self.mix['task_mix'][t]), 1 / n)
        self.assertEqual(TM.blocks(1030, 100), [100] * 9 + [130])
        self.assertEqual(TM.blocks(1060, 100), [100] * 10 + [60])
        with self.assertRaises(TM.QuotaError):
            TM.blocks(1000, 40)
        with self.assertRaises(TM.QuotaError):
            TM.plan_block(49, np.random.default_rng(0), self.mix)

    def test_plan_meets_quota_per_block(self):
        rows = TM.plan(2030, 7, 100, self.mix)
        self.assertEqual([r['index'] for r in rows], list(range(2030)))
        for b in {r['block'] for r in rows}:
            chk = TM.check([r['task'] for r in rows if r['block'] == b], self.mix)
            self.assertTrue(chk['passed'], chk)
        self.assertEqual(rows, TM.plan(2030, 7, 100, self.mix))          # deterministic
        self.assertNotEqual([r['task'] for r in rows], [r['task'] for r in TM.plan(2030, 8, 100, self.mix)])
        g1 = [r for r in rows if r['family'] == 'G1']
        self.assertTrue(g1 and all(r['task'] == 'event' for r in g1))

    def test_check_counts_failures(self):
        req = ['event'] * 25 + ['ongoing'] * 45 + ['evoked_avg'] * 30
        real = ['event'] * 21 + ['ongoing'] * 45 + ['evoked_avg'] * 30   # 4 event failures, not replaced
        chk = TM.check(real, self.mix, req)
        self.assertFalse(chk['passed'])
        self.assertEqual(chk['tasks']['event']['requested_deviation'], 0.0)

    def test_epoch_ids(self):
        pools = {t: [f'{t}:{i}' for i in range(n)] for t, n in (('evoked_avg', 40), ('event', 30), ('ongoing', 60))}
        ids = TM.epoch_ids(pools, 100, np.random.default_rng(1), self.mix)
        self.assertEqual(len(set(ids)), 100)
        self.assertTrue(TM.check([i.split(':')[0] for i in ids], self.mix)['passed'])
        with self.assertRaises(TM.QuotaError):                           # event short: never filled by others
            TM.epoch_ids(pools, 200, np.random.default_rng(1), self.mix)

    def test_store_epoch(self):
        from storage.store import SampleStore
        st = SampleStore.__new__(SampleStore)
        st.index = {f'{t}:{i}': ('p', dict(split='calibration', task_type=t, shard='s'))
                    for t, n in (('evoked_avg', 40), ('event', 30), ('ongoing', 60)) for i in range(n)}
        ids = st.epoch_ids('calibration', 100, np.random.default_rng(2), self.mix)
        self.assertEqual(sum(i.startswith('event') for i in ids), 25)


if __name__ == '__main__':
    unittest.main()
