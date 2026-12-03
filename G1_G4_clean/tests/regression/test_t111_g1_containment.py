"""T1.11 containment, end to end on real G1 recipes: content hashes in the store, bitwise replay checks at write and
read time, the recheck in new processes (pass and mismatch), and blocking on incident records."""
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    from Simulation_Compose.config import load_config
    _CFG = load_config()
    ASSETS = all(Path(_CFG['assets'][k]).exists() for k in ('leadfield', 'cortex', 'g1_recipes', 'geometry_cache'))
except Exception:
    ASSETS = False


@unittest.skipUnless(ASSETS, 'G1 assets, recipe cache or G-Compose geometry missing')
class G1ContainmentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from Simulation_Compose.compose import Composer
        cls.comp = Composer(_CFG)
        g1 = cls.comp.g1
        res = [i for i in range(len(g1)) if (g1.recipe(i)[0].source_background_multiscale or {}).get('fraction')
               and g1.recipe(i)[0].source_background_type is not None]
        cls.recipes = res[:2]
        cls.samples = {r: g1[r] for r in cls.recipes}

    def setUp(self):
        from Simulation_Common import g1_guard as G
        self.G = G
        self.root = Path(tempfile.mkdtemp(prefix='t111store_'))
        self.inc = Path(tempfile.mkdtemp(prefix='t111inc_'))
        self.old = G.INCIDENT_DIR
        G.INCIDENT_DIR = self.inc

    def tearDown(self):
        self.G.INCIDENT_DIR = self.old
        shutil.rmtree(self.root, ignore_errors=True)
        shutil.rmtree(self.inc, ignore_errors=True)

    def _write(self, pairs, **config):
        """pairs: [(recipe whose data is stored, recipe named in the hint)]."""
        from Simulation_Common import adapters
        from Simulation_Common.roles import SampleV2, condition_inputs
        from storage import PoolingOperator, Rebuilder, SampleStoreWriter
        rng = np.random.default_rng(0)
        A = rng.normal(size=(8, self.comp.geometry.n_vertices))
        A -= A.mean(0, keepdims=True)
        rb = Rebuilder(composers={})
        w = SampleStoreWriter(self.root, 'p0', pooling=PoolingOperator.from_geometry(self.comp.geometry),
                              rebuilder=rb, config=config)
        cfg_id = w.register_compose(self.comp)
        w.register_forward('v', A)
        for k, (data_recipe, hint_recipe) in enumerate(pairs):
            comps = adapters.g1_components(self.samples[data_recipe], 'ongoing', projection_id='v', version='t',
                                           parent=f'G1:recipe{hint_recipe}', seed=hint_recipe)
            s = SampleV2(sample_id=f's{k}', task_type='ongoing', condition_inputs=condition_inputs('ongoing', 'x'),
                         observation_view_id='v', projection_id='v', split='calibration', ancestors={},
                         units=dict(source='relative', sensor='projected_relative_model_units'), sampling={},
                         preprocessing_id='p', requested_index=k, resolved_index=k, components=comps)
            s.assemble(A)
            w.add(s, hints={c.component_id: dict(codec='g1', config=cfg_id, recipe=hint_recipe,
                                                 field=c.component_id.split('_', 1)[1]) for c in comps})
        return w.finalize(), cfg_id

    def test_store_hash_write_and_read_checks(self):
        from storage import Rebuilder, SampleStore, StorageError
        m, cfg_id = self._write([(r, r) for r in self.recipes])            # write-time replay: bitwise equal
        self.assertTrue(m['g1_guard']['incidents_clear_at_finalize'])
        st = SampleStore(self.root, rebuilder=Rebuilder(composers={cfg_id: self.comp}))
        np.testing.assert_array_equal(st.component('s0', 0), self.samples[self.recipes[0]]['source_foreground'])
        rb = Rebuilder(composers={cfg_id: self.comp})                     # a replay that drifted by one ulp
        good = rb.g1(cfg_id, self.recipes[1])
        bad = {k: v.copy() for k, v in good.items()}
        i = int(np.flatnonzero(bad['foreground'].any(1))[0])
        bad['foreground'][i, 0] = np.nextafter(bad['foreground'][i, 0], np.inf)
        rb.cache[('g1', cfg_id, self.recipes[1])] = bad
        st2 = SampleStore(self.root, rebuilder=rb)
        with self.assertRaises(StorageError):
            st2.component('s1', 0)
        self.assertEqual(self.G.incidents()[0]['kind'], 'replay_mismatch')
        st.close(), st2.close()
        shutil.rmtree(self.root)
        with self.assertRaises(self.G.G1IncidentBlocking):                 # and it blocks the next G1 part
            self._write([(self.recipes[0], self.recipes[0])])
        self.assertFalse((self.root / 'parts' / 'p0' / 'part.json').exists())

    def test_write_time_replay_mismatch_is_refused(self):
        from storage import StorageError
        with self.assertRaises(StorageError):                              # data of one recipe, hint names another
            self._write([(self.recipes[0], self.recipes[1])])
        self.assertEqual(len(self.G.incidents()), 1)

    def test_recheck_in_new_processes(self):
        from wp1 import t111_recheck as R
        os.environ['ESI_G1_INCIDENT_DIR'] = str(self.inc)
        try:
            self._write([(r, r) for r in self.recipes])
            self.assertFalse(R.status(self.root)['accepted'])               # not rechecked yet
            rec = R.recheck(self.root, jobs=2, per_process=1)                # first batch: full
            self.assertEqual((rec['mode'], rec['n_selected'], rec['n_mismatch'], rec['verdict']), ('full', 2, 0, 'pass'))
            self.assertEqual(rec['n_processes'], 2)                          # one fresh process per chunk
            self.assertNotIn(os.getpid(), [r['pid'] for r in rec['rows']])
            self.assertTrue(R.status(self.root)['accepted'])
            rec2 = R.recheck(self.root, jobs=1, seed=1)                      # later batches: 1 % (at least one)
            self.assertEqual((rec2['mode'], rec2['n_selected']), ('fraction', 1))
            shutil.rmtree(self.root)
            self._write([(self.recipes[0], self.recipes[1])], verify='none')   # a stored hash that will not match
            rec3 = R.recheck(self.root, jobs=1)
            self.assertEqual((rec3['verdict'], rec3['n_mismatch']), ('fail', 1))
            self.assertEqual(self.G.incidents()[0]['kind'], 'recheck_mismatch')
            self.assertFalse(R.status(self.root)['accepted'])
        finally:
            os.environ.pop('ESI_G1_INCIDENT_DIR', None)

    def test_recheck_uses_recorded_thread_pin(self):
        """A part records the pin and the BLAS identity; a recheck environment that differs is refused without an
        incident (rounding noise is not a defect), as is a part without the record."""
        import json
        from wp1 import t111_recheck as R
        os.environ['ESI_G1_INCIDENT_DIR'] = str(self.inc)
        try:
            m, _ = self._write([(self.recipes[0], self.recipes[0])])
            env = m['g1_guard']['environment']
            self.assertEqual(env, self.G.blas_environment())
            self.assertEqual(env['blas_threads'], 1)
            part = self.root / 'parts' / 'p0' / 'part.json'
            doc = json.loads(part.read_text(encoding='utf-8'))
            for changed in (dict(env, blas_threads=24), None):       # generated at another count / unrecorded
                doc['g1_guard']['environment'] = changed
                part.write_text(json.dumps(doc), encoding='utf-8')
                rec = R.recheck(self.root, jobs=1)
                self.assertEqual((rec['verdict'], rec['n_mismatch'], rec['n_environment_mismatch']),
                                 ('environment_mismatch', 0, 1))
                self.assertTrue(rec['environment_differences'])
                self.assertEqual(self.G.incidents(), [])
                self.assertFalse(R.status(self.root)['accepted'])
            doc['g1_guard']['environment'] = env                     # recorded environment restored: replays, passes
            part.write_text(json.dumps(doc), encoding='utf-8')
            rec = R.recheck(self.root, jobs=1)
            self.assertEqual((rec['mode'], rec['verdict']), ('full', 'pass'))
            self.assertTrue(R.status(self.root)['accepted'])
        finally:
            os.environ.pop('ESI_G1_INCIDENT_DIR', None)


if __name__ == '__main__':
    unittest.main()
