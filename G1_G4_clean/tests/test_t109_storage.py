"""T1.09: sample store (shared assets, source codecs, on-the-fly pooling, failures, float16 trial)."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from Simulation_Common.roles import Component, SampleV2, condition_inputs, loss_target
from storage import PoolingOperator, Rebuilder, SampleStore, SampleStoreWriter, StorageError
from storage import codecs as K

N_CH, N_V, N_T = 8, 60, 256


def _pool():
    valid = np.ones(N_V, bool)
    valid[[0, 1, 2, 30]] = False                                   # "medial wall"
    p4 = np.arange(N_V) // 2
    p3 = np.arange(N_V) // 6
    p3[:6] = 0                                                      # parent 0 of fs3: children 0-5 (0-2 invalid)
    p2 = np.arange(N_V) // 20
    return PoolingOperator({4: p4, 3: p3, 2: p2}, valid)


def _sample(sid, rng, A, *, index=0, task='event', diag_dense=True):
    patch = np.zeros((N_V, N_T))
    patch[10:14] = np.outer(rng.normal(size=4), np.sin(np.arange(N_T) / 7.0))        # rank 1 on 4 rows
    sparse = np.zeros((N_V, N_T))
    sparse[20:23] = rng.normal(size=(3, N_T))                                         # full-rank support rows
    comps = [Component('evoked_target', 'target_source', 'source', patch, 't', 'p1', 0, 'relative', 'v'),
             Component('second_target', 'target_source', 'source', sparse, 't', 'p1', 0, 'relative', 'v', gain=0.5)]
    if diag_dense:
        comps.append(Component('residual_simulated_mean', 'simulated_brain_nuisance', 'source',
                               rng.normal(size=(N_V, N_T)), 't', 'p1', 0, 'relative', 'v', gain=0.3))
    comps.append(Component('instrument_white', 'instrument_noise', 'sensor', rng.normal(size=(N_CH, N_T)), 't',
                           'p1', 0, 'projected_relative_model_units', 'none', gain=0.1))
    s = SampleV2(sample_id=sid, task_type=task, condition_inputs=condition_inputs(task, 'test'),
                 observation_view_id='v', projection_id='v', split='calibration', ancestors={},
                 units=dict(source='relative', sensor='projected_relative_model_units'), sampling=dict(sfreq_hz=128),
                 preprocessing_id='p', requested_index=index, resolved_index=index, components=comps,
                 extra=dict(task_params=dict(snr_db=3.0), baseline=dict(sensor=rng.normal(size=(N_CH, N_T)),
                                                                        pairing='averaged_trials'),
                            covariance=dict(matrix=np.eye(N_CH) * 2.0, covariance_role='noise')))
    s.assemble(A)
    return s


class PoolingTest(unittest.TestCase):
    def test_mean_sum_and_valid_mask(self):
        op = _pool()
        x = np.random.default_rng(0).normal(size=(N_V, 5))
        m3 = op.pool(x, 3)
        np.testing.assert_allclose(m3[0], x[3:6].mean(0))                  # invalid children are left out
        np.testing.assert_allclose(op.pool(x, 3, 'A*m')[0], x[3:6].sum(0))  # extensive units: total moment
        np.testing.assert_array_equal(op.pool(x, 5)[0], 0)                  # fs5: invalid vertex zeroed
        self.assertTrue(op.valid_mask(3).all())
        with self.assertRaises(ValueError):
            op.pool(x, 3, 'uV')
        rows, cols, vals, shape = op.coo(4)
        self.assertEqual(shape, (N_V // 2, N_V))
        self.assertFalse(op.valid_mask(4)[0])                                 # parent of vertices 0, 1: none valid
        self.assertTrue(op.valid_mask(4)[1])
        self.assertEqual(op.matrix(4)[0].nnz, 0)
        same = PoolingOperator.from_arrays(op.arrays())
        self.assertEqual(same.digest(), op.digest())


class CodecTest(unittest.TestCase):
    def test_float16_scaled_roundtrip(self):
        x = np.random.default_rng(1).normal(size=(6, 100)) * np.logspace(-8, 3, 6)[:, None]   # rows of any scale
        y = K.decode(K.encode(x, 'float16_scaled'))
        self.assertLess(np.max(np.abs(y - x) / np.abs(x).max(1, keepdims=True)), 1e-3)
        np.testing.assert_array_equal(K.decode(K.encode(x, 'float32')), x.astype(np.float32))

    def test_tree_sha256_of_a_directory_asset(self):
        from storage.store import tree_sha256
        d = Path(tempfile.mkdtemp(prefix='t109tree_'))
        try:
            (d / 'sub').mkdir()
            (d / 'a.jsonl').write_bytes(b'1')
            (d / 'sub' / 'b.npy').write_bytes(b'2')
            h = tree_sha256(d)
            self.assertEqual(h, tree_sha256(d))
            (d / 'sub' / 'b.npy').write_bytes(b'3')
            self.assertNotEqual(h, tree_sha256(d))
            self.assertEqual(len(tree_sha256(d / 'a.jsonl')), 64)
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_lowrank_keeps_cancelling_rows_exact(self):
        t = np.sin(np.arange(N_T) / 5.0)
        x = np.zeros((N_V, N_T))
        x[10:20] = np.outer(np.linspace(1, 2, 10), t)
        x[10:20] += np.outer(-np.linspace(1, 2, 10) * (1 + 1e-5), t) + np.outer(np.linspace(0, 1, 10), np.cos(t))
        x[15] = np.outer([1.0], t) - np.outer([1.0 - 1e-6], t) + 1e-3 * np.outer([1.0], np.cos(t))  # cancels
        c = Component('evoked_target', 'target_source', 'source', x, 't', 'p', 0, 'relative', 'v')
        codec, arrays = K.encode_source(c, dtype='float32', policy=dict(max_sparse_bytes=1e9,
                                        diagnostic_without_factors='dense', sensor_dtype='float32'))
        self.assertEqual(codec, 'lowrank')
        y = K.decode_source(codec, arrays, x.shape)
        self.assertLessEqual(K.row_errors(y[10:20], x[10:20]).max(), K.CLOSE_RTOL)

    def test_fingerprint_detects_a_change(self):
        x = np.random.default_rng(2).normal(size=(N_V, N_T))
        fp = K.fingerprint(x)
        self.assertEqual(K.fingerprint_error(x, fp), 0.0)
        x[5, 7] += 1e-3
        self.assertGreater(K.fingerprint_error(x, fp), 1e-6)


class StoreTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix='t109test_'))
        rng = np.random.default_rng(3)
        A = rng.normal(size=(N_CH, N_V))
        self.A = A - A.mean(0, keepdims=True)
        self.rng = rng

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def _write(self, samples, part='p0', config=None, fail=()):
        w = SampleStoreWriter(self.root, part, pooling=_pool(), config=config)
        w.register_forward('v', self.A)
        for s in samples:
            w.add(s)
        for f in fail:
            w.fail(*f)
        return w.finalize()

    def test_roundtrip_codecs_closure_and_labels(self):
        s = _sample('a', self.rng, self.A)
        m = self._write([s])
        self.assertEqual(m['codec_counts'], {'lowrank': 1, 'sparse_rows': 1, 'sensor_projection': 1})
        st = SampleStore(self.root)
        self.assertLess(K.rel_error(st.target('a'), loss_target(s)), 1e-6)
        self.assertLess(st.closure('a'), 1e-6)
        self.assertLess(K.rel_error(st.labels('a', 3), _pool().pool(loss_target(s), 3)), 1e-6)
        self.assertLess(K.rel_error(st.baseline_sensor('a'), s.extra['baseline']['sensor']), 1e-6)
        np.testing.assert_array_equal(st.meta('a')['extra']['covariance']['matrix'], np.eye(N_CH) * 2.0)
        self.assertIsNone(st.component('a', 2))                         # diagnostic source truth not stored
        with self.assertRaises(StorageError):
            st.sample('a')
        doc = st.meta('a')
        self.assertIn('not_stored', doc['components'][2]['source_truth'])
        st.close()

    def test_full_sample_when_every_source_is_stored_and_dense_fallback(self):
        s = _sample('b', self.rng, self.A, diag_dense=False)
        self._write([s], config=dict(diagnostic_without_factors='dense'))
        back = SampleStore(self.root).sample('b')
        self.assertEqual([c.component_id for c in back.components], [c.component_id for c in s.components])
        self.assertLess(K.rel_error(loss_target(back), loss_target(s)), 1e-6)

    def test_shared_forward_failures_and_parts(self):
        a, b = _sample('a', self.rng, self.A), _sample('b', self.rng, self.A, index=1)
        self._write([a], part='p0', fail=[(7, 'c', 'G1 recipe has no background (refused)')])
        self._write([b], part='p1')
        self.assertEqual(len(list((self.root / 'assets' / 'forward').glob('*.npz'))), 1)   # stored once
        st = SampleStore(self.root)
        self.assertEqual(st.ids(), ['a', 'b'])
        self.assertEqual(st.failures()[0]['requested_index'], 7)                          # recorded, not replaced
        with self.assertRaises(StorageError):                                              # same id in two parts
            self._write([_sample('a', self.rng, self.A)], part='p2')
            SampleStore(self.root)

    def test_shards_follow_split_task_and_keep_parent_groups(self):
        samples = [_sample(f's{i}', self.rng, self.A, index=i, task='event' if i % 2 else 'evoked_avg')
                   for i in range(6)]
        m = self._write(samples, config=dict(shard_size=2))
        for shard in m['shards']:
            tasks = {m['samples'][sid]['task_type'] for sid in shard['samples']}
            self.assertEqual(len(tasks), 1)
        st = SampleStore(self.root)
        seen = [sid for b in st.batches('calibration', 2, np.random.default_rng(0)) for sid in b['ids']]
        self.assertEqual(sorted(seen), sorted(s.sample_id for s in samples))

    def test_float16_trial_is_close_but_not_exact(self):
        s = _sample('a', self.rng, self.A)
        self._write([s], config=dict(dtypes=dict(sensor='float16_scaled', source_factors='float16_scaled')))
        st = SampleStore(self.root)
        e = K.rel_error(st.sensor('a'), s.sensor)
        self.assertTrue(0 < e < 1e-3)
        self.assertLess(K.rel_error(st.target('a'), loss_target(s)), 1e-3)

    def test_writer_refuses_unregistered_forward_and_duplicates(self):
        w = SampleStoreWriter(self.root, 'p0', pooling=_pool())
        s = _sample('a', self.rng, self.A)
        with self.assertRaises(StorageError):
            w.add(s)
        w.register_forward('v', self.A)
        w.add(s)
        with self.assertRaises(StorageError):
            w.add(s)


try:
    from Simulation_Compose.config import load_config
    _CFG = load_config()
    ASSETS = all(Path(_CFG['assets'][k]).exists() for k in ('geometry_cache', 'leadfield', 'cortex'))
except Exception:
    ASSETS = False


@unittest.skipUnless(ASSETS, 'G-Compose geometry or leadfield missing')
class ComposeFactorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from Simulation_Compose.compose import Composer
        cls.comp = Composer(_CFG, load_g1=False)

    def test_pooling_equals_compose_averaging(self):
        op = PoolingOperator.from_geometry(self.comp.geometry, self.comp.cfg['labels']['levels'])
        for level, m in self.comp.averaging.items():
            self.assertEqual(abs(op.matrix(level) - m).max(), 0)

    def test_compose_record_is_stored_once_and_rebuilt_exactly(self):
        from Simulation_Common import adapters
        out = self.comp.generate(20261129, 3, family='compose_full', dense=True)
        rng = np.random.default_rng(0)
        A = rng.normal(size=(N_CH, self.comp.geometry.n_vertices))
        A -= A.mean(0, keepdims=True)
        root = Path(tempfile.mkdtemp(prefix='t109compose_'))
        try:
            rb = Rebuilder()
            w = SampleStoreWriter(root, 'p0', pooling=PoolingOperator.from_geometry(self.comp.geometry), rebuilder=rb)
            cfg_id = w.register_compose(self.comp)
            refs = []
            for v in ('v1', 'v2'):
                w.register_forward(v, A)
                comps = adapters.compose_components(out, 'ongoing', projection_id=v, version='t', parent='p', seed=3)
                for c in comps:
                    c.role = 'target_source'
                s = SampleV2(sample_id=v, task_type='ongoing', condition_inputs=condition_inputs('ongoing', 'x'),
                             observation_view_id=v, projection_id=v, split='calibration', ancestors={},
                             units=dict(source='relative', sensor='projected_relative_model_units'), sampling={},
                             preprocessing_id='p', requested_index=3, resolved_index=3, components=comps)
                s.assemble(A)
                w.add(s, hints={c.component_id: dict(codec='compose', config=cfg_id, record=out['record'],
                                                     field=c.component_id.split('_', 1)[1]) for c in comps})
                refs.append(s)
            m = w.finalize()
            self.assertEqual(m['shards'][0]['n_factors'], 1)                  # one record for both views
            self.assertLess(m['samples']['v1']['bytes_shared'], m['samples']['v1']['bytes_unshared'])
            st = SampleStore(root)                                             # Composer rebuilt from stored config
            np.testing.assert_allclose(st.target('v2'), loss_target(refs[1]), rtol=0, atol=1e-12)
            self.assertLess(st.closure('v1'), 1e-6)
            cfg = json.loads(next((root / 'assets' / 'config').glob('*.json')).read_text())
            self.assertNotIn('_root', cfg)
            st.close()
        finally:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
