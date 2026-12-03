"""T1.11: integrity-checked G1 residual-operator cache, and same-process replay determinism of G1 recipes."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from Simulation_Common import g1_guard as G


def _prepared(n=30, seed=0):
    rng = np.random.default_rng(seed)
    a = sparse.random(n, n, density=0.2, random_state=seed)
    op = (a @ a.T + sparse.eye(n) * n).tocsc()
    q = np.linalg.qr(rng.standard_normal((n, 4)))[0]
    return dict(factor=splu(op), root_mass=rng.uniform(0.5, 1.5, n), q=q, projection_rank=4)


class GuardTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = G.INCIDENT_DIR
        G.INCIDENT_DIR = Path(self.tmp.name)

    def tearDown(self):
        G.INCIDENT_DIR = self.old
        self.tmp.cleanup()

    def test_reuse_passes_and_counts(self):
        c = G.VerifiedOperatorCache()
        p = _prepared()
        c['k'] = p
        self.assertIn('k', c)
        self.assertEqual(c.reuses, 0)                        # membership is not a reuse
        got = c.pop('k')                                     # the pattern G1 uses: pop then re-insert
        self.assertIsNot(got, p)                             # a private copy ...
        np.testing.assert_array_equal(got['q'], p['q'])      # ... with the same content
        c['k'] = got                                         # re-insert of what the pop returned: free
        self.assertEqual((c.builds, c.reuses, c.reinserts, len(c)), (1, 1, 1, 1))

    def test_private_copy_is_read_only_and_detached(self):
        c = G.VerifiedOperatorCache()
        p = _prepared()
        c['k'] = p
        p['q'][3, 1] += 1.0                                   # the caller's array: does not reach the cache
        p['factor'] = _prepared(seed=1)['factor']
        got = c['k']                                          # verifies: unchanged
        with self.assertRaises(ValueError):
            got['q'][0, 0] = 0.0                              # no write through the returned reference
        with self.assertRaises(ValueError):
            got['root_mass'][0] = 0.0

    def test_changed_basis_is_caught_and_recorded(self):
        c = G.VerifiedOperatorCache()
        c['k'] = _prepared()
        q = c._data['k']['q']
        q.flags.writeable = True                              # simulate corruption below numpy's write protection
        q[3, 1] += 1e-12
        with self.assertRaises(G.G1OperatorCacheCorrupted):
            c['k']
        rec = json.loads(next(Path(self.tmp.name).glob('incident_*.json')).read_text())
        self.assertIn("'q'", rec['what'])
        with self.assertRaises(G.G1IncidentBlocking):          # any incident blocks
            G.check_clear()

    def test_changed_factor_is_caught(self):
        c = G.VerifiedOperatorCache()
        c['k'] = _prepared()
        c._data['k']['factor'] = _prepared(seed=1)['factor']  # different factorization behind the same key
        with self.assertRaises(G.G1OperatorCacheCorrupted):
            c.pop('k')

    def test_rebuild_must_equal_first_build(self):
        c = G.VerifiedOperatorCache()
        c['k'] = _prepared()
        del c['k']                                            # evicted (G1 keeps at most two)
        c['k'] = _prepared()                                  # rebuilt identically: accepted
        del c['k']
        with self.assertRaises(G.G1OperatorCacheCorrupted):    # rebuilt differently: refused
            c['k'] = _prepared(seed=2)
        self.assertEqual(len(G.incidents()), 1)

    def test_install_is_idempotent_and_keeps_entries(self):
        from Simulation_G1.g1_simulation_core import G1SourceSimulator
        sim = object.__new__(G1SourceSimulator)               # state is irrelevant here
        with self.assertRaises(G.G1IncidentBlocking):
            G.assert_guarded(sim)
        sim._multiscale_operator_cache = {'k': _prepared()}
        c = G.install(sim)
        self.assertIsInstance(sim._multiscale_operator_cache, G.VerifiedOperatorCache)
        self.assertIsInstance(sim, G.GuardedG1SourceSimulator)          # draws are pinned
        self.assertIs(G.install(sim), c)
        self.assertIn('k', c)
        self.assertIs(G.assert_guarded(sim), sim)
        plain = object.__new__(G1SourceSimulator)               # verified cache alone is not enough
        plain._multiscale_operator_cache = G.VerifiedOperatorCache()
        with self.assertRaises(G.G1IncidentBlocking):
            G.assert_guarded(plain)
        with self.assertRaises(TypeError):
            G.install(type('Sim', (), {})())

    def test_thread_pin(self):
        import pickle
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=4):                     # whatever the caller set ...
            with G.pinned():                                  # ... a G1 draw runs at the pinned count
                self.assertEqual({s['num_threads'] for s in G.thread_state()}, {G.BLAS_THREADS})
        self.assertIs(pickle.loads(pickle.dumps(G.GuardedG1SourceSimulator)), G.GuardedG1SourceSimulator)
        env = G.blas_environment()
        import subprocess, sys                                # a fresh process (no torch, sklearn, ...) records the same
        fresh = subprocess.run([sys.executable, '-c', 'import json; from Simulation_Common import g1_guard as G; '
                                'print(json.dumps(G.blas_environment()))'], capture_output=True, text=True, check=True,
                               cwd=str(Path(G.__file__).resolve().parents[1]))
        self.assertEqual(json.loads(fresh.stdout.strip().splitlines()[-1]), env)
        self.assertEqual(env['blas_threads'], 1)
        self.assertTrue(env['pools'])
        self.assertEqual(G.environment_differences(env), [])
        self.assertTrue(G.environment_differences(None))                     # unrecorded part
        self.assertTrue(G.environment_differences(dict(env, blas_threads=24)))
        other = dict(env, pools=[dict(p, version='0.0.0') for p in env['pools']])
        self.assertTrue(G.environment_differences(other))

    def test_content_hash_and_clear(self):
        x = np.arange(12.0).reshape(3, 4)
        h = G.content_hash(x)
        self.assertEqual(h, G.content_hash(x.copy()))
        self.assertNotEqual(h, G.content_hash(x.astype(np.float32)))         # dtype is part of the content
        y = x.copy()
        y[1, 2] = np.nextafter(y[1, 2], np.inf)                              # one ulp
        self.assertNotEqual(h, G.content_hash(y))
        self.assertEqual(G.content_hash({'a': x, 'b': y}), G.content_hash({'b': y, 'a': x}))
        self.assertTrue(G.check_clear())
        G.record_incident('test', kind='recheck_mismatch')
        with self.assertRaises(G.G1IncidentBlocking):
            G.check_clear()


try:
    from Simulation_Compose.config import load_config
    _CFG = load_config()
    ASSETS = all(Path(_CFG['assets'][k]).exists() for k in ('leadfield', 'cortex', 'g1_recipes'))
except Exception:
    ASSETS = False


@unittest.skipUnless(ASSETS, 'G1 assets and recipe cache missing')
class G1ReplayTest(unittest.TestCase):
    """Guarded output is bitwise equal to unguarded output, and a recipe replayed after other recipes in the same
    process equals its first draw (the property the look-1 failures violated)."""

    @classmethod
    def setUpClass(cls):
        from Simulation_Compose.compose import Composer
        cls.g1 = Composer(_CFG).g1

    def _residual_recipes(self, n):
        out = []
        for i in range(len(self.g1)):
            cfg, _ = self.g1.recipe(i)
            if (cfg.source_background_multiscale or {}).get('fraction'):
                out.append(i)
            if len(out) == n:
                return out
        self.skipTest('no residual-using recipes')

    def test_guarded_equals_plain_and_replay_is_deterministic(self):
        a, b, c = self._residual_recipes(3)
        sim = self.g1.simulator
        self.assertIsInstance(sim._multiscale_operator_cache, G.VerifiedOperatorCache)
        first = self.g1[a]['source_total'].copy()
        self.g1[b]; self.g1[c]
        again = self.g1[a]['source_total']
        np.testing.assert_array_equal(first, again)
        from threadpoolctl import threadpool_limits
        from Simulation_G1.g1_simulation_core import G1SourceSimulator
        with threadpool_limits(limits=4):                      # caller's count does not matter: the draw is pinned
            np.testing.assert_array_equal(first, self.g1[a]['source_total'])
        guarded = sim._multiscale_operator_cache
        try:
            sim._multiscale_operator_cache = {}                # plain cache and plain class at one thread,
            sim.__class__ = G1SourceSimulator                  # as G1 itself would draw
            with threadpool_limits(limits=1):
                plain = self.g1[a]['source_total']
        finally:
            sim._multiscale_operator_cache = guarded
            sim.__class__ = G.GuardedG1SourceSimulator
        np.testing.assert_array_equal(first, plain)
        self.assertGreaterEqual(guarded.reuses, 3)


if __name__ == '__main__':
    unittest.main()
