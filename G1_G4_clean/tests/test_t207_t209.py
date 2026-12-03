"""T2.07 spatial modes and continuity, T2.08 geodesic solvers, T2.09 stratified slots and boundary jumps."""
import unittest

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra

from Simulation_Compose.geodesic import HeatGeodesic, diffuse, midpoint_subdivide
from Simulation_Compose.strata import cell_counts, eps_in_bin, extent_bin, plan_cells


def icosphere(level=3, radius=100.0):
    t = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2],
                  [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11],
                  [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    for _ in range(level):
        v, f, _ = midpoint_subdivide(v, f)
        v = v / np.linalg.norm(v, axis=1, keepdims=True)
    return radius * v / np.linalg.norm(v, axis=1, keepdims=True), f


class GeodesicTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v, cls.f = icosphere(4)                     # 2562 vertices, edge ~7.6 mm on R = 100
        cls.unit = cls.v / 100.0

    def test_heat_close_to_great_circle_and_dijkstra_biased(self):
        h = HeatGeodesic(self.v, self.f)
        e = np.unique(np.sort(np.vstack([self.f[:, [0, 1]], self.f[:, [1, 2]], self.f[:, [2, 0]]]), axis=1), axis=0)
        w = np.linalg.norm(self.v[e[:, 0]] - self.v[e[:, 1]], axis=1)
        graph = sparse.coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(self.v),) * 2).tocsr()
        for src in (0, 100, 2000):
            exact = 100.0 * np.arccos(np.clip(self.unit @ self.unit[src], -1, 1))
            sel = (exact > 20) & (exact < 80)
            rel_h = (h.distance(src)[sel] - exact[sel]) / exact[sel]
            rel_d = (dijkstra(graph, directed=False, indices=src)[sel] - exact[sel]) / exact[sel]
            self.assertLess(abs(rel_h.mean()), 0.02)
            self.assertGreater(rel_d.mean(), 0.04)            # edge paths zig-zag
            self.assertEqual(h.distance(src)[src], 0.0)

    def test_other_component_is_inf(self):
        v2 = np.vstack([self.v, self.v + [500.0, 0, 0]])
        f2 = np.vstack([self.f, self.f + len(self.v)])
        d = HeatGeodesic(v2, f2).distance(0)
        self.assertTrue(np.all(np.isinf(d[len(self.v):])))
        self.assertTrue(np.all(np.isfinite(d[:len(self.v)])))

    def test_subdivision_keeps_surface(self):
        v2, f2, edges = midpoint_subdivide(self.v, self.f)
        self.assertEqual(len(f2), 4 * len(self.f))
        np.testing.assert_allclose(v2[len(self.v):], 0.5 * (self.v[edges[:, 0]] + self.v[edges[:, 1]]))

    def test_diffuse_keeps_constants_and_smooths(self):
        ones = diffuse(np.ones(len(self.v)), self.v, self.f, np.ones(len(self.v), bool), 10.0)
        np.testing.assert_allclose(ones, 1.0, atol=1e-8)
        step = (self.v[:, 0] > 0).astype(float)
        out = diffuse(step, self.v, self.f, np.ones(len(self.v), bool), 10.0)
        self.assertTrue(np.all((out > -1e-9) & (out < 1 + 1e-9)))
        self.assertLess(np.abs(np.diff(np.sort(out))).max(), np.abs(np.diff(np.sort(step))).max())


class StrataTest(unittest.TestCase):
    def test_counts_and_plan_exact(self):
        self.assertEqual(cell_counts(190, 12).tolist(), [16] * 10 + [15] * 2)
        counts = [0, 1, 3, 2, 0, 6, 1] * 10
        plan = plan_cells(counts, 3, 4, np.random.default_rng(0))
        self.assertEqual([len(p) for p in plan], counts)
        cells = np.bincount([g * 4 + e for p in plan for g, e in p], minlength=12)
        self.assertLessEqual(cells.max() - cells.min(), 1)

    def test_eps_bin(self):
        from Simulation_Compose.slots import copula_sigma
        rng = np.random.default_rng(1)
        for b in range(4):
            for _ in range(50):
                s, _ = copula_sigma(eps_in_bin(rng, b, 4), 0.5, 0.0, (3.0, 40.0))
                self.assertEqual(extent_bin(s, (3.0, 40.0), 4), b)


class FieldCheckTest(unittest.TestCase):
    def test_contrast_step_vs_smooth(self):
        from Simulation_Compose import field_checks as FC

        class G:
            pass
        v, f = icosphere(3)
        e = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0)
        w = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
        g = G()
        g.graph = sparse.coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(v),) * 2).tocsr()
        g.mask, g.n_vertices = np.ones(len(v), bool), len(v)
        edges = FC.EdgeSet(g)
        labels = (v[:, 2] > 0).astype(int)
        b = FC.label_boundary(edges, labels)
        step, _ = edges.jumps(labels.astype(float))
        self.assertEqual(FC.contrast(edges, step, b), float('inf'))
        smooth, _ = edges.jumps(v[:, 0] / 100.0)                       # linear field: no step anywhere
        self.assertLess(FC.contrast(edges, smooth, b), 1.5)
        noisy, _ = edges.jumps(v[:, 0] / 100.0 + 0.5 * labels)
        self.assertGreater(FC.contrast(edges, noisy, b), 1.5)


class SpatialModeTest(unittest.TestCase):
    def test_training_guard(self):
        import copy
        from Simulation_Common import task_mix as TM
        from Simulation_Common.tasks import tasks_config
        cfg = copy.deepcopy(tasks_config())
        mix = TM.resolve_mix(cfg)
        self.assertEqual(set(mix['spatial']['exceptions_in_use']), {'sharp_background'})
        cfg['spatial']['training_exceptions'] = {}
        with self.assertRaises(ValueError):
            TM.resolve_mix(cfg)
        cfg = copy.deepcopy(tasks_config())
        cfg['family_mix']['evoked_avg'] = {'weights': {'G4_atlas_membership': 1.0}}
        with self.assertRaises(ValueError):
            TM.resolve_mix(cfg)
        cfg['family_mix']['evoked_avg'] = {'weights': {'unregistered_family': 1.0}}
        with self.assertRaises(ValueError):
            TM.resolve_mix(cfg)

    def test_g4_smooth_needs_mesh(self):
        from Simulation_G4.atlas import parcel_projection
        with self.assertRaises(ValueError):
            parcel_projection(np.array([1, 1, 2]), np.array([1, 2]), np.ones(3), mode='smooth')


class ComposerStrataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from Simulation_Compose.compose import Composer
        from Simulation_Compose.config import load_config
        cls.c = Composer(load_config(), load_g1=False)

    def test_planned_generation(self):
        c = self.c
        self.assertEqual(c.geometry.distance_method, 'heat')
        req = [(i, 'compose_full', None) for i in range(100)]
        plan = c.plan_slots(11, req, 0)
        cells = [x for i in plan for x in plan[i]]
        counts = np.bincount([g * 4 + e for g, e in cells], minlength=12)
        self.assertLessEqual(counts.max() - counts.min(), 1)
        for i in range(6):
            r = c.generate(11, i, family='compose_full', slot_cells=plan[i])['record']
            self.assertEqual(r['params']['n_slots'], len(plan[i]))
            self.assertTrue(r['params']['slots_stratified'])
            for s, (g, e) in zip(r['slots'], plan[i]):
                self.assertEqual((s['gain_stratum'], s['extent_bin_planned']), (g, e))
                self.assertEqual(c.stratum_of[s['centre']], g)
                if s['rho'] is None:
                    self.assertEqual(s['extent_bin'], e)
        with self.assertRaises(ValueError):
            c.generate(11, 0, family='compose_full', slot_cells=plan[0] + [(0, 0)])
        r = c.generate(11, 0, family='compose_full')['record']
        self.assertFalse(r['params']['slots_stratified'])

    def test_bad_solver(self):
        with self.assertRaises(ValueError):
            self.c.geometry.set_distance('fast_marching')


if __name__ == '__main__':
    unittest.main()
