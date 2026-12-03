"""The full998 atlas exports all TVB regions and restores the four the legacy 994 export drops."""
from pathlib import Path
import json
import unittest

import numpy as np
from scipy import sparse

import simulate_source_sensor as pipeline
from Simulation_G2.nmm_bank import projection_hash
from Simulation_G3.atlas_profiles import ATLAS_CHOICES, get_atlas_profile
from Simulation_G3.g3_tvb_core import TVBSourceGenerator
from Simulation_G3.prepare_full998 import DROPPED, build_full998, legacy_output_indices

ROOT = Path(__file__).resolve().parents[1]
MAP = ROOT / 'Simulation_G3/anatomy/FS_998_to_20k.npz'


def fixture():
    """998 regions on a 3-D grid, 5 vertices each; the legacy map gives each dropped region's vertices to the
    region next to it, as the real legacy export does."""
    rng = np.random.default_rng(0)
    grid = np.stack(np.meshgrid(np.arange(10), np.arange(10), np.arange(10), indexing='ij'), -1).reshape(-1, 3)[:998]
    centres = grid * 10.0
    owner = np.repeat(np.arange(998), 5)
    vertices = centres[owner] + rng.uniform(-2, 2, (owner.size, 3))
    legacy_owner = owner.copy()
    for region in DROPPED:
        legacy_owner[owner == region] = region + 1                     # absorbed by a neighbour
    slot_of_raw = np.full(998, -1)
    slot_of_raw[legacy_output_indices()] = np.arange(994)
    P994 = sparse.csc_matrix((np.ones(owner.size), (np.arange(owner.size), slot_of_raw[legacy_owner])),
                             shape=(owner.size, 994))
    chain = sparse.diags([np.ones(owner.size - 1)], [1], shape=(owner.size, owner.size))
    return P994, vertices, (chain + chain.T).tocsr(), np.array([f'R{i}' for i in range(998)]), centres, owner


class Full998Tests(unittest.TestCase):
    def test_profile_exports_all_raw_regions(self):
        self.assertIn('full998', ATLAS_CHOICES)
        profile = get_atlas_profile('full998')
        self.assertEqual((profile['n_regions'], profile['reshape_to_994']), (998, False))
        self.assertEqual(profile['connectivity_path'], get_atlas_profile('legacy998')['connectivity_path'])
        np.testing.assert_array_equal(TVBSourceGenerator._output_region_indices(998, False), np.arange(998))
        self.assertEqual(get_atlas_profile(None)['atlas_id'], 'legacy998_export994')

    def test_builder_restores_dropped_regions_and_keeps_the_rest(self):
        P994, vertices, conn, names, centres, owner = fixture()
        P998, report = build_full998(P994, vertices, conn, names, centres)
        self.assertEqual(P998.shape, (owner.size, 998))
        np.testing.assert_array_equal(np.diff(P998.tocsr().indptr), 1)
        np.testing.assert_array_equal(P998.tocsr().indices, owner)    # exact recovery on the clean fixture
        self.assertEqual(sorted(report['restored_regions']), sorted(DROPPED))
        self.assertEqual(report['vertices_reassigned'], 5 * len(DROPPED))
        # every legacy slot maps to the same vertices in its raw TVB column
        moved = np.isin(owner, DROPPED)
        legacy = P994.tocsr().indices
        np.testing.assert_array_equal(legacy_output_indices()[legacy][~moved], P998.tocsr().indices[~moved])

    def test_builder_rejects_wrong_sizes(self):
        P994, vertices, conn, names, centres, _ = fixture()
        with self.assertRaisesRegex(ValueError, '994-region'):
            build_full998(P994[:, :990], vertices, conn, names, centres)

    def test_cli_uses_profile_projection_and_refuses_legacy_spike_library(self):
        args = pipeline.build_parser().parse_args(['--engine', 'g2', '--atlas', 'full998'])
        self.assertEqual(pipeline.get_projection_path(args), get_atlas_profile('full998')['projection_path'])
        self.assertEqual(pipeline.build_g2_config(args, [10]).projection_id, 'FS_998_to_20k.npz')
        with self.assertRaisesRegex(ValueError, 'requires --nmm-bank'):
            pipeline.run_g2(args, ROOT / 'unused')

    @unittest.skipUnless(MAP.exists(), 'full998 map not built (python -m Simulation_G3.prepare_full998)')
    def test_built_map_matches_its_manifest(self):
        P = sparse.load_npz(MAP)
        manifest = json.loads(MAP.with_name('FS_998_to_20k.manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(projection_hash(P), manifest['projection_sha256'])
        self.assertEqual(P.shape, (20484, 998))
        self.assertTrue(np.all(np.diff(sparse.csc_matrix(P).indptr) > 0))
        np.testing.assert_array_equal(np.diff(P.tocsr().indptr), 1)


if __name__ == '__main__':
    unittest.main()
