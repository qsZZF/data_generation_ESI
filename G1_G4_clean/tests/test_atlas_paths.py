"""Named atlases accept optional asset locations, but a moved map must still be the named atlas."""
from pathlib import Path
import hashlib
import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import sparse

import simulate_source_sensor as pipeline
from Simulation_G2.nmm_bank import projection_hash
from Simulation_G3.atlas_profiles import PROJECTION_SHA256, expected_projection_sha256, get_atlas_profile
from Simulation_G3.generate_nmm_bank import generate_bank

ROOT = Path(__file__).resolve().parents[1]


class AtlasPathTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_defaults_are_unchanged(self):
        profile = get_atlas_profile('legacy998')
        self.assertEqual(profile['projection_path'], ROOT / 'Anatomy/FS_994nmm_to_20k.mat')
        self.assertEqual(profile['connectivity_path'], ROOT / 'Simulation_G3/anatomy/connectivity_998.zip')
        self.assertEqual(get_atlas_profile('full998')['projection_path'],
                         ROOT / 'Simulation_G3/anatomy/FS_998_to_20k.npz')

    def test_overrides_reach_the_profile(self):
        legacy = get_atlas_profile('legacy998', anatomy_dir=self.dir)
        self.assertEqual(legacy['projection_path'], self.dir / 'FS_994nmm_to_20k.mat')
        moved = get_atlas_profile('full998', projection_path=self.dir / 'm.npz', connectivity_path=self.dir / 'c.zip')
        self.assertEqual((moved['projection_path'], moved['connectivity_path']), (self.dir / 'm.npz', self.dir / 'c.zip'))
        self.assertEqual(moved['atlas_id'], 'legacy998_full998')

    def test_identity_uses_reference_file_else_published_checksum(self):
        with patch('Simulation_G3.atlas_profiles.ROOT', self.dir):          # no reference map at the default place
            profile = get_atlas_profile('legacy998', projection_path=self.dir / 'elsewhere.mat')
            self.assertEqual(expected_projection_sha256(profile), PROJECTION_SHA256['legacy998_export994'])
            reference = sparse.random(6, 3, density=.5, format='csc', random_state=0)
            (self.dir / 'Simulation_G3/anatomy').mkdir(parents=True)
            sparse.save_npz(self.dir / 'Simulation_G3/anatomy/FS_998_to_20k.npz', reference)
            self.assertEqual(expected_projection_sha256(get_atlas_profile('full998')), projection_hash(reference))

    def test_cli_rejects_a_different_map_under_a_named_atlas(self):
        args = pipeline.build_parser().parse_args(['--engine', 'g3', '--source-type', 'spike_jr', '--atlas', 'full998',
                                                   '--projection-path', str(self.dir / 'm.npz')])
        wrong = SimpleNamespace(n_regions=998, projection_matrix=sparse.eye(998, format='csc'))
        with self.assertRaisesRegex(ValueError, 'differs from the named atlas'):
            pipeline.validate_named_projection(args, wrong)
        self.assertEqual(pipeline.get_projection_path(args), self.dir / 'm.npz')

    def test_cli_accepts_the_named_map_from_another_folder(self):
        source = ROOT / 'Simulation_G3/anatomy/FS_998_to_20k.npz'
        if not source.exists():
            self.skipTest('full998 map not built')
        moved = self.dir / 'copy.npz'
        moved.write_bytes(source.read_bytes())
        args = pipeline.build_parser().parse_args(['--engine', 'g3', '--source-type', 'spike_jr', '--atlas', 'full998',
                                                   '--projection-path', str(moved)])
        backend = SimpleNamespace(n_regions=998, projection_matrix=sparse.load_npz(moved))
        self.assertEqual(pipeline.validate_named_projection(args, backend)['atlas_id'], 'legacy998_full998')

    def test_aal_bundle_from_another_anatomy_dir(self):
        anatomy = self.dir / 'Anatomy'
        atlas_dir, graph = anatomy / 'G4_AAL_cortical', anatomy / 'G3_AAL78_TVB'
        atlas_dir.mkdir(parents=True)
        graph.mkdir()
        atlas = atlas_dir / 'atlas.npz'
        np.savez(atlas, region_names=[f'R{i}' for i in range(78)])
        projection = sparse.eye(78, format='csc')
        sparse.save_npz(atlas_dir / 'projection.npz', projection)
        path = graph / 'connectivity_78.zip'
        path.write_bytes(b'graph-fixture')
        (graph / 'manifest.json').write_text(json.dumps(dict(
            connectivity_file=path.name, connectivity_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            projection_sha256=projection_hash(projection),
            source_files_sha256={str(atlas): hashlib.sha256(atlas.read_bytes()).hexdigest()})))
        profile = get_atlas_profile('aal78', anatomy_dir=anatomy)
        self.assertEqual((profile['projection_path'], profile['connectivity_path']),
                         (atlas_dir / 'projection.npz', path))

    def test_bank_plan_accepts_anatomy_dir_and_checks_the_map(self):
        sparse.save_npz(self.dir / 'FS_994nmm_to_20k.npz', sparse.eye(994, format='csc'))
        plan = dict(atlas='legacy998', anatomy_dir='.', projection_path='FS_994nmm_to_20k.npz',
                    defaults={}, samples=[dict(sample_id='a', signal_type='spike_jr', active_regions=[1])])
        (self.dir / 'plan.json').write_text(json.dumps(plan))
        with self.assertRaisesRegex(ValueError, 'differs from the named atlas'):
            generate_bank(self.dir / 'plan.json', self.dir / 'bank', dry_run=True)


if __name__ == '__main__':
    unittest.main()
