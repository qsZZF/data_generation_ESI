"""T1.10: fixed-seed G1-G4 regression against the references in reports/compose/regression/.

Runs scripts/compose_regression.py --compare in a fresh process (the script pins BLAS to one thread, so the
result does not depend on the caller's thread settings) and requires every array of every generator to be
bit-identical. Skipped when the anatomy assets, the G1 recipe cache or the references are not present.
"""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REFERENCES = ROOT / 'reports/compose/regression'
GENERATORS = ('G1_plain', 'G1_recipe', 'G2_legacy', 'G3_tvb', 'G4_jr')
NEEDED = [ROOT.parents[1] / 'Dataset/Anatomy/Cortex_FS_20k.mat', ROOT.parents[1] / 'Dataset/Anatomy/Gain_20k_FS.mat',
          ROOT / 'generated_simulation_dataset/compose_cache/G1_recipes'] + \
         [REFERENCES / f'{name}.npz' for name in GENERATORS]
AVAILABLE = all(path.exists() for path in NEEDED)


@unittest.skipUnless(AVAILABLE, 'regression assets or references not present')
class G1G4RegressionTest(unittest.TestCase):
    def test_bit_identical_to_references(self):
        run = subprocess.run([sys.executable, '-B', str(ROOT / 'scripts/compose_regression.py'), '--compare'],
                             cwd=ROOT, capture_output=True, text=True, timeout=1800)
        out = run.stdout[run.stdout.index('{'):]           # TVB logs a warning line to stdout first
        result = json.loads(out)
        for name in GENERATORS:
            with self.subTest(generator=name):
                self.assertTrue(result[name]['identical'], result[name])
        self.assertEqual(run.returncode, 0, run.stderr[-2000:])


if __name__ == '__main__':
    unittest.main()
