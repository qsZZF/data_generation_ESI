"""Build the G-Compose geometry cache (LBO, hierarchy, depth proxies) once."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Simulation_Compose.config import load_config
from Simulation_Compose.geometry import build_geometry, save_geometry


def load_leadfields(cfg):
    from Simulation_G2.g2_simulation_core import load_brainstorm_leadfield
    # Only an EEG forward exists for this surface; MEG would be added here as a second entry.
    return {'eeg': load_brainstorm_leadfield(cfg['assets']['leadfield'], n_vertices=20484)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    path = Path(cfg['assets']['geometry_cache'])
    if path.exists() and not args.force:
        raise FileExistsError(f'{path} exists; pass --force to rebuild')
    bundle = build_geometry(cfg, load_leadfields(cfg))
    save_geometry(path, bundle)
    metadata = json.loads(str(bundle['metadata_json']))
    metadata['cache_bytes'] = path.stat().st_size
    print(json.dumps(metadata, indent=1))


if __name__ == '__main__':
    main()
