"""Named atlas assets shared by the G3 producer and G2 projection interface."""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json

import numpy as np
from scipy.sparse import load_npz
from Simulation_G2.nmm_bank import projection_hash

ROOT = Path(__file__).resolve().parents[1]
ATLAS_CHOICES = ("legacy998", "full998", "aal78", "aal78_membership")

# Published identity of the named vertex maps (Simulation_G2.nmm_bank.projection_hash). A map supplied from another
# location must match: a path override changes where the file is read, never which atlas it is.
PROJECTION_SHA256 = {
    "legacy998_export994": "d7735af4fb8e0f49314927015015cbc96c08fed1ea94a8f5cf001e5251dc2fd1",
    "legacy998_full998": "185c454edfff399e531978b8b52e7d5e276682e359a5fae65d244b81f21e7051",
}


def get_atlas_profile(name=None, *, anatomy_dir=None, projection_path=None, connectivity_path=None):
    """Named atlas assets. All paths are optional overrides of the code-tree defaults:

    anatomy_dir        folder that replaces <root>/Anatomy (FS_994nmm_to_20k.mat, G4_AAL_cortical*/, G3_AAL78*_TVB/)
    projection_path    the vertex map itself (for AAL: its projection.npz; atlas.npz and manifest.json sit beside it)
    connectivity_path  the TVB connectivity zip
    """
    anatomy = Path(anatomy_dir) if anatomy_dir else ROOT / "Anatomy"
    if name in (None, "legacy998", "full998"):
        full = name == "full998"
        default_map = (ROOT / "Simulation_G3/anatomy/FS_998_to_20k.npz" if full
                       else ROOT / "Anatomy/FS_994nmm_to_20k.mat")
        if projection_path:
            projection = Path(projection_path)
        elif full:
            projection = default_map
        else:
            projection = anatomy / "FS_994nmm_to_20k.mat"
        atlas_id = "legacy998_full998" if full else "legacy998_export994"
        # full998: all 998 TVB regions in raw order; the four regions the legacy export drops are restored on the
        # mesh by Simulation_G3/prepare_full998.py (see FS_998_to_20k.manifest.json).
        return dict(atlas_id=atlas_id, n_regions=998 if full else 994, n_regions_raw=998,
                    connectivity_path=(Path(connectivity_path) if connectivity_path
                                       else ROOT / "Simulation_G3/anatomy/connectivity_998.zip"),
                    projection_path=projection, reference_projection_path=default_map,
                    projection_sha256=PROJECTION_SHA256[atlas_id],
                    reshape_to_994=not full, region_names=None)
    if name not in ("aal78", "aal78_membership"):
        raise ValueError(f"Unknown atlas {name!r}; choose from {ATLAS_CHOICES}")
    membership = name == 'aal78_membership'
    if projection_path:
        projection_path = Path(projection_path)
        atlas_dir = projection_path.parent
    else:
        atlas_dir = anatomy / ('G4_AAL_cortical_membership' if membership else 'G4_AAL_cortical')
        projection_path = atlas_dir / 'projection.npz'
    atlas_path = atlas_dir / 'atlas.npz'
    connectivity_path = (Path(connectivity_path) if connectivity_path else
                         anatomy / ('G3_AAL78_membership_TVB/connectivity_78.zip' if membership
                                    else 'G3_AAL78_TVB/connectivity_78.zip'))
    metadata = load_connectivity_metadata(connectivity_path)
    if metadata is None:
        raise ValueError('Build the verified AAL bundle first: python -m Simulation_G3.prepare_aal_tvb')
    expected_atlas = [digest for path, digest in metadata['source_files_sha256'].items()
                      if Path(path).name == 'atlas.npz']
    if expected_atlas != [hashlib.sha256(atlas_path.read_bytes()).hexdigest()]:
        raise ValueError('AAL atlas bundle differs from the connectivity build')
    if projection_hash(load_npz(projection_path)) != metadata['projection_sha256']:
        raise ValueError('AAL projection differs from the connectivity build')
    expected_mode = 'membership' if membership else 'area_unit_sum'
    manifest_path = atlas_dir / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {}
    with np.load(atlas_path, allow_pickle=False) as atlas:
        names = atlas["region_names"].tolist()
        array_mode = str(atlas['projection_mode'].item()) if 'projection_mode' in atlas else 'area_unit_sum'
    if (array_mode != expected_mode or manifest.get('projection_mode', 'area_unit_sum') != expected_mode
            or metadata.get('projection_mode', 'area_unit_sum') != expected_mode):
        raise ValueError('AAL projection mode differs from the named atlas or connectivity sidecar')
    if len(names) != 78 or len(set(names)) != 78:
        raise ValueError("Expected 78 distinct cortical AAL parcel names")
    return dict(atlas_id="aal78_cortical_fsaverage5_regfusion" + ('_membership' if membership else ''),
                projection_mode=expected_mode, n_regions=78, n_regions_raw=78,
                connectivity_path=connectivity_path, projection_path=projection_path,
                reshape_to_994=False, region_names=names)


def expected_projection_sha256(profile):
    """Identity a projection must have to count as this named atlas: the map at the code-tree default location
    when that file exists, else the published checksum, else (custom profiles) the profile's own file."""
    reference = profile.get('reference_projection_path')
    if reference is not None and Path(reference).exists():
        from Simulation_G2.g2_simulation_core import load_projection_matrix
        return projection_hash(load_projection_matrix(reference))
    if profile.get('projection_sha256'):
        return profile['projection_sha256']
    from Simulation_G2.g2_simulation_core import load_projection_matrix
    return projection_hash(load_projection_matrix(profile['projection_path']))


def validate_atlas_connectivity(profile, path):
    """A matching matrix size alone cannot establish matching parcel order."""
    with ZipFile(path) as archive:
        names = np.loadtxt(archive.open('centres.txt'), dtype=str, ndmin=2)[:, 0].tolist()
    if len(names) != profile['n_regions_raw']:
        raise ValueError('Connectivity region count differs from the named atlas')
    if profile['region_names'] is not None and names != profile['region_names']:
        raise ValueError('Connectivity region order differs from the named atlas')


def load_connectivity_metadata(path):
    """Carry verified bundle assumptions into each simulation, if supplied."""
    path = Path(path)
    sidecar = path.parent / 'manifest.json'
    if not sidecar.exists():
        return None
    content = sidecar.read_bytes()
    metadata = json.loads(content)
    if metadata.get('connectivity_file') != path.name:
        return None
    if hashlib.sha256(path.read_bytes()).hexdigest() != metadata.get('connectivity_sha256'):
        raise ValueError('Connectivity checksum differs from its bundle manifest')
    return {**metadata, 'manifest_sha256': hashlib.sha256(content).hexdigest()}
