"""Build the full 998-region vertex map (atlas 'full998') from the legacy 994-region export.

The legacy export (FS_994nmm_to_20k.mat, reshape_to_994) drops TVB regions 7 (rLOF), 325 (rPCUN), 921 (lTP)
and 949 (lMT) and puts the last four regions, 994-997 (all lTT), in their slots. Their cortex was absorbed by
neighbouring regions. This script restores them:

  1. map every 994 slot to its raw TVB index (column idx[s] of the 998 map);
  2. align the mesh to the TVB centres with an affine fit of the slot centroids;
  3. give each dropped region the vertices whose nearest TVB centre (among all 998) is that region, on its
     own hemisphere, keeping the largest mesh-connected piece; those vertices leave their current region.

All other vertices keep their legacy assignment, so the 998 map equals the 994 map outside the four carved
patches. Columns are in raw TVB order, matching TVB output with reshape_to_994=False. Weights are 1 per vertex,
as in the legacy map. The carved boundaries come from nearest-centre assignment, not from the parcellation the
legacy map was made from (that source is not available), so they are approximate.

    python -m Simulation_G3.prepare_full998 [--anatomy-dir Anatomy] [--connectivity ...] [--output ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from Simulation_G2.g2_simulation_core import load_brainstorm_cortex, load_projection_matrix
from Simulation_G2.nmm_bank import projection_hash

ROOT = Path(__file__).resolve().parents[1]
ANATOMY = ROOT / 'Simulation_G3' / 'anatomy'
OUTPUT = ANATOMY / 'FS_998_to_20k.npz'
DROPPED = (7, 325, 921, 949)
MIN_REGION_VERTICES = 4          # smallest region in the legacy map


def legacy_output_indices():
    """Raw TVB index of each legacy 994 output slot (same rule as TVBSourceGenerator._output_region_indices)."""
    indices = np.arange(994)
    indices[list(DROPPED)] = [994, 997, 996, 995]
    return indices


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _centres(connectivity_path):
    with ZipFile(connectivity_path) as archive:
        table = np.loadtxt(archive.open('centres.txt'), dtype=str, ndmin=2)
    return table[:, 0], table[:, 1:4].astype(float)


def build_full998(projection_994, vertices, vert_conn, names, centres):
    """Return (P998 csc [N, 998], report dict). vertices [N, 3] in any units/frame; centres [998, 3]."""
    P = sparse.csc_matrix(projection_994, dtype=float)
    P.eliminate_zeros()
    n_vertices, n_slots = P.shape
    if n_slots != 994 or len(centres) != 998:
        raise ValueError('Expected a 994-region legacy map and 998 TVB centres')
    per_vertex = np.diff(P.tocsr().indptr)
    if np.any(per_vertex != 1):
        raise ValueError('The legacy map must assign every vertex to exactly one region')
    slot = P.tocsr().indices                                       # [N] legacy slot per vertex
    raw = legacy_output_indices()[slot]                            # [N] raw TVB region per vertex

    # affine alignment of mesh coordinates to the TVB centre frame, from slot centroids
    counts = np.bincount(slot, minlength=994)
    centroid = np.stack([np.bincount(slot, weights=vertices[:, k], minlength=994) for k in range(3)], 1) / counts[:, None]
    design = np.c_[centroid, np.ones(994)]
    affine, *_ = np.linalg.lstsq(design, centres[legacy_output_indices()], rcond=None)
    residual = np.linalg.norm(design @ affine - centres[legacy_output_indices()], axis=1)
    aligned = np.c_[vertices, np.ones(n_vertices)] @ affine

    nearest = np.empty(n_vertices, int)
    for start in range(0, n_vertices, 4096):                       # chunked [chunk, 998] distances
        block = aligned[start:start + 4096]
        nearest[start:start + 4096] = np.argmin(((block[:, None] - centres[None]) ** 2).sum(2), 1)

    adjacency = sparse.csr_matrix(vert_conn)
    _, component = connected_components(adjacency, directed=False)
    new_raw = raw.copy()
    report = {}
    for region in DROPPED:
        candidates = np.flatnonzero(nearest == region)
        if candidates.size == 0:
            raise ValueError(f'No vertex is nearest to dropped region {region}')
        # stay on the hemisphere (mesh component) that holds most candidates
        hemi = np.bincount(component[candidates]).argmax()
        candidates = candidates[component[candidates] == hemi]
        sub = adjacency[candidates][:, candidates]
        _, piece = connected_components(sub, directed=False)
        keep = candidates[piece == np.bincount(piece).argmax()]
        hosts = {int(h): int(n) for h, n in zip(*np.unique(raw[keep], return_counts=True))}
        new_raw[keep] = region
        report[int(region)] = dict(name=str(names[region]), n_vertices=int(keep.size),
                                   n_nearest_vertices=int((nearest == region).sum()),
                                   taken_from={str(h): dict(name=str(names[h]), n_vertices=n,
                                                            n_before=int((raw == h).sum()))
                                               for h, n in hosts.items()},
                                   centroid_to_centre_mm=float(np.linalg.norm(aligned[keep].mean(0) - centres[region])))
    sizes = np.bincount(new_raw, minlength=998)
    for region in {h for r in report.values() for h in map(int, r['taken_from'])}:
        report_size = int(sizes[region])
        if report_size < MIN_REGION_VERTICES:
            raise ValueError(f'Region {region} would keep only {report_size} vertices')
    for entry in report.values():
        for host, info in entry['taken_from'].items():
            info['n_after'] = int(sizes[int(host)])
    if np.any(sizes == 0):
        raise ValueError(f'Empty regions: {np.flatnonzero(sizes == 0).tolist()}')

    P998 = sparse.csc_matrix((np.ones(n_vertices), (np.arange(n_vertices), new_raw)), shape=(n_vertices, 998))
    summary = dict(alignment_residual_mm=dict(median=float(np.median(residual)), p95=float(np.percentile(residual, 95)),
                                              max=float(residual.max())),
                   region_vertices=dict(min=int(sizes.min()), median=float(np.median(sizes)), max=int(sizes.max())),
                   vertices_reassigned=int((new_raw != raw).sum()), restored_regions=report)
    return P998, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--anatomy-dir', default=str(ROOT / 'Anatomy'),
                        help='folder with FS_994nmm_to_20k.mat and Cortex_FS_20k.mat')
    parser.add_argument('--connectivity', default=str(ANATOMY / 'connectivity_998.zip'))
    parser.add_argument('--output', default=str(OUTPUT))
    args = parser.parse_args(argv)
    anatomy = Path(args.anatomy_dir)
    projection_path, cortex_path = anatomy / 'FS_994nmm_to_20k.mat', anatomy / 'Cortex_FS_20k.mat'
    cortex = load_brainstorm_cortex(cortex_path, use_cortex_mask=False)
    vertices = cortex['Vertices'].T if cortex['Vertices'].shape[0] == 3 else cortex['Vertices']
    projection = load_projection_matrix(projection_path, n_vertices=len(vertices))
    names, centres = _centres(args.connectivity)
    P998, summary = build_full998(projection, vertices * 1000.0, cortex['VertConn'], names, centres)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(output, P998)
    manifest = dict(atlas_id='legacy998_full998', projection_file=output.name, projection_sha256=projection_hash(P998),
                    n_regions=998, column_order='raw TVB connectivity_998 order (reshape_to_994=False)',
                    method=('legacy 994 map with each slot moved to its raw TVB column; dropped regions '
                            f'{list(DROPPED)} restored from vertices whose nearest affine-aligned TVB centre is that '
                            'region (own hemisphere, largest connected piece)'),
                    source_files_sha256={projection_path.name: _sha256(projection_path),
                                         cortex_path.name: _sha256(cortex_path),
                                         Path(args.connectivity).name: _sha256(args.connectivity)},
                    **summary)
    manifest_path = output.with_name(output.stem + '.manifest.json')
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: manifest[k] for k in ('projection_sha256', 'alignment_residual_mm', 'region_vertices',
                                               'vertices_reassigned')}, indent=1))
    for region, entry in summary['restored_regions'].items():
        print(region, entry['name'], entry['n_vertices'], 'vertices from',
              {f"{h} {i['name']}": f"{i['n_before']}->{i['n_after']}" for h, i in entry['taken_from'].items()})
    print(output)


if __name__ == '__main__':
    main()
