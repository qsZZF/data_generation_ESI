"""Geometry precomputation for G-Compose (computed once, cached to disk).

All lengths are mm on the Brainstorm ``Cortex_FS_20k`` surface, the same surface
as the leadfield. Vertex order is never changed. The surface is fsaverage5 in
FreeSurfer vertex order (faces are checked against the Nilearn GIFTIs), so the
fsaverage spheres and sulc maps apply by index.

LBO: per hemisphere, cotangent stiffness L and lumped mass M on the cortex-mask
submesh (medial wall excluded and set to zero), generalized problem
L phi = lambda M phi, phi M-orthonormal. The constant mode is kept.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree

from Simulation_G1.geometry import _fem_matrices
from Simulation_G1.geodesic import mesh_edge_graph
from Simulation_G1.g1_simulation_core import coordinate_unit_scale_to_mm, normalize_cortex

N_HEMI = {2: 162, 3: 642, 4: 2562, 5: 10242}
GEOMETRY_SCHEMA = 'g-compose-geometry-v1'


def _sha(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        digest.update(str(array.dtype).encode() + str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _read_gifti(path):
    import nibabel as nib
    image = nib.load(str(path))
    return [np.asarray(array.data) for array in image.darrays]


def load_surface(cortex_path):
    """Return vertices (mm), zero-based faces, adjacency and the Desikan cortex mask."""
    from Simulation_G2.g2_simulation_core import load_brainstorm_cortex
    cortex = load_brainstorm_cortex(cortex_path)
    vertices, faces, adjacency = normalize_cortex(cortex['Vertices'], cortex['Faces'], cortex['VertConn'])
    vertices = vertices * coordinate_unit_scale_to_mm(vertices)
    mask = cortex.get('CortexMask')
    if mask is None:
        raise ValueError('G-Compose requires the embedded cortex mask (medial wall)')
    return dict(vertices=vertices, faces=faces, adjacency=adjacency, mask=np.asarray(mask, bool),
                mask_provenance=cortex.get('CortexMaskProvenance'))


def average_reference(leadfield):
    leadfield = np.asarray(leadfield, dtype=np.float64)
    return leadfield - leadfield.mean(axis=0, keepdims=True)


def hemisphere_lbo(vertices, faces, mask, hemi_index, n_modes, tol):
    """LBO modes of one hemisphere's cortex submesh; returns full-length rows."""
    n_vertices = len(vertices)
    in_hemi = np.zeros(n_vertices, bool)
    in_hemi[hemi_index] = True
    keep_face = np.all(mask[faces] & in_hemi[faces], axis=1)
    used = np.unique(faces[keep_face])
    local = -np.ones(n_vertices, np.int64)
    local[used] = np.arange(len(used))
    stiffness, mass, adjacency = _fem_matrices(vertices[used], local[faces[keep_face]])
    n_components, _ = connected_components(adjacency, directed=False)
    inverse_sqrt = 1.0 / np.sqrt(mass)
    normalized = sparse.diags(inverse_sqrt) @ stiffness @ sparse.diags(inverse_sqrt)
    scale = max(float(np.median(normalized.diagonal())), np.finfo(float).tiny)
    values, vectors = eigsh(normalized, k=n_modes, sigma=-scale * 1e-8, which='LM', tol=tol,
                            v0=np.random.default_rng(0).normal(size=len(used)))
    order = np.argsort(values)
    values, vectors = values[order], vectors[:, order]
    modes = inverse_sqrt[:, None] * vectors
    signs = np.sign(modes[np.argmax(np.abs(modes), axis=0), np.arange(n_modes)])
    modes *= np.where(signs == 0, 1.0, signs)
    full = np.zeros((n_vertices, n_modes))
    full[used] = modes
    full_mass = np.zeros(n_vertices)
    full_mass[used] = mass
    dropped = np.flatnonzero(mask & in_hemi & (local < 0))
    return dict(modes=full, eigenvalues=values, mass=full_mass, n_components=int(n_components),
                lbo_vertices=used, isolated_mask_vertices=dropped)


def _unit(points):
    return points / np.linalg.norm(points, axis=1, keepdims=True)


def build_hierarchy(sphere5, levels, spheres, atol):
    """Nesting check and nearest-parent maps between successive levels.

    ``spheres[l]`` is the stacked (lh, rh) sphere of level l. Parents are found
    within the same hemisphere by nearest direction on the unit sphere.
    """
    report, parents = {}, {}
    for level in levels[1:]:
        n = N_HEMI[level]
        nested, same_index = [], []
        for hemi in range(2):
            fine = sphere5[hemi * N_HEMI[5]: hemi * N_HEMI[5] + n]
            coarse = spheres[level][hemi * n:(hemi + 1) * n]
            nested.append(float(np.max(np.abs(fine - coarse))))
            # Index nesting: the closest level-l vertex to fs5 vertex i (i < N_l) is vertex i.
            _, nearest = cKDTree(_unit(coarse)).query(_unit(fine))
            same_index.append(bool(np.array_equal(nearest, np.arange(n))))
        report[f'fs{level}_is_first_vertices_of_fs5'] = dict(
            max_abs_coordinate_difference=max(nested), within_tolerance=bool(max(nested) <= atol),
            tolerance=atol, index_nested=bool(all(same_index)))
    for fine_level, coarse_level in zip(levels[:-1], levels[1:]):
        n_fine, n_coarse = N_HEMI[fine_level], N_HEMI[coarse_level]
        parent = np.empty(2 * n_fine, np.int64)
        angles = np.empty(2 * n_fine)
        for hemi in range(2):
            fine = _unit(spheres[fine_level][hemi * n_fine:(hemi + 1) * n_fine])
            coarse = _unit(spheres[coarse_level][hemi * n_coarse:(hemi + 1) * n_coarse])
            distance, index = cKDTree(coarse).query(fine)
            parent[hemi * n_fine:(hemi + 1) * n_fine] = index + hemi * n_coarse
            angles[hemi * n_fine:(hemi + 1) * n_fine] = 2 * np.degrees(np.arcsin(np.clip(distance / 2, 0, 1)))
        parents[(fine_level, coarse_level)] = parent
        report[f'fs{fine_level}_to_fs{coarse_level}'] = dict(
            every_vertex_has_parent=bool(np.all(parent >= 0)),
            max_parent_angle_deg=float(angles.max()),
            max_parent_distance_mm_on_100mm_sphere=float(np.radians(angles.max()) * 100.0),
            children_per_parent=dict(zip(('min', 'median', 'max'), np.percentile(
                np.bincount(parent, minlength=2 * n_coarse), [0, 50, 100]).tolist())))
    composite = {levels[0]: np.arange(2 * N_HEMI[levels[0]])}
    for fine_level, coarse_level in zip(levels[:-1], levels[1:]):
        composite[coarse_level] = parents[(fine_level, coarse_level)][composite[fine_level]]
    return parents, composite, report


def build_geometry(cfg, leadfields):
    """Compute the full cache dictionary; ``leadfields`` maps modality -> (C, N)."""
    start = time.perf_counter()
    assets, gcfg = cfg['assets'], cfg['geometry']
    surface = load_surface(assets['cortex'])
    vertices, faces, mask = surface['vertices'], surface['faces'], surface['mask']
    n_vertices = len(vertices)
    n5 = N_HEMI[5]
    if n_vertices != 2 * n5:
        raise ValueError('G-Compose expects an fsaverage5 surface with 20,484 vertices')
    hemisphere = (np.arange(n_vertices) >= n5).astype(np.int8)
    if np.any(hemisphere[faces].min(axis=1) != hemisphere[faces].max(axis=1)):
        raise ValueError('Faces cross hemispheres; hemisphere split by index is invalid')
    gifti = Path(assets['fsaverage_gifti_dir'])
    gifti2 = Path(assets['fsaverage2_gifti_dir'])
    spheres, sulc, fs_faces = {}, None, []
    for level in gcfg['hierarchy_levels']:
        folder = gifti2 if level == 2 else gifti
        parts = [_read_gifti(folder / f'fsaverage{level}_sphere_{h}.gii.gz') for h in ('lh', 'rh')]
        spheres[level] = np.vstack([np.asarray(p[0], np.float64) for p in parts])
        if level == 5:
            fs_faces = np.vstack([parts[0][1], parts[1][1] + n5])
    faces_identical = (set(map(tuple, np.sort(fs_faces, 1))) == set(map(tuple, np.sort(faces, 1))))
    if not faces_identical:
        raise ValueError('Cortex faces differ from fsaverage5; sphere/sulc correspondence by index is invalid')
    sulc = np.concatenate([np.asarray(_read_gifti(gifti / f'fsaverage5_sulc_{h}.gii.gz')[0], np.float64)
                           for h in ('lh', 'rh')])
    parents, composite, hierarchy_report = build_hierarchy(spheres[5], gcfg['hierarchy_levels'], spheres,
                                                           gcfg['nesting_atol'])
    K = int(gcfg['lbo_modes_per_hemisphere'])
    lbo = [hemisphere_lbo(vertices, faces, mask, np.flatnonzero(hemisphere == h), K, gcfg['lbo_eigensolver_tol'])
           for h in range(2)]
    graph = mesh_edge_graph(vertices, surface['adjacency'], mask)
    edge_lengths = sparse.triu(graph).data
    depth = {f'{name}_column_norm': np.linalg.norm(average_reference(G), axis=0) for name, G in leadfields.items()}
    out = dict(
        vertices=vertices, faces=faces, mask=mask, hemisphere=hemisphere, sulc=sulc,
        sphere=spheres[5], phi=np.hstack([lbo[0]['modes'], lbo[1]['modes']]),
        eigenvalues=np.concatenate([lbo[0]['eigenvalues'], lbo[1]['eigenvalues']]),
        mode_hemisphere=np.repeat(np.arange(2), K).astype(np.int8),
        mode_rank=np.tile(np.arange(K), 2).astype(np.int32),
        mass=lbo[0]['mass'] + lbo[1]['mass'],
        graph_data=graph.data, graph_indices=graph.indices, graph_indptr=graph.indptr,
        **{f'parent_fs{a}_fs{b}': p for (a, b), p in parents.items()},
        **{f'composite_parent_fs{level}': p for level, p in composite.items() if level != 5},
        **{f'sphere_fs{level}': s for level, s in spheres.items() if level != 5},
        **{f'depth_{key}': value for key, value in depth.items()},
    )
    metadata = dict(
        schema=GEOMETRY_SCHEMA, lbo_modes_per_hemisphere=K, n_vertices=n_vertices,
        cortex_vertices=int(mask.sum()), medial_wall_vertices=int((~mask).sum()),
        mask_provenance=surface['mask_provenance'], faces_identical_to_fsaverage5=bool(faces_identical),
        mean_edge_length_mm=float(edge_lengths.mean()), median_edge_length_mm=float(np.median(edge_lengths)),
        lbo_components=[item['n_components'] for item in lbo],
        lbo_isolated_mask_vertices=[int(len(item['isolated_mask_vertices'])) for item in lbo],
        hierarchy=hierarchy_report, depth_proxies=sorted(out_key for out_key in depth),
        surface_sha256=_sha(vertices, faces, mask.astype(np.uint8)),
        leadfield_sha256={name: _sha(np.asarray(G, np.float64)) for name, G in leadfields.items()},
        sulc_depth_correlation={key: float(np.corrcoef(sulc[mask], value[mask])[0, 1]) for key, value in depth.items()},
        geometry_seconds=None)
    metadata['geometry_seconds'] = time.perf_counter() - start
    out['metadata_json'] = np.asarray(json.dumps(metadata, sort_keys=True))
    return out


def save_geometry(path, bundle):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.partial.npz')
    np.savez(temporary, **bundle)
    temporary.replace(path)


class Geometry:
    """Read-only view of the cache with geodesic queries."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as archive:
            self.data = {key: archive[key] for key in archive.files}
        self.metadata = json.loads(str(self.data.pop('metadata_json')))
        if self.metadata.get('schema') != GEOMETRY_SCHEMA:
            raise ValueError('Unsupported G-Compose geometry cache')
        d = self.data
        self.vertices, self.mask, self.hemisphere = d['vertices'], d['mask'], d['hemisphere']
        self.phi, self.eigenvalues, self.mass = d['phi'], d['eigenvalues'], d['mass']
        self.mode_hemisphere, self.mode_rank = d['mode_hemisphere'], d['mode_rank']
        self.n_vertices = len(self.vertices)
        self.graph = sparse.csr_matrix((d['graph_data'], d['graph_indices'], d['graph_indptr']),
                                       shape=(self.n_vertices, self.n_vertices))
        self.cortex_index = np.flatnonzero(self.mask)
        self.path = Path(path)
        self.sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        self._normals = None
        self.distance_method, self.heat_time_factor, self._heat = 'dijkstra', 1.0, None

    def set_distance(self, method, time_factor=1.0):
        """Geodesic solver for footprints (T2.08): 'dijkstra' (mesh edges, biased ~+8 %) or 'heat' (heat method)."""
        if method not in ('dijkstra', 'heat'):
            raise ValueError(f'unknown geodesic solver {method!r}')
        if (method, float(time_factor)) != (self.distance_method, self.heat_time_factor):
            self._heat = None
        self.distance_method, self.heat_time_factor = method, float(time_factor)

    def parents(self, level):
        """fs5 vertex -> parent index at ``level`` (fs5 maps to itself)."""
        return np.arange(self.n_vertices) if level == 5 else self.data[f'composite_parent_fs{level}']

    def depth(self, name):
        return self.data[f'depth_{name}']

    def geodesic(self, centre, radius_mm):
        """Geodesic distances (mm) from ``centre`` with the configured solver; inf beyond ``radius_mm``."""
        if self.distance_method == 'dijkstra':
            return dijkstra(self.graph, directed=False, indices=int(centre), limit=float(radius_mm))
        if self._heat is None:
            from .geodesic import HeatGeodesic
            self._heat = HeatGeodesic(self.vertices, self.data['faces'], self.mask, self.heat_time_factor,
                                      fallback_graph=self.graph)
        d = self._heat.distance(int(centre))
        d[d > float(radius_mm)] = np.inf
        return d

    @property
    def normals(self):
        if self._normals is None:
            faces = self.data['faces']
            points = self.vertices[faces]
            face_normal = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
            normals = np.zeros_like(self.vertices)
            for column in range(3):
                np.add.at(normals, faces[:, column], face_normal)
            self._normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        return self._normals
