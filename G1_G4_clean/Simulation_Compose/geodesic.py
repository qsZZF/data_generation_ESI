"""Geodesic distance on the cortex mesh (T2.08).

Two solvers:
- ``dijkstra``: shortest paths along mesh edges (the G-Compose default until T2.08). Edge paths zig-zag, so distances
  are biased high, and the bias does not shrink when the mesh is refined.
- ``heat``: the heat method (Crane, Weischedel & Wardetzky 2013): diffuse a unit impulse for a short time t, normalize
  the gradient of the result, and recover the distance by a Poisson solve. It converges to the surface geodesic as the
  mesh is refined. Both systems are factorized once per mesh.

Distances are computed on faces whose three vertices are all in the cortex mask. A masked vertex that touches no such
face falls back to its Dijkstra distance (counted in ``fallback_vertices``). Other connected components get inf.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import splu


def cotan_laplacian(vertices, faces):
    """Positive semidefinite cotangent Laplacian L and lumped (barycentric) mass vector."""
    v = np.asarray(vertices, np.float64)
    f = np.asarray(faces, np.int64)
    n = len(v)
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cross = np.cross(p1 - p0, p2 - p0)
    double_area = np.linalg.norm(cross, axis=1)
    rows, cols, vals = [], [], []
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):            # angle at a, opposite edge (b, c)
        u, w = v[f[:, b]] - v[f[:, a]], v[f[:, c]] - v[f[:, a]]
        cot = np.einsum('ij,ij->i', u, w) / np.maximum(np.linalg.norm(np.cross(u, w), axis=1), 1e-300)
        rows += [f[:, b], f[:, c]]
        cols += [f[:, c], f[:, b]]
        vals += [-0.5 * cot, -0.5 * cot]
    off = sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    lap = off - sparse.diags(np.asarray(off.sum(axis=1)).ravel())
    mass = np.zeros(n)
    for k in range(3):
        np.add.at(mass, f[:, k], double_area / 6.0)
    return lap.tocsc(), mass


def mean_edge_length(vertices, faces):
    v, f = np.asarray(vertices, np.float64), np.asarray(faces, np.int64)
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    return float(np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1).mean())


class HeatGeodesic:
    """Heat-method distances from single sources; ``t = time_factor * h^2`` with h the mean edge length."""

    def __init__(self, vertices, faces, mask=None, time_factor=1.0, fallback_graph=None):
        v = np.asarray(vertices, np.float64)
        f = np.asarray(faces, np.int64)
        n = len(v)
        mask = np.ones(n, bool) if mask is None else np.asarray(mask, bool)
        f = f[mask[f].all(axis=1)]
        self.n, self.v, self.f, self.mask = n, v, f, mask
        self.lap, self.mass = cotan_laplacian(v, f)
        self.h = mean_edge_length(v, f)
        self.t = float(time_factor) * self.h ** 2
        self.time_factor = float(time_factor)
        covered = np.zeros(n, bool)
        covered[f.ravel()] = True
        self.covered = covered
        self.fallback = np.flatnonzero(mask & ~covered)
        self.fallback_graph = fallback_graph
        # components of the face mesh (vertices not on any face are their own component)
        e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        adj = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
        self.n_components, self.component = connected_components(adj, directed=False)
        reg = sparse.diags(np.where(covered, self.mass, 1.0))
        self._heat = splu((reg + self.t * self.lap).tocsc())
        # Poisson step: L is singular on each component; a tiny mass term fixes the constant
        self._poisson = splu((self.lap + 1e-10 * reg).tocsc())
        p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        normal = np.cross(p1 - p0, p2 - p0)
        self._double_area = np.linalg.norm(normal, axis=1)
        self._unit_normal = normal / np.maximum(self._double_area, 1e-300)[:, None]
        self._edges = [(p2 - p1), (p0 - p2), (p1 - p0)]                # edge opposite vertex k
        cots = []
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            u, w = v[f[:, b]] - v[f[:, a]], v[f[:, c]] - v[f[:, a]]
            cots.append(np.einsum('ij,ij->i', u, w) / np.maximum(np.linalg.norm(np.cross(u, w), axis=1), 1e-300))
        self._cot = cots                                                 # cot of the angle at vertex k
        self._adj = adj.tocsr() + adj.T.tocsr()

    def _ring(self, source):
        row = self._adj.getrow(int(source))
        return row.indices[row.data > 0]

    def distance(self, source):
        source = int(source)
        n, f = self.n, self.f
        delta = np.zeros(n)
        delta[source] = 1.0
        u = self._heat.solve(delta)
        # per-face gradient of u: (1 / 2A) sum_k u_k (N x e_k)
        grad = np.zeros((len(f), 3))
        for k in range(3):
            grad += u[f[:, k]][:, None] * np.cross(self._unit_normal, self._edges[k])
        grad /= np.maximum(self._double_area, 1e-300)[:, None]
        norm = np.linalg.norm(grad, axis=1)
        X = -np.divide(grad, norm[:, None], out=np.zeros_like(grad), where=norm[:, None] > 0)
        # integrated divergence at vertices: 1/2 sum over faces [cot(theta_1) (e_1 . X) + cot(theta_2) (e_2 . X)]
        div = np.zeros(n)
        v = self.v
        for k, (a, b, c) in enumerate(((0, 1, 2), (1, 2, 0), (2, 0, 1))):
            # at vertex a: edges a->b (opposite angle at c) and a->c (opposite angle at b)
            e1 = v[f[:, b]] - v[f[:, a]]
            e2 = v[f[:, c]] - v[f[:, a]]
            contrib = 0.5 * (self._cot[c] * np.einsum('ij,ij->i', e1, X) + self._cot[b] * np.einsum('ij,ij->i', e2, X))
            np.add.at(div, f[:, a], contrib)
        phi = self._poisson.solve(div)
        # sign: phi grows away from the source on its component
        same = (self.component == self.component[source]) & self.covered
        if np.median(phi[same] - phi[source]) < 0:
            phi = -phi
        # offset: the heat solution is smoothed over ~sqrt(t) around the source, which shifts every distance by a
        # near-constant amount; fix the constant on the source's 1-ring, where the geodesic is the edge itself
        ring = self._ring(source)
        if len(ring):
            phi = phi - np.median(phi[ring] - np.linalg.norm(self.v[ring] - self.v[source], axis=1))
        else:
            phi = phi - phi[source]
        out = np.full(n, np.inf)
        out[same] = np.maximum(phi[same], 0.0)
        out[source] = 0.0
        if len(self.fallback) and self.fallback_graph is not None:
            d = dijkstra(self.fallback_graph, directed=False, indices=source)
            out[self.fallback] = d[self.fallback]
        return out


def midpoint_subdivide(vertices, faces):
    """Split every triangle into four at edge midpoints (the surface is unchanged). Returns the new vertices, faces and
    the indices of the original vertices (0..n-1, kept in place)."""
    v = np.asarray(vertices, np.float64)
    f = np.asarray(faces, np.int64)
    n = len(v)
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    key = np.sort(e, axis=1)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    mids = 0.5 * (v[uniq[:, 0]] + v[uniq[:, 1]])
    m = n + inv.reshape(3, -1).T                                          # midpoint of edges (01, 12, 20) per face
    a, b, c = f[:, 0], f[:, 1], f[:, 2]
    m01, m12, m20 = m[:, 0], m[:, 1], m[:, 2]
    new_faces = np.vstack([np.c_[a, m01, m20], np.c_[m01, b, m12], np.c_[m20, m12, c], np.c_[m01, m12, m20]])
    return np.vstack([v, mids]), new_faces, uniq


def diffuse(columns, vertices, faces, mask, sigma_mm, steps=4):
    """Smooth vertex fields (n x k) by heat diffusion on the cortex-mask mesh for time t = sigma^2 / 2 (a Gaussian of
    width sigma on a flat sheet), in ``steps`` implicit steps. Constants are preserved (a partition of unity stays one);
    vertices off the mesh keep their values."""
    v = np.asarray(vertices, np.float64)
    f = np.asarray(faces, np.int64)
    mask = np.asarray(mask, bool)
    f = f[mask[f].all(axis=1)]
    lap, mass = cotan_laplacian(v, f)
    covered = np.zeros(len(v), bool)
    covered[f.ravel()] = True
    m = np.where(covered, mass, 1.0)
    dt = sigma_mm ** 2 / 2.0 / steps
    solver = splu((sparse.diags(m) + dt * lap).tocsc())
    x = np.asarray(columns.toarray() if sparse.issparse(columns) else columns, np.float64)
    squeeze = x.ndim == 1
    x = x[:, None] if squeeze else x.copy()
    for _ in range(steps):
        x = solver.solve(m[:, None] * x)
    return x[:, 0] if squeeze else x
