"""Pooling of fs5 source arrays to coarser fsaverage levels, computed on the fly (T1.09; plan WP6: "pooling by unit
and valid mask, computed on the fly; the pooling operator is shared with the model code").

Rule (G-Compose labels config: unweighted child mean, medial wall excluded; open question 6 keeps it unweighted):
  intensive units  (`relative` activity, current density)  mean over the valid fs5 children of each parent
  extensive units  (`A*m`, dipole moment)                   sum over the valid children (total moment of the region)
Level 5 is the fs5 array itself with invalid vertices zeroed. A parent without a valid child has an empty row and is
False in `valid_mask(level)`; a model must mask it out of the loss instead of reading it as zero activity.

Model code imports `PoolingOperator` from here (numpy / scipy only; `coo()` hands the matrix to any framework), and
checks `digest()` against the one recorded in the dataset manifest, so data and model pool the same way.
"""
from __future__ import annotations

import hashlib

import numpy as np
from scipy import sparse

INTENSIVE = ('relative', 'A*m/m^2', 'nA*m/mm^2')
EXTENSIVE = ('A*m',)
WEIGHTINGS = ('unweighted_mean',)


def _kind(units):
    if units in INTENSIVE:
        return 'mean'
    if units in EXTENSIVE:
        return 'sum'
    raise ValueError(f'no pooling rule for source units {units!r} (known: {INTENSIVE + EXTENSIVE})')


class PoolingOperator:
    """fs5 → level-l pooling. `parents[l]`: fs5 vertex → parent index at level l; `valid`: fs5 vertices that can
    carry a label (cortex mask, medial wall excluded)."""

    def __init__(self, parents, valid, *, weighting='unweighted_mean'):
        if weighting not in WEIGHTINGS:
            raise NotImplementedError(f'pooling weighting {weighting!r}; only {WEIGHTINGS} (open question 6)')
        self.valid = np.asarray(valid, bool)
        self.n_vertices = int(self.valid.size)
        self.parents = {int(k): np.asarray(v, np.int64) for k, v in parents.items()}
        for level, p in self.parents.items():
            if p.shape != (self.n_vertices,):
                raise ValueError(f'parents of level {level} have shape {p.shape}, expected ({self.n_vertices},)')
        self.weighting = weighting
        self.levels = tuple(sorted(self.parents, reverse=True))
        self._cache = {}

    @classmethod
    def from_geometry(cls, geometry, levels=(4, 3, 2), *, exclude_medial_wall=True):
        valid = geometry.mask if exclude_medial_wall else np.ones(geometry.n_vertices, bool)
        return cls({int(level): geometry.parents(int(level)) for level in levels}, valid)

    def n_parents(self, level):
        return self.n_vertices if level == 5 else int(self.parents[level].max()) + 1

    def matrix(self, level, units='relative'):
        """Sparse (n_parents × n_vertices) operator; rows of parents without a valid child are empty."""
        key = (int(level), _kind(units))
        if key not in self._cache:
            columns = np.flatnonzero(self.valid)
            if level == 5:
                m = sparse.csr_matrix((np.ones(columns.size), (columns, columns)), shape=(self.n_vertices,) * 2)
            else:
                parent = self.parents[level]
                n = self.n_parents(level)
                if key[1] == 'mean':          # same construction as Simulation_Compose.compose.averaging_matrix
                    counts = np.bincount(parent[columns], minlength=n).astype(float)
                    weights = 1.0 / counts[parent[columns]]
                else:
                    weights = np.ones(columns.size)
                m = sparse.csr_matrix((weights, (parent[columns], columns)), shape=(n, self.n_vertices))
            self._cache[key] = m
        return self._cache[key]

    def valid_mask(self, level):
        """Level-l units that carry a label (at least one valid fs5 child)."""
        if level == 5:
            return self.valid.copy()
        return np.bincount(self.parents[level][self.valid], minlength=self.n_parents(level)) > 0

    def pool(self, x, level, units='relative'):
        """x: (n_vertices, ...) → (n_parents(level), ...)."""
        x = np.asarray(x)
        if x.shape[0] != self.n_vertices:
            raise ValueError(f'first axis is {x.shape[0]}, expected {self.n_vertices} fs5 vertices')
        flat = x.reshape(self.n_vertices, -1)
        return np.asarray(self.matrix(level, units) @ flat).reshape((-1,) + x.shape[1:])

    def coo(self, level, units='relative'):
        """(rows, cols, values, shape) of the operator, for model code in any framework."""
        m = self.matrix(level, units).tocoo()
        return m.row.astype(np.int64), m.col.astype(np.int64), m.data.astype(np.float64), m.shape

    def digest(self):
        """SHA-256 over the valid mask, the parent maps and the weighting; recorded in the dataset manifest."""
        h = hashlib.sha256(self.weighting.encode())
        h.update(np.ascontiguousarray(self.valid.astype(np.uint8)).tobytes())
        for level in sorted(self.parents):
            h.update(str(level).encode())
            h.update(np.ascontiguousarray(self.parents[level]).tobytes())
        return h.hexdigest()

    def arrays(self):
        """What a dataset stores once to rebuild this operator without the geometry cache."""
        out = {'valid': self.valid.astype(np.uint8)}
        out.update({f'parents_fs{level}': self.parents[level].astype(np.int32) for level in sorted(self.parents)})
        return out

    @classmethod
    def from_arrays(cls, arrays, *, weighting='unweighted_mean'):
        parents = {int(k[len('parents_fs'):]): v for k, v in arrays.items() if k.startswith('parents_fs')}
        return cls(parents, np.asarray(arrays['valid'], bool), weighting=weighting)
