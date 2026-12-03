"""Array dtypes and source-component codecs of the sample store (T1.09).

Array dtypes (per module, `StorageConfig.dtypes`):
  float32          default (plan WP6: float32 factors)
  float64          covariance (schema) and forward operators
  float16_scaled   trial only: x / s in float16 with one float32 scale s = max|x| per leading-axis row; the plan's
                   candidate budget is a relative error < 1e-3, otherwise float32 stays

Source components (fs5 vertices × time) are never stored dense when a cheaper exact form exists. In order:
  compose            the G-Compose factored record (LBO coefficients, slots, residual seed), stored once per shard
                     and shared by every view and component of that parent; rebuilt with Composer.reconstruct
  g1                 the G1 recipe index; rebuilt by recipe replay (plan WP6 storage order: "G1 recipe replay" first)
  lowrank            support rows × exact rank: x[support] = U·V with the numerical rank of the block (patch sums are
                     rank ≤ number of patches). Rows where U·V loses float32 precision relative to the row itself
                     (overlapping patches that cancel) are stored explicitly, so every row is exact to float32;
                     kept only if smaller than the rows
  sparse_rows        support rows stored as they are
  sensor_projection  only for diagnostic-only roles (simulated_brain_nuisance) without a cheaper form: A·x on the
                     sample's view is stored; the source truth is not, and this is recorded per component
  dense              fallback, counted in the manifest
Every source component also stores a fingerprint (energy and a fixed ±1 projection over vertices), checked when it
is rebuilt, so a replay that drifts is refused instead of returned.
"""
from __future__ import annotations

import numpy as np

DTYPES = ('float32', 'float64', 'float16_scaled')
MODULES = ('sensor', 'compose_coefficients', 'source_factors')
FINGERPRINT_SEED = 20261129
LOWRANK_RTOL = 1e-10            # singular values below rtol·σ1 are zero in float64: the block's exact rank
CLOSE_RTOL = 1e-6               # rebuilt vs original component, max |Δ| / max |x| (roles.CLOSURE_RTOL)
DIAGNOSTIC_ROLES = ('simulated_brain_nuisance',)


# ------------------------------------------------------------------------------------------------ arrays
def encode(x, dtype):
    """{suffix: array}; '' holds the plain array, '@f16' / '@scale' the scaled float16 pair."""
    if dtype in ('float32', 'float64'):
        return {'': np.asarray(x, dtype)}
    if dtype != 'float16_scaled':
        raise ValueError(f'unknown storage dtype {dtype!r}; known {DTYPES}')
    x = np.asarray(x, np.float64)
    rows = x.reshape(x.shape[0], -1) if x.ndim > 1 else x.reshape(1, -1)
    scale = np.max(np.abs(rows), axis=1)
    scale = np.where(scale > 0, scale, 1.0).astype(np.float32)
    q = (rows / scale.astype(np.float64)[:, None]).astype(np.float16).reshape(x.shape)
    return {'@f16': q, '@scale': scale if x.ndim > 1 else scale[:1]}


def decode(parts):
    """Inverse of `encode` (float64 out)."""
    if '' in parts:
        return np.asarray(parts[''], np.float64)
    q, scale = np.asarray(parts['@f16'], np.float64), np.asarray(parts['@scale'], np.float64)
    if q.ndim > 1:
        return q * scale.reshape((-1,) + (1,) * (q.ndim - 1))
    return q * scale[0]


def put(arrays, key, x, dtype):
    for suffix, value in encode(x, dtype).items():
        arrays[key + suffix] = value


def get(arrays, key):
    parts = {s: arrays[key + s] for s in ('', '@f16', '@scale') if key + s in arrays}
    if not parts:
        raise KeyError(key)
    return decode(parts)


def group_keys(keys):
    """Plain field names of a set of stored keys (suffixes removed)."""
    out = set()
    for k in keys:
        for s in ('@f16', '@scale'):
            if k.endswith(s):
                k = k[:-len(s)]
        out.add(k)
    return out


# ------------------------------------------------------------------------------------------------ fingerprints
_PROBE = {}


def probe(n_vertices):
    if n_vertices not in _PROBE:
        _PROBE[n_vertices] = np.random.default_rng(FINGERPRINT_SEED).choice([-1.0, 1.0], n_vertices)
    return _PROBE[n_vertices]


def fingerprint(x):
    x = np.asarray(x, np.float64)
    return dict(energy=float(np.sum(x ** 2)), projection=probe(x.shape[0]) @ x)


def fingerprint_error(x, fp):
    """Relative difference of a rebuilt array from its stored fingerprint (0 = same)."""
    now = fingerprint(x)
    e = abs(now['energy'] - fp['energy']) / max(fp['energy'], 1e-300)
    p = float(np.max(np.abs(now['projection'] - fp['projection'])) / max(float(np.max(np.abs(fp['projection']))),
                                                                       1e-300))
    return max(e, p) if fp['energy'] > 0 else float(now['energy'] > 0)


def rel_error(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    scale = float(np.max(np.abs(b))) if b.size else 0.0
    return float(np.max(np.abs(a - b)) / scale) if scale > 0 else float(np.max(np.abs(a)) > 0)


# ------------------------------------------------------------------------------------------------ source codecs
def support(x):
    return np.flatnonzero(np.any(x != 0, axis=1))


def row_errors(a, b):
    """Per row: max |a − b| / max |b| (0 for zero rows of b that a reproduces)."""
    scale = np.max(np.abs(b), axis=1)
    err = np.max(np.abs(a - b), axis=1)
    return np.where(scale > 0, err / np.where(scale > 0, scale, 1.0), (err > 0).astype(float))


def lowrank_factors(block):
    """Exact-rank factorization of a support block (float64), or None when it is full rank."""
    if block.shape[0] == 0:
        return None
    u, s, vt = np.linalg.svd(block, full_matrices=False)
    r = int(np.sum(s > LOWRANK_RTOL * s[0])) if s[0] > 0 else 0
    if r == 0 or r >= min(block.shape) // 2:
        return None
    return u[:, :r] * s[:r], vt[:r]


def encode_source(c, *, dtype, policy, forward=None):
    """(codec, arrays) for a source component without a generator factor hint."""
    x = np.asarray(c.data, np.float64)
    idx = support(x)
    if idx.size == 0:
        return 'zero', {}
    block = x[idx]
    rows_bytes = block.size * 4
    if idx.size < x.shape[0] // 2:
        f = lowrank_factors(block)
        if f is not None:
            approx = f[0].astype(np.float32).astype(np.float64) @ f[1].astype(np.float32).astype(np.float64)
            fix = np.flatnonzero(row_errors(approx, block) > CLOSE_RTOL)          # chosen on float32
            if (f[0].size + f[1].size + fix.size * block.shape[1]) * 4 < rows_bytes:
                arrays = {'indices': idx.astype(np.int32), 'fix_rows': fix.astype(np.int32)}
                put(arrays, 'u', f[0], dtype)
                put(arrays, 'v', f[1], dtype)
                if fix.size:
                    put(arrays, 'fix', block[fix], dtype)
                return 'lowrank', arrays
        if rows_bytes <= policy['max_sparse_bytes']:
            arrays = {'indices': idx.astype(np.int32)}
            put(arrays, 'rows', block, dtype)
            return 'sparse_rows', arrays
    if c.role in DIAGNOSTIC_ROLES and policy['diagnostic_without_factors'] == 'sensor_projection':
        if forward is None:
            raise ValueError('sensor_projection needs the forward operator of the sample view')
        arrays = {}
        put(arrays, 'projection', forward @ x, policy['sensor_dtype'])
        return 'sensor_projection', arrays
    arrays = {}
    put(arrays, 'dense', x, dtype)
    return 'dense', arrays


def decode_lowrank(arrays, shape):
    block = get(arrays, 'u') @ get(arrays, 'v')
    fix = np.asarray(arrays.get('fix_rows', np.zeros(0, np.int32)), np.int64)
    if fix.size:
        block[fix] = get(arrays, 'fix')
    out = np.zeros(shape)
    out[np.asarray(arrays['indices'], np.int64)] = block
    return out


def decode_source(codec, arrays, shape):
    """Dense array for the self-contained codecs (compose and g1 go through the Rebuilder)."""
    if codec == 'zero':
        return np.zeros(shape)
    if codec == 'lowrank':
        return decode_lowrank(arrays, shape)
    if codec == 'sparse_rows':
        out = np.zeros(shape)
        out[np.asarray(arrays['indices'], np.int64)] = get(arrays, 'rows')
        return out
    if codec == 'dense':
        return get(arrays, 'dense')
    if codec == 'sensor_projection':
        return None
    raise ValueError(f'codec {codec!r} is rebuilt by the Rebuilder')
