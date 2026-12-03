"""Sample store for production samples (SampleV2, docs/sample_schema_v2.yaml) — T1.09.

Layout (one dataset = one root; parts are written independently, e.g. one per worker, and appear when their
manifest is renamed into place):

    <root>/assets/forward/<id>.npz      A of one observation view (float64), content-addressed, shared by all parts
    <root>/assets/pooling/<id>.npz      valid mask + parent maps (storage.pooling), shared
    <root>/assets/config/<id>.json      generator config (G-Compose), shared
    <root>/parts/<part>/shard_*.npz     samples of one (split, task_type); views of one parent stay in one shard
    <root>/parts/<part>/part.json       manifest: storage config, code digest, assets, shards, samples, failures

Shared geometry and forward (plan WP6): samples carry `projection_id`; the operator is stored once per dataset and
checked by hash. Dense multilevel labels are never stored: `labels(sid, level)` pools the rebuilt target with the
shared PoolingOperator. Sharding follows the access pattern of training (a split and a task are read together;
batches are drawn shard-locally, see `batches`). A failed sample is recorded with its requested index and reason
(`fail`), never replaced.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from . import codecs as K
from .pooling import PoolingOperator

SCHEMA = 'esi-sample-store-v1'
DEFAULT_CONFIG = dict(
    shard_size=64,
    compress=True,
    dtypes=dict(sensor='float32', compose_coefficients='float32', source_factors='float32'),
    covariance_dtype='float64',
    diagnostic_without_factors='sensor_projection',
    max_sparse_bytes=2_000_000,
    verify='all',
    target_mb_per_sample=2.5,
)


class StorageError(RuntimeError):
    pass


def storage_config(overrides=None):
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    for k, v in (overrides or {}).items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k].update(v)
        else:
            cfg[k] = v
    for module, dtype in cfg['dtypes'].items():
        if module not in K.MODULES or dtype not in K.DTYPES:
            raise ValueError(f'storage dtype {module}={dtype}')
    return cfg


def code_digest():
    files = sorted(Path(__file__).parent.glob('*.py'))
    return hashlib.sha256(''.join(f'{p.name}:{hashlib.sha256(p.read_bytes()).hexdigest()};' for p in files)
                          .encode()).hexdigest()


def _json_safe(value):
    from Simulation_Compose.storage import json_safe
    return json_safe(value)


def _atomic_write(path, write):
    path = Path(path)
    tmp = path.with_name(path.name + f'.{os.getpid()}.partial')
    with tmp.open('wb') as handle:
        write(handle)
    try:
        os.replace(tmp, path)
    except PermissionError:                     # Windows: a parallel writer placed the same content-addressed file
        if not path.exists():
            raise
        tmp.unlink()


def tree_sha256(path):
    """SHA-256 of a file, or of a directory as (relative name, file SHA-256) pairs in sorted order."""
    path = Path(path)
    if path.is_file():
        return hashlib.sha256(path.read_bytes()).hexdigest()
    files = sorted(p for p in path.rglob('*') if p.is_file())
    return hashlib.sha256(''.join(f'{p.relative_to(path).as_posix()}:{hashlib.sha256(p.read_bytes()).hexdigest()};'
                                  for p in files).encode()).hexdigest()


def _sha_arrays(arrays):
    h = hashlib.sha256()
    for key in sorted(arrays):
        a = np.ascontiguousarray(arrays[key])
        h.update(key.encode())
        h.update(str(a.dtype).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def split_arrays(obj, prefix, arrays, dtype_of):
    """JSON structure with arrays (size > 16) moved to `arrays[prefix + path]` and a placeholder left behind."""
    if isinstance(obj, dict):
        return {str(k): split_arrays(v, f'{prefix}{k}/', arrays, dtype_of) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [split_arrays(v, f'{prefix}{i}/', arrays, dtype_of) for i, v in enumerate(obj)]
    if isinstance(obj, np.ndarray) and obj.size > 16:
        key = prefix.rstrip('/')
        if obj.dtype.kind == 'f':
            K.put(arrays, key, obj, dtype_of(key))
        else:
            arrays[key] = obj
        return {'__array__': key}
    return _json_safe(obj)


def join_arrays(obj, arrays):
    if isinstance(obj, dict):
        if set(obj) == {'__array__'}:
            key = obj['__array__']
            return K.get(arrays, key) if (key in arrays and arrays[key].dtype.kind == 'f') or key + '@f16' in arrays \
                else arrays[key]
        return {k: join_arrays(v, arrays) for k, v in obj.items()}
    if isinstance(obj, list):
        return [join_arrays(v, arrays) for v in obj]
    return obj


# ------------------------------------------------------------------------------------------------ assets
class Assets:
    """Content-addressed shared assets of one dataset root (safe for parallel writers: same content, same name)."""

    def __init__(self, root):
        self.dir = Path(root) / 'assets'

    def _put_npz(self, kind, arrays, ident=None):
        ident = ident or _sha_arrays(arrays)[:16]
        path = self.dir / kind / f'{ident}.npz'
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write(path, lambda h: np.savez(h, **arrays))
        return ident

    def _get_npz(self, kind, ident):
        with np.load(self.dir / kind / f'{ident}.npz', allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def put_forward(self, A):
        A = np.ascontiguousarray(A, np.float64)
        return self._put_npz('forward', {'A': A})

    def forward(self, ident):
        A = self._get_npz('forward', ident)['A']
        if _sha_arrays({'A': A})[:16] != ident:
            raise StorageError(f'forward asset {ident} does not match its hash')
        return A

    def put_pooling(self, op):
        return self._put_npz('pooling', op.arrays(), ident=op.digest()[:16])

    def pooling(self, ident):
        op = PoolingOperator.from_arrays(self._get_npz('pooling', ident))
        if op.digest()[:16] != ident:
            raise StorageError(f'pooling asset {ident} does not match its digest')
        return op

    def put_config(self, cfg):
        from Simulation_Compose.config import config_hash
        public = {k: v for k, v in cfg.items() if not k.startswith('_')}
        ident = config_hash(cfg)[:16]
        path = self.dir / 'config' / f'{ident}.json'
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            text = json.dumps(_json_safe(public), indent=1, sort_keys=True).encode()
            _atomic_write(path, lambda h: h.write(text))
        return ident

    def config(self, ident):
        from Simulation_Compose.config import config_hash
        cfg = json.loads((self.dir / 'config' / f'{ident}.json').read_text(encoding='utf-8'))
        if config_hash(cfg)[:16] != ident:
            raise StorageError(f'config asset {ident} does not match its hash')
        return cfg


# ------------------------------------------------------------------------------------------------ rebuild
class Rebuilder:
    """Dense source components from generator factors. `composers` ({config id: Composer}) may be passed live;
    otherwise a Composer is built from the stored config. The last rebuilt records are cached."""

    def __init__(self, root=None, composers=None, cache=4):
        self.assets = Assets(root) if root is not None else None
        self.composers = dict(composers or {})
        self.cache = collections.OrderedDict()
        self.size = int(cache)

    def composer(self, cfg_id):
        if cfg_id not in self.composers:
            if self.assets is None:
                raise StorageError(f'no Composer for config {cfg_id}')
            from Simulation_Compose.compose import Composer
            self.composers[cfg_id] = Composer(self.assets.config(cfg_id))
        return self.composers[cfg_id]

    def _cached(self, key, make):
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        value = self.cache[key] = make()
        while len(self.cache) > self.size:
            self.cache.popitem(last=False)
        return value

    def compose(self, cfg_id, fid, arrays):
        def make():
            from Simulation_Compose.storage import unflatten_record
            plain = {}
            for key in K.group_keys(arrays):
                plain[key] = K.get(arrays, key) if (key not in arrays or arrays[key].dtype.kind == 'f') else arrays[key]
            record = unflatten_record(plain)
            return self.composer(cfg_id).reconstruct(record)
        return self._cached(('compose', cfg_id, fid), make)

    def g1(self, cfg_id, recipe):
        """G1 recipe replay: only through a guarded simulator (T1.11), with the generation thread count."""
        def make():
            from threadpoolctl import threadpool_limits
            from Simulation_Common.g1_guard import assert_guarded
            composer = self.composer(cfg_id)
            assert_guarded(composer.g1.simulator)
            with threadpool_limits(limits=int(composer.cfg['reproducibility']['blas_threads'])):
                s = composer.g1[int(recipe)]
            fg = np.asarray(s['source_foreground'], np.float64)
            return dict(foreground=fg, background=np.asarray(s['source_total'], np.float64) - fg)
        return self._cached(('g1', cfg_id, int(recipe)), make)


def compose_factor_arrays(record, dtype):
    """Factor arrays of a G-Compose record (no dense labels, no G-Compose sensors) in the store's dtype."""
    from Simulation_Compose.storage import flatten_record
    rec = {k: v for k, v in record.items() if k not in ('labels', 'sensors', 'background_fs3_modulated')}
    rec['labels'], rec['sensors'] = {}, {}
    flat = flatten_record(rec, dict(label_dtype='float32', sensor_dtype='float32', coefficient_dtype='float32',
                                    store_labels=False))
    out = {}
    for key, value in flat.items():
        if value.dtype.kind == 'f':
            K.put(out, key, value, dtype)
        else:
            out[key] = value
    return out


def _check_g1_content(x, meta, sample_id, where):
    """Bitwise check of a replayed G1 component against its stored content hash; a mismatch is a T1.11 incident."""
    from Simulation_Common import g1_guard as G
    now = G.content_hash(np.asarray(x, np.float64))
    if now != meta['content_sha256']:
        G.record_incident(f'G1 {where} differs from the stored content hash', kind='replay_mismatch',
                          sample_id=sample_id, component=meta['component_id'], recipe=meta['recipe'],
                          stored=meta['content_sha256'], replayed=now)
        raise StorageError(f'{sample_id}/{meta["component_id"]}: G1 {where} differs from its content hash '
                           f'(incident recorded; blocking)')


# ------------------------------------------------------------------------------------------------ writer
class SampleStoreWriter:
    """Writes one part of a dataset. Register the pooling operator, forwards and generator configs, then `add`."""

    def __init__(self, root, part, *, pooling, config=None, rebuilder=None):
        self.root, self.part = Path(root), str(part)
        self.dir = self.root / 'parts' / self.part
        if self.dir.exists() and any(self.dir.iterdir()):
            raise FileExistsError(f'{self.dir} is not empty')
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cfg = storage_config(config)
        self.assets = Assets(self.root)
        self.pooling = pooling
        self.pooling_id = self.assets.put_pooling(pooling)
        self.rebuilder = rebuilder
        self.forward_ids, self.forwards, self.configs, self.g1, self._composers = {}, {}, {}, {}, {}
        self.buckets, self.shards, self.samples, self.failures = {}, [], {}, []
        self.codec_counts = collections.Counter()

    # registration
    def register_forward(self, projection_id, A):
        if projection_id not in self.forward_ids:
            self.forward_ids[projection_id] = self.assets.put_forward(A)
            self.forwards[projection_id] = np.asarray(A, np.float64)
        return self.forward_ids[projection_id]

    def register_compose(self, composer):
        cfg_id = self.assets.put_config(composer.cfg)
        self.configs[cfg_id] = dict(generator='G-Compose', config_sha256=composer.config_hash,
                                    geometry_sha256=getattr(composer.geometry, 'sha256', None))
        self._composers[cfg_id] = composer
        if self.rebuilder is not None:
            self.rebuilder.composers.setdefault(cfg_id, composer)
        return cfg_id

    def register_g1(self, cfg_id):
        if cfg_id not in self.g1:
            path = Path(self._composers[cfg_id].cfg['assets']['g1_recipes'])
            self.g1[cfg_id] = dict(recipes=path.name, recipes_sha256=tree_sha256(path))
        return cfg_id

    # samples
    def fail(self, requested_index, sample_id, reason):
        """A requested sample that could not be produced or stored; never replaced by another one."""
        self.failures.append(dict(requested_index=int(requested_index), sample_id=str(sample_id), reason=str(reason)))

    def _dtype_of(self, key):
        if key.endswith('covariance/matrix'):
            return self.cfg['covariance_dtype']
        if key.startswith('baseline/') or key.endswith('baseline/sensor'):
            return self.cfg['dtypes']['sensor']
        return 'float64'

    def add(self, sample, hints=None, group=None):
        """Store one assembled SampleV2. `hints`: {component_id: dict(codec='compose', config=, record=, field=) |
        dict(codec='g1', config=, recipe=, field=)}. `group` (default: the parent of the first source component)
        keeps the views of one parent in one shard."""
        hints = hints or {}
        sample.validate()
        if sample.sensor is None:
            raise StorageError(f'{sample.sample_id}: not assembled')
        if not np.isfinite(sample.sensor).all() or any(not np.isfinite(c.data).all() for c in sample.components):
            raise StorageError(f'{sample.sample_id}: non-finite values')     # record with fail(); never stored
        if sample.projection_id not in self.forward_ids:
            raise StorageError(f'{sample.sample_id}: forward {sample.projection_id} not registered')
        if sample.sample_id in self.samples:
            raise StorageError(f'duplicate sample_id {sample.sample_id}')
        A = self.forwards[sample.projection_id]
        dt = self.cfg['dtypes']
        arrays, factors, comps = {}, {}, []
        K.put(arrays, 'sensor', sample.sensor, dt['sensor'])
        for j, c in enumerate(sample.components):
            meta = _json_safe(c.metadata())
            pre = f'c{j}/'
            if c.domain == 'sensor':
                K.put(arrays, pre + 'data', c.data, dt['sensor'])
                meta['codec'] = 'array'
                comps.append(meta)
                continue
            fp = K.fingerprint(c.data)
            meta['fingerprint_energy'] = fp['energy']
            arrays[pre + 'fp'] = fp['projection']
            hint = hints.get(c.component_id)
            if hint and hint['codec'] == 'compose':
                fa = compose_factor_arrays(hint['record'], dt['compose_coefficients'])
                fid = _sha_arrays(fa)[:16]
                factors[fid] = fa
                meta.update(codec='compose', config=hint['config'], factor=fid, field=hint['field'])
            elif hint and hint['codec'] == 'g1':
                self.register_g1(hint['config'])
                from Simulation_Common.g1_guard import content_hash
                meta.update(codec='g1', config=hint['config'], recipe=int(hint['recipe']), field=hint['field'],
                            content_sha256=content_hash(np.asarray(c.data, np.float64)))
            else:
                codec, ca = K.encode_source(c, dtype=dt['source_factors'],
                                            policy=dict(self.cfg, sensor_dtype=dt['sensor']), forward=A)
                arrays.update({pre + k: v for k, v in ca.items()})
                meta['codec'] = codec
                if codec == 'sensor_projection':
                    meta['source_truth'] = 'not_stored (diagnostic-only role; A·x on this view is stored)'
            self.codec_counts[meta['codec']] += 1
            comps.append(meta)
        base_meta = {k: getattr(sample, k) for k in ('sample_id', 'task_type', 'condition_inputs', 'observation_view_id',
                                                       'projection_id', 'split', 'ancestors', 'units', 'sampling',
                                                       'preprocessing_id', 'requested_index', 'resolved_index')}
        extra = split_arrays(sample.extra, '', arrays, self._dtype_of)
        doc = dict(base_meta, schema='esi-sample-v2', components=comps, extra=extra)
        arrays['json'] = np.asarray(json.dumps(_json_safe(doc), allow_nan=False))
        if self.cfg['verify'] == 'all':
            self._verify(sample, arrays, factors, comps)
        key = (sample.split, sample.task_type)
        b = self.buckets.setdefault(key, dict(ids=[], arrays=[], factors={}, refs=[], last_group=None))
        group = group or next((c.parent_record_id for c in sample.components if c.domain == 'source'), sample.sample_id)
        if len(b['ids']) >= self.cfg['shard_size'] and group != b['last_group']:
            self._flush(key)
            b = self.buckets.setdefault(key, dict(ids=[], arrays=[], factors={}, refs=[], last_group=None))
        b['ids'].append(sample.sample_id)
        b['arrays'].append(arrays)
        b['factors'].update(factors)
        b['refs'].append(sorted(factors))
        b['last_group'] = group
        self.samples[sample.sample_id] = dict(requested_index=sample.requested_index,
                                              resolved_index=sample.resolved_index, split=sample.split,
                                              task_type=sample.task_type, codecs=[m['codec'] for m in comps],
                                              bytes_own=int(sum(v.nbytes for v in arrays.values())))

    def _verify(self, sample, arrays, factors, comps):
        """Rebuild every source component from what will be stored and compare (float32 formats only)."""
        for j, (c, meta) in enumerate(zip(sample.components, comps)):
            if c.domain != 'source':
                continue
            codec = meta['codec']
            module = 'compose_coefficients' if codec == 'compose' else 'source_factors'
            if codec in ('g1', 'compose') and self.rebuilder is None:
                raise StorageError('verify=all needs a Rebuilder for factor codecs')
            if codec == 'compose':
                x = self.rebuilder.compose(meta['config'], meta['factor'], factors[meta['factor']])[meta['field']]
            elif codec == 'g1':
                x = self.rebuilder.g1(meta['config'], meta['recipe'])[meta['field']]
            else:
                pre = f'c{j}/'
                x = K.decode_source(codec, {k[len(pre):]: v for k, v in arrays.items() if k.startswith(pre)},
                                    c.data.shape)
            if codec == 'g1':                            # T1.11: a same-process replay must match bitwise
                _check_g1_content(x, meta, sample.sample_id, 'write-time replay')
            if x is None or self.cfg['dtypes'][module] == 'float16_scaled':
                continue
            err = K.rel_error(x, c.data)
            if not err <= K.CLOSE_RTOL:                  # NaN fails too
                raise StorageError(f'{sample.sample_id}/{c.component_id}: {codec} rebuild differs by {err:.2e}')

    def _flush(self, key):
        b = self.buckets.pop(key, None)
        if not b or not b['ids']:
            return
        split, task = key
        name = f'shard_{split}_{task}_{sum(s["split"] == split and s["task"] == task for s in self.shards):05d}.npz'
        payload = {}
        for k, arrays in enumerate(b['arrays']):
            payload.update({f's{k}/{f}': v for f, v in arrays.items()})
        fbytes = {}
        for fid, fa in b['factors'].items():
            payload.update({f'f{fid}/{f}': v for f, v in fa.items()})
            fbytes[fid] = int(sum(v.nbytes for v in fa.values()))
        n_refs = collections.Counter(f for refs in b['refs'] for f in set(refs))
        for sid, refs in zip(b['ids'], b['refs']):
            s = self.samples[sid]
            s['shard'] = name
            s['position'] = b['ids'].index(sid)
            s['bytes_shared'] = s['bytes_own'] + sum(fbytes[f] / n_refs[f] for f in set(refs))
            s['bytes_unshared'] = s['bytes_own'] + sum(fbytes[f] for f in set(refs))
        saver = np.savez_compressed if self.cfg['compress'] else np.savez
        _atomic_write(self.dir / name, lambda h: saver(h, **payload))
        self.shards.append(dict(file=name, split=split, task=task, samples=list(b['ids']), n_factors=len(fbytes),
                                file_bytes=(self.dir / name).stat().st_size))

    def finalize(self, extra=None):
        """Write the part manifest (the part becomes visible). A part with G1 replays is refused while any G1
        incident record exists (T1.11: any incident blocks)."""
        for key in list(self.buckets):
            self._flush(key)
        g1_guard = None
        if self.codec_counts.get('g1'):
            from Simulation_Common import g1_guard as G
            G.check_clear()
            g1_guard = dict(guarded_replay=True, incidents_clear_at_finalize=True, incident_dir=str(G.INCIDENT_DIR),
                            content_hash='sha256 of the float64 component (Simulation_Common.g1_guard.content_hash)',
                            environment=G.blas_environment())     # thread pin and BLAS identity of the replays
        sizes = np.array([s['bytes_shared'] for s in self.samples.values()]) / 1e6 if self.samples else np.zeros(1)
        unshared = np.array([s['bytes_unshared'] for s in self.samples.values()]) / 1e6 if self.samples else np.zeros(1)
        manifest = dict(schema=SCHEMA, part=self.part, storage=self.cfg, storage_code_sha256=code_digest(),
                        pooling=dict(asset=self.pooling_id, digest=self.pooling.digest()),
                        forwards=self.forward_ids, configs=self.configs, g1=self.g1, shards=self.shards,
                        samples=self.samples, failures=self.failures, codec_counts=dict(self.codec_counts),
                        mb_per_sample=dict(mean=float(sizes.mean()), max=float(sizes.max()),
                                           unshared_max=float(unshared.max())),
                        g1_guard=g1_guard, **(extra or {}))
        text = json.dumps(_json_safe(manifest), indent=1).encode()
        _atomic_write(self.dir / 'part.json', lambda h: h.write(text))
        return manifest


# ------------------------------------------------------------------------------------------------ reader
class SampleStore:
    """Random and shard-local access to a dataset root (all finalized parts)."""

    def __init__(self, root, rebuilder=None, *, cache_shards=4, verify=True):
        self.root = Path(root)
        self.assets = Assets(self.root)
        self.parts = {}
        for path in sorted((self.root / 'parts').glob('*/part.json')):
            m = json.loads(path.read_text(encoding='utf-8'))
            if m.get('schema') != SCHEMA:
                raise StorageError(f'{path}: unsupported schema {m.get("schema")}')
            self.parts[m['part']] = m
        self.index = {}
        for part, m in self.parts.items():
            for sid, s in m['samples'].items():
                if sid in self.index:
                    raise StorageError(f'sample {sid} appears in two parts')
                self.index[sid] = (part, s)
        pools = {m['pooling']['asset'] for m in self.parts.values()}
        if len(pools) > 1:
            raise StorageError(f'parts use different pooling operators: {sorted(pools)}')
        self.pooling = self.assets.pooling(pools.pop()) if pools else None
        self.rebuilder = rebuilder or Rebuilder(self.root)
        self.verify = verify
        self._shards = collections.OrderedDict()
        self._raw = collections.OrderedDict()
        self._forwards = {}
        self.cache_shards = int(cache_shards)

    def __len__(self):
        return len(self.index)

    def ids(self, split=None, task=None):
        return sorted(sid for sid, (_, s) in self.index.items()
                      if (split is None or s['split'] == split) and (task is None or s['task_type'] == task))

    def failures(self):
        return [dict(f, part=p) for p, m in self.parts.items() for f in m['failures']]

    # shards
    def _shard(self, part, name):
        key = (part, name)
        if key in self._shards:
            self._shards.move_to_end(key)
            return self._shards[key]
        z = np.load(self.root / 'parts' / part / name, allow_pickle=False)
        members = collections.defaultdict(list)
        for k in z.files:
            members[k.split('/', 1)[0]].append(k)
        self._shards[key] = (z, members)
        while len(self._shards) > self.cache_shards:
            old, _ = self._shards.popitem(last=False)[1]
            old.close()
        return self._shards[key]

    def _group(self, part, name, prefix):
        z, members = self._shard(part, name)
        return {k[len(prefix) + 1:]: z[k] for k in members.get(prefix, [])}

    def raw(self, sid):
        if sid in self._raw:
            self._raw.move_to_end(sid)
            part, s, doc, arrays = self._raw[sid]
            return part, s, json.loads(json.dumps(doc)), arrays
        part, s = self.index[sid]
        arrays = self._group(part, s['shard'], f's{s["position"]}')
        doc = json.loads(str(arrays.pop('json')))
        self._raw[sid] = (part, s, doc, arrays)
        while len(self._raw) > 8:
            self._raw.popitem(last=False)
        return part, s, json.loads(json.dumps(doc)), arrays

    def forward(self, projection_id, part):
        ident = self.parts[part]['forwards'][projection_id]
        if ident not in self._forwards:
            self._forwards[ident] = self.assets.forward(ident)
        return self._forwards[ident]

    # sample content
    def meta(self, sid):
        _, _, doc, arrays = self.raw(sid)
        doc['extra'] = join_arrays(doc['extra'], arrays)
        return doc

    def sensor(self, sid):
        return K.get(self.raw(sid)[3], 'sensor')

    def baseline_sensor(self, sid):
        _, _, doc, arrays = self.raw(sid)
        b = doc['extra'].get('baseline')
        return None if b is None else join_arrays(b['sensor'], arrays)

    def component(self, sid, j):
        """Dense data (float64) of component j, or None when only its sensor projection is stored."""
        part, s, doc, arrays = self.raw(sid)
        return self._component(part, s, doc, arrays, j)

    def _component(self, part, s, doc, arrays, j):
        meta = doc['components'][j]
        pre = f'c{j}/'
        own = {k[len(pre):]: v for k, v in arrays.items() if k.startswith(pre)}
        codec = meta['codec']
        if codec == 'array':
            return K.get(own, 'data')
        if codec == 'compose':
            fa = self._group(part, s['shard'], f'f{meta["factor"]}')
            x = self.rebuilder.compose(meta['config'], meta['factor'], fa)[meta['field']]
        elif codec == 'g1':
            x = self.rebuilder.g1(meta['config'], meta['recipe'])[meta['field']]
        else:
            x = K.decode_source(codec, own, tuple(meta['shape']))
        if x is not None and self.verify and codec == 'g1' and 'content_sha256' in meta:
            _check_g1_content(x, meta, doc['sample_id'], 'read-time replay')
        if x is not None and self.verify and codec in ('compose', 'g1'):
            err = K.fingerprint_error(x, dict(energy=meta['fingerprint_energy'], projection=own['fp']))
            if err > K.CLOSE_RTOL and self._float32(part, codec):
                raise StorageError(f'{doc["sample_id"]}/{meta["component_id"]}: rebuilt {codec} component differs '
                                   f'from its fingerprint by {err:.2e}')
        return x

    def _float32(self, part, codec):
        module = 'compose_coefficients' if codec == 'compose' else 'source_factors'
        return self.parts[part]['storage']['dtypes'][module] != 'float16_scaled'

    def contribution(self, sid, j, *, _cache=None):
        """Sensor-domain contribution gain·(A·x) or gain·x of component j."""
        part, s, doc, arrays = _cache or self.raw(sid)
        meta = doc['components'][j]
        if meta['codec'] == 'sensor_projection':
            return meta['gain'] * K.get({k[len(f'c{j}/'):]: v for k, v in arrays.items() if k.startswith(f'c{j}/')},
                                        'projection')
        x = self._component(part, s, doc, arrays, j)
        return meta['gain'] * (self.forward(doc['projection_id'], part) @ x if meta['domain'] == 'source' else x)

    def target(self, sid):
        """loss_target: Σ gain·data over target_source components (rebuilt from factors)."""
        part, s, doc, arrays = self.raw(sid)
        parts = [m['gain'] * self._component(part, s, doc, arrays, j)
                 for j, m in enumerate(doc['components']) if m['role'] == 'target_source']
        if not parts:
            raise StorageError(f'{sid}: no target_source component')
        return np.sum(parts, axis=0)

    def labels(self, sid, level):
        """Target pooled to `level` on the fly (5 = fs5 with invalid vertices zeroed); units from the sample."""
        units = self.raw(sid)[2]['units']['source']
        return self.pooling.pool(self.target(sid), level, units)

    def closure(self, sid):
        """max |Σ contributions − stored sensor| / max |stored sensor| (contract CLOSURE_RTOL = 1e-6)."""
        cache = self.raw(sid)
        total = np.sum([self.contribution(sid, j, _cache=cache) for j in range(len(cache[2]['components']))], axis=0)
        return K.rel_error(total, K.get(cache[3], 'sensor'))

    def sample(self, sid):
        """The SampleV2 with dense components; refuses when a component's source truth is not stored."""
        from Simulation_Common.roles import Component, SampleV2
        part, s, doc, arrays = self.raw(sid)
        comps = []
        for j, m in enumerate(doc['components']):
            x = self._component(part, s, doc, arrays, j)
            if x is None:
                raise StorageError(f'{sid}/{m["component_id"]}: source truth not stored ({m["codec"]})')
            fields = {k: m[k] for k in ('component_id', 'role', 'domain', 'generator_version', 'parent_record_id',
                                        'seed', 'units', 'projection_id', 'gain', 'preprocessing_id', 'requested',
                                        'applied')}
            comps.append(Component(data=x, **fields))
        keys = ('sample_id', 'task_type', 'condition_inputs', 'observation_view_id', 'projection_id', 'split',
                'ancestors', 'units', 'sampling', 'preprocessing_id', 'requested_index', 'resolved_index')
        out = SampleV2(components=comps, extra=join_arrays(doc['extra'], arrays), **{k: doc[k] for k in keys})
        out.sensor = K.get(arrays, 'sensor')
        return out.validate()

    def epoch_ids(self, split, n, rng, mix=None):
        """Ids of one epoch of n samples with task counts by quota on task_mix (T2.01; Simulation_Common.task_mix).
        A task short of samples raises task_mix.QuotaError: its share is never moved to the other tasks."""
        from Simulation_Common import task_mix as TM
        return TM.epoch_ids({t: self.ids(split, t) for t in TM.TASKS}, n, rng, mix or TM.resolve_mix())

    def batches(self, split, batch_size, rng, *, task=None, level=3, labels=True, epoch=None):
        """Shard-local batches: shards in random order, samples shuffled within a shard (each shard is opened once
        per epoch). Yields dict(ids, sensor, baseline_sensor, condition_inputs, labels, valid_mask).
        `epoch` (optional) = the ids of this epoch (e.g. `epoch_ids`, which meets task_mix); only those are read.
        Shards hold one task, so the task quota holds per epoch, not per batch."""
        keep = None if epoch is None else set(epoch)
        if keep is not None and not keep <= set(self.index):
            raise KeyError(f'epoch ids not in the store: {sorted(keep - set(self.index))[:3]}')
        shards = sorted({(p, s['shard']) for sid, (p, s) in self.index.items()
                         if s['split'] == split and (task is None or s['task_type'] == task)
                         and (keep is None or sid in keep)})
        order = [shards[i] for i in rng.permutation(len(shards))]
        pending = []
        for part, name in order:
            members = [sid for sid, (p, s) in self.index.items() if p == part and s['shard'] == name
                       and (task is None or s['task_type'] == task) and (keep is None or sid in keep)]
            pending += [members[i] for i in rng.permutation(len(members))]
            while len(pending) >= batch_size:
                yield self._batch(pending[:batch_size], level, labels)
                pending = pending[batch_size:]
        if pending:
            yield self._batch(pending, level, labels)

    def _batch(self, ids, level, labels):
        metas = [self.raw(sid)[2] for sid in ids]
        out = dict(ids=ids, sensor=[self.sensor(sid) for sid in ids],
                   baseline_sensor=[self.baseline_sensor(sid) for sid in ids],
                   condition_inputs=[m['condition_inputs'] for m in metas])
        if labels:
            out['labels'] = [self.labels(sid, level) for sid in ids]
            out['valid_mask'] = self.pooling.valid_mask(level)
        return out

    def close(self):
        for z, _ in self._shards.values():
            z.close()
        self._shards.clear()
        self._raw.clear()
