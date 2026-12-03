"""Factored storage for G-Compose samples (no dense fs5 arrays per sample).

Layout (repository convention: NumPy archives + JSON manifest, sharded, written
to a temporary name and renamed):

    <dataset>/dataset.json                  config, hashes, shard table, family per sample
    <dataset>/shard_00000.npz               keys "<index>/<field>", JSON params as strings

``ComposeDataset`` reads records lazily and rebuilds dense fs5 fields with a
``Composer`` (geometry + leadfields), including G1 samples by recipe replay.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SLOT_ARRAYS = ('indices', 'weights', 'timecourse', 'erd_indices', 'erd_weights', 'envelope')
BACKGROUND_ARRAYS = ('coeff', 'alpha_coeff', 'alpha_topography_coeff', 'region_timecourses')


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def flatten_record(record, storage_cfg):
    """Return {field: array} for one sample; small metadata goes into JSON strings."""
    label_dtype, sensor_dtype = storage_cfg['label_dtype'], storage_cfg['sensor_dtype']
    coeff_dtype = storage_cfg['coefficient_dtype']
    arrays = {}
    background = record['background']
    for key in BACKGROUND_ARRAYS:
        if key in background:
            arrays[f'background/{key}'] = np.asarray(background[key], coeff_dtype)
    meta = dict(kind=background['kind'], gain=float(background['gain']))
    slots_meta = []
    for m, slot in enumerate(record['slots']):
        for key in SLOT_ARRAYS:
            if key in slot:
                dtype = np.int32 if key.endswith('indices') else coeff_dtype
                arrays[f'slot{m}/{key}'] = np.asarray(slot[key], dtype)
        slots_meta.append({k: v for k, v in slot.items() if k not in SLOT_ARRAYS})
    # T1.09: `store_labels: false` drops the dense fs4/fs3/fs2 labels; they are rebuilt from the factors on read
    # (ComposeDataset.labels; audit reports/wp1/t109_storage_audit.json: max rel. error ≤ 6e-8). Default True keeps
    # the written format, and the config hash, unchanged.
    if storage_cfg.get('store_labels', True):
        for key, value in record['labels'].items():
            arrays[f'labels/{key}'] = np.asarray(value, label_dtype)
        if 'background_fs3_modulated' in record:   # equals labels/background_fs3 (audit); kept for format stability
            arrays['labels/background_fs3_modulated'] = np.asarray(record['background_fs3_modulated'], label_dtype)
    for modality, sensors in record['sensors'].items():
        for kind, value in sensors.items():
            arrays[f'sensors/{modality}/{kind}'] = np.asarray(value, sensor_dtype)
    document = dict(family=record['family'], params=record['params'], background=meta, slots=slots_meta,
                    residual=record['residual'], observability=record['observability'])
    arrays['json'] = np.asarray(json.dumps(json_safe(document), allow_nan=False))
    return arrays


def unflatten_record(arrays):
    document = json.loads(str(arrays['json']))
    record = dict(family=document['family'], params=document['params'], residual=document['residual'],
                  observability=document['observability'], labels={}, sensors={})
    background = dict(document['background'])
    for key in BACKGROUND_ARRAYS:
        if f'background/{key}' in arrays:
            background[key] = arrays[f'background/{key}']
    record['background'] = background
    record['slots'] = []
    for m, meta in enumerate(document['slots']):
        slot = dict(meta)
        for key in SLOT_ARRAYS:
            if f'slot{m}/{key}' in arrays:
                slot[key] = arrays[f'slot{m}/{key}']
        record['slots'].append(slot)
    for key, value in arrays.items():
        if key.startswith('labels/'):
            name = key.split('/', 1)[1]
            if name == 'background_fs3_modulated':
                record['background_fs3_modulated'] = value
            else:
                record['labels'][name] = value
        elif key.startswith('sensors/'):
            _, modality, kind = key.split('/')
            record['sensors'].setdefault(modality, {})[kind] = value
    return record


def record_bytes(record, storage_cfg):
    return int(sum(np.asarray(value).nbytes for value in flatten_record(record, storage_cfg).values()))


class ComposeWriter:
    """Accumulates records into shards; finalize() writes dataset.json."""

    def __init__(self, directory, cfg, *, seed):
        self.directory = Path(directory)
        if self.directory.exists() and any(self.directory.iterdir()):
            raise FileExistsError(f'{self.directory} is not empty')
        self.directory.mkdir(parents=True, exist_ok=True)
        self.cfg, self.seed = cfg, int(seed)
        self.shard_size = int(cfg['storage']['shard_size'])
        self.pending, self.shards, self.families, self.bytes = {}, [], {}, []

    def add(self, record):
        index = int(record['params']['index'])
        flat = flatten_record(record, self.cfg['storage'])
        self.bytes.append(int(sum(value.nbytes for value in flat.values())))
        self.families[index] = record['family']
        self.pending.update({f'{index:08d}/{key}': value for key, value in flat.items()})
        self.pending.setdefault('_indices', []).append(index)
        if len(self.pending['_indices']) >= self.shard_size:
            self._flush()

    def _flush(self):
        indices = self.pending.pop('_indices', [])
        if not indices:
            return
        name = f'shard_{len(self.shards):05d}.npz'
        temporary = self.directory / (name + '.partial')
        with temporary.open('wb') as handle:
            np.savez_compressed(handle, **self.pending)
        temporary.replace(self.directory / name)
        self.shards.append(dict(file=name, indices=indices))
        self.pending = {}

    def finalize(self, extra=None):
        self._flush()
        from .config import config_hash
        manifest = dict(schema='g-compose-dataset-v1', seed=self.seed, config_sha256=config_hash(self.cfg),
                        config={k: v for k, v in self.cfg.items() if not k.startswith('_')},
                        shards=self.shards, families={str(k): v for k, v in sorted(self.families.items())},
                        stored_bytes_per_sample=dict(mean=float(np.mean(self.bytes)), max=int(np.max(self.bytes))),
                        **(extra or {}))
        (self.directory / 'dataset.json').write_text(json.dumps(json_safe(manifest), indent=1), encoding='utf-8')
        return manifest


class ComposeDataset:
    """Random access to stored records; ``dense(i)`` rebuilds fs5 fields."""

    def __init__(self, directory, composer=None):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / 'dataset.json').read_text(encoding='utf-8'))
        self.location = {index: shard['file'] for shard in self.manifest['shards'] for index in shard['indices']}
        self.indices = sorted(self.location)
        self.composer = composer
        self._open = {}

    def __len__(self):
        return len(self.indices)

    def record(self, index):
        archive = self._open.get(self.location[index])
        if archive is None:
            archive = self._open[self.location[index]] = np.load(self.directory / self.location[index],
                                                                  allow_pickle=False)
        prefix = f'{index:08d}/'
        return unflatten_record({key[len(prefix):]: archive[key] for key in archive.files if key.startswith(prefix)})

    def dense(self, index):
        if self.composer is None:
            raise ValueError('Dense reconstruction needs a Composer (geometry and leadfields)')
        return self.composer.reconstruct(self.record(index))

    def labels(self, index):
        """Stored labels, or (format without labels) labels rebuilt from the factors with the Composer."""
        record = self.record(index)
        if record['labels']:
            return record['labels']
        if self.composer is None:
            raise ValueError('labels are not stored; rebuilding them needs a Composer')
        dense = self.composer.reconstruct(record)
        level = self.composer.cfg['labels']['component_level']
        out = self.composer.labels(dense['total'])
        out[f'background_fs{level}'] = self.composer.averaging[level] @ dense['background']
        out[f'local_fs{level}'] = self.composer.averaging[level] @ dense['local']
        return out

    def close(self):
        for archive in self._open.values():
            archive.close()
        self._open = {}
