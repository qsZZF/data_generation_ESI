"""YAML configuration for G-Compose; every numeric range comes from the file."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).with_name('compose.default.yaml')
REQUIRED_SECTIONS = ('assets', 'sampling', 'geometry', 'background', 'voronoi', 'slots', 'coupling',
                     'composition', 'sensor', 'reproducibility', 'g1', 'families', 'labels', 'storage', 'timecourse_library',
                     'diagnostics')
FAMILIES = ('compose_full', 'compose_indep', 'background_only', 'local_only', 'sharp_background',
            'irregular_local', 'inverted_scale', 'G1')


def _merge(base, override):
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path=None, overrides=None):
    """Read YAML, apply nested overrides, resolve asset paths against ``path_root``."""
    path = Path(path or DEFAULT_CONFIG).resolve()
    raw = yaml.safe_load(path.read_text(encoding='utf-8'))
    cfg = _merge(copy.deepcopy(raw), overrides or {})
    if cfg.get('schema') != 'g-compose-v1':
        raise ValueError('Unsupported G-Compose config schema')
    missing = [name for name in REQUIRED_SECTIONS if name not in cfg]
    if missing:
        raise ValueError(f'Missing config sections: {missing}')
    if set(cfg['families']) != set(FAMILIES):
        raise ValueError(f'families must list exactly {FAMILIES}')
    shares = [float(cfg['families'][name]) for name in FAMILIES]
    if min(shares) < 0 or abs(sum(shares) - 1) > 1e-9:
        raise ValueError('Family shares must be nonnegative and sum to 1')
    root = (path.parent / cfg.get('path_root', '.')).resolve()
    cfg['assets'] = {key: str((root / value).resolve()) for key, value in cfg['assets'].items()}
    cfg['_config_path'] = str(path)
    cfg['_root'] = str(root)
    return cfg


def config_hash(cfg):
    public = {key: value for key, value in cfg.items() if not key.startswith('_') and key != 'assets'}
    return hashlib.sha256(json.dumps(public, sort_keys=True).encode()).hexdigest()


def n_times(cfg):
    count = cfg['sampling']['srate_hz'] * cfg['sampling']['duration_s']
    if abs(count - round(count)) > 1e-9:
        raise ValueError('duration_s must contain whole samples')
    return int(round(count))
