"""T1.06: artifact residual (role `artifact_residual`, sensor domain).

Source: ICA-removed eye/muscle components of CALIBRATION subjects (RealEEG.artifact_bank), kept only when they pass
the leakage rule (ICLabel brain probability <= 0.2 and no alpha peak > 3 dB above the aperiodic fit). The sensor
contribution of the kept components of the view subject is added back with probability `probability` at `rel_db`
(plan section 3.1: prob 0.3, scale −20 … −6 dB):
  ongoing  relative to the target's sensor power;
  event    relative to the summed interference before the common SNR gain, so the contract SNR still holds.
A view subject with no leak-free component gets no artifact; this is recorded (`artifact_reason`), never replaced by
another subject's recording (channel sets differ per subject).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ESI_ROOT = Path(__file__).resolve().parents[3]
BANK_DIR = ESI_ROOT / 'Dataset' / 'RealEEG' / 'artifact_bank'


class ArtifactBank:
    """Leak-checked artifact residual windows of calibration-split subjects only."""

    def __init__(self, dataset, directory=BANK_DIR):
        from stats.real import split_of
        directory = Path(directory)
        with np.load(directory / f'{dataset}.npz') as z:
            self.windows = {k: z[k] for k in z.files}
        self.meta = json.loads((directory / f'{dataset}.json').read_text(encoding='utf-8'))
        bad = [s for s in self.windows if split_of(dataset, s) != 'calibration']
        if bad:
            raise PermissionError(f'artifact bank {dataset} holds non-calibration subjects: {bad[:3]}')
        by_subject = {m['subject']: m for m in self.meta['subjects']}
        for s in self.windows:
            comps = by_subject[s]['components']
            if not any(c['kept'] for c in comps) or any(c['kept'] and (c['p_brain'] > self.meta['brain_p_max'] or
                                                                      c['alpha_excess_db'] > self.meta['alpha_db_max'])
                                                         for c in comps):
                raise ValueError(f'artifact bank {dataset}:{s} has components that fail the leakage rule')
        self.dataset = dataset

    def has(self, subject):
        return subject in self.windows

    def draw(self, subject, rng):
        bank = self.windows[subject]
        k = int(rng.integers(len(bank)))
        return np.asarray(bank[k], np.float64), f'{self.dataset}:{subject}:artifact_w{k}'


def draw(cfg, view, rng, bank, reference_power, *, version, sample_id):
    """Returns (Component or None, params). Gain sets power(gain·x) = reference_power · 10^(rel_db/10)."""
    from wp0 import contract as C

    from .roles import Component
    from .tasks import scale_to
    params = dict(artifact_probability=float(cfg['probability']))
    if rng.random() >= cfg['probability']:
        params['artifact_reason'] = 'not drawn'
        return None, params
    if bank is None or not bank.has(view['subject']):
        params['artifact_reason'] = 'no bank' if bank is None else 'view subject has no leak-free artifact component'
        return None, params
    x, record = bank.draw(view['subject'], rng)
    if x.shape[0] != view['A'].shape[0]:
        raise ValueError(f'artifact window has {x.shape[0]} channels, view {view["view_id"]} has {view["A"].shape[0]}')
    x = x - x.mean(0, keepdims=True)
    rel = cfg['rel_db']
    rel_db = float(rng.uniform(*rel))
    gain = scale_to(x, C.power(x), reference_power, rel_db)
    comp = Component('artifact_residual', 'artifact_residual', 'sensor', x, 'real:' + bank.dataset, record, 0, 'uV',
                     'none', gain=gain, preprocessing_id=view.get('profile', 'ongoing'),
                     requested=dict(rel_db=rel_db),
                     applied=dict(rel_db=C.db(C.power(gain * x) / reference_power)))
    params.update(artifact_reason='applied', artifact_rel_db=rel_db, artifact_record=record)
    return comp, params
