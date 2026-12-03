"""T1.07: condition-input encoding and the shuffle ablation (plan WP1: the shuffle test is an ablation, not a
requirement for interface correctness).

Condition inputs (task_type, log_n_trials, montage) are written into every SampleV2 and validated there
(`roles.SampleV2.validate`). The ablation never edits stored samples: it permutes the *model-input copies* of the
condition fields within an evaluation batch, so each field keeps its marginal distribution while its link to the
sample is broken, then reports the change of a caller-supplied metric with a bootstrap interval over samples.

    from eval.shuffle_condition import ablation
    report = ablation(metric_per_sample, conditions, fields=('task_type',), n_repeats=20, seed=0)
"""
from __future__ import annotations

import numpy as np

from wp0.contract import TASKS

FIELDS = ('task_type', 'log_n_trials', 'montage')


def encode(conditions, montages):
    """Rows: one-hot task_type over contract.TASKS, log_n_trials, one-hot montage over `montages`."""
    montages = list(montages)
    out = np.zeros((len(conditions), len(TASKS) + 1 + len(montages)), np.float32)
    for i, c in enumerate(conditions):
        out[i, list(TASKS).index(c['task_type'])] = 1.0
        out[i, len(TASKS)] = c['log_n_trials']
        if c['montage'] in montages:                   # unseen montage: all-zero block
            out[i, len(TASKS) + 1 + montages.index(c['montage'])] = 1.0
    return out


def shuffle(conditions, fields, rng):
    """Copies of `conditions` with each field in `fields` permuted across the batch (one permutation per field)."""
    bad = set(fields) - set(FIELDS)
    if bad:
        raise ValueError(f'unknown condition fields {sorted(bad)}')
    out = [dict(c) for c in conditions]
    for f in fields:
        perm = rng.permutation(len(conditions))
        for i, j in enumerate(perm):
            out[i][f] = conditions[j][f]
    return out


def ablation(metric, conditions, *, fields=FIELDS, n_repeats=20, seed=0, n_boot=2000):
    """metric(conditions) -> per-sample scores (higher = better). Returns the mean change shuffled − original,
    its bootstrap 95 % interval over samples, and the share of samples whose condition actually changed."""
    rng = np.random.default_rng(seed)
    base = np.asarray(metric(conditions), float)
    deltas, changed = [], []
    for _ in range(n_repeats):
        sh = shuffle(conditions, fields, rng)
        deltas.append(np.asarray(metric(sh), float) - base)
        changed.append(np.mean([any(a[f] != b[f] for f in fields) for a, b in zip(conditions, sh)]))
    d = np.mean(deltas, axis=0)                          # per-sample change averaged over repeats
    boots = [d[rng.integers(len(d), size=len(d))].mean() for _ in range(n_boot)]
    return dict(fields=list(fields), n_samples=len(d), n_repeats=n_repeats, mean_change=float(d.mean()),
                ci95=np.percentile(boots, [2.5, 97.5]).tolist(), share_changed=float(np.mean(changed)),
                baseline_mean=float(base.mean()))
