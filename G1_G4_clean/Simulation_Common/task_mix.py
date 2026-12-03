"""T2.01: production task mix. Each sample is assigned a task (`task_mix` in tasks.yaml) and a generator family within
the task (`family_mix`) by quota, instead of per-index rotation or independent draws. Plan section 3.1 / WP2: the
task shares are design shares, not population shares, and are checked per block (one generation unit, a store part
or a group of parts) and per training epoch; acceptance = every task within `quota_tolerance` (2 points) of its share.

Quota rule (deterministic, per block of n samples): task counts by largest remainder on `task_mix`, then family counts
by largest remainder inside each task; the assignment order inside the block is shuffled with the block's own rng.
With largest remainder every share is within 1/n of its target, so blocks have at least MIN_BLOCK = 50 samples
(1/50 = 2 points); a short tail is merged into the previous block.

Family weights (owner rule from T1.05, 2026-11-29): exclusions are explicit and the remaining weights are renormalized
in the open (`resolve_mix` returns the excluded share and the factor); a share never falls silently to other families.
G1 is event-only (owner 2026-11-30, acceptance-v5): a G1 entry in the ongoing mix is refused. `background_only` has no
local slot, so it cannot give an event target and is refused in the event mix.

Failures are never replaced (contracts §7): a failed sample stays a recorded failure of its planned (task, family);
`check` reports requested and realized shares separately.
"""
from __future__ import annotations

import zlib

import numpy as np

from .tasks import tasks_config

TASKS = ('evoked_avg', 'event', 'ongoing')
MIN_BLOCK = 50
EVOKED_FAMILIES = ('erp_source',)                   # Simulation_Common.evoked.draw_erp_source
EVENT_TARGETLESS = ('background_only',)             # no local slot: no event target
ONGOING_REFUSED = ('G1',)                           # event-only (acceptance-v5; T1.11 containment)


class QuotaError(ValueError):
    pass


def _compose_shares():
    from Simulation_Compose.config import load_config
    return {k: float(v) for k, v in load_config()['families'].items()}


def _resolve_family(task, spec, compose_shares):
    """{family: weight} for one task from its `family_mix` entry, with the exclusion and renormalization recorded."""
    if 'weights' in spec:
        raw = {k: float(v) for k, v in spec['weights'].items()}
        base = 'explicit'
    elif spec.get('base') == 'compose.families':
        raw = dict(compose_shares if compose_shares is not None else _compose_shares())
        base = 'compose.families'
    else:
        raise ValueError(f'family_mix.{task}: give `weights` or `base: compose.families`')
    exclude = list(spec.get('exclude', []))
    unknown = [k for k in exclude if k not in raw]
    if unknown:
        raise ValueError(f'family_mix.{task}: excluded families not in the base: {unknown}')
    kept = {k: v for k, v in raw.items() if k not in exclude and v > 0}
    excluded_share = float(sum(raw[k] for k in exclude))
    total = sum(kept.values())
    if total <= 0:
        raise ValueError(f'family_mix.{task}: no family left')
    if abs(total - 1) > 1e-9 and not spec.get('renormalize', False):
        raise ValueError(f'family_mix.{task}: weights sum to {total:.6f}; set `renormalize: true` to rescale them '
                         'explicitly (excluded share is never moved silently)')
    if task == 'ongoing' and any(k in kept for k in ONGOING_REFUSED):
        raise ValueError('family_mix.ongoing: G1 is event-only (acceptance-v5, T1.11 containment); exclude it')
    if task == 'event' and any(k in kept for k in EVENT_TARGETLESS):
        raise ValueError(f'family_mix.event: {EVENT_TARGETLESS} has no local slot, so no event target; exclude it')
    if task == 'evoked_avg' and set(kept) - set(EVOKED_FAMILIES):
        raise ValueError(f'family_mix.evoked_avg: only {EVOKED_FAMILIES}')
    weights = {k: v / total for k, v in kept.items()}
    added = {k: float(v) for k, v in (spec.get('add') or {}).items()}
    if added:                                         # explicit extra families: base scaled by 1 - sum(added)
        if set(added) & set(weights) or min(added.values()) < 0 or sum(added.values()) >= 1:
            raise ValueError(f'family_mix.{task}: `add` must name new families with shares summing below 1')
        scale = 1.0 - sum(added.values())
        weights = {**{k: v * scale for k, v in weights.items()}, **added}
    else:
        scale = 1.0
    return weights, dict(base=base, base_weights=raw, excluded=exclude, excluded_share=excluded_share,
                         renormalized_by=1.0 / total, added=added, base_scaled_by=scale)


def resolve_mix(cfg=None, compose_shares=None):
    """dict(task_mix, family_mix, family_notes, tolerance) from tasks.yaml, validated."""
    cfg = cfg or tasks_config()
    tm = {k: float(v) for k, v in cfg['task_mix'].items()}
    if set(tm) != set(TASKS):
        raise ValueError(f'task_mix must list exactly {TASKS}')
    if min(tm.values()) < 0 or abs(sum(tm.values()) - 1) > 1e-9:
        raise ValueError('task_mix shares must be nonnegative and sum to 1')
    fam, notes = {}, {}
    for task in TASKS:
        fam[task], notes[task] = _resolve_family(task, cfg['family_mix'][task], compose_shares)
    spatial = check_spatial(fam, cfg)
    return dict(task_mix=tm, family_mix=fam, family_notes=notes, tolerance=float(cfg.get('quota_tolerance', 0.02)),
                spatial=spatial)


def check_spatial(family_mix, cfg=None):
    """T2.07: every family with a positive share has a registered spatial mode; refused modes (hard partitions,
    uniform network maps) are refused in the training mix unless the family is a listed exception.
    Returns {task: {family: mode}} and the exceptions in use."""
    cfg = cfg or tasks_config()
    sp = cfg.get('spatial')
    if sp is None:
        raise ValueError('tasks.yaml has no spatial section (T2.07)')
    modes, refused = sp['families'], set(sp['refused_in_training'])
    exceptions = sp.get('training_exceptions') or {}
    out, used = {}, {}
    for task, weights in family_mix.items():
        out[task] = {}
        for family, share in weights.items():
            if share <= 0:
                continue
            if family not in modes:
                raise ValueError(f'family {family} ({task}) has no registered spatial mode (tasks.yaml spatial.families)')
            mode = modes[family]
            if mode in refused:
                if family not in exceptions:
                    raise ValueError(f'{family} ({task}) has spatial mode {mode}, refused in training (T2.07)')
                used[family] = dict(mode=mode, reason=exceptions[family])
            out[task][family] = mode
    return dict(mode=sp['mode'], families=out, exceptions_in_use=used)


def quota(n, weights):
    """Largest-remainder counts summing to n; ties go to the earlier name in sorted order."""
    names = sorted(weights)
    raw = np.array([weights[k] for k in names], float) * n
    counts = np.floor(raw).astype(int)
    left = n - int(counts.sum())
    order = sorted(range(len(names)), key=lambda i: (-(raw[i] - counts[i]), i))
    for i in order[:left]:
        counts[i] += 1
    return {k: int(c) for k, c in zip(names, counts)}


def plan_block(n, rng, mix):
    """[(task, family)] of length n: task counts by quota, family counts by quota inside each task, shuffled."""
    if n < MIN_BLOCK:
        raise QuotaError(f'block of {n} < {MIN_BLOCK}: rounding alone could exceed the 2-point quota tolerance')
    slots = []
    for task, k in quota(n, mix['task_mix']).items():
        for family, m in quota(k, mix['family_mix'][task]).items():
            slots += [(task, family)] * m
    return [slots[i] for i in rng.permutation(len(slots))]


def blocks(n_total, block_size):
    """Block sizes: block_size each, a short tail merged into the previous block."""
    if block_size < MIN_BLOCK:
        raise QuotaError(f'block_size {block_size} < {MIN_BLOCK}')
    sizes = [block_size] * (n_total // block_size)
    tail = n_total - sum(sizes)
    if tail:
        if tail >= MIN_BLOCK or not sizes:
            sizes.append(tail)
        else:
            sizes[-1] += tail
    if not sizes or sizes[-1] < MIN_BLOCK:
        raise QuotaError(f'{n_total} samples cannot form a block of at least {MIN_BLOCK}')
    return sizes


def plan(n_total, seed, block_size, mix=None):
    """Production plan: one row per requested sample, dict(index, block, task, family). Block b is planned with its
    own rng [seed, b, crc32('task_mix')], so a block can be (re)planned alone."""
    mix = mix or resolve_mix()
    rows, start = [], 0
    for b, n in enumerate(blocks(n_total, block_size)):
        rng = np.random.default_rng([int(seed), b, zlib.crc32(b'task_mix')])
        for j, (task, family) in enumerate(plan_block(n, rng, mix)):
            rows.append(dict(index=start + j, block=b, task=task, family=family))
        start += n
    return rows


def shares(labels):
    labels = list(labels)
    n = len(labels)
    out = {}
    for x in labels:
        out[x] = out.get(x, 0) + 1
    return {k: v / n for k, v in out.items()} if n else {}


def check(tasks_realized, mix, tasks_requested=None):
    """Quota check of one block or epoch. `tasks_realized` = task of every sample that exists (failures removed);
    `tasks_requested` (optional) = task of every planned sample. Deviations are in share points (fractions)."""
    tol = mix['tolerance']
    out = dict(n=len(list(tasks_realized)), tolerance=tol, tasks={})
    real = shares(tasks_realized)
    req = shares(tasks_requested) if tasks_requested is not None else None
    for task, target in mix['task_mix'].items():
        row = dict(target=target, realized=real.get(task, 0.0), deviation=real.get(task, 0.0) - target)
        if req is not None:
            row.update(requested=req.get(task, 0.0), requested_deviation=req.get(task, 0.0) - target)
        out['tasks'][task] = row
    out['max_abs_deviation'] = max(abs(r['deviation']) for r in out['tasks'].values())
    out['passed'] = out['max_abs_deviation'] <= tol + 1e-12
    return out


def epoch_ids(ids_by_task, n, rng, mix):
    """Ids of one training epoch of n samples with task counts by quota on task_mix, each drawn without replacement
    from that task's pool. A task with too few samples raises QuotaError: its share is never moved to other tasks."""
    want = quota(n, mix['task_mix'])
    short = {t: (k, len(ids_by_task.get(t, ()))) for t, k in want.items() if k > len(ids_by_task.get(t, ()))}
    if short:
        raise QuotaError(f'epoch of {n}: tasks short of samples (wanted, available): {short}')
    out = []
    for task in sorted(want):
        pool = sorted(ids_by_task.get(task, ()))
        out += [pool[i] for i in rng.choice(len(pool), want[task], replace=False)] if want[task] else []
    return out
