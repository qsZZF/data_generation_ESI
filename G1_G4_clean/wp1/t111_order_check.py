"""T1.11 acceptance check: a G1 recipe replayed by the same worker in any order equals its replay in a new process,
bitwise, with the guard (private read-only operator copy, first-build reference) installed.

  workers   persistent processes, as in generation: each replays a shuffled list in which every recipe appears
            twice at different positions, interleaved with the others (residual-using recipes share one operator)
  fresh     spawned processes used for one chunk only; the first draw of a recipe in such a process is the reference
The hash covers every float array of the G1 sample (sources and sensors). Any difference, failed draw or incident
record fails the check.

    python -m wp1.t111_order_check --n 200 --jobs 10
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
OUT = CODE_ROOT / 'reports' / 'wp1' / 't111_order_check.json'
SEED = 20261129
_W = {}


def _init():
    from Simulation_Common import g1_guard as G
    from Simulation_Compose.compose import Composer
    from Simulation_Compose.config import load_config
    _W['g1'] = Composer(load_config()).g1
    G.assert_guarded(_W['g1'].simulator)


def _hash(sample):
    import numpy as np
    from Simulation_Common.g1_guard import content_hash
    return content_hash({k: v for k, v in sample.items() if isinstance(v, np.ndarray) and v.dtype.kind == 'f'})


def _draws(order):
    from threadpoolctl import threadpool_limits
    out = []
    for pos, recipe in order:
        try:
            with threadpool_limits(limits=1):
                h = _hash(_W['g1'][recipe])
            out.append(dict(recipe=recipe, position=pos, hash=h, pid=os.getpid()))
        except Exception as error:
            out.append(dict(recipe=recipe, position=pos, error=f'{type(error).__name__}: {error}', pid=os.getpid()))
    cache = _W['g1'].simulator._multiscale_operator_cache
    return out, dict(pid=os.getpid(), builds=cache.builds, reuses=cache.reuses, reinserts=cache.reinserts)


def _fresh(recipes):
    _init()
    return _draws([(None, r) for r in recipes])


def main(argv=None):
    import numpy as np
    from Simulation_Common import g1_guard as G
    p = argparse.ArgumentParser()
    p.add_argument('--n', type=int, default=200, help='recipes')
    p.add_argument('--jobs', type=int, default=10)
    p.add_argument('--per-process', type=int, default=10)
    a = p.parse_args(argv)
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[v] = '1'
    t0 = time.time()
    from Simulation_Compose.compose import Composer
    from Simulation_Compose.config import load_config
    g1 = Composer(load_config()).g1
    rng = np.random.default_rng(SEED)
    residual = [i for i in range(len(g1)) if (g1.recipe(i)[0].source_background_multiscale or {}).get('fraction')]
    other = [i for i in range(len(g1)) if i not in set(residual)]
    n_res = min(len(residual), int(round(a.n * 0.75)))
    recipes = sorted(rng.choice(residual, n_res, replace=False).tolist()
                     + rng.choice(other, min(len(other), a.n - n_res), replace=False).tolist())
    # worker lists: every recipe twice, in different worker-local positions, interleaved with the others
    per = [[] for _ in range(a.jobs)]
    for k, r in enumerate(rng.permutation(recipes)):
        per[k % a.jobs] += [int(r), int(r)]
    orders = [[(pos, r) for pos, r in enumerate(rng.permutation(lst).tolist())] for lst in per]
    ctx = mp.get_context('spawn')
    with cf.ProcessPoolExecutor(a.jobs, mp_context=ctx, initializer=_init) as pool:
        worker = list(pool.map(_draws, orders))
    chunks = [recipes[i:i + a.per_process] for i in range(0, len(recipes), a.per_process)]
    with cf.ProcessPoolExecutor(a.jobs, mp_context=ctx, max_tasks_per_child=1) as pool:
        fresh = list(pool.map(_fresh, chunks))
    ref = {}
    for rows, _ in fresh:
        for r in rows:
            ref[r['recipe']] = r
    w_rows = [r for rows, _ in worker for r in rows]
    errors = [r for r in w_rows + list(ref.values()) if 'error' in r]
    diff = [r for r in w_rows if 'hash' in r and ref.get(r['recipe'], {}).get('hash') != r['hash']]
    second_differs = []
    seen = {}
    for r in w_rows:
        if 'hash' in r:
            if r['recipe'] in seen and seen[r['recipe']] != r['hash']:
                second_differs.append(r['recipe'])
            seen.setdefault(r['recipe'], r['hash'])
    incidents = G.incidents()
    summary = dict(n_recipes=len(recipes), n_residual_using=n_res, worker_draws=len(w_rows), workers=a.jobs,
                   fresh_processes=len(chunks), errors=len(errors), differ_from_fresh=len(diff),
                   second_draw_differs=len(second_differs), incidents=len(incidents),
                   guard=[s for _, s in worker], wall_s=time.time() - t0,
                   passed=not errors and not diff and not second_differs and not incidents)
    OUT.write_text(json.dumps(dict(summary=summary, errors=errors[:20], differ=diff[:20]), indent=1, default=str),
                   encoding='utf-8')
    print(json.dumps(summary, indent=1, default=str))
    return 0 if summary['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
