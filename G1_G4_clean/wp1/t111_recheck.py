"""T1.11 recheck: replay the G1 draws of a sample store in NEW processes and compare their content hashes bitwise.

Policy (owner, 2026-11-29): every G1 component stored carries the SHA-256 of its float64 array. A random 1 % of the
G1 draws of a dataset (at least one) are replayed in fresh processes — spawned, each used for one chunk only and
never for generation — at the thread count and on the BLAS libraries the part recorded (owner, 2026-11-30: G1 is
pinned to one BLAS thread everywhere, `g1_guard.pinned`; a part without the record, or a recheck process whose pin
or BLAS identity differs, gives verdict `environment_mismatch`: no replay, no incident, not accepted, because a
bitwise mismatch there would be rounding noise rather than a defect). The first recheck of a dataset root (its first
production batch) replays every draw. Any mismatch, failed replay or existing incident record fails the recheck, writes an
incident (Simulation_Common.g1_guard) and blocks: `status(root)` is accepted only when the latest recheck passed,
covered every part, and no incident record exists.

    python -m wp1.t111_recheck <store root> [--full | --fraction 0.01] [--jobs 8] [--per-process 10]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import math
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

THREAD_VARS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
FRACTION = 0.01
RECORD_DIR = 'g1_recheck'


def collect(root):
    """{(config id, recipe): {'fields': {field: content_sha256}, 'samples': [...], 'parts': {...}}}."""
    from storage import SampleStore
    st = SampleStore(root, verify=False)
    draws = {}
    envs = {part: (m.get('g1_guard') or {}).get('environment') for part, m in st.parts.items()}
    try:
        for sid in st.ids():
            part, rec = st.index[sid]
            if 'g1' not in rec['codecs']:
                continue
            doc = st.raw(sid)[2]
            for m in doc['components']:
                if m.get('codec') != 'g1':
                    continue
                if 'content_sha256' not in m:
                    raise SystemExit(f'{sid}/{m["component_id"]}: G1 component without a content hash (pre-T1.11 store)')
                d = draws.setdefault((m['config'], int(m['recipe'])), dict(fields={}, samples=[], parts=set()))
                if d['fields'].setdefault(m['field'], m['content_sha256']) != m['content_sha256']:
                    raise SystemExit(f'recipe {m["recipe"]}: two stored hashes for {m["field"]}')
                d['samples'].append(sid)
                d['parts'].add(part)
    finally:
        st.close()
    for d in draws.values():
        d['environments'] = [envs[p] for p in sorted(d['parts'])]
    return draws, sorted(st.parts)


def _replay_chunk(args):
    """Runs in a fresh process: build the Composer from the stored config, replay, hash."""
    root, cfg_id, items = args
    out = []
    try:
        import numpy as np
        from Simulation_Common import g1_guard as G
        from Simulation_Compose.compose import Composer
        from storage.store import Assets
        cfg = Assets(root).config(cfg_id)
        composer = Composer(cfg)
        ds = composer.g1
        G.assert_guarded(ds.simulator)
        here = G.blas_environment()
        for recipe, fields, recorded in items:
            row = dict(config=cfg_id, recipe=recipe, pid=os.getpid(), fields={})
            diffs = sorted({d for env in recorded for d in G.environment_differences(env, here)})
            if diffs:                                   # replaying here would compare rounding, not content
                row['environment'] = diffs
                out.append(row)
                continue
            try:
                with G.pinned():                        # also inside the guarded draw; explicit here
                    s = ds[recipe]
                fg = np.asarray(s['source_foreground'], np.float64)
                now = dict(foreground=fg, background=np.asarray(s['source_total'], np.float64) - fg)
                for field, stored in fields.items():
                    h = G.content_hash(now[field])
                    row['fields'][field] = dict(stored=stored, replayed=h, equal=h == stored)
            except G.G1ThreadPinError as error:
                row['environment'] = [str(error)]
            except Exception as error:
                row['error'] = f'{type(error).__name__}: {error}'
            out.append(row)
    except Exception as error:
        out.append(dict(config=cfg_id, chunk_error=f'{type(error).__name__}: {error}',
                        trace=traceback.format_exc()[-1500:], recipes=[r for r, _, _ in items]))
    return out


def previous(root):
    d = Path(root) / RECORD_DIR
    recs = []
    for p in sorted(d.glob('recheck_*.json')) if d.exists() else []:
        recs.append(dict(json.loads(p.read_text(encoding='utf-8')), file=p.name))
    return recs


def status(root):
    """Accepted only if the latest recheck passed, covered every current part with G1 draws, and no incident exists."""
    from Simulation_Common import g1_guard as G
    draws, parts = collect(root)
    g1_parts = sorted({p for d in draws.values() for p in d['parts']})
    recs = previous(root)
    last = recs[-1] if recs else None
    incidents = G.incidents()
    covered = set().union(*[set(r['parts_with_g1']) for r in recs if r['verdict'] == 'pass']) if recs else set()
    ok = bool(not g1_parts or (last and last['verdict'] == 'pass' and set(g1_parts) <= covered)) and not incidents
    return dict(accepted=ok, g1_draws=len(draws), parts_with_g1=g1_parts, uncovered_parts=sorted(set(g1_parts) - covered),
                last_recheck=None if last is None else {k: last[k] for k in ('file', 'verdict', 'mode', 'n_selected')},
                n_incidents=len(incidents))


def recheck(root, *, full=None, fraction=FRACTION, jobs=8, per_process=10, seed=None):
    import numpy as np
    from Simulation_Common import g1_guard as G
    root = Path(root)
    for v in THREAD_VARS:                       # children inherit this environment (spawned, numpy loads at 1 thread)
        os.environ[v] = '1'
    t0 = time.time()
    draws, parts = collect(root)
    passed_before = [r for r in previous(root) if r['verdict'] == 'pass']
    mode = 'full' if (full or (full is None and not passed_before)) else 'fraction'
    keys = sorted(draws)
    seed = int(seed if seed is not None else time.time_ns() % 2 ** 32)
    if mode == 'full':
        pick = keys
    else:
        k = min(len(keys), max(1, math.ceil(fraction * len(keys)))) if keys else 0
        pick = [keys[i] for i in sorted(np.random.default_rng(seed).choice(len(keys), k, replace=False))] if k else []
    chunks = []
    for cfg_id in sorted({c for c, _ in pick}):
        items = [(r, draws[(c, r)]['fields'], draws[(c, r)]['environments']) for c, r in pick if c == cfg_id]
        chunks += [(str(root), cfg_id, items[i:i + per_process]) for i in range(0, len(items), per_process)]
    rows = []
    if chunks:
        ctx = mp.get_context('spawn')
        with cf.ProcessPoolExecutor(min(jobs, len(chunks)), mp_context=ctx, max_tasks_per_child=1) as pool:
            for out in pool.map(_replay_chunk, chunks):
                rows += out
    env = [r for r in rows if 'environment' in r]           # not a defect: refused without an incident
    bad = [r for r in rows if 'environment' not in r and ('chunk_error' in r or 'error' in r
                                                         or not all(f['equal'] for f in r['fields'].values()))]
    incidents_before = G.incidents()
    for r in bad:
        G.record_incident('G1 recheck in a new process failed or differs from the stored content hash',
                          kind='recheck_mismatch', store=str(root), **{k: v for k, v in r.items() if k != 'trace'})
    pids = sorted({r['pid'] for r in rows if 'pid' in r})
    verdict = ('fail' if bad or incidents_before else 'environment_mismatch' if env
               else 'pass' if len(rows) >= len(pick) else 'fail')
    rec = dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'), store=str(root), mode=mode,
               fraction=None if mode == 'full' else fraction, seed=seed, n_draws=len(keys), n_selected=len(pick),
               n_replayed=sum(1 for r in rows if r.get('fields') and 'error' not in r), n_mismatch=len(bad),
               n_environment_mismatch=len(env), environment_differences=sorted({d for r in env for d in r['environment']}),
               n_processes=len(pids), parts_with_g1=sorted({p for d in draws.values() for p in d['parts']}),
               incidents_before=len(incidents_before), verdict=verdict, seconds=time.time() - t0,
               rows=rows, failures=bad[:20])
    out = root / RECORD_DIR
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"recheck_{rec['utc'].replace(':', '').replace('-', '')}_{seed}.json"
    path.write_text(json.dumps(rec, indent=1, default=str), encoding='utf-8')
    rec['written_to'] = str(path)
    return rec


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('root')
    g = p.add_mutually_exclusive_group()
    g.add_argument('--full', action='store_true', default=None, help='replay every G1 draw (default for a first batch)')
    g.add_argument('--fraction', type=float, default=FRACTION)
    p.add_argument('--jobs', type=int, default=8)
    p.add_argument('--per-process', type=int, default=10)
    p.add_argument('--seed', type=int)
    a = p.parse_args(argv)
    rec = recheck(a.root, full=a.full, fraction=a.fraction, jobs=a.jobs, per_process=a.per_process, seed=a.seed)
    print(json.dumps({k: v for k, v in rec.items() if k not in ('rows',)}, indent=1, default=str))
    return 0 if rec['verdict'] == 'pass' else 1


if __name__ == '__main__':
    sys.exit(main())
