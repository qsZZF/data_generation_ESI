"""#16: resumable pool building in chunks (sessions end after ~45 min; each chunk is saved before the next).

    python -m wp2.t216_pools ssvep --target 700 [--chunk 100 --jobs 16]                       calibration views
    python -m wp2.t216_pools evoked --target 2000 [--chunk 300 --jobs 16]                     calibration views
    python -m wp2.t216_pools ssvep --target 700 --views validation --look 5                   INSIDE THE LOOK
    python -m wp2.t216_pools evoked --target 2000 --views validation --look 5                 INSIDE THE LOOK

Each chunk calls the pool code of wp2.t214_event_gate / wp1.evoked_gate with the next index range; rows are seeded
by (view, index), so a chunked pool equals a pool built at once. Re-run until it prints 'complete'.
"""
from __future__ import annotations

import argparse
import json


def _ssvep(target, chunk, jobs, views, look):
    from wp2 import t214_event_gate as T
    path = T._pool_path('ssvep')
    while True:
        pool = json.loads(path.read_text()) if path.exists() else None
        vset = None
        from stats.real import subjects
        vset = subjects('ssvep', splits=(views,))
        done = {v: 0 for v in vset}
        if pool:
            for r in pool['rows'] + pool['errors']:
                if r['view'] in done:
                    done[r['view']] = max(done[r['view']], r['index'] + 1)
        start = min(done.values())
        if start >= target:
            print('complete', len(pool['rows']) if pool else 0, 'rows', pool['n_errors'] if pool else 0, 'errors',
                  flush=True)
            return
        if len(set(done.values())) > 1:
            raise SystemExit(f'views at different indices: {done}')
        n = min(chunk, target - start)
        args = ['pool', '--dataset', 'ssvep', '--n-per-view', str(n), '--start', str(start), '--jobs', str(jobs)]
        if views == 'validation':
            args += ['--views', 'validation', '--look', str(look)]
        if start == 0 and views == 'calibration' and path.exists():
            raise SystemExit('a calibration pool exists at index 0; archive it first')
        T.main(args)
        print(f'ssvep {views}: indices {start}-{start + n - 1} done', flush=True)


def _evoked(target, chunk, jobs, views, look):
    from wp1 import evoked_gate as E
    path = E._pool_path(views)
    while True:
        cur = json.loads(path.read_text())['n_per_view'] if path.exists() else 0
        if cur >= target:
            print('complete', cur, 'per view', flush=True)
            return
        n = min(cur + chunk, target)
        args = ['pool', '--views', views, '--n-per-view', str(n), '--jobs', str(jobs)]
        if cur:
            args.append('--extend')
        if views == 'validation':
            args += ['--look', str(look), '--acceptance', 'v5']
        E.main(args)
        print(f'evoked {views}: {cur} -> {n} per view', flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=('ssvep', 'evoked'))
    ap.add_argument('--target', type=int, required=True)
    ap.add_argument('--chunk', type=int)
    ap.add_argument('--jobs', type=int, default=16)
    ap.add_argument('--views', default='calibration', choices=('calibration', 'validation'))
    ap.add_argument('--look', type=int)
    a = ap.parse_args(argv)
    if a.views == 'validation' and a.look is None:
        raise SystemExit('validation views only inside the look (--look N)')
    if a.kind == 'ssvep':
        _ssvep(a.target, a.chunk or 100, a.jobs, a.views, a.look)
    else:
        _evoked(a.target, a.chunk or 300, a.jobs, a.views, a.look)


if __name__ == '__main__':
    main()
