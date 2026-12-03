"""T1.09 check: the sample store on real generator output (calibration subjects only).

Production-like samples (ongoing: 8 families; event: 4 families × 3 interference branches; evoked_avg: 3 residual
routes; each on calibration views, with their T1.05 baselines and OAS covariance) are written to the store and read
back. Four variants of the format are written:
  float32         the format (plan WP6 default)
  f16_sensor      float16_scaled for sensor arrays (sensor, baseline, sensor components, sensor projections)
  f16_compose     float16_scaled for G-Compose factor coefficients
  f16_factors     float16_scaled for the low-rank / sparse source factors
Errors are measured against the in-memory float64 sample and reported separately (acceptance of T1.09):
  quantization    stored arrays vs the float64 originals
  low-rank        rank of the exact low-rank codec and its error; trial truncation of the target to rank r
  closure         factor-rebuilt components vs the generator's dense components; fingerprints
  sensor          stored sensor, and Σ stored components through the stored forward vs the stored sensor
  spectral/shape  band power of the pooled fs3 target and of the sensors (dB); GFP peak latency / amplitude
Also: bytes per sample (shared across the views of a parent and unshared), disk bytes, write/read time, random and
shard-local batch throughput, peak memory, write reproducibility, recorded failures.

    python -m wp1.t109_storage_check --n 3 --jobs 12
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import shutil
import time
import traceback
import zlib
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
OUT = CODE_ROOT / 'reports' / 'wp1' / 't109_storage_check.json'
WORK = CODE_ROOT / 'generated_simulation_dataset' / 't109_storage_check'
VARIANTS = dict(float32={}, f16_sensor=dict(dtypes=dict(sensor='float16_scaled')),
                f16_compose=dict(dtypes=dict(compose_coefficients='float16_scaled')),
                f16_factors=dict(dtypes=dict(source_factors='float16_scaled')))
RANKS = (16, 32, 64, 128)
F16_BUDGET = 1e-3
CLOSURE_RTOL = 1e-6              # roles.CLOSURE_RTOL; correctness checks are not relaxed (plan section 4)
F16_BAND_DB = 0.1                # band power of the affected quantity, (row, band) within 60 dB of the strongest
_W = {}


def _init():
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    from wp1 import t105_baseline_check as T
    T._init()
    _W['T'] = T


# ------------------------------------------------------------------------------------------------ samples
def _views(task, family, index, d):
    from wp0.sim_preprocess import view_operator
    T = _W['T']
    tag = 2 if task == 'event' else None
    key = [T.SEED, index, zlib.crc32((family + d).encode())] + ([tag] if tag else [])
    subject = T._S['views'][d][np.random.default_rng(key).integers(len(T._S['views'][d]))]
    A, chans = view_operator(d, subject)
    return dict(A=A, view_id=f'{d}:{subject}', montage=d, subject=subject,
                profile='ongoing' if task == 'ongoing' else 'event_erd')


def _parent(task, family, index):
    """(window factory, baseline factory, pairing, hint factory, composer) — as wp1.t105_baseline_check._sources, with
    the G-Compose record / G1 recipe kept for the storage hints."""
    from Simulation_Common import adapters
    T = _W['T']
    comp, sibling = T._S[task]
    version = 't109-check'
    if family == 'G1':
        ds = comp.g1
        if task == 'ongoing':
            from wp1.ongoing_sims import g1_ongoing_indices
            eligible = g1_ongoing_indices()
            pick = int(eligible[np.random.default_rng([T.SEED, 1]).permutation(len(eligible))[index]])
        else:
            pick = int(np.random.default_rng([T.SEED, 1]).permutation(len(ds))[index])
        sample, base = adapters.g1_replay_with_baseline(ds, pick)
        win = lambda vid: adapters.g1_components(sample, task, projection_id=vid, version=version,
                                                 parent=f'G1:recipe{pick}', seed=pick)
        if task == 'ongoing':
            fresh, _ = adapters.g1_fresh_realization(ds, pick, ds[pick])
            bas = lambda vid: adapters.g1_components(fresh, task, projection_id=vid, version=version,
                                                     parent=f'G1:recipe{pick}:fresh', seed=pick)
            pairing = 'fresh_realization'
        else:
            bas = lambda vid: adapters.g1_baseline_components(base, task, projection_id=vid, version=version,
                                                              parent=f'G1:recipe{pick}', seed=pick)
            pairing = 'g1_joint_background'
        hint = lambda cid, cfg_id: dict(codec='g1', config=cfg_id, recipe=pick, field=cid.split('_', 1)[1])
        return win, bas, pairing, hint, comp
    out = comp.generate(T.SEED, index, family=family, dense=True)
    sib = sibling.generate(T.SEED, index, family=family, dense=True)
    parent = f'{family}:{T.SEED}:{index}'
    win = lambda vid: adapters.compose_components(out, task, projection_id=vid, version=version, parent=parent,
                                                  seed=index)
    bas = lambda vid: adapters.compose_baseline_components(out, sib, task, projection_id=vid, version=version,
                                                           parent=parent, seed=index)
    hint = lambda cid, cfg_id: dict(codec='compose', config=cfg_id, record=out['record'], field=cid.split('_', 1)[1])
    return win, bas, 'sibling_realization', hint, comp


def _samples(task, family, index):
    """[(SampleV2, hints-factory)] for one parent, plus the composer whose config the hints use."""
    from Simulation_Common import evoked as E
    from Simulation_Common import tasks
    T = _W['T']
    out = []
    if task == 'evoked_avg':
        from wp0.sim_preprocess import view_operator
        subjects = sorted({k.split('/')[0] for k in T._S['epochs'].data if k.endswith('/residuals')})
        subject = subjects[index % len(subjects)]
        A, _ = view_operator('ds000117', subject)
        view = dict(A=A, view_id=f'ds000117:{subject}', montage='ds000117', subject=subject, profile='evoked_avg')
        seeds = [T.SEED, index, zlib.crc32(family.encode())]
        n = int(np.random.default_rng(seeds + [1]).integers(20, 301))
        s, _ = E.generate(np.random.default_rng(seeds), T._S['event'][0], view, sample_id=f'evoked:{family}:{index}',
                          split='calibration', ancestors={}, index=index, version='t109-check',
                          epoch_bank=T._S['epochs'], route=family, n_trials=n,
                          baseline_rng=np.random.default_rng(seeds + [5]), covariance='oas')
        return [(s, view, lambda cfg_id: {})], T._S['event'][0]
    win, bas, pairing, hint, comp = _parent(task, family, index)
    for d in T.DATASETS:
        view = _views(task, family, index, d)
        if task == 'ongoing':
            seeds = [T.SEED, index, zlib.crc32(family.encode()), zlib.crc32(d.encode())]
            s = tasks.ongoing(win(view['view_id']), view=view, rng=np.random.default_rng(seeds),
                              sample_id=f'{family}:{index}:{d}', split='calibration', ancestors={}, index=index,
                              version='t109-check', artifact_bank=T._S['artifacts'][d],
                              artifact_rng=np.random.default_rng(seeds + [6]), baseline_sources=bas(view['view_id']),
                              baseline_rng=np.random.default_rng(seeds + [5]), baseline_pairing=pairing,
                              covariance='oas')
            out.append((s, view, lambda cfg_id, s=s: {c.component_id: hint(c.component_id, cfg_id)
                                                      for c in s.components if c.domain == 'source'}))
            continue
        for branch in T.BRANCHES:
            seeds = [T.SEED, index, zlib.crc32((family + d + branch).encode())]
            comps = win(view['view_id'])
            tgt = [c for c in comps if c.role == 'target_source']
            nuis = [c for c in comps if c.role == 'simulated_brain_nuisance']
            if not tgt:
                continue
            bnuis = [c for c in bas(view['view_id']) if c.component_id in {x.component_id for x in nuis}]
            s = tasks.event(tgt, nuis, view=view, rng=np.random.default_rng(seeds),
                            sample_id=f'{family}:{index}:{d}:{branch}', split='calibration', ancestors={}, index=index,
                            version='t109-check', donor_bank=T._S['donors'][d], branch=branch,
                            artifact_bank=T._S['artifacts'][d], artifact_rng=np.random.default_rng(seeds + [6]),
                            baseline_nuisance=bnuis, baseline_rng=np.random.default_rng(seeds + [5]),
                            baseline_pairing=pairing, covariance='oas')
            out.append((s, view, lambda cfg_id, s=s: {c.component_id: hint(c.component_id, cfg_id)
                                                      for c in s.components if c.domain == 'source'}))
    return out, comp


# ------------------------------------------------------------------------------------------------ metrics
def _band_db(a, b, sfreq=128.0, averaging=None):
    """max |10 log10(P_a / P_b)| over rows and bands whose reference power is within 60 dB of the strongest
    (row, band) of the sample. A band the signal does not occupy (e.g. gamma of a smooth ERP) holds only rounding
    noise in the reference itself and is left out."""
    from Simulation_Common.labels import band_power
    pa, pb = band_power(a, sfreq, averaging=averaging), band_power(b, sfreq, averaging=averaging)
    top = max(max(float(v.max()) for v in pb.values()), 1e-300)
    worst = 0.0
    for k in pb:
        keep = pb[k] > 1e-6 * top
        if keep.any():
            worst = max(worst, float(np.max(np.abs(10 * np.log10(pa[k][keep] / pb[k][keep])))))
    return worst


def _rms_rel(a, b):
    b = np.asarray(b, np.float64)
    den = float(np.sqrt(np.mean(b ** 2)))
    return float(np.sqrt(np.mean((np.asarray(a, np.float64) - b) ** 2)) / den) if den > 0 else 0.0


def _gfp(x):
    return np.sqrt(np.mean((x - x.mean(0, keepdims=True)) ** 2, axis=0))


def _measure(st, s, A, pool):
    from Simulation_Common.roles import loss_target
    from storage import codecs as K
    sid = s.sample_id
    part, rec, doc, arrays = st.raw(sid)
    m = dict(sample=sid, task=s.task_type)
    m['sensor_rel'] = K.rel_error(st.sensor(sid), s.sensor)
    m['sensor_rms_rel'] = _rms_rel(st.sensor(sid), s.sensor)
    m['sensor_band_db'] = _band_db(st.sensor(sid), s.sensor)
    b = s.extra.get('baseline')
    m['baseline_rel'] = K.rel_error(st.baseline_sensor(sid), b['sensor']) if b else None
    meta = st.meta(sid)
    cov = s.extra.get('covariance')
    m['covariance_rel'] = K.rel_error(meta['extra']['covariance']['matrix'], cov['matrix']) if cov else None
    src, sens, fps = {}, [], []
    for j, c in enumerate(s.components):
        codec = doc['components'][j]['codec']
        x = st.component(sid, j)
        if c.domain == 'sensor':
            sens.append(K.rel_error(x, c.data))
            continue
        if x is None:                                        # sensor_projection
            y = st.contribution(sid, j)
            src.setdefault(codec, []).append(K.rel_error(y, c.gain * (A @ c.data)))
            continue
        src.setdefault(codec, []).append(K.rel_error(x, c.data))
        if codec in ('compose', 'g1'):
            fps.append(K.fingerprint_error(x, dict(energy=doc['components'][j]['fingerprint_energy'],
                                                   projection=arrays[f'c{j}/fp'])))
        if codec == 'lowrank':
            m.setdefault('lowrank_rank', []).append(int(arrays[f'c{j}/v' if f'c{j}/v' in arrays else f'c{j}/v@f16']
                                                        .shape[0]))
            m.setdefault('lowrank_fixed_rows', []).append(int(arrays[f'c{j}/fix_rows'].size))
            m.setdefault('lowrank_support_rows', []).append(int(arrays[f'c{j}/indices'].size))
    m['sensor_component_rel'] = max(sens) if sens else None
    m['source_component_rel'] = {k: max(v) for k, v in src.items()}
    m['fingerprint_error'] = max(fps) if fps else None
    m['codecs'] = [c['codec'] for c in doc['components']]
    m['closure_stored'] = st.closure(sid)
    ref = loss_target(s)
    tgt = st.target(sid)
    m['target_rel'] = K.rel_error(tgt, ref)
    m['target_rms_rel'] = _rms_rel(tgt, ref)
    lab = st.labels(sid, 3)
    m['labels3_rel'] = K.rel_error(lab, pool.pool(ref, 3))
    m['labels3_band_db'] = _band_db(tgt, ref, averaging=pool.matrix(3))
    if s.task_type in ('event', 'evoked_avg'):
        ga, gb = _gfp(A @ tgt), _gfp(A @ ref)
        m['gfp_peak_latency_samples'] = int(abs(int(np.argmax(ga)) - int(np.argmax(gb))))
        m['gfp_peak_amp_rel'] = float(abs(ga.max() - gb.max()) / gb.max())
        m['gfp_corr'] = float(np.corrcoef(ga, gb)[0, 1])
    m['bytes'] = dict(own=rec['bytes_own'], shared=rec['bytes_shared'], unshared=rec['bytes_unshared'])
    return m


def _lowrank_trial(x):
    """Rank-r truncation of the dense target (not used by the format): relative Frobenius error, MB."""
    x = np.asarray(x, np.float64)
    s = np.linalg.svd(x, compute_uv=False)
    tot = float(np.sum(s ** 2))
    return {str(r): dict(rel_fro=float(np.sqrt(np.sum(s[r:] ** 2) / tot)) if tot > 0 else 0.0,
                         mb=float((x.shape[0] + x.shape[1]) * r * 4 / 1e6)) for r in RANKS}


def _digest_part(directory):
    h = {}
    for f in sorted(Path(directory).glob('shard_*.npz')):
        with np.load(f) as z:
            h[f.name] = hashlib.sha256(b''.join(k.encode() + np.ascontiguousarray(z[k]).tobytes()
                                                for k in sorted(z.files))).hexdigest()
    return h


def _job(job):
    task, family, index = job
    from storage import PoolingOperator, Rebuilder, SampleStore, SampleStoreWriter
    from Simulation_Common.roles import loss_target
    part = f'{task}_{family}_{index}'
    try:
        t0 = time.time()
        try:
            items, comp = _samples(task, family, index)
            error = None
        except Exception as e:                                     # recorded as a failure, never replaced
            items, comp, error = [], _W['T']._S['event' if task == 'event' else 'ongoing'][0], f'{type(e).__name__}: {e}'
        t_gen = time.time() - t0
        pool = PoolingOperator.from_geometry(comp.geometry, comp.cfg['labels']['levels'])
        rb = Rebuilder(cache=8)
        res = dict(task=task, family=family, index=index, n_samples=len(items), generate_s=t_gen, variants={})
        if error:
            res['failure'] = error
        roots = dict(VARIANTS, **({'repeat': {}} if index == 0 else {}))
        for name, over in roots.items():
            root = WORK / name
            w = SampleStoreWriter(root, part, pooling=pool, config=over, rebuilder=rb)
            cfg_id = w.register_compose(comp)
            if error:
                w.fail(index, part, error)
            t1 = time.time()
            for s, view, hints in items:
                w.register_forward(view['view_id'], view['A'])
                w.add(s, hints=hints(cfg_id))
            manifest = w.finalize()
            t_write = time.time() - t1
            if name == 'repeat':
                res['repeat_identical'] = _digest_part(root / 'parts' / part) == _digest_part(WORK / 'float32' / 'parts' / part)
                continue
            st = SampleStore(root, rebuilder=rb)
            st.parts = {part: st.parts[part]}
            st.index = {k: v for k, v in st.index.items() if v[0] == part}
            t2 = time.time()
            rows = [_measure(st, s, view['A'], pool) for s, view, _ in items]
            res['variants'][name] = dict(rows=rows, write_s=t_write, read_measure_s=time.time() - t2,
                                         mb_per_sample=manifest['mb_per_sample'], codec_counts=manifest['codec_counts'],
                                         failures=manifest['failures'])
            st.close()
        if items:
            targets = {}
            for s, _, _ in items:                                  # the target is view-independent for a parent
                key = s.sample_id if task != 'ongoing' else part
                targets.setdefault(key, loss_target(s))
            res['lowrank_trial'] = [_lowrank_trial(x) for x in list(targets.values())[:3]]
        return res
    except Exception as e:
        return dict(task=task, family=family, index=index, error=f'{type(e).__name__}: {e}',
                    trace=traceback.format_exc()[-1500:])


# ------------------------------------------------------------------------------------------------ summary
def _q(x):
    x = np.asarray([v for v in x if v is not None], float)
    return dict(n=int(x.size), max=float(x.max()), median=float(np.median(x)), q95=float(np.quantile(x, .95))) \
        if x.size else None


def summarize(results):
    ok = [r for r in results if 'error' not in r]
    out = dict(n_parents=len(results), n_errors=len(results) - len(ok),
               failures_recorded=[dict(task=r['task'], family=r['family'], index=r['index'], reason=r['failure'])
                                  for r in ok if 'failure' in r],
               repeat_identical=sorted({r['repeat_identical'] for r in ok if 'repeat_identical' in r}))
    metrics = ('sensor_rel', 'sensor_rms_rel', 'sensor_band_db', 'baseline_rel', 'covariance_rel', 'sensor_component_rel',
               'fingerprint_error', 'closure_stored', 'target_rel', 'target_rms_rel', 'labels3_rel', 'labels3_band_db',
               'gfp_peak_latency_samples', 'gfp_peak_amp_rel', 'gfp_corr')
    for name in VARIANTS:
        rows = [row for r in ok for row in r['variants'][name]['rows']]
        v = dict(n_samples=len(rows))
        for task in ('all', 'ongoing', 'event', 'evoked_avg'):
            sel = rows if task == 'all' else [x for x in rows if x['task'] == task]
            v[task] = {k: _q([x.get(k) for x in sel]) for k in metrics}
            codecs = sorted({c for x in sel for c in x['source_component_rel']})
            v[task]['source_component_rel'] = {c: _q([x['source_component_rel'].get(c) for x in sel]) for c in codecs}
        v['lowrank_rank'] = _q([k for x in rows for k in x.get('lowrank_rank', [])])
        v['lowrank_fixed_rows'] = _q([k for x in rows for k in x.get('lowrank_fixed_rows', [])])
        v['lowrank_support_rows'] = _q([k for x in rows for k in x.get('lowrank_support_rows', [])])
        v['codec_counts'] = {}
        for r in ok:
            for c, n in r['variants'][name]['codec_counts'].items():
                v['codec_counts'][c] = v['codec_counts'].get(c, 0) + n
        b = [x['bytes'] for x in rows]
        v['mb_per_sample'] = dict(shared=_q([x['shared'] / 1e6 for x in b]), unshared=_q([x['unshared'] / 1e6 for x in b]),
                                  by_task={t: _q([x['bytes']['shared'] / 1e6 for x in rows if x['task'] == t])
                                           for t in ('ongoing', 'event', 'evoked_avg')})
        files = list((WORK / name / 'parts').glob('*/shard_*.npz'))
        assets = list((WORK / name / 'assets').rglob('*.*'))
        v['disk_mb_per_sample'] = sum(f.stat().st_size for f in files) / max(len(rows), 1) / 1e6
        v['assets_mb_total'] = sum(f.stat().st_size for f in assets) / 1e6
        v['write_s_per_sample'] = sum(r['variants'][name]['write_s'] for r in ok) / max(len(rows), 1)
        out[name] = v
    out['lowrank_trial'] = {str(rk): _q([t[str(rk)]['rel_fro'] for r in ok for t in r.get('lowrank_trial', [])])
                            for rk in RANKS}
    out['lowrank_trial_mb'] = {str(rk): float((20484 + 256) * rk * 4 / 1e6) for rk in RANKS}
    f16 = {}
    for name, quantity, band in (('f16_sensor', 'sensor_rel', 'sensor_band_db'),
                                 ('f16_compose', 'target_rel', 'labels3_band_db'),
                                 ('f16_factors', None, 'labels3_band_db')):
        rows = [x for r in ok for x in r['variants'][name]['rows']]
        if name == 'f16_factors':                      # only samples that have low-rank / sparse factors
            rows = [x for x in rows if set(x['source_component_rel']) & {'lowrank', 'sparse_rows'}]
            vals = [max(v for c, v in x['source_component_rel'].items() if c in ('lowrank', 'sparse_rows'))
                    for x in rows]
        else:
            vals = [x[quantity] for x in rows]
        q, qb, qc = _q(vals), _q([x[band] for x in rows]), _q([x['closure_stored'] for x in rows])
        saved = out['float32']['mb_per_sample']['shared']['median'] - out[name]['mb_per_sample']['shared']['median']
        f16[name] = dict(max_rel_error=q, band_db=qb, band_metric=band, closure_stored=qc, median_mb_saved=saved,
                         passes_budget=bool(q and q['max'] < F16_BUDGET), passes_band=bool(qb and qb['max'] < F16_BAND_DB),
                         passes_closure=bool(qc and qc['max'] <= CLOSURE_RTOL))
        f16[name]['candidate'] = all(f16[name][k] for k in ('passes_budget', 'passes_band', 'passes_closure'))
    out['float16_trial'] = f16
    return out


def throughput(n_random=40, batch=16, n_batches=3):
    """Single process, fresh store and Rebuilder built from the stored configs (self-contained read)."""
    import psutil
    from storage import SampleStore
    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    t0 = time.time()
    st = SampleStore(WORK / 'float32', cache_shards=2)
    ids = st.ids()
    rng = np.random.default_rng(20261129)
    pick = [ids[i] for i in rng.choice(len(ids), min(n_random, len(ids)), replace=False)]
    peak, per = rss0, {}
    t_open = time.time() - t0
    t1 = time.time()
    for sid in pick:
        t = time.time()
        st.sensor(sid), st.baseline_sensor(sid), st.labels(sid, 3)
        per.setdefault(st.index[sid][1]['task_type'], []).append(time.time() - t)
        fam = 'G1' if 'g1' in st.index[sid][1]['codecs'] else None
        if fam:
            per.setdefault('G1 replay', []).append(time.time() - t)
        peak = max(peak, proc.memory_info().rss)
    t_rand = time.time() - t1
    t2 = time.time()
    n = 0
    for k, b in enumerate(st.batches('calibration', batch, rng, level=3)):
        n += len(b['ids'])
        peak = max(peak, proc.memory_info().rss)
        if k + 1 >= n_batches:
            break
    t_batch = time.time() - t2
    st.close()
    return dict(open_and_first_read_note='includes building the Composers from the stored configs on first use',
                open_s=t_open, random_access=dict(n=len(pick), samples_per_s=len(pick) / t_rand,
                                                  seconds_by_task={k: _q(v) for k, v in per.items()}),
                shard_local_batches=dict(n=n, batch=batch, samples_per_s=n / t_batch),
                peak_rss_mb=peak / 1e6, rss_increase_mb=(peak - rss0) / 1e6)


def main(argv=None):
    from wp1 import t105_baseline_check as T
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=3, help='parents per family / route')
    parser.add_argument('--jobs', type=int, default=12)
    parser.add_argument('--keep', action='store_true', help='keep the written stores')
    args = parser.parse_args(argv)
    if WORK.exists():
        shutil.rmtree(WORK)
    work = ([('ongoing', f, i) for f in T.ONGOING_FAMILIES for i in range(args.n)]
            + [('event', f, i) for f in T.EVENT_FAMILIES for i in range(args.n)]
            + [('evoked_avg', r, i) for r in T.ROUTES for i in range(args.n)])
    t0 = time.time()
    with cf.ProcessPoolExecutor(args.jobs, initializer=_init) as pool:
        results = list(pool.map(_job, work))
    summary = summarize([r for r in results])
    summary['wall_s'] = time.time() - t0
    summary['throughput'] = throughput()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(summary=summary, errors=[r for r in results if 'error' in r][:10],
                                   results=results), indent=1, default=float), encoding='utf-8')
    print(json.dumps(summary, indent=1, default=float))
    if not args.keep:
        shutil.rmtree(WORK)


if __name__ == '__main__':
    main()
