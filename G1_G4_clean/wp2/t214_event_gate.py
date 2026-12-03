"""T2.02 / T2.03 event fits (acceptance-v5 `event`): MMIDB motor ERD and SSVEP, calibration subjects only.

Procedure (v5 event.procedure; rules declared in Simulation_Common/tasks.yaml event_families.*.fit before scoring):
- pool: one shared pool per dataset, drawn uniformly on the wide pool ranges, through each calibration subject's own
  view (MMIDB 35, SSVEP 14). One row = one sample set (distinct parent) summarized like one real unit:
    MMIDB: 22 task windows (2 s from the cue) + 45 rest windows, one hand; the contract gain is set on the rest windows
           (rest-level motor generator vs interference) and applied to the task windows, so the ERD stays measurable;
    SSVEP: SSVEP Benchmark design (40 frequencies 8-15.8 Hz, phases k pi/2, 6 blocks), 4 s analysis span 0.14-4.14 s;
           one contract gain over the set.
  Interference branch, BNR and background state are drawn per parent (one subject); windows draw fresh time courses.
- fit: candidates on the declared grid (min widths), >= MIN_ROWS rows; score = sum over the dataset's core statistics
  of |median_sim - median_real| / IQR_real + coverage shortfall max(0, need - inside) / n_real, plus for the property
  statistic (apparent latency) max(0, 0.75 - w) + max(0, w - 3.0), w = IQR_sim / IQR_real; lowest score, ties
  within TIE to the larger normalized area. Real = calibration values (MMIDB: 140 subject x task x hand values; SSVEP:
  the training subjects' values).
- folds (SSVEP; test of the procedure, calibration only): leave-one-subject-out with per-fold refit, aggregated as v5
  event.aggregation; a fold with < 1000 rows inside its ranges is report-only and flagged.
No validation subject, view or value is read here; the look is next-step 16.

    python -m wp2.t214_event_gate pilot --dataset ssvep|eegmmidb
    python -m wp2.t214_event_gate pool --dataset ssvep|eegmmidb --n-per-view N [--jobs 20]
    python -m wp2.t214_event_gate fit --dataset ssvep|eegmmidb
    python -m wp2.t214_event_gate folds --dataset ssvep
    python -m wp2.t214_event_gate pool --dataset ssvep --views validation --look 5 --start 0 --n-per-view 700
    python -m wp2.t214_event_gate look --dataset ssvep|eegmmidb --look 5      THE P2 look (next-step 16)
Pools record the G-Compose version and a hash of the generating part of tasks.yaml (from 2026-12-02); the look
refuses stale pools.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import itertools
import json
import os
import time
import traceback
import zlib
from pathlib import Path

import numpy as np
from scipy.stats import binom

CODE_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = CODE_ROOT / 'reports' / 'wp2' / 't214_event'
SEED = 20261203
MIN_ROWS = 200
TIE = 0.02
N_FOLD_MIN = 1000
N_BOOT = 2000
CORE = dict(eegmmidb=('mu_erd_contra', 'mu_lateralization'), ssvep=('snr_f_db', 'apparent_latency_ms'))
PROPERTY = ('apparent_latency_ms',)
REPORT = dict(eegmmidb=('mu_erd_ipsi', 'beta_erd_contra', 'beta_lateralization', 'mu_onset_ms'),
              ssvep=('snr_2f_db', 'occipital_fraction'))
FAMILY = dict(eegmmidb='motor_erd', ssvep='ssvep')
_S = {}


# ------------------------------------------------------------------------------------------------ pool
def _init(dataset, pool):
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    import mne
    mne.set_log_level('ERROR')
    from Simulation_Common.tasks import DonorBank, tasks_config
    from Simulation_Compose.compose import Composer
    from Simulation_Compose.config import load_config
    from wp1.ongoing_sims import calibrated_background, ongoing_overrides
    _S['comp'] = Composer(load_config(overrides=ongoing_overrides(calibrated_background())), load_g1=False)
    cfg = copy.deepcopy(tasks_config())
    _S['cfg'] = cfg
    _S['pool'] = pool
    _S['dataset'] = dataset
    _S['views'] = {}
    _S['donors'] = DonorBank(dataset) if dataset == 'eegmmidb' else None
    if dataset == 'eegmmidb':
        from Simulation_Common.artifact_residual import ArtifactBank
        _S['artifacts'] = ArtifactBank(dataset)
    else:
        _S['artifacts'] = None


def _view(subject):
    from wp0.sim_preprocess import view_operator
    if subject not in _S['views']:
        A, chans = view_operator(_S['dataset'], subject)
        _S['views'][subject] = (np.asarray(A, float), list(chans))
    return _S['views'][subject]


def _branch(rng, probs):
    names = list(probs)
    return names[int(rng.choice(len(names), p=np.array([probs[n] for n in names], float)))]


def _interference_windows(rng, path, n_windows, n_t, branch, bnr, subject):
    from Simulation_Common import artifact_residual
    from Simulation_Common import event_families as EF
    from wp0 import contract as C
    out = []
    art_cfg = _S['cfg'].get('artifact_residual')
    view = dict(subject=subject, A=path.A, view_id=f"{_S['dataset']}:{subject}", profile='event_erd')
    for _ in range(n_windows):
        donor = _S['donors'].draw(subject, rng)[0] if branch == 'measured_sensor_donor' else None
        x = EF.interference(rng, path, n_t, branch, bnr, donor)
        if art_cfg and _S['artifacts'] is not None:
            art, _ = artifact_residual.draw(art_cfg, view, rng, _S['artifacts'], C.power(x), version='t214',
                                            sample_id='t214')
            if art is not None:
                x = x + art.gain * art.data[:, :n_t]
        out.append(x)
    return out


def _mmidb_row(subject, i):
    from Simulation_Common import event_families as EF
    from stats import event as SE
    from wp0.sim_preprocess import bandpass
    rng = np.random.default_rng([SEED, zlib.crc32(subject.encode()), i])
    A, chans = _view(subject)
    comp, cfg = _S['comp'], _S['cfg']
    fam = cfg['event_families']['motor_erd']
    pool = fam['fit']['pool']
    patches, p = EF.draw_motor(rng, comp, cfg['event_families'], A, chans, fitted=pool)
    topo = [A[:, idx] @ w for idx, w in patches]
    hand = 'left' if rng.random() < 0.5 else 'right'
    path = EF.SensorPath(comp, A, rng)
    branch = _branch(rng, fam.get('interference', cfg['event']['interference']))
    bnr = float(rng.uniform(*cfg['event']['bnr_db'] if branch == 'simulated_brain' else cfg['event']['donor_to_added_db']))
    g = fam['fit']['gate_design']
    n_t = 256
    tgt = lambda task: np.array(topo).T @ EF.motor_timecourses(rng, p, n_t, hand, task, cue_s=0.0)
    rest_t = [tgt(False) for _ in range(g['rest_windows'])]
    task_t = [tgt(True) for _ in range(g['task_windows'])]
    rest_i = _interference_windows(rng, path, g['rest_windows'], n_t, branch, bnr, subject)
    task_i = _interference_windows(rng, path, g['task_windows'], n_t, branch, bnr, subject)
    k = EF.contract_gain(rest_t, rest_i, p['snr_db'], cfg['event']['window_quantile'])
    rest = np.array([bandpass(a + k * b, 'event_erd') for a, b in zip(rest_t, rest_i)])
    task = np.array([bandpass(a + k * b, 'event_erd') for a, b in zip(task_t, task_i)])
    m = SE.erd_measures(task, rest, chans, hand)
    return dict(view=subject, index=i, hand=hand, branch=branch, snr_db=p['snr_db'], erd_depth=p['eta_contra'],
                ipsi_ratio=p['rho_ipsi'], stats={k2: float(v) for k2, v in m.items() if k2 != 'n_task'})


def _ssvep_row(subject, i):
    from Simulation_Common import event_families as EF
    from stats import event as SE
    from stats.real import SSVEP_OCCIPITAL
    from wp0.sim_preprocess import bandpass
    rng = np.random.default_rng([SEED, zlib.crc32(subject.encode()), i])
    A, chans = _view(subject)
    comp, cfg = _S['comp'], _S['cfg']
    fam = cfg['event_families']['ssvep']
    patches, p = EF.draw_ssvep(rng, comp, cfg['event_families'], fitted=fam['fit']['pool'], A=A, chans=chans)
    topo = np.array([A[:, idx] @ w for idx, w in patches]).T
    path = EF.SensorPath(comp, A, rng)
    branch = _branch(rng, fam['interference'])
    bnr = float(rng.uniform(*cfg['event']['bnr_db']))
    g = fam['gate_design']
    freqs, phases = EF.ssvep_design(cfg['event_families'])
    t0, t1 = g['span_s']
    n_t = int(round((t1 - t0) * EF.SRATE))
    targets, interf, fl = [], [], []
    for _ in range(int(g['blocks'])):
        for f, ph in zip(freqs, phases):
            targets.append(topo @ EF.ssvep_timecourses(rng, p, float(f), float(ph), n_t, t0=t0))
            interf.append(EF.interference(rng, path, n_t, branch, bnr))
            fl.append(float(f))
    k = EF.contract_gain(targets, interf, p['snr_db'], cfg['event']['window_quantile'])
    segs = [bandpass(a + k * b, 'event_ssvep') for a, b in zip(targets, interf)]
    m = SE.ssvep_measures(segs, fl, dict(zip(map(float, freqs), map(float, phases))), chans, SSVEP_OCCIPITAL, t0)
    return dict(view=subject, index=i, branch=branch, snr_db=p['snr_db'], latency_ms=p['latency_s'] * 1000.0,
                stats={k2: float(v) for k2, v in m.items() if k2 != 'n_epochs'})


def _job(args):
    subject, i = args
    try:
        t = time.time()
        r = (_mmidb_row if _S['dataset'] == 'eegmmidb' else _ssvep_row)(subject, i)
        r['seconds'] = time.time() - t
        return r
    except Exception as error:
        return dict(view=subject, index=i, error=f'{type(error).__name__}: {error}', trace=traceback.format_exc()[-900:])


def make_pool(dataset, views, n_per_view, jobs, start=0):
    work = [(v, i) for v in views for i in range(start, start + n_per_view)]
    rows = []
    with cf.ProcessPoolExecutor(jobs, initializer=_init, initargs=(dataset, None)) as pool:
        for k, r in enumerate(pool.map(_job, work, chunksize=4)):
            rows.append(r)
            if (k + 1) % 500 == 0:
                print(f'{dataset}: {k + 1}/{len(work)} errors {sum("error" in x for x in rows)}', flush=True)
    return rows


# ------------------------------------------------------------------------------------------------ real values
def real_values(dataset, splits=('calibration',)):
    """{subject: {stat: [unit values]}}: MMIDB 4 values (task x hand), SSVEP one value."""
    from stats.real import CACHE, subjects
    cache = json.loads((CACHE / f'{dataset}_subjects.json').read_text())
    out = {}
    for s in [x for sp in splits for x in subjects(dataset, splits=(sp,))]:
        if dataset == 'ssvep':
            out[s] = {k: [float(cache[s]['ssvep'][k])] for k in CORE[dataset] + REPORT[dataset]}
        else:
            vals = [cache[s]['erd'][m][h] for m in ('exec', 'imag') if cache[s]['erd'].get(m) for h in ('left', 'right')]
            out[s] = {k: [float(v[k]) for v in vals] for k in CORE[dataset] + REPORT[dataset]}
    return out


# ------------------------------------------------------------------------------------------------ joint rule
def _grid(lo, hi, step, min_w):
    pts = np.round(np.arange(lo, hi + 1e-9, step), 6)
    return [(float(a), float(b)) for i, a in enumerate(pts) for b in pts[i:] if b - a >= min_w - 1e-9]


def fit_spec(dataset):
    from Simulation_Common.tasks import tasks_config
    f = tasks_config()['event_families'][FAMILY[dataset]]['fit']
    return f['pool'], f['grid']


def select(rows, real, dataset):
    """real: {stat: array of training unit values}. Returns the chosen ranges and the ten best candidates."""
    pool, grid = fit_spec(dataset)
    dims = list(pool)
    P = {d: np.array([r[d] for r in rows]) for d in dims}
    X = {k: np.array([r['stats'][k] for r in rows], float) for k in CORE[dataset]}
    ref = {}
    for k in CORE[dataset]:
        rv = np.asarray(real[k], float)
        rv = rv[np.isfinite(rv)]
        q25, q50, q75 = np.percentile(rv, [25, 50, 75])
        ref[k] = (rv, q50, max(q75 - q25, 1e-12), int(binom.ppf(0.05, len(rv), 0.95)))
    cand = {d: _grid(pool[d][0], pool[d][1], grid[d]['step'], grid[d]['min_width']) for d in dims}
    masks = {d: {c: (P[d] >= c[0]) & (P[d] <= c[1]) for c in cand[d]} for d in dims}
    table = []
    for combo in itertools.product(*[cand[d] for d in dims]):
        m = np.ones(len(rows), bool)
        for d, c in zip(dims, combo):
            m &= masks[d][c]
        if m.sum() < MIN_ROWS:
            continue
        score, det = 0.0, {}
        for k in CORE[dataset]:
            rv, med, iqr, need = ref[k]
            p = np.nanpercentile(X[k][m], [2.5, 25, 50, 75, 97.5])
            inside = int(np.sum((rv >= p[0]) & (rv <= p[4])))
            pos = abs(p[2] - med) / iqr
            s = pos + max(0, need - inside) / len(rv)
            w = (p[3] - p[1]) / iqr
            if k in PROPERTY:
                s += max(0.0, 0.75 - w) + max(0.0, w - 3.0)
            det[k] = dict(position_iqr=float(pos), inside=inside, need=need, width_iqr=float(w))
            score += s
        table.append(dict(ranges={d: list(c) for d, c in zip(dims, combo)}, n=int(m.sum()), score=float(score),
                          detail=det))
    if not table:
        raise RuntimeError('no candidate has enough rows')
    best = min(t['score'] for t in table)
    area = lambda t: sum((t['ranges'][d][1] - t['ranges'][d][0]) / (pool[d][1] - pool[d][0]) for d in dims)
    chosen = max((t for t in table if t['score'] <= best + TIE), key=area)
    return chosen, sorted(table, key=lambda t: t['score'])[:10]


def inside(rows, ranges):
    return [r for r in rows if all(lo <= r[d] <= hi for d, (lo, hi) in ranges.items())]


def wquantile(v, w, q):
    o = np.argsort(v)
    v, w = v[o], w[o]
    c = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(q, c, v)


def scale(dataset):
    v5 = json.loads((CODE_ROOT / 'acceptance-v5.json').read_text(encoding='utf-8'))
    return {k: v['S'] for k, v in v5['event']['scale']['values'].items() if v['dataset'] == dataset}


def subject_value(units):
    """Subject value = median of its finite unit values; NaN if it has none (non-evaluable for that statistic).
    2026-12-03 (owner, after P2 look 5): a subject without a finite value for a statistic is excluded from n, need,
    position and coverage of that statistic and listed as excluded_non_evaluable (look 5 scored MMIDB NaN because
    validation subjects sub-081 and sub-097 have no real ERD values; that result stays as scored)."""
    u = np.asarray(units, float)
    u = u[np.isfinite(u)]
    return float(np.median(u)) if len(u) else float('nan')


def _evaluable(real, st, subs=None):
    """({subject: value} for subjects with a finite value, [excluded subjects])."""
    subs = sorted(real) if subs is None else subs
    vals = {s: subject_value(real[s][st]) for s in subs}
    return {s: v for s, v in vals.items() if np.isfinite(v)}, sorted(s for s, v in vals.items() if not np.isfinite(v))


def in_sample(rows, real, ranges, dataset):
    """Report-only: the production fit against the calibration units themselves (in-sample, not a gate)."""
    S = scale(dataset)
    sim = inside(rows, ranges)
    out = {}
    for st in CORE[dataset] + REPORT[dataset]:
        v = np.array([r['stats'][st] for r in sim], float)
        lo, q25, med, q75, hi = np.nanpercentile(v, [2.5, 25, 50, 75, 97.5])
        unit, excluded = _evaluable(real, st)                            # subject value = median of its units
        vals = np.array(list(unit.values()))
        out[st] = dict(position=abs(float(np.median(vals)) - float(med)) / S[st], width=float((q75 - q25) / S[st]),
                       covered=int(np.sum((vals >= lo) & (vals <= hi))), n=len(vals),
                       need=int(binom.ppf(0.05, len(vals), 0.95)), sim_median=float(med),
                       real_median=float(np.median(vals)), excluded_non_evaluable=excluded)
    return dict(n_rows=len(sim), statistics=out)


def loso(rows, real, dataset):
    """Leave-one-subject-out with per-fold refit over the subjects in `real` (v5 event.aggregation)."""
    S = scale(dataset)
    subs = sorted(real)
    k = len(subs)
    member, folds = {}, {}
    index = {(r['view'], r['index']): j for j, r in enumerate(rows)}
    for s in subs:
        train = [r for r in rows if r['view'] != s]
        rtrain = {st: np.concatenate([real[t][st] for t in subs if t != s]) for st in CORE[dataset]}
        chosen, _ = select(train, rtrain, dataset)
        sim = inside(train, chosen['ranges'])
        member[s] = np.array([index[(r['view'], r['index'])] for r in sim])
        folds[s] = dict(ranges=chosen['ranges'], n_rows=len(sim), report_only=len(sim) < N_FOLD_MIN)
    stats = CORE[dataset] + REPORT[dataset]
    X = {st: np.array([r['stats'][st] for r in rows], float) for st in stats}
    weights = np.zeros(len(rows))
    for s in subs:
        weights[member[s]] += 1.0 / (k * len(member[s]))
    rng = np.random.default_rng(SEED)
    boots = [rng.integers(0, len(rows), len(rows)) for _ in range(N_BOOT)]
    out = {}
    for st in stats:
        d, covered, per = [], 0, {}
        evaluable, excluded = _evaluable(real, st, subs)
        n_eval = len(evaluable)
        need = int(binom.ppf(0.05, n_eval, 0.95))
        for s in evaluable:
            v = X[st][member[s]]
            value = evaluable[s]
            lo, med, hi = np.nanpercentile(v, [2.5, 50, 97.5])
            d.append(value - med)
            cov = bool(lo <= value <= hi)
            covered += cov
            per[s] = dict(value=value, sim_median=float(med), covered=cov)
        ok = np.isfinite(X[st]) & (weights > 0)
        iqr = lambda idx: float(np.subtract(*wquantile(X[st][idx], weights[idx], [0.75, 0.25])))
        width = iqr(np.flatnonzero(ok)) / S[st]
        bw = [iqr(b[ok[b]]) / S[st] for b in boots if ok[b].any()]
        ci = [float(np.percentile(bw, 2.5)), float(np.percentile(bw, 97.5))]
        position = abs(float(np.median(d))) / S[st]
        cls = 'property' if st in PROPERTY else 'signal' if st in CORE[dataset] else 'report_only'
        width_fail = ci[1] < 0.75 or (cls == 'property' and ci[0] > 3.0)
        res = dict(cls=cls, S=S[st], position=position, position_pass=position <= 0.5, width=width, width_ci=ci,
                   width_pass=not width_fail, covered=covered, need=need, n=n_eval, coverage_pass=covered >= need,
                   per_subject=per, excluded_non_evaluable=excluded)
        res['pass'] = None if cls == 'report_only' else bool(res['position_pass'] and res['width_pass']
                                                               and res['coverage_pass'])
        out[st] = res
    fails = [st for st in CORE[dataset] if not out[st]['pass']]
    return dict(subjects=subs, folds=folds, statistics=out, core_failures=fails,
                folds_below_min=[s for s in subs if folds[s]['report_only']])


# ------------------------------------------------------------------------------------------------ the P2 look (#16)
def production_ranges(dataset):
    """The shipped calibration fit (tasks.yaml event_families.<family>, keys of fit.pool)."""
    from Simulation_Common.tasks import tasks_config
    fam = tasks_config()['event_families'][FAMILY[dataset]]
    return {d: [float(x) for x in fam[d]] for d in fam['fit']['pool']}


def score_fixed(rows, real, dataset, ranges):
    """v5 event.aggregation for a fixed fit (MMIDB gate: production fit, validation subjects): position =
    |median of subject values - median_sim| / S; width = IQR_sim / S with a 95 % bootstrap over parents; coverage of
    subject values by the simulated 2.5-97.5 %; class rules as loso()."""
    S = scale(dataset)
    sim = inside(rows, ranges)
    out = {}
    for st in CORE[dataset] + REPORT[dataset]:
        v = np.array([r['stats'][st] for r in sim], float)
        v = v[np.isfinite(v)]
        rng = np.random.default_rng(SEED)
        boots = [rng.integers(0, len(v), len(v)) for _ in range(N_BOOT)]
        lo, q25, med, q75, hi = np.percentile(v, [2.5, 25, 50, 75, 97.5])
        vals, excluded = _evaluable(real, st)
        x = np.array(list(vals.values()))
        position = abs(float(np.median(x)) - float(med)) / S[st]
        width = float(q75 - q25) / S[st]
        bw = [float(np.subtract(*np.percentile(v[b], [75, 25]))) / S[st] for b in boots]
        ci = [float(np.percentile(bw, 2.5)), float(np.percentile(bw, 97.5))]
        n, need = len(x), int(binom.ppf(0.05, len(x), 0.95))
        covered = int(np.sum((x >= lo) & (x <= hi)))
        cls = 'property' if st in PROPERTY else 'signal' if st in CORE[dataset] else 'report_only'
        width_fail = ci[1] < 0.75 or (cls == 'property' and ci[0] > 3.0)
        res = dict(cls=cls, S=S[st], position=position, position_pass=position <= 0.5, width=width, width_ci=ci,
                   width_pass=not width_fail, covered=covered, need=need, n=n, coverage_pass=covered >= need,
                   sim_median=float(med), real_median=float(np.median(x)), excluded_non_evaluable=excluded,
                   per_subject={s: dict(value=val, covered=bool(lo <= val <= hi)) for s, val in vals.items()})
        res['pass'] = None if cls == 'report_only' else bool(res['position_pass'] and res['width_pass']
                                                               and res['coverage_pass'])
        out[st] = res
    return dict(n_rows=len(sim), ranges=ranges, statistics=out,
                core_failures=[st for st in CORE[dataset] if not out[st]['pass']],
                below_min=len(sim) < N_FOLD_MIN)


def kfold(rows, real, dataset, k=10):
    """Report-only (v5 eegmmidb.report_only): subject-level k-fold over the given subjects with per-fold refit on
    the training subjects; simulated rows come from calibration views only, never from a held-out subject's view."""
    S = scale(dataset)
    subs = sorted(real)
    order = np.random.default_rng(SEED).permutation(len(subs))
    groups = [[subs[j] for j in order[i::k]] for i in range(k)]
    out_vals = {st: {} for st in CORE[dataset]}
    folds = []
    for g in groups:
        train_s = [s for s in subs if s not in g]
        rtrain = {st: np.concatenate([real[t][st] for t in train_s]) for st in CORE[dataset]}
        train_rows = [r for r in rows if r['view'] not in g]
        chosen, _ = select(train_rows, rtrain, dataset)
        sim = inside(train_rows, chosen['ranges'])
        folds.append(dict(held_out=g, ranges=chosen['ranges'], n_rows=len(sim), report_only=len(sim) < N_FOLD_MIN))
        for st in CORE[dataset]:
            v = np.array([r['stats'][st] for r in sim], float)
            lo, med, hi = np.nanpercentile(v, [2.5, 50, 97.5])
            for s in g:
                val = subject_value(real[s][st])
                if np.isfinite(val):
                    out_vals[st][s] = dict(d=val - float(med), covered=bool(lo <= val <= hi))
    stats = {st: dict(position=abs(float(np.median([x['d'] for x in v.values()]))) / S[st],
                      covered=int(sum(x['covered'] for x in v.values())), n=len(v),
                      need=int(binom.ppf(0.05, len(v), 0.95)),
                      excluded_non_evaluable=sorted(set(subs) - set(v)))
             for st, v in out_vals.items()}
    return dict(k=k, folds=folds, statistics=stats)


def look(dataset, look_no):
    """THE validation look for one event dataset (acceptance-v5 event; next-step 16). Validation values are read
    here and nowhere else. MMIDB: production fit on calibration-view rows, scored on the 18 validation subjects
    (+ report-only 10-fold over calibration + validation). SSVEP: leave-one-out over the 21 non-test subjects with
    per-fold refit on the pool that includes the validation views (+ report-only production fit on the 7
    validation subjects)."""
    import datetime
    from stats.real import subjects
    from wp0.version_manifest import gcompose_provenance
    v5 = json.loads((CODE_ROOT / 'acceptance-v5.json').read_text(encoding='utf-8'))
    if not v5.get('frozen'):
        raise SystemExit('acceptance-v5 must be frozen for the look')
    pool = json.loads(_pool_path(dataset).read_text())
    if pool.get('g_compose') != gcompose_provenance():
        raise SystemExit('the pool was not generated with the current production G-Compose version')
    if pool.get('tasks_sha256') != _tasks_sha():
        raise SystemExit('tasks.yaml (generating part) changed since the pool was generated')
    rows = pool['rows']
    val = subjects(dataset, splits=('validation',))
    real_val = real_values(dataset, splits=('validation',))
    real_cal = real_values(dataset, splits=('calibration',))
    prod = production_ranges(dataset)
    if dataset == 'eegmmidb':
        cal_rows = [r for r in rows if r['view'] not in val]
        if len(cal_rows) != len(rows):
            raise SystemExit('the MMIDB gate uses calibration views only')
        res = dict(gate=score_fixed(cal_rows, real_val, dataset, prod),
                   kfold_report_only=kfold(cal_rows, dict(real_cal, **real_val), dataset))
    else:
        missing = sorted(set(val) - {r['view'] for r in rows})
        if missing:
            raise SystemExit(f'SSVEP pool lacks validation views {missing}')
        cal_rows = [r for r in rows if r['view'] not in val]
        res = dict(gate=loso(rows, dict(real_cal, **real_val), dataset),
                   production_fit_on_validation_report_only=score_fixed(cal_rows, real_val, dataset, prod))
    fails = res['gate']['core_failures']
    res.update(dataset=dataset, look=look_no, acceptance=dict(schema=v5['schema'], rules_sha256=v5['rules_sha256']),
               g_compose=pool['g_compose'], tasks_sha256=pool['tasks_sha256'], production_ranges=prod,
               n_pool=len(rows), n_pool_errors=pool['n_errors'],
               utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))
    path = OUT_DIR / f'look{look_no}_{dataset}.json'
    path.write_text(json.dumps(res, indent=1, default=float), encoding='utf-8')
    for st, r in res['gate']['statistics'].items():
        print(f"{st:22s} {r['cls']:11s} pos {r['position']:.2f} width {r['width']:.2f} "
              f"[{r['width_ci'][0]:.2f}, {r['width_ci'][1]:.2f}] cov {r['covered']}/{r['n']} (need {r['need']}) -> {r['pass']}")
    print('core failures', fails)
    return res


def _tasks_sha():
    """Hash of the tasks.yaml content that generates pool rows: everything except the fitted production ranges
    (event_families.<family>[k] for k in fit.pool), which only select rows and are refitted on calibration; plus the
    ongoing background (Simulation_Common/background_field.yaml), which the interference path uses. evoked_avg is
    left out (2026-12-03, #16 topography refit): event generation never reads it (Simulation_Common.event_families,
    this module); pools hashed before that were migrated after checking the old hash."""
    import hashlib
    from Simulation_Common.tasks import tasks_config
    from wp1.ongoing_sims import calibrated_background
    cfg = copy.deepcopy(tasks_config())
    for fam in FAMILY.values():
        for k in cfg['event_families'][fam]['fit']['pool']:
            cfg['event_families'][fam].pop(k, None)
    cfg.pop('evoked_avg', None)
    cfg['_background_field'] = calibrated_background()
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()


# ------------------------------------------------------------------------------------------------ CLI
def _pool_path(dataset):
    return OUT_DIR / f'pool_{dataset}.json'


def main(argv=None):
    from stats.real import subjects
    ap = argparse.ArgumentParser()
    ap.add_argument('part', choices=('pilot', 'pool', 'fit', 'folds', 'look'))
    ap.add_argument('--views', default='calibration', choices=('calibration', 'validation'))
    ap.add_argument('--look', type=int)
    ap.add_argument('--dataset', required=True, choices=('eegmmidb', 'ssvep'))
    ap.add_argument('--n-per-view', type=int, default=100)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--jobs', type=int, default=20)
    a = ap.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if a.views == 'validation' and (a.part != 'pool' or a.look is None):
        raise SystemExit('validation views are pooled only inside the look (pool --views validation --look N)')
    if a.part == 'look':
        if a.look is None:
            raise SystemExit('the look needs its number (--look N)')
        look(a.dataset, a.look)
        return
    views = subjects(a.dataset, splits=(a.views,))
    if a.part == 'pilot':
        t = time.time()
        rows = make_pool(a.dataset, views, 3, a.jobs)
        ok = [r for r in rows if 'error' not in r]
        print('errors', [r['error'] for r in rows if 'error' in r][:3], 'seconds/row', np.median([r['seconds'] for r in ok]))
        for r in ok[:12]:
            print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items() if k not in ('stats', 'trace')},
                  {k: round(v, 2) for k, v in r['stats'].items() if k in CORE[a.dataset]})
        (OUT_DIR / f'pilot_{a.dataset}.json').write_text(json.dumps(rows, default=float), encoding='utf-8')
        print('total', time.time() - t)
        return
    if a.part == 'pool':
        from wp0.version_manifest import gcompose_provenance
        provenance, tasks_sha = gcompose_provenance(), _tasks_sha()
        path = _pool_path(a.dataset)
        extend = path.exists() and (a.start or a.views == 'validation')
        old = json.loads(path.read_text()) if extend else dict(rows=[], errors=[], views=[])
        if extend and (old.get('g_compose') != provenance or old.get('tasks_sha256') != tasks_sha):
            raise SystemExit('cannot extend: the pool was generated with another G-Compose version or tasks.yaml')
        rows = make_pool(a.dataset, views, a.n_per_view, a.jobs, a.start)
        if gcompose_provenance() != provenance or _tasks_sha() != tasks_sha:
            raise RuntimeError('G-Compose or tasks.yaml changed during the pool run')
        old['rows'] += [r for r in rows if 'error' not in r]
        old['errors'] += [r for r in rows if 'error' in r]
        old.update(dataset=a.dataset, seed=SEED, views=sorted(set(old.get('views', [])) | set(views)),
                   n_rows=len(old['rows']), n_errors=len(old['errors']), g_compose=provenance, tasks_sha256=tasks_sha)
        path.write_text(json.dumps(old, default=float), encoding='utf-8')
        print('rows', len(old['rows']), 'errors', len(old['errors']))
        return
    pool = json.loads(_pool_path(a.dataset).read_text())
    rows = pool['rows']
    if any(r['view'] not in views for r in rows):
        raise SystemExit('the pool holds validation views: fit and folds are calibration-only')
    real = real_values(a.dataset)
    out_path = OUT_DIR / f'{a.part}_{a.dataset}.json'
    if a.part == 'fit':
        flat = {st: np.concatenate([real[s][st] for s in real]) for st in CORE[a.dataset]}
        chosen, top = select(rows, flat, a.dataset)
        res = dict(dataset=a.dataset, n_pool=len(rows), n_pool_errors=pool['n_errors'], chosen=chosen, top10=top,
                   in_sample_report_only=in_sample(rows, real, chosen['ranges'], a.dataset))
        print(json.dumps(dict(chosen=chosen['ranges'], score=chosen['score'], n=chosen['n'], detail=chosen['detail']),
                         indent=1))
        for st, v in res['in_sample_report_only']['statistics'].items():
            print(st, {k: round(x, 3) if isinstance(x, float) else x for k, x in v.items()})
    else:
        res = loso(rows, real, a.dataset)
        for st, r in res['statistics'].items():
            print(f"{st:22s} {r['cls']:11s} pos {r['position']:.2f} width {r['width']:.2f} "
                  f"[{r['width_ci'][0]:.2f}, {r['width_ci'][1]:.2f}] cov {r['covered']}/{r['n']} (need {r['need']}) -> {r['pass']}")
        for s, f in res['folds'].items():
            print(f'  fold {s}: {f["ranges"]} rows {f["n_rows"]}{" REPORT-ONLY" if f["report_only"] else ""}')
        print('core failures', res['core_failures'])
    out_path.write_text(json.dumps(res, indent=1, default=float), encoding='utf-8')


if __name__ == '__main__':
    main()
