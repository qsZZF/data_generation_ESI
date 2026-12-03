"""T1.02 evoked gate (acceptance-v4 `evoked`): shared simulated pool, joint range rule, leave-one-subject-out.

Fitted quantities (re-fitted per fold by the same rule; production keeps the calibration fit):
  * single-trial SNR range        (tasks.yaml evoked_avg.single_trial_snr_db)
  * pre-event relative amplitude  (tasks.yaml evoked_avg.pre_event.rel_amplitude)
Joint rule (fixed 2026-11-28, before any pool was scored):
  * one pool: SNR uniform on WIDE_SNR, rel_amplitude uniform on WIDE_REL, N uniform on the calibration per-condition
    trial counts N_RANGE, production residual-route mix; restricting rows to a sub-rectangle of (SNR, rel) is an
    exact uniform draw on it;
  * candidates: SNR on a 1 dB grid, width >= 10 dB; rel on a 0.1 grid inside FIT_REL, width >= 0.3; >= MIN_SAMPLES
    rows (FIT_REL = WIDE_REL until 2026-11-30, as at the P1 look 4; then capped at 1.1, see below);
  * score = sum over FIT_STATS of |median_sim - median_real| / IQR_real + coverage shortfall
    max(0, need - inside) / n_real (need = binom.ppf(0.05, n_real, 0.95), inside = real values within the simulated
    2.5-97.5 %), plus for the baseline ratio the width terms max(0, 0.75 - w) + max(0, w - 3.0), w = IQR_sim/IQR_real;
    real = the training subjects' condition averages;
  * the lowest score wins; ties within TIE go to the larger normalized area (SNR width / 40 + rel width / 1.5).
Aggregation (v4): held-out subject value = median of its 3 condition values; position = |median_s (value_s -
median_sim(fold s))| / S; coverage = held-out subjects inside their fold's 2.5-97.5 %, need binom.ppf(0.05, n, 0.95);
width = IQR of the union of the folds' rows (each fold weighted 1/k) / S, 95 % bootstrap over pool parents.

    python -m wp1.evoked_gate pool --views calibration [--n-per-view 600 --jobs 12]
    python -m wp1.evoked_gate fit                       joint rule on calibration subjects (production ranges)
    python -m wp1.evoked_gate folds                     LOSO on calibration subjects only (test of the procedure)
    python -m wp1.evoked_gate look --look N             THE validation look (frozen acceptance-v4 required)

P2 (acceptance-v5, --acceptance v5): topo_top2_share is core with the residual-class rules (position, width both
bounds, coverage), S from v5 evoked.scale; the joint rule (select) is unchanged; pools must be generated with the
current production G-Compose version (v5 evoked.procedure.g_compose), not the P1 pin; in the look the validation
topo_top2_share values are computed by stats.real.extend_evoked_cache(..., allow_validation=True).
    python -m wp1.evoked_gate folds --acceptance v5     calibration LOSO rehearsal under v5 (no validation value)
    python -m wp1.evoked_gate look --look 5 --acceptance v5
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import datetime
import json
import os
import traceback
import zlib
from pathlib import Path

import numpy as np
from scipy.stats import binom

CODE_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = CODE_ROOT / 'reports' / 'wp1' / 'evoked_gate'
V4 = CODE_ROOT / 'acceptance-v4.json'
V5 = CODE_ROOT / 'acceptance-v5.json'
SEED = 20261128
WIDE_SNR = (-25.0, 15.0)
WIDE_REL = (0.0, 1.5)                   # pool range (unchanged)
FIT_REL = (0.0, 1.1)                    # candidate range of the joint rule. P3 watch (owner 2026-11-30, calibration
                                        # only): the cap 1.1 is the largest on the 0.1 grid whose shipped baseline-ratio
                                        # width has a 95 % CI upper < 3 on the calibration pool (2.63 [2.41, 2.93];
                                        # 1.3: 2.99 [2.74, 3.27]). wp1.p3_watch_baseline_ratio; the P1 look used 1.5.
SNR_STEP, SNR_MIN_W = 1.0, 10.0
REL_STEP, REL_MIN_W = 0.1, 0.3
MIN_SAMPLES = 200
TIE = 0.02
N_RANGE = (254, 295)                    # calibration per-condition trial counts (min, max)
FIT_STATS = ('pm_residual_over_evoked', 'gfp_peak_over_baseline', 'n_topo_components_95',
             'baseline_ratio_avg_over_single')
WIDTH_STATS = ('baseline_ratio_avg_over_single',)
RESIDUAL = ('rms_vs_n_slope', 'baseline_ratio_avg_over_single', 'pm_residual_exponent')
SIGNAL = ('pm_residual_over_evoked', 'gfp_peak_over_baseline')
REPORT_ONLY = ('gfp_peak_latency_ms', 'n_topo_components_95')
TOPO = ('topo_top2_share',)                   # v5: core, residual-class rules
N_FOLD_MIN = 1000
N_BOOT = 2000
_S = {}


# ------------------------------------------------------------------------------------------------ guards
def require_frozen(path=V4):
    doc = json.loads(path.read_text(encoding='utf-8'))
    if not doc.get('frozen'):
        raise SystemExit(f'{path.name} is not frozen; a validation look needs frozen rules')
    return doc


def real_values(splits):
    """{subject: {stat: [3 condition values]}} for the given splits (validation only inside the look)."""
    from stats.real import CACHE, subjects
    from stats.evoked import STAT_NAMES
    subs = [s for sp in splits for s in subjects('ds000117', splits=(sp,))]
    cache = json.loads((CACHE / 'ds000117_subjects.json').read_text())
    out = {s: {k: [float(cache[s]['evoked'][c][k]) for c in sorted(cache[s]['evoked'])] for k in STAT_NAMES}
           for s in subs}
    del cache
    return out


# ------------------------------------------------------------------------------------------------ pool
def _init(allow_validation):
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    import mne
    mne.set_log_level('ERROR')
    from Simulation_Common.evoked import EpochBank
    from Simulation_Common.tasks import tasks_config
    from Simulation_Compose.compose import Composer
    from Simulation_Compose.config import load_config
    _S['comp'] = Composer(load_config(), load_g1=False)
    _S['bank'] = EpochBank(allow_validation=allow_validation)
    cfg = copy.deepcopy(tasks_config())
    cfg['evoked_avg']['single_trial_snr_db'] = list(WIDE_SNR)
    cfg['evoked_avg']['pre_event']['rel_amplitude'] = list(WIDE_REL)
    _S['cfg'] = cfg
    _S['views'] = {}


def _job(args):
    view_subject, i = args
    from Simulation_Common import evoked as E
    from stats import evoked as SE
    from wp0.sim_preprocess import bandpass, view_operator
    try:
        rng = np.random.default_rng([SEED, zlib.crc32(view_subject.encode()), i])
        if view_subject not in _S['views']:
            _S['views'][view_subject] = view_operator('ds000117', view_subject)[0]
        A = _S['views'][view_subject]
        view = dict(A=A, view_id=f'ds000117:{view_subject}', montage='ds000117', subject=view_subject,
                    profile='evoked_avg')
        n = int(rng.integers(N_RANGE[0], N_RANGE[1] + 1))
        sample, trials = E.generate(rng, _S['comp'], view, sample_id=f'gate:{view_subject}:{i}', split='gate',
                                    ancestors={}, index=i, version='t102-gate', epoch_bank=_S['bank'], n_trials=n,
                                    cfg=_S['cfg'])
        tr = bandpass(trials.reshape(-1, trials.shape[-1]), 'evoked_avg').reshape(trials.shape)
        m = SE.condition_measures(tr, 128.0, np.random.default_rng([SEED, zlib.crc32(view_subject.encode()), i, 1]))
        p = sample.extra['task_params']
        return dict(view=view_subject, index=i, n_trials=n, route=p['route'],
                    snr=p['single_trial_snr_db_requested'], rel=p['pre_event']['rel_amplitude'],
                    stats={k: float(m[k]) for k in SE.STAT_NAMES})
    except Exception as error:
        return dict(view=view_subject, index=i, error=f'{type(error).__name__}: {error}',
                    trace=traceback.format_exc()[-800:])


def make_pool(views, n_per_view, jobs, allow_validation=False, start=0):
    work = [(v, i) for v in views for i in range(start, n_per_view)]
    with cf.ProcessPoolExecutor(jobs, initializer=_init, initargs=(allow_validation,)) as pool:
        rows = list(pool.map(_job, work, chunksize=4))
    return [r for r in rows if 'error' not in r], [r for r in rows if 'error' in r]


# ------------------------------------------------------------------------------------------------ joint rule
def _grid(lo, hi, step, min_w):
    pts = np.round(np.arange(lo, hi + 1e-9, step), 6)
    return [(a, b) for i, a in enumerate(pts) for b in pts[i:] if b - a >= min_w - 1e-9]


def select(rows, real):
    """real: {stat: array of training condition values}. Returns the chosen ranges and the scored table head."""
    snr = np.array([r['snr'] for r in rows])
    rel = np.array([r['rel'] for r in rows])
    X = {k: np.array([r['stats'][k] for r in rows]) for k in FIT_STATS}
    ref = {}
    for k in FIT_STATS:
        rv = np.asarray(real[k], float)
        q25, q50, q75 = np.percentile(rv, [25, 50, 75])
        ref[k] = (rv, q50, max(q75 - q25, 1e-12), int(binom.ppf(0.05, len(rv), 0.95)))
    table = []
    for ra, rb in _grid(*FIT_REL, REL_STEP, REL_MIN_W):
        mr = (rel >= ra) & (rel <= rb)
        if mr.sum() < MIN_SAMPLES:
            continue
        for sa, sb in _grid(*WIDE_SNR, SNR_STEP, SNR_MIN_W):
            m = mr & (snr >= sa) & (snr <= sb)
            if m.sum() < MIN_SAMPLES:
                continue
            score, det = 0.0, {}
            for k in FIT_STATS:
                rv, med, iqr, need = ref[k]
                p = np.nanpercentile(X[k][m], [2.5, 25, 50, 75, 97.5])
                inside = int(np.sum((rv >= p[0]) & (rv <= p[4])))
                pos = abs(p[2] - med) / iqr
                s = pos + max(0, need - inside) / len(rv)
                w = (p[3] - p[1]) / iqr
                if k in WIDTH_STATS:
                    s += max(0.0, 0.75 - w) + max(0.0, w - 3.0)
                det[k] = dict(position_iqr=float(pos), inside=inside, need=need, width_iqr=float(w))
                score += s
            table.append(dict(snr=[float(sa), float(sb)], rel=[float(ra), float(rb)], n=int(m.sum()),
                              score=float(score), detail=det))
    best = min(t['score'] for t in table)
    area = lambda t: (t['snr'][1] - t['snr'][0]) / (WIDE_SNR[1] - WIDE_SNR[0]) + \
        (t['rel'][1] - t['rel'][0]) / (FIT_REL[1] - FIT_REL[0])
    chosen = max((t for t in table if t['score'] <= best + TIE), key=area)
    return chosen, sorted(table, key=lambda t: t['score'])[:10]


def inside_ranges(rows, chosen):
    (sa, sb), (ra, rb) = chosen['snr'], chosen['rel']
    return [r for r in rows if sa <= r['snr'] <= sb and ra <= r['rel'] <= rb]


# ------------------------------------------------------------------------------------------------ aggregation
def wquantile(v, w, q):
    o = np.argsort(v)
    v, w = v[o], w[o]
    c = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(q, c, v)


def production_ranges():
    from Simulation_Common.tasks import tasks_config
    e = tasks_config()['evoked_avg']
    return dict(snr=list(map(float, e['single_trial_snr_db'])), rel=list(map(float, e['pre_event']['rel_amplitude'])))


def _evoked_sha():
    """Hash of the tasks.yaml evoked_avg content that generates pool rows (everything except the fitted SNR and
    rel ranges, which the pool draws wide and the joint rule selects) plus the calibrated ongoing background.
    Added 2026-12-03 (#16 topography refit: evoked_avg.erp_source changes the rows, not only G-Compose)."""
    import hashlib
    from Simulation_Common.tasks import tasks_config
    from wp1.ongoing_sims import calibrated_background
    e = copy.deepcopy(tasks_config()['evoked_avg'])
    e.pop('single_trial_snr_db', None)
    e['pre_event'].pop('rel_amplitude', None)
    e['_background_field'] = calibrated_background()
    return hashlib.sha256(json.dumps(e, sort_keys=True, default=str).encode()).hexdigest()


def _check_pool(pool, name):
    if pool.get('evoked_sha256') != _evoked_sha():
        raise SystemExit(f'the {name} evoked pool was not generated with the current evoked_avg configuration '
                         f'(rebuild it: wp2.t216_pools evoked)')


def shipped(rows, real, scale, topo=False):
    """Report-only: the production ranges (calibration fit) against subjects directly, nothing refitted."""
    sim = inside_ranges(rows, production_ranges())
    out = {}
    for st in RESIDUAL + SIGNAL + (TOPO if topo else ()) + REPORT_ONLY:
        v = np.array([r['stats'][st] for r in sim])
        lo, med, hi = np.nanpercentile(v, [2.5, 50, 97.5])
        vals = {s: float(np.median(real[s][st])) for s in real}
        out[st] = dict(position=abs(float(np.median(list(vals.values()))) - float(med)) / scale[st],
                       covered=int(sum(lo <= x <= hi for x in vals.values())), n=len(vals))
    return dict(n_rows=len(sim), ranges=production_ranges(), statistics=out)


def loso(rows, real, scale, topo=False):
    """Leave-one-subject-out over the subjects in `real` (all must have pool rows from their own view).
    topo=True (acceptance-v5): topo_top2_share is scored as a core statistic with the residual-class rules."""
    subs = sorted(real)
    k = len(subs)
    folds, member = {}, {}
    index = {(r['view'], r['index']): j for j, r in enumerate(rows)}
    for s in subs:
        train = [r for r in rows if r['view'] != s]
        rtrain = {st: np.concatenate([real[t][st] for t in subs if t != s]) for st in FIT_STATS}
        chosen, _ = select(train, rtrain)
        sim = inside_ranges(train, chosen)
        member[s] = np.array([index[(r['view'], r['index'])] for r in sim])
        prod = production_ranges()
        folds[s] = dict(chosen_snr=chosen['snr'], chosen_rel=chosen['rel'], n_rows=len(sim),
                        report_only=len(sim) < N_FOLD_MIN,
                        stability_flag=bool(max(abs(a - b) for a, b in zip(chosen['snr'], prod['snr'])) > 3.0 or
                                            max(abs(a - b) for a, b in zip(chosen['rel'], prod['rel'])) > 0.3 + 1e-9))
    allstats = RESIDUAL + SIGNAL + (TOPO if topo else ()) + REPORT_ONLY
    X = {st: np.array([r['stats'][st] for r in rows]) for st in allstats}
    weights = np.zeros(len(rows))
    for s in subs:
        weights[member[s]] += 1.0 / (k * len(member[s]))
    need = int(binom.ppf(0.05, k, 0.95))
    rng = np.random.default_rng(SEED)
    boots = [rng.integers(0, len(rows), len(rows)) for _ in range(N_BOOT)]
    out = {}
    for st in allstats:
        S = scale[st]
        d, covered, per = [], 0, {}
        for s in subs:
            v = X[st][member[s]]
            value = float(np.median(real[s][st]))
            lo, med, hi = np.nanpercentile(v, [2.5, 50, 97.5])
            d.append(value - med)
            cov = bool(lo <= value <= hi)
            covered += cov
            per[s] = dict(value=value, sim_median=float(med), covered=cov)
        ok = np.isfinite(X[st]) & (weights > 0)
        iqr = lambda idx: float(np.subtract(*wquantile(X[st][idx], weights[idx], [0.75, 0.25])))
        width = iqr(np.flatnonzero(ok)) / S
        bw = []
        for b in boots:
            b = b[ok[b]]
            if len(b):
                bw.append(iqr(b) / S)
        ci = [float(np.percentile(bw, 2.5)), float(np.percentile(bw, 97.5))]
        position = abs(float(np.median(d))) / S
        cls = ('residual' if st in RESIDUAL else 'signal' if st in SIGNAL else 'topography' if st in TOPO
               else 'report_only')
        width_fail = ci[1] < 0.75 or (cls in ('residual', 'topography') and ci[0] > 3.0)
        res = dict(cls=cls, S=S, position=position, position_pass=position <= 0.5, width=width, width_ci=ci,
                   width_pass=not width_fail, width_upper_report=bool(ci[0] > 3.0), covered=covered, need=need,
                   n=k, coverage_pass=covered >= need, per_subject=per)
        res['pass'] = None if cls == 'report_only' else bool(res['position_pass'] and res['width_pass']
                                                               and res['coverage_pass'])
        out[st] = res
    core = [st for st in RESIDUAL + SIGNAL + (TOPO if topo else ())]
    fails = [st for st in core if not out[st]['pass']]
    flagged = [s for s in subs if folds[s]['report_only']]
    verdict = ('pass' if not fails else 'pass with one failure (written diagnosis required)' if len(fails) == 1
               else 'fail')
    return dict(subjects=subs, folds=folds, statistics=out, core_failures=fails, folds_below_min=flagged,
                t102=verdict if not flagged else verdict + ' (folds below the sample minimum are report-only)')


# ------------------------------------------------------------------------------------------------ CLI
def _pool_path(tag):
    return OUT_DIR / f'pool_{tag}.json'


def _scale(v5=False):
    if v5:
        doc = json.loads(V5.read_text(encoding='utf-8'))
        return {k: v['S'] for k, v in doc['evoked']['scale']['values'].items()}
    from wp0.acceptance_v4 import evoked_scale
    return {k: v['S'] for k, v in evoked_scale().items()}


def _print(res):
    for st, r in res['statistics'].items():
        print(f"{st:32s} {r['cls']:11s} pos {r['position']:.2f} width {r['width']:.2f} "
              f"[{r['width_ci'][0]:.2f}, {r['width_ci'][1]:.2f}] cov {r['covered']}/{r['n']} (need {r['need']}) "
              f"-> {r['pass']}")
    for s, f in res['folds'].items():
        print(f"  fold {s}: SNR {f['chosen_snr']} rel {f['chosen_rel']} rows {f['n_rows']}")
    print('core failures', res['core_failures'], '| T1.02:', res['t102'])


def main(argv=None):
    from stats.real import subjects
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=('pool', 'fit', 'folds', 'look'))
    ap.add_argument('--views', default='calibration', choices=('calibration', 'validation'))
    ap.add_argument('--n-per-view', type=int, default=2000)
    ap.add_argument('--extend', action='store_true', help='append indices to an existing pool (seeds are per index)')
    ap.add_argument('--jobs', type=int, default=12)
    ap.add_argument('--look', type=int)
    ap.add_argument('--acceptance', default='v4', choices=('v4', 'v5'))
    args = ap.parse_args(argv)
    v5 = args.acceptance == 'v5'
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.mode == 'pool':
        if args.views == 'validation':
            if args.look is None:
                raise SystemExit('validation views are pooled only inside the look (--look N)')
            require_frozen(V5 if v5 else V4)
        views = subjects('ds000117', splits=(args.views,))
        from wp0.version_manifest import gcompose_provenance
        provenance = gcompose_provenance()
        old = json.loads(_pool_path(args.views).read_text()) if args.extend else None
        if old and old['g_compose'] != provenance:
            raise SystemExit('cannot extend: the pool was generated with another G-Compose version')
        evoked_sha = _evoked_sha()
        if old and old.get('evoked_sha256') != evoked_sha:
            raise SystemExit('cannot extend: the pool was generated with another evoked_avg configuration')
        start = old['n_per_view'] if old else 0
        rows, errors = make_pool(views, args.n_per_view, args.jobs, allow_validation=args.views == 'validation',
                                 start=start)
        if old:
            rows = old['rows'] + rows
        if gcompose_provenance() != provenance or _evoked_sha() != evoked_sha:
            raise RuntimeError('G-Compose or the evoked_avg configuration changed during the pool run')
        _pool_path(args.views).write_text(json.dumps(dict(
            rule=__doc__, g_compose=provenance, evoked_sha256=evoked_sha, views=views, n_per_view=args.n_per_view, wide_snr=WIDE_SNR, wide_rel=WIDE_REL,
            n_range=N_RANGE, errors=errors[:5], n_errors=len(errors), rows=rows), default=float), encoding='utf-8')
        print('rows', len(rows), 'errors', len(errors), errors[:1])
        return
    cal_pool = json.loads(_pool_path('calibration').read_text())
    if v5:
        _check_pool(cal_pool, 'calibration')
    cal_rows = cal_pool['rows']
    del cal_pool
    if args.mode == 'fit':
        real = real_values(('calibration',))
        rflat = {st: np.concatenate([real[s][st] for s in real]) for st in FIT_STATS}
        chosen, top = select(cal_rows, rflat)
        (OUT_DIR / 'fit_calibration.json').write_text(json.dumps(dict(chosen=chosen, top=top), indent=1,
                                                                 default=float), encoding='utf-8')
        print('chosen SNR', chosen['snr'], 'rel', chosen['rel'], 'n', chosen['n'], 'score', round(chosen['score'], 3))
        for k, d in chosen['detail'].items():
            print(f"  {k:32s} pos {d['position_iqr']:.2f} inside {d['inside']}/21 width {d['width_iqr']:.2f}")
        return
    if args.mode == 'folds':
        res = loso(cal_rows, real_values(('calibration',)), _scale(v5), topo=v5)
        (OUT_DIR / ('folds_calibration_v5.json' if v5 else 'folds_calibration.json')).write_text(json.dumps(res, indent=1, default=float), encoding='utf-8')
        _print(res)
        return
    # ---- the validation look
    if args.look is None:
        raise SystemExit('the look needs its number (--look N)')
    doc = require_frozen(V5 if v5 else V4)
    pools = {t: json.loads(_pool_path(t).read_text()) for t in ('calibration', 'validation')}
    if v5:
        from wp0.version_manifest import gcompose_provenance
        now = gcompose_provenance()
        if not all(p['g_compose'] == now for p in pools.values()):
            raise SystemExit('the evoked pools were not generated with the current production G-Compose version')
        for t, p in pools.items():
            _check_pool(p, t)
        from stats.real import extend_evoked_cache
        extend_evoked_cache(list(TOPO), 'validation', allow_validation=True)
    elif not all(p['g_compose']['p1_pinned'] for p in pools.values()):
        raise SystemExit('the evoked pools were not generated with the P1-pinned G-Compose version')
    val_rows = pools['validation']['rows']
    real = real_values(('calibration', 'validation'))
    res = loso(cal_rows + val_rows, real, _scale(v5), topo=v5)
    res['shipped_config_report_only'] = shipped(cal_rows, {s: v for s, v in real.items()
                                                           if s in subjects('ds000117', splits=('validation',))},
                                                _scale(v5), topo=v5)
    res.update(look=args.look, acceptance=dict(schema=doc['schema'], rules_sha256=doc['rules_sha256']),
               utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))
    (OUT_DIR / f'look{args.look}.json').write_text(json.dumps(res, indent=1, default=float), encoding='utf-8')
    _print(res)


if __name__ == '__main__':
    main()
