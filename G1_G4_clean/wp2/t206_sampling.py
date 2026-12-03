"""T2.06 check: explicit bounded sampling in G-Compose and the applied effect of coupling. CALIBRATION ONLY; not a look.

Acceptance (sheet): no pile-up at the bounds; the applied effect of coupling is reported.
Rules, declared before the runs:
  draws     N_DRAWS slot draws (dominant frequency from the library as G-Compose draws it, sigma score, rho, PIT jitter):
            sigma by the T2.06 Gaussian copula against the old rule on the same frequencies (sigma0·(f/10)^-kappa·
            exp(N(0, 0.2)) clipped to [3, 40], kappa ~ U(0.3, 1)). Bound mass = share within 1 % of a bound
            (|log sigma - log bound| <= ln 1.01); a log-uniform sigma puts ln(1.01)/ln(40/3) = 0.38 % on each side.
            Also sigma quantiles per frequency band, Spearman rho(f, sigma), and M under the old and new rules.
            No redraws exist, so the acceptance rate per band and scale is 1 by construction.
  coupling  N_COUPLED samples per coupled family (compose_full, inverted_scale, irregular_local), default config:
            ERD requested / applied per band with reasons, applied alpha suppression against eta; PAC requested depth
            against realized depth, its no-modulation null, and phase reliability.
  merge     the merge check as wp1.p2_gcompose_merge (7 compose families x N_MERGE, calibration views, same seed),
            GATED against the pinned P1 look-4 run (the anchor of the P2 no-worsening rule; v5 tolerance 0.1 S), and
            REPORTED against the current merged version (p2_gcompose_merge_candidate_refit2); per-dataset spatial
            diagnostics against both (report-only, acceptance-v5 calibration_diagnostics).

    python -m wp2.t206_sampling --part draws|coupling|merge [--jobs 20]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = CODE_ROOT / 'reports' / 'wp2'
N_DRAWS = 40_000
N_COUPLED = 200
N_MERGE = 1000
SEED = 20261201
BAND_EDGES = (1.0, 4.0, 8.0, 13.0, 30.0, 61.0)
BOUND_LOG = np.log(1.01)
MERGED = 'p2_gcompose_merge_candidate_refit2'
CANDIDATE = 'p2_t206_candidate'
_W = {}


def _old_sigma(eps, f, kappa, jitter_z, lo=3.0, hi=40.0):
    from scipy.stats import norm
    sigma0 = np.exp(np.log(lo) + norm.cdf(eps) * (np.log(hi) - np.log(lo)))
    return float(np.clip(sigma0 * (f / 10.0) ** (-kappa) * np.exp(0.2 * jitter_z), lo, hi))


def _bound_mass(sigmas, lo=3.0, hi=40.0):
    s = np.log(np.asarray(sigmas))
    return dict(low=float(np.mean(s <= np.log(lo) + BOUND_LOG)), high=float(np.mean(s >= np.log(hi) - BOUND_LOG)))


def draws():
    from scipy.stats import spearmanr
    from Simulation_Compose.compose import Composer, stream
    from Simulation_Compose.config import load_config
    from Simulation_Compose.slots import copula_sigma
    out = {}
    for name, over in (('event_default', None), ('ongoing', 'ongoing')):
        if over:
            from wp1.ongoing_sims import calibrated_background, ongoing_overrides
            c = Composer(load_config(overrides=ongoing_overrides(calibrated_background())), load_g1=False)
        else:
            c = Composer(load_config(), load_g1=False)
        joint, smm = c.cfg['slots']['sigma_frequency_joint'], c.cfg['slots']['sigma_mm']
        rng = np.random.default_rng([SEED, len(name)])
        ref = c.frequency_reference
        rows = []
        for _ in range(N_DRAWS):
            eps = float(rng.standard_normal())
            f = c._slot_timecourse(rng)[1]
            rho, v = float(rng.uniform(*joint['rho'])), float(rng.random())
            new, _ = copula_sigma(eps, ref.u(f, v), rho, smm)
            unc, _ = copula_sigma(eps, 0.5, 0.0, smm)
            old = _old_sigma(eps, f, float(rng.uniform(0.3, 1.0)), float(rng.standard_normal()))
            rows.append((f, new, old, unc))
        f, new, old, unc = (np.array(x) for x in zip(*rows))
        band = np.digitize(f, BAND_EDGES) - 1
        per_band = {}
        for b in range(len(BAND_EDGES) - 1):
            m = band == b
            if m.sum() >= 20:
                per_band[f'{BAND_EDGES[b]:g}-{BAND_EDGES[b + 1]:g} Hz'] = dict(
                    n=int(m.sum()), new_q10_50_90=np.percentile(new[m], [10, 50, 90]).tolist(),
                    old_q10_50_90=np.percentile(old[m], [10, 50, 90]).tolist(), new_bound=_bound_mass(new[m]),
                    old_bound=_bound_mass(old[m]))
        lu = np.log(new / 3.0) / np.log(40.0 / 3.0)                    # uniform on (0, 1) if sigma is log-uniform
        out[name] = dict(
            n=N_DRAWS, frequency_reference_n=ref.n,
            coupled_new=dict(bound=_bound_mass(new), spearman_f_sigma=float(spearmanr(f, new)[0]),
                             ks_log_uniform=float(np.max(np.abs(np.sort(lu) - (np.arange(1, len(lu) + 1) - 0.5) / len(lu))))),
            coupled_old=dict(bound=_bound_mass(old), spearman_f_sigma=float(spearmanr(f, old)[0])),
            uncoupled=dict(bound=_bound_mass(unc)),
            expected_bound_each_side_log_uniform=float(BOUND_LOG / np.log(40.0 / 3.0)),
            per_band=per_band, acceptance_rate='1 (no redraw; sigma is a deterministic function of the draws)')
    # M: old rule vs new categorical
    from Simulation_Compose.config import load_config as L
    c = Composer(L(), load_g1=False)
    rng = np.random.default_rng([SEED, 99])
    mu = rng.uniform(0.5, 3.0, N_DRAWS)
    raw = rng.poisson(mu)
    old_any, old_lo = np.minimum(raw, 6), np.maximum(np.minimum(raw, 6), 1)
    new_any = [c.slot_count(stream(SEED, i, 'slots'), 'compose_full')[0] for i in range(N_DRAWS)]
    new_lo = [c.slot_count(stream(SEED, i, 'slots'), 'local_only')[0] for i in range(N_DRAWS)]
    pmf = lambda x: (np.bincount(np.asarray(x), minlength=7) / len(x)).tolist()
    out['n_slots'] = dict(configured=c.cfg['slots']['n_slots']['probabilities'], old_any=pmf(old_any), new_any=pmf(new_any),
                          old_local_only=pmf(old_lo), new_local_only=pmf(new_lo),
                          poisson_mixture_tail_ge7=float(np.mean(raw >= 7)))
    return out


def _cinit():
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    from Simulation_Compose.compose import Composer
    from Simulation_Compose.config import load_config
    _W['c'] = Composer(load_config(), load_g1=False)


def _cjob(job):
    family, i = job
    try:
        r = _W['c'].generate(SEED, i, family=family)['record']
        return dict(family=family, index=i, n_slots=r['params']['n_slots'], coupling=r['params']['coupling'],
                    background_kind=r['background']['kind'], alpha_present=r['params'].get('alpha_present'),
                    alpha_height_db=r['params'].get('alpha_height_db'))
    except Exception as e:
        return dict(family=family, index=i, error=f'{type(e).__name__}: {e}', trace=traceback.format_exc()[-800:])


def coupling(jobs):
    fams = ('compose_full', 'inverted_scale', 'irregular_local')
    with cf.ProcessPoolExecutor(jobs, initializer=_cinit) as ex:
        res = list(ex.map(_cjob, [(f, i) for f in fams for i in range(N_COUPLED)], chunksize=4))
    ok = [r for r in res if 'error' not in r]
    coupled = [r for r in ok if 'erd_bands' in r['coupling']]
    out = dict(n=len(res), errors=[r for r in res if 'error' in r][:5], n_errors=len(res) - len(ok),
               n_eligible=len(coupled), erd={}, pac={})
    for band in ('alpha', 'beta'):
        xs = [r['coupling']['erd_bands'][band] for r in coupled]
        reasons = {}
        for x in xs:
            if x['requested'] and not x['applied']:
                key = x['reason'].split(' peak ')[0] + (' peak below threshold' if ' peak ' in x['reason'] else '')
                reasons[key] = reasons.get(key, 0) + 1
        out['erd'][band] = dict(requested=float(np.mean([x['requested'] for x in xs])),
                                applied=float(np.mean([x['applied'] for x in xs])),
                                applied_given_requested=float(np.mean([x['applied'] for x in xs if x['requested']]))
                                if any(x['requested'] for x in xs) else None, not_applied_reasons=reasons)
    erd = [r['coupling'] for r in coupled if r['coupling']['erd']]
    if erd:
        eta = np.array([c['erd_eta'] for c in erd])
        sup = np.array([c['erd_suppression_realized'] for c in erd])
        out['erd']['alpha_applied_effect'] = dict(n=len(erd), eta_q=np.percentile(eta, [10, 50, 90]).tolist(),
                                                  suppression_q=np.percentile(sup, [10, 50, 90]).tolist(),
                                                  suppression_over_eta_median=float(np.median(sup / eta)),
                                                  spearman_eta_suppression=float(
                                                      __import__('scipy.stats', fromlist=['spearmanr']).spearmanr(eta, sup)[0]))
    pac = [r['coupling'] for r in coupled if r['coupling'].get('pac')]
    out['pac'] = dict(requested=float(np.mean([r['coupling'].get('pac_requested', False) for r in coupled])), n=len(pac))
    if pac:
        mu = np.array([c['pac_mu'] for c in pac])
        dr = np.array([c['pac_realized']['depth_realized'] for c in pac])
        dn = np.array([c['pac_realized']['depth_null'] for c in pac])
        rel = np.array([c['pac_realized']['phase_band_power_fraction'] for c in pac])
        out['pac'].update(mu_q=np.percentile(mu, [10, 50, 90]).tolist(), depth_realized_q=np.percentile(dr, [10, 50, 90]).tolist(),
                          depth_null_q=np.percentile(dn, [10, 50, 90]).tolist(),
                          phase_band_power_fraction_q=np.percentile(rel, [10, 50, 90]).tolist(),
                          slope_realized_on_mu=float(np.polyfit(mu, dr, 1)[0]),
                          share_realized_above_null=float(np.mean(dr > dn)))
    return out


def merge(jobs):
    from wp1 import p2_gcompose_merge as M
    from wp1 import spatial_diagnostics as SD
    from wp1.ongoing_sims import COMPOSE_FAMILIES, run
    t0 = time.time()
    r = run(N_MERGE, list(COMPOSE_FAMILIES), jobs, CANDIDATE, quiet=True)
    errors = sum('error' in s for s in r['samples'])
    M.OUT = OUT_DIR / 't206_merge_check.json'
    M.main(['--candidate', CANDIDATE])
    doc = json.loads(M.OUT.read_text(encoding='utf-8'))
    import yaml
    v5 = json.loads((CODE_ROOT / 'acceptance-v5.json').read_text(encoding='utf-8'))
    core = v5['core']['statistics']
    S = {k: v5['pooled_scale'][k]['S'] for k in core}
    het = [k for k, v in v5['heterogeneity'].items() if v['heterogeneous']]
    shares = yaml.safe_load((CODE_ROOT / 'Simulation_Compose' / 'compose.default.yaml').read_text(encoding='utf-8'))['families']
    real = {d: M.calibration_real(d, core) for d in M.DATASETS}
    merged = M.score_run(MERGED, real, S, shares, core, het)
    cand = doc['candidate_scores']
    vs = {}
    for d in M.DATASETS:
        for st in core:
            if st not in het:
                vs[f'{d}/{st}'] = cand['datasets'][d][st]['position'] - merged['datasets'][d][st]['position']
    for st in het:
        vs[f'pooled/{st}'] = cand['pooled'][st]['position'] - merged['pooled'][st]['position']
    doc['vs_current_merged'] = dict(run=MERGED, changes=vs)
    doc['spatial_diagnostics']['vs_current_merged'] = SD.compare(SD.profile(CANDIDATE), SD.profile(MERGED))
    doc['run'] = dict(name=CANDIDATE, errors=errors, seconds=time.time() - t0)
    M.OUT.write_text(json.dumps(doc, indent=1, default=float), encoding='utf-8')
    print('vs merged:', {k: round(v, 3) for k, v in vs.items()}, 'errors', errors, flush=True)
    print('opposing vs merged:', doc['spatial_diagnostics']['vs_current_merged']['opposing'] or 'none', flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', required=True, choices=('draws', 'coupling', 'merge'))
    ap.add_argument('--jobs', type=int, default=20)
    a = ap.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if a.part == 'merge':
        merge(a.jobs)
        return
    path = OUT_DIR / 't206_sampling.json'
    doc = json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(declared_rules=__doc__)
    t0 = time.time()
    doc[a.part] = draws() if a.part == 'draws' else coupling(a.jobs)
    doc[a.part + '_seconds'] = time.time() - t0
    path.write_text(json.dumps(doc, indent=1, default=float), encoding='utf-8')
    print(json.dumps(doc[a.part], default=float)[:3000], flush=True)


if __name__ == '__main__':
    main()
