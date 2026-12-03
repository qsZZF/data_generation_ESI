"""P2 next-step 16 prerequisite, background refit round 3 (owner 2026-12-02: "Refit exponent first"). CALIBRATION
ONLY; not a look.

Why: the single v5 P2 look scores the ongoing core statistics against p1_reference (P1 look-4 positions; no position
more than 0.1 S worse). After #11, #13 and #15 the calibration positions against the pinned look-4 run are +0.12 S
for the LEMON and EEGMMIDB aperiodic exponent (simulated exponent 1.114 in every view; real 1.111 / 1.348 / 1.228)
and +0.10 S for EEGMMIDB alpha_peak_db (sim 6.35 dB, real 7.71). The production version would very likely fail the
P2 look on those. Round 3 moves the ongoing background (Simulation_Common/background_field.yaml) back inside the
margin, the same way round 2 did at the P2 merge.

Rules, declared before any round-3 run (written to the output first):
  1. G-Compose: production (#15 merge: G4 ESI-mode library). Only the ongoing background override changes.
  2. Candidates: temporal_alpha = current [0.35, 1.65] + d, d in SHIFTS (both ends), crossed with
     alpha_peak.height_db = [0, H], H in HEIGHTS (probability 0.7 unchanged). From the calibration numbers the
     exponent window that keeps every dataset within 0.1 - MARGIN S of pinned is about [1.134, 1.187] (sim now
     1.114); round 2 moved the exponent by ~0.7 x d.
  3. Screen: N_SCREEN per compose family (7 families, calibration views of gigadb, lemon, eegmmidb). Checks as
     wp1.p2_gcompose_merge (per dataset for the non-heterogeneous core statistics, pooled for corr_0_40mm).
     Feasible if every change against the pinned look-4 run is <= 0.1 - MARGIN AND every change against the #13
     reference run (the production merge gate since 2026-12-02) is <= 0.1 - MARGIN.
  4. Among feasible candidates, the smallest worst change against pinned look 4 wins (the quantity the P2 look's
     no-worsening rule uses); ties within TIE go to the smallest move from the current setting (|d| / 0.1 +
     |H - 16| / 3). If none is feasible, stop and report (no confirmation run).
  5. Confirmation: N_CONFIRM per family, scored by wp1.p2_gcompose_merge against the #13 reference (the merge
     gate) with the change against look 4 reported. The refit is applied to background_field.yaml only if the
     confirmation passes the merge gate AND every change against look 4 is <= 0.1 S.
  6. Event pools use the same background (wp2.t214_event_gate). After applying, the #14 calibration fits are
     re-checked in-sample on a fresh calibration pool (wp2.t216_event_recheck); that is reported, not part of this
     rule.

    python -m wp1.p2_background_refit3 [--jobs 20]
"""
from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
from pathlib import Path

import yaml

from wp1 import p2_gcompose_merge as M
from wp1.ongoing_sims import COMPOSE_FAMILIES, calibrated_background, run

CODE_ROOT = Path(__file__).resolve().parents[1]
OUT = CODE_ROOT / 'reports' / 'wp1' / 'p2_background_refit3.json'
CURRENT_ALPHA = [0.35, 1.65]
CURRENT_HEIGHT = 16.0
SHIFTS = (0.05, 0.075, 0.10)
HEIGHTS = (16.0, 17.5, 19.0)
N_SCREEN = 300
N_CONFIRM = 1000
MARGIN = 0.03
TIE = 0.02
CONFIRM_NAME = 'p2_refit3_confirm'
TAG = 'p2_refit3'
MERGE_OUT = 'p2_gcompose_merge_refit3.json'


def checks(ref, cand, core, het):
    out = {}
    for d in M.DATASETS:
        for st in core:
            if st not in het:
                out[f'{d}/{st}'] = cand['datasets'][d][st]['position'] - ref['datasets'][d][st]['position']
    for st in het:
        out[f'pooled/{st}'] = cand['pooled'][st]['position'] - ref['pooled'][st]['position']
    return out


def background(base, shift, height):
    return dict(base, temporal_alpha=[round(CURRENT_ALPHA[0] + shift, 4), round(CURRENT_ALPHA[1] + shift, 4)],
                alpha_peak=dict(base['alpha_peak'], height_db=[0.0, float(height)]))


def move(r):
    return abs(r['shift']) / 0.1 + abs(r['height'] - CURRENT_HEIGHT) / 3.0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=20)
    a = ap.parse_args(argv)
    from wp0.version_manifest import gcompose_provenance
    prov = gcompose_provenance()
    if not prov.get('p2_t215'):
        raise SystemExit('production G-Compose is not the #15 version')
    base = calibrated_background()
    if list(base['temporal_alpha']) != CURRENT_ALPHA or float(base['alpha_peak']['height_db'][1]) != CURRENT_HEIGHT:
        raise SystemExit(f'background_field.yaml is not the expected starting point: {base}')
    v5 = json.loads((CODE_ROOT / 'acceptance-v5.json').read_text(encoding='utf-8'))
    core = v5['core']['statistics']
    S = {k: v5['pooled_scale'][k]['S'] for k in core}
    het = [k for k, v in v5['heterogeneity'].items() if v['heterogeneous']]
    shares = yaml.safe_load((CODE_ROOT / 'Simulation_Compose' / 'compose.default.yaml').read_text(encoding='utf-8'))['families']
    real = {d: M.calibration_real(d, core) for d in M.DATASETS}
    pinned = M.score_run(M.PINNED, real, S, shares, core, het)
    reference = M.score_run(M.REFERENCE, real, S, shares, core, het)
    doc = dict(declared_rules=__doc__, declared_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
               g_compose=prov, start=base, shifts=SHIFTS, heights=HEIGHTS, n_screen=N_SCREEN, margin=MARGIN,
               results=[])
    OUT.write_text(json.dumps(doc, indent=1, default=float), encoding='utf-8')
    for k, (shift, height) in enumerate(itertools.product(SHIFTS, HEIGHTS)):
        tag = f'{TAG}/c{k}'
        r = run(N_SCREEN, list(COMPOSE_FAMILIES), a.jobs, tag, background=background(base, shift, height), quiet=True)
        cand = M.score_run(tag, real, S, shares, core, het)
        ch_pin, ch_ref = checks(pinned, cand, core, het), checks(reference, cand, core, het)
        feasible = all(v <= 0.1 - MARGIN for v in ch_pin.values()) and all(v <= 0.1 - MARGIN for v in ch_ref.values())
        doc['results'].append(dict(tag=tag, shift=shift, height=height, feasible=feasible,
                                   worst_vs_look4=max(ch_pin.values()), changes_vs_look4=ch_pin,
                                   changes_vs_reference=ch_ref,
                                   exponent={d: cand['datasets'][d]['aperiodic_exponent']['sim_median'] for d in M.DATASETS},
                                   alpha_peak_db={d: cand['datasets'][d]['alpha_peak_db']['sim_median'] for d in M.DATASETS},
                                   errors=sum('error' in s for s in r['samples'])))
        OUT.write_text(json.dumps(doc, indent=1, default=float), encoding='utf-8')
        res = doc['results'][-1]
        worst = max(ch_pin, key=ch_pin.get)
        print(f"d={shift} H={height}: feasible {feasible} worst vs look4 {worst} {ch_pin[worst]:+.3f} "
              f"worst vs #13 {max(ch_ref.values()):+.3f} exp " +
              ' '.join(f"{d[:4]}={v:.3f}" for d, v in res['exponent'].items()) + ' alpha ' +
              ' '.join(f"{d[:4]}={v:.2f}" for d, v in res['alpha_peak_db'].items()) + f" errors {res['errors']}",
              flush=True)
    ok = [r for r in doc['results'] if r['feasible']]
    if not ok:
        doc['winner'] = None
        OUT.write_text(json.dumps(doc, indent=1, default=float), encoding='utf-8')
        print('no feasible candidate; stopped', flush=True)
        return
    best = min(r['worst_vs_look4'] for r in ok)
    winner = min((r for r in ok if r['worst_vs_look4'] <= best + TIE), key=move)
    bg = background(base, winner['shift'], winner['height'])
    doc['winner'] = dict(shift=winner['shift'], height=winner['height'], tag=winner['tag'],
                         temporal_alpha=bg['temporal_alpha'], alpha_peak=bg['alpha_peak'])
    OUT.write_text(json.dumps(doc, indent=1, default=float), encoding='utf-8')
    print('winner', doc['winner'], flush=True)
    r = run(N_CONFIRM, list(COMPOSE_FAMILIES), a.jobs, CONFIRM_NAME, background=bg, quiet=True)
    doc['confirmation_run'] = dict(name=CONFIRM_NAME, errors=sum('error' in s for s in r['samples']))
    OUT.write_text(json.dumps(doc, indent=1, default=float), encoding='utf-8')
    M.OUT = CODE_ROOT / 'reports' / 'wp1' / MERGE_OUT
    M.main(['--candidate', CONFIRM_NAME])
    m = json.loads(M.OUT.read_text(encoding='utf-8'))
    apply = bool(m['passed'] and all(v['change_vs_look4'] <= 0.1 for v in m['checks'].values()))
    doc['confirmation'] = dict(merge_gate_passed=m['passed'],
                               worst_vs_look4=max(v['change_vs_look4'] for v in m['checks'].values()),
                               apply=apply)
    OUT.write_text(json.dumps(doc, indent=1, default=float), encoding='utf-8')
    print('confirmation', doc['confirmation'], 'errors', doc['confirmation_run']['errors'], flush=True)


if __name__ == '__main__':
    main()
