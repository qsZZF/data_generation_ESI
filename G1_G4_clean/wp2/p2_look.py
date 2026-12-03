"""The single acceptance-v5 P2 validation look (next-step 16): plan, ongoing scoring and the P2 verdict.

acceptance-v5 gates.progress (P2): no core statistic (ongoing per dataset, heterogeneous ones pooled; evoked) has a
position more than 0.1 S worse than its p1_reference value (the recorded P1 look-4 positions), and the P2 targets
pass: the event core statistics (event.acceptance: all four pass, or exactly one fails with a written diagnosis) and
topo_top2_share (evoked core; no P1 value, so it is a target, not under the no-worsening rule).

Parts (in this order; only `ongoing` and the event / evoked `look` parts read validation values):
    python -m wp2.p2_look plan --look 5 --ongoing-run NAME     record the frozen inputs (hashes) before any read
    python -m wp2.p2_look ongoing --look 5                     ongoing core statistics on the validation subjects
    python -m wp1.evoked_gate look --look 5 --acceptance v5    (evoked, its own tool)
    python -m wp2.t214_event_gate look --dataset eegmmidb|ssvep --look 5
    python -m wp2.p2_look verdict --look 5                     combine (reads only the look outputs)

Ongoing: the plan's run (production G-Compose ongoing mix WITHOUT G1, calibration views, >= 1000 parents per
family, as the P1 looks), scored on the validation subjects by wp0.realism_v2.evaluate with dataset pooling of
heterogeneous statistics (v5 rules.heterogeneous.implementation). The v5 position / width / coverage verdicts are
reported beside the no-worsening rule (they gate at the final realism gate, not here).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

CODE_ROOT = Path(__file__).resolve().parents[1]
OUT = CODE_ROOT / 'reports' / 'wp2' / 'p2_look'
V5 = CODE_ROOT / 'acceptance-v5.json'
WORSEN_MAX = 0.1
EVOKED_LOOK = CODE_ROOT / 'reports' / 'wp1' / 'evoked_gate'
EVENT_LOOK = CODE_ROOT / 'reports' / 'wp2' / 't214_event'
HASHED = ('acceptance-v5.json', 'Simulation_Compose/compose.default.yaml', 'Simulation_Common/tasks.yaml',
          'Simulation_Common/background_field.yaml', 'wp2/p2_look.py', 'wp1/evoked_gate.py', 'wp2/t214_event_gate.py',
          'wp0/realism_v2.py', 'stats/real.py', 'stats/event.py', 'stats/evoked.py', 'stats/ongoing.py')


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _v5():
    doc = json.loads(V5.read_text(encoding='utf-8'))
    if not doc.get('frozen'):
        raise SystemExit('acceptance-v5 is not frozen')
    return doc


def _plan(look):
    path = OUT / f'look{look}_plan.json'
    if not path.exists():
        raise SystemExit('write the plan first (p2_look plan)')
    plan = json.loads(path.read_text(encoding='utf-8'))
    changed = [f for f, h in plan['files_sha256'].items() if _sha(CODE_ROOT / f) != h and f not in plan.get('may_change', [])]
    if changed:
        raise SystemExit(f'files changed since the plan: {changed}')
    return plan


def plan(look, ongoing_run):
    from wp0.version_manifest import gcompose_provenance
    from wp1.ongoing_sims import CACHE
    v5 = _v5()
    path = OUT / f'look{look}_plan.json'
    if path.exists():
        raise SystemExit(f'{path.name} exists: a look is planned once')
    doc = json.loads((CACHE / ongoing_run / 'samples.json').read_text())
    prov = gcompose_provenance()
    if doc['g_compose'] != prov:
        raise SystemExit('the ongoing run was not generated with the current production G-Compose version')
    from wp1.ongoing_sims import calibrated_background
    bg = calibrated_background()
    if json.loads(json.dumps(doc['background_override'])) != json.loads(json.dumps(bg)):
        raise SystemExit(f"the ongoing run's background {doc['background_override']} is not production {bg}")
    fams = sorted({s['family'] for s in doc['samples']})
    OUT.mkdir(parents=True, exist_ok=True)
    out = dict(look=look, purpose='the single acceptance-v5 P2 validation look (next-step 16)',
               utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
               acceptance=dict(schema=v5['schema'], rules_sha256=v5['rules_sha256']),
               ongoing_run=ongoing_run, ongoing_families=fams, ongoing_errors=sum('error' in s for s in doc['samples']),
               g_compose=prov, files_sha256={f: _sha(CODE_ROOT / f) for f in HASHED},
               may_change=[],
               note='stats/real.py is hashed; the evoked look only extends the ds000117 cache file (data), not code')
    path.write_text(json.dumps(out, indent=1, default=float), encoding='utf-8')
    print(json.dumps({k: v for k, v in out.items() if k != 'files_sha256'}, indent=1, default=float))


def ongoing(look):
    from wp0 import realism_v2 as R
    from wp0.baseline_rr import FLOORS
    from wp0.baseline_v2_report import parents, sim_rows
    from wp1.ongoing_sims import CACHE
    v5 = _v5()
    p = _plan(look)
    doc = json.loads((CACHE / p['ongoing_run'] / 'samples.json').read_text())
    if doc['g_compose'] != p['g_compose']:
        raise SystemExit('run / plan G-Compose mismatch')
    samples = [s for s in doc['samples'] if s['family'] != 'G1']
    names = doc['stat_names']
    shares = yaml.safe_load((CODE_ROOT / 'Simulation_Compose' / 'compose.default.yaml').read_text(encoding='utf-8'))['families']
    shares = {f: v for f, v in shares.items() if f != 'G1'}
    frozen_het = sorted(n for n, v in v5['heterogeneity'].items() if v['heterogeneous'])
    if frozen_het != sorted(n for n, v in R.heterogeneity(R.CORE).items() if v['heterogeneous']):
        raise SystemExit('heterogeneity classification differs from the frozen acceptance file')
    rows = sim_rows(samples, names)
    n_par = parents(samples)
    small = {f: n for f, n in n_par.items() if n < v5['rules']['sample_size']['min_distinct_parents_per_stratum']}
    ev = R.evaluate(rows, names, shares, w1_floors=FLOORS, pool_weighting='datasets')
    ref = v5['p1_reference']['ongoing']
    worsen = {}
    for d in R.DATASETS:
        now = ev['datasets'][d]['strata']['production_mix']['stats']
        worsen[d] = {n: dict(p1_reference=ref[d][n], p2=now[n]['position'], change=now[n]['position'] - ref[d][n],
                             ok=bool(now[n]['position'] - ref[d][n] <= WORSEN_MAX)) for n in v5['core']['statistics']}
    verdicts = {d: {n: dict(position=v['position'], width=v.get('width_ratio'), status=v.get('status'),
                            coverage=f"{v.get('coverage_count')}/{v.get('coverage_n')}", passed=v.get('pass'))
                    for n, v in ev['datasets'][d]['strata']['production_mix']['stats'].items()} for d in R.DATASETS}
    res = dict(look=look, run=p['ongoing_run'], n_samples=len(samples), n_errors=sum('error' in s for s in samples),
               n_parents=n_par, strata_below_min=small, shares_without_g1=shares,
               no_worsening=dict(rule=f'position - p1_reference <= {WORSEN_MAX} S', datasets=worsen,
                                 passed=all(v['ok'] for d in worsen.values() for v in d.values())),
               v5_verdicts_report=verdicts, evaluation=ev,
               utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'))
    (OUT / f'look{look}_ongoing.json').write_text(json.dumps(res, indent=1, default=float), encoding='utf-8')
    for d, v in worsen.items():
        for n, x in v.items():
            print(f"{d:9s} {n:20s} p1 {x['p1_reference']:.3f} -> p2 {x['p2']:.3f} ({x['change']:+.3f}) "
                  f"{'ok' if x['ok'] else 'WORSE > 0.1'} | v5 {verdicts[d][n]['status']}")
    print('ongoing no-worsening', 'PASSED' if res['no_worsening']['passed'] else 'FAILED')


def verdict(look):
    v5 = _v5()
    _plan(look)
    og = json.loads((OUT / f'look{look}_ongoing.json').read_text(encoding='utf-8'))
    evk = json.loads((EVOKED_LOOK / f'look{look}.json').read_text(encoding='utf-8'))
    evt = {d: json.loads((EVENT_LOOK / f'look{look}_{d}.json').read_text(encoding='utf-8')) for d in ('eegmmidb', 'ssvep')}
    ref = v5['p1_reference']['evoked']
    core_evoked = v5['evoked']['core']['residual']['statistics'] + v5['evoked']['core']['signal']['statistics']
    evoked_worsen = {st: dict(p1_reference=ref[st], p2=evk['statistics'][st]['position'],
                              change=evk['statistics'][st]['position'] - ref[st],
                              ok=bool(evk['statistics'][st]['position'] - ref[st] <= WORSEN_MAX))
                     for st in ref if st in core_evoked}
    rule1 = bool(og['no_worsening']['passed'] and all(v['ok'] for v in evoked_worsen.values()))
    event_fail = [f'{d}/{st}' for d in evt for st in evt[d]['gate']['core_failures']]
    below_min = {d: (evt[d]['gate'].get('folds_below_min') or ([] if not evt[d]['gate'].get('below_min') else ['gate']))
                 for d in evt}
    topo = evk['statistics']['topo_top2_share']
    event_target = 'pass' if not event_fail else ('one failure: written diagnosis required' if len(event_fail) == 1
                                                  else 'fail')
    targets = dict(event=dict(core_failures=event_fail, verdict=event_target, report_only_folds=below_min),
                   topo_top2_share=dict(passed=bool(topo['pass']), position=topo['position'], width=topo['width'],
                                        width_ci=topo['width_ci'], coverage=f"{topo['covered']}/{topo['n']}"))
    passed = bool(rule1 and event_target != 'fail' and topo['pass'])
    res = dict(look=look, acceptance=dict(schema=v5['schema'], rules_sha256=v5['rules_sha256']),
               rule_no_worsening=dict(passed=rule1, ongoing=og['no_worsening'], evoked=evoked_worsen),
               targets=targets, evoked_core_failures=evk.get('core_failures'),
               evoked_folds_below_min_report_only=evk.get('folds_below_min'),   # v5 evoked.procedure.sample_size
               p2_gate=('PASS' if passed and event_target == 'pass' else
                        'PASS pending the written diagnosis of one event failure' if passed else 'FAIL'),
               utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'))
    (OUT / f'look{look}_verdict.json').write_text(json.dumps(res, indent=1, default=float), encoding='utf-8')
    print(json.dumps({k: v for k, v in res.items() if k != 'rule_no_worsening'}, indent=1, default=float))
    print('evoked no-worsening', {k: (round(v['change'], 3), v['ok']) for k, v in evoked_worsen.items()})
    print('ongoing no-worsening', og['no_worsening']['passed'])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('part', choices=('plan', 'ongoing', 'verdict'))
    ap.add_argument('--look', type=int, required=True)
    ap.add_argument('--ongoing-run')
    a = ap.parse_args(argv)
    if a.part == 'plan':
        if not a.ongoing_run:
            raise SystemExit('--ongoing-run is required for the plan')
        plan(a.look, a.ongoing_run)
    elif a.part == 'ongoing':
        ongoing(a.look)
    else:
        verdict(a.look)


if __name__ == '__main__':
    main()
