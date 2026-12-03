"""P1 progress gate (acceptance-v2 `gates.progress`), evaluated after T1.08 on ≥ 1000 samples per family.

  rule 1  no core statistic's position worsens by more than 0.1 (S units) vs the P0 baseline (production mix)
  rule 2  every P1 target (all four core statistics) passes position + width in ≥ 2 of 3 datasets
Also reported: coverage, every stratum's v2 verdicts, and the grouped C2ST (report only).
Rules come from a frozen acceptance file (`--acceptance`, default acceptance-v4.json, frozen 2026-11-28, which copies v3's ongoing rules; looks 1-3
were evaluated under acceptance-v2.json); its pooled weighting of heterogeneous statistics is applied.
The P0 reference is re-evaluated from the P0 samples under the current rules (so a heterogeneous statistic's
pooled position is compared with P0's pooled position); `--look` records the validation-look number.

    python -m wp1.p1_gate [--run p1_ongoing_gate]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from stats.real import CACHE
from wp0 import realism_v2 as R
from wp0.baseline_rr import FLOORS
from wp0.baseline_v2_report import parents, sim_rows

CODE_ROOT = Path(__file__).resolve().parents[1]
WORSEN_MAX = 0.1
SEED = 20261125


def c2st_mix(rows, names, shares, dataset, rng):
    from wp0.t012_report import c2st, real_reference
    _, _, real = real_reference(dataset)
    per = rows[dataset]
    fams = [f for f in per if shares.get(f, 0) > 0]
    tot = sum(shares[f] for f in fams)
    counts = rng.multinomial(800, [shares[f] / tot for f in fams])
    X = np.vstack([per[f][rng.integers(len(per[f]), size=c)] for f, c in zip(fams, counts) if c])
    return c2st(X, real, names, rng)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default='p1_ongoing_gate')
    parser.add_argument('--p0-run', default='baseline_P0_v2')
    parser.add_argument('--look', type=int, required=True, help='validation look number (change log)')
    parser.add_argument('--acceptance', default=str(CODE_ROOT / 'acceptance-v4.json'))
    parser.add_argument('--out', default=str(CODE_ROOT / 'reports' / 'wp1' / 'p1_gate.json'))
    args = parser.parse_args(argv)
    rules = json.loads(Path(args.acceptance).read_text(encoding='utf-8'))
    if not rules.get('frozen'):
        raise SystemExit(f'{args.acceptance} is not frozen; a validation look needs frozen rules')
    het_rules = rules['rules'].get('heterogeneous', {})
    pool = 'datasets' if str(het_rules.get('pool_weighting', 'subjects')).startswith('datasets') else 'subjects'
    frozen_het = sorted(n for n, v in rules.get('heterogeneity', {}).items() if v['heterogeneous'])
    if frozen_het != sorted(n for n, v in R.heterogeneity(R.CORE).items() if v['heterogeneous']):
        raise SystemExit('heterogeneity classification differs from the frozen acceptance file')
    data = json.loads((CACHE / args.run / 'samples.json').read_text())
    # P1 pin (2026-11-28): every P1 look evaluates the G-Compose libraries the progress gate (look 3) saw
    if not data.get('g_compose', {}).get('p1_pinned'):
        raise SystemExit(f'{args.run} was not generated with the P1-pinned G-Compose libraries '
                         '(see reports/wp1/gcompose_pin.md)')
    names = data['stat_names']
    shares = yaml.safe_load((CODE_ROOT / 'Simulation_Compose' / 'compose.default.yaml').read_text(encoding='utf-8'))['families']
    rows = sim_rows(data['samples'], names)
    n_par = parents(data['samples'])
    v2 = R.evaluate(rows, names, shares, w1_floors=FLOORS, pool_weighting=pool)
    p0_doc = json.loads((CACHE / args.p0_run / 'samples.json').read_text())
    p0_eval = R.evaluate(sim_rows(p0_doc['samples'], p0_doc['stat_names']), p0_doc['stat_names'], shares,
                         pool_weighting=pool)
    p0 = p0_eval['datasets']
    rng = np.random.default_rng(SEED)
    worsen, targets = {}, {n: [] for n in R.CORE}
    for d in R.DATASETS:
        now = v2['datasets'][d]['strata']['production_mix']['stats']
        before = p0[d]['strata']['production_mix']['stats']
        worsen[d] = {n: dict(p0=before[n]['position'], p1=now[n]['position'],
                             change=now[n]['position'] - before[n]['position'],
                             ok=bool(now[n]['position'] - before[n]['position'] <= WORSEN_MAX)) for n in R.CORE}
        for n in R.CORE:
            if now[n]['evaluable'] and now[n]['position_pass'] and now[n]['width_pass']:
                targets[n].append(d)
    rule1 = all(v['ok'] for d in worsen.values() for v in d.values())
    rule2 = {n: dict(datasets_passing=ds, ok=len(ds) >= 2) for n, ds in targets.items()}
    gate = dict(rule1_no_worsening=rule1, rule2_targets=rule2,
                passed=bool(rule1 and all(v['ok'] for v in rule2.values())))
    c2 = {d: c2st_mix(rows, names, shares, d, rng) for d in R.DATASETS}
    report = dict(run=args.run, validation_look=args.look,
                  acceptance=dict(schema=rules['schema'], rules_sha256=rules['rules_sha256'], pool_weighting=pool), heterogeneity=v2['heterogeneity'], p0_run=args.p0_run,
                  n_samples=len(data['samples']), n_errors=sum('error' in s for s in data['samples']),
                  n_parents=n_par, roles_seen=sorted({r for s in data['samples'] if 'rows' in s
                                                      for x in s['rows'].values() for r in x['roles']}),
                  g_compose=data['g_compose'],
                  config=dict(background=data.get('background_override'), noise=data.get('noise_override'),
                              slot_generators=data.get('slot_generators'),
                              g1_excluded_waveforms=data.get('g1_excluded_waveforms')),
                  gate=gate, worsening=worsen, v2=v2, c2st_production_mix_report_only=c2)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1, default=float), encoding='utf-8')
    print(json.dumps(gate, indent=1))
    for d in R.DATASETS:
        m = v2['datasets'][d]['strata']['production_mix']['stats']
        print(d, {n: (round(v['position'], 2), round(v['width_ratio'], 2), f"{v['coverage_count']}/{v['coverage_n']}",
                      v['status']) for n, v in m.items()}, 'AUC', round(c2[d]['auc'], 3))


if __name__ == '__main__':
    main()
