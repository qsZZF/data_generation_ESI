"""Resumable confirmation run of a background refit (round 4 onward). CALIBRATION ONLY; not a look.

Sessions end after ~45 min and take tracked background jobs with them, so the N_CONFIRM-per-family confirmation
is generated one family at a time into <run>/parts/<family>/samples.json (each sample is seeded by
(family, index) in wp1.ongoing_sims, so the parts equal one combined run) and joined into <run>/samples.json when
all seven exist; then scored by wp1.p2_gcompose_merge against the #13 reference (change vs look 4 reported) and the
round's apply rule (merge gate passed and every change against look 4 <= 0.1 S) is recorded in the round's JSON.

    python -m wp1.p2_refit_confirm --round 4 [--jobs 14]       (re-run until it prints 'confirmation')
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from wp1 import p2_gcompose_merge as M
from wp1.ongoing_sims import CACHE, COMPOSE_FAMILIES, calibrated_background, run

CODE_ROOT = Path(__file__).resolve().parents[1]
N_CONFIRM = 1000


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--round', type=int, required=True)
    ap.add_argument('--jobs', type=int, default=14)
    a = ap.parse_args(argv)
    path = CODE_ROOT / 'reports' / 'wp1' / f'p2_background_refit{a.round}.json'
    doc = json.loads(path.read_text(encoding='utf-8'))
    w = doc.get('winner')
    if not w:
        raise SystemExit('no winner recorded for this round')
    bg = dict(calibrated_background(), temporal_alpha=w['temporal_alpha'], alpha_peak=w['alpha_peak'])
    name = f'p2_refit{a.round}_confirm'
    for fam in COMPOSE_FAMILIES:
        part = CACHE / name / 'parts' / fam / 'samples.json'
        if part.exists():
            continue
        run(N_CONFIRM, [fam], a.jobs, f'{name}/parts/{fam}', background=bg, quiet=True)
        r = json.loads(part.read_text())
        print(fam, 'errors', sum('error' in s for s in r['samples']), flush=True)
    parts = [json.loads((CACHE / name / 'parts' / f / 'samples.json').read_text()) for f in COMPOSE_FAMILIES]
    if any(p['g_compose'] != parts[0]['g_compose'] or p['background_override'] != parts[0]['background_override']
           for p in parts):
        raise SystemExit('the parts differ in G-Compose version or background')
    joined = dict(parts[0], samples=[s for p in parts for s in p['samples']],
                  parts=[f'parts/{f}' for f in COMPOSE_FAMILIES])
    (CACHE / name / 'samples.json').write_text(json.dumps(joined, default=float), encoding='utf-8')
    errors = sum('error' in s for s in joined['samples'])
    M.OUT = CODE_ROOT / 'reports' / 'wp1' / f'p2_gcompose_merge_refit{a.round}.json'
    M.main(['--candidate', name])
    m = json.loads(M.OUT.read_text(encoding='utf-8'))
    apply = bool(m['passed'] and all(v['change_vs_look4'] <= 0.1 for v in m['checks'].values()))
    doc['confirmation_run'] = dict(name=name, errors=errors, jobs=a.jobs, resumable_parts=True)
    doc['confirmation'] = dict(merge_gate_passed=m['passed'],
                               worst_vs_look4=max(v['change_vs_look4'] for v in m['checks'].values()),
                               worst_vs_reference=max(v['change'] for v in m['checks'].values()), apply=apply)
    path.write_text(json.dumps(doc, indent=1, default=float), encoding='utf-8')
    print('confirmation', doc['confirmation'], 'errors', errors, flush=True)


if __name__ == '__main__':
    main()
