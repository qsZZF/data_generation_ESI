"""Build acceptance-v3.json (supersedes the frozen acceptance-v2). Two changes, decided 2026-11-25 by the project
owner before any P3 evaluation:
  1. heterogeneous statistics: the pooled validation reference weights each dataset equally (1/3), on the real and
     the simulated side, instead of by validation-subject count (LEMON had 40 of 69 subjects);
  2. validation-look policy (part of the hashed gates): tuning uses calibration subjects only; validation is looked
     at once per phase gate.
Everything else is copied verbatim from frozen v2. v2 stays frozen and governs the P1 progress result it produced.
Refuses to overwrite a frozen v3.

    python -m wp0.acceptance_v3 --changelog reports/wp0/acceptance_v3_changelog.json [--freeze]
"""
from __future__ import annotations

import argparse
import copy
import datetime
import json
from pathlib import Path

from wp0.acceptance_v2 import HASHED, rules_hash

CODE_ROOT = Path(__file__).resolve().parents[1]
V2 = CODE_ROOT / 'acceptance-v2.json'
V3 = CODE_ROOT / 'acceptance-v3.json'
V2_HASH = '77260a903acd19575b70adba88a0c21f51945664d9266dc7c07b944ab4f04d19'


def build(changelog):
    v2 = json.loads(V2.read_text(encoding='utf-8'))
    if not (v2['frozen'] and v2['rules_sha256'] == V2_HASH and rules_hash(v2) == V2_HASH):
        raise SystemExit('acceptance-v2.json is not the frozen v2 this builder supersedes')
    doc = dict(schema='acceptance-v3', status='proposed', frozen=False,
               supersedes=dict(schema=v2['schema'], rules_sha256=v2['rules_sha256'], frozen_utc=v2['frozen_utc']))
    for k in HASHED:
        doc[k] = copy.deepcopy(v2[k])
    het = doc['rules']['heterogeneous']
    het['position'] = ('judged once against the pooled validation subjects of all three datasets, each DATASET '
                       'weighted 1/3 regardless of its subject count: median_real = weighted median of the subject '
                       'medians with weight 1/(3 n_d) per subject of dataset d; median_sim = weighted median of the '
                       'simulated rows of the three views, each view weighted 1/3; pass if <= 0.5')
    het['pool_weighting'] = 'datasets (equal, 1/3 each); v2 used subjects'
    het['implementation'] = "wp0.realism_v2.evaluate(..., pool_weighting='datasets')"
    doc['gates']['validation_looks'] = dict(
        tuning='calibration subjects only',
        looks='one validation look per phase gate: the full P1 gate (after T1.06 and T1.02), then one per later phase',
        record='every look is counted, dated and given its reason in the change log',
        test_split='unread until P4')
    doc['changelog'] = changelog
    return doc


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--changelog', type=Path, required=True)
    parser.add_argument('--freeze', action='store_true')
    args = parser.parse_args(argv)
    if V3.exists() and json.loads(V3.read_text(encoding='utf-8')).get('frozen'):
        raise SystemExit('acceptance-v3.json is frozen; it is never rewritten')
    doc = build(json.loads(args.changelog.read_text(encoding='utf-8')))
    if args.freeze:
        doc.update(status='frozen', frozen=True,
                   frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))
    doc['rules_sha256'] = rules_hash(doc)
    doc['rules_sha256_definition'] = (f'sha256 of json.dumps({{{", ".join(HASHED)}}}, sort_keys=True, '
                                      'separators=(",", ":"))')
    V3.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding='utf-8')
    print(doc['status'], doc['rules_sha256'])


if __name__ == '__main__':
    main()
