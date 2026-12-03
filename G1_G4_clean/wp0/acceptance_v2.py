"""Build acceptance-v2.json (supersedes acceptance-v1). Kept fields are copied verbatim from the frozen v1 file;
the pooled scales S come from calibration subjects only. Refuses to overwrite a frozen v2.

    python -m wp0.acceptance_v2 --changelog reports/wp0/acceptance_v2_changelog.json [--freeze]
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
from pathlib import Path

from wp0 import realism_v2 as R

CODE_ROOT = Path(__file__).resolve().parents[1]
V1 = CODE_ROOT / 'acceptance.json'
V2 = CODE_ROOT / 'acceptance-v2.json'
KEPT = ('gate_split', 'fit_split', 'test_lists_sha256', 'split_manifest_sha256', 'sheet_thresholds',
        'correctness_checks', 'illustration_only')
HASHED = KEPT + ('core', 'rules', 'report_only', 'pending', 'gates', 'pooled_scale', 'heterogeneity')


def rules_hash(doc):
    body = {k: doc[k] for k in HASHED}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def build(changelog):
    v1 = json.loads(V1.read_text(encoding='utf-8'))
    assert v1['frozen'] and v1['rules_sha256'].startswith('d639af12')
    scale = R.pooled_scale(R.CORE)
    doc = dict(schema='acceptance-v2', status='proposed', frozen=False,
               supersedes=dict(schema=v1['schema'], rules_sha256=v1['rules_sha256'], frozen_utc=v1['frozen_utc']))
    doc.update({k: v1[k] for k in KEPT})
    doc['core'] = dict(task='ongoing', datasets=list(R.DATASETS), statistics=list(R.CORE),
                       note='all other ongoing statistics are report-only')
    doc['pooled_scale'] = {n: dict(S=v['S'], definition='median over gigadb, lemon, eegmmidb of the calibration IQR '
                                   '(subject-weighted window-level)', calibration_iqr=v['calibration_iqr'])
                           for n, v in scale.items()}
    doc['rules'] = dict(
        position=dict(metric='|median_sim - median_real| / S', median_real='median of validation subjects\' medians',
                      pass_if=f'<= {R.POSITION_MAX}', estimate='point'),
        width=dict(metric='IQR_sim / S',
                   fail_if=f'95 % bootstrap interval entirely below {R.WIDTH_LOW} or entirely above {R.WIDTH_HIGH}',
                   bootstrap=f'{R.N_BOOT} resamples of simulated parents, stratified by family; S fixed'),
        coverage=dict(covered='validation subjects whose median lies in the simulated 2.5-97.5 % quantiles',
                      pass_if=f'covered_count >= binom.ppf({R.COVERAGE_ALPHA}, n_gate, {R.COVERAGE_P})',
                      examples={str(n): R.coverage_threshold(n) for n in (11, 13, 18, 26, 40, 54)},
                      also_report='exact binomial (Clopper-Pearson) 95 % lower bound'),
        heterogeneous=dict(
            classify=(f'from calibration subjects only: spread = (max - min over the three datasets of the median of '
                      f'subject medians) / S; heterogeneous if spread > {R.HETEROGENEITY_MAX}'),
            position=('judged once against the pooled validation subjects of all three datasets: median_real = median '
                      'of all their subject medians; median_sim = weighted median of the simulated rows of all three '
                      'views, each dataset weighted by its share of pooled validation subjects; pass if <= '
                      f'{R.POSITION_MAX}'),
            width_and_coverage='per dataset, unchanged',
            dataset_pass='pooled position pass AND that dataset\'s width pass AND that dataset\'s coverage pass',
            report_only='per-dataset position (position_dataset)',
            other_statistics='per-dataset position rule unchanged'),
        sample_size=dict(min_distinct_parents_per_stratum=R.MIN_PARENTS,
                         below='rule is report-only and flagged, never counted as passed'),
        statistical_unit=dict(real='subject', simulated='distinct parent (sample ancestor)'),
        gate_split_subjects={d: R.real_summary(d, R.CORE[:1])['validation']['n_subjects'] for d in R.DATASETS})
    doc['heterogeneity'] = {n: dict(calibration_medians=v['calibration_medians'], spread_over_S=v['spread_over_S'],
                                    heterogeneous=v['heterogeneous']) for n, v in R.heterogeneity(R.CORE).items()}
    doc['report_only'] = ['W1 / max(IQR_real, floor) (v1 floors)', 'grouped C2ST AUC', 'real-vs-real baselines',
                          'all non-core ongoing statistics']
    doc['pending'] = dict(
        rms_uv='pending (WP4): not evaluable until simulated sensors are in microvolts; never counted as passed',
        event_and_evoked=('pending until a generator for the task exists; then SSVEP and ds000117 gate on '
                          'calibration + validation subjects with subject-level k-fold (fit on k-1 folds, check '
                          'the held-out fold, each subject checked once; where nothing is fitted on those '
                          'subjects, calibration + validation are pooled directly); test subjects stay unread '
                          'until P4'))
    doc['gates'] = dict(
        progress=dict(phases=['P1', 'P2'], reference='P0 baseline under v2, production mix',
                      rule=('no core statistic\'s position worsens by more than 0.1 (in S units) vs the P0 baseline, '
                            'and the statistics targeted by the phase pass position + width in >= 2 of 3 datasets; '
                            'for a heterogeneous statistic the position is the pooled-validation position (P0 '
                            're-evaluated the same way) and a dataset counts when the pooled position and that '
                            'dataset\'s width pass'),
                      targets=dict(P1=list(R.CORE), P2='event statistics')),
        final_realism=dict(when='end of P3, before training-data generation',
                           rule=('all evaluable core rules pass, or exactly one fails with a written diagnosis '
                                 'attached; two or more failures fail the gate')))
    doc['changelog'] = changelog
    return doc


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--changelog', type=Path, required=True)
    parser.add_argument('--freeze', action='store_true')
    args = parser.parse_args(argv)
    if V2.exists() and json.loads(V2.read_text(encoding='utf-8')).get('frozen'):
        raise SystemExit('acceptance-v2.json is frozen; it is never rewritten')
    doc = build(json.loads(args.changelog.read_text(encoding='utf-8')))
    if args.freeze:
        doc.update(status='frozen', frozen=True,
                   frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))
    doc['rules_sha256'] = rules_hash(doc)
    doc['rules_sha256_definition'] = (f'sha256 of json.dumps({{{", ".join(HASHED)}}}, sort_keys=True, '
                                      'separators=(",", ":"))')
    V2.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding='utf-8')
    print(doc['status'], doc['rules_sha256'])


if __name__ == '__main__':
    main()
