"""Build acceptance-v4.json (supersedes the frozen acceptance-v3): the evoked (ds000117) rules for T1.02.

Approved by the project owner on 2026-11-28 with four changes: the scale from all 21 averages with native-unit floors;
the baseline mechanism checked before its fix; both residual-exponent fixes, the second as a range; coverage and
position over all 11 held-out subjects together. v3 left `pending.event_and_evoked` open; v4 fills the evoked part and
leaves SSVEP pending. Everything else is copied verbatim from frozen v3 (same S, thresholds, equal dataset weights,
look policy). The evoked scale S is computed from CALIBRATION subjects only; no validation or test value is read by
this builder. Refuses to overwrite a frozen v4.

    python -m wp0.acceptance_v4 --changelog reports/wp0/acceptance_v4_changelog.json [--freeze]
"""
from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import json
from pathlib import Path

import numpy as np

from wp0.acceptance_v2 import HASHED as HASHED_V3, rules_hash as rules_hash_v3

CODE_ROOT = Path(__file__).resolve().parents[1]
V3 = CODE_ROOT / 'acceptance-v3.json'
V4 = CODE_ROOT / 'acceptance-v4.json'
V3_HASH = '82abbcf503e5d365c0de7c40fd1c8ee7e5ee4394ebe0e9d7c74310c2c95da659'
HASHED = HASHED_V3 + ('evoked',)

RESIDUAL = ('rms_vs_n_slope', 'baseline_ratio_avg_over_single', 'pm_residual_exponent')
SIGNAL = ('pm_residual_over_evoked', 'gfp_peak_over_baseline')
REPORT_ONLY = ('gfp_peak_latency_ms', 'n_topo_components_95')
POOL_PER_VIEW = 2000
N_FOLD_MIN = 1000


def rules_hash(doc):
    body = {k: doc[k] for k in HASHED}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def evoked_scale():
    """S = max(IQR of the 21 calibration condition averages (7 subjects x 3 conditions), native-unit floor), for the
    residual and the signal statistics alike. Calibration only."""
    from stats.real import CACHE, subjects
    from wp0.baseline_rr import FLOORS
    cal = subjects('ds000117', splits=('calibration',))
    cache = json.loads((CACHE / 'ds000117_subjects.json').read_text())
    out = {}
    for k in RESIDUAL + SIGNAL + REPORT_ONLY:
        v = np.array([cache[s]['evoked'][c][k] for s in cal for c in sorted(cache[s]['evoked'])], float)
        q25, q75 = np.percentile(v, [25, 75])
        iqr = float(q75 - q25)
        out[k] = dict(S=max(iqr, FLOORS[k]), iqr=iqr, floor=FLOORS[k], n_values=int(len(v)),
                      calibration_subjects=cal)
    del cache          # validation entries of the cache are never touched
    return out


def evoked_block():
    from scipy.stats import binom
    n = 11
    need = int(binom.ppf(0.05, n, 0.95))
    return dict(
        dataset='ds000117 (Wakeman-Henson), task evoked_avg',
        subjects=dict(
            gate='calibration (7) + validation (4) = 11 usable non-test subjects; sub-04 excluded by WP0 QC',
            test='unread until P4'),
        units=dict(
            real=("one condition average (subject x condition: famous, unfamiliar, scrambled); a subject's value is "
                  'the median of its 3 condition values'),
            simulated=('one evoked_avg sample (distinct parent), production residual-route mix, trial count N uniform '
                       'on the calibration per-condition trial counts 254-295 (several statistics depend on N; trial '
                       'counts are not EEG values)'),
            reason=('a simulated sample is one average, so S is the spread of single real averages, not of subject '
                    'medians (with 7 subjects the subject-median IQR is unstable: latency 11.7 ms vs 54.7 ms)')),
        scale=dict(definition=('S = max(IQR of the 21 calibration condition values (7 subjects x 3 conditions), '
                               'native-unit floor of wp0.baseline_rr.FLOORS), fixed; the same for residual and signal '
                               'statistics (a residual should not depend on the face condition; for the signal '
                               'statistics condition differences only widen S, harmless as their width fails only '
                               'when too narrow)'),
                   values=evoked_scale()),
        core=dict(
            residual=dict(statistics=list(RESIDUAL),
                          rules='position, width (both bounds) and coverage, as v3 rules.position/width/coverage'),
            signal=dict(statistics=list(SIGNAL),
                        rules=('position and coverage as v3; width fails only if its 95 % bootstrap interval lies '
                               'entirely below 0.75; the upper bound (3.0) is report-only'),
                        reason=('their spread follows the single-trial SNR range, a design choice, not a property of '
                                'one face paradigm in 11 subjects'))),
        report_only=dict(
            statistics=list(REPORT_ONLY) + ['rms_curve'],
            gfp_peak_latency_ms='the ERP latency prior (50-600 ms) is a design range, not a face-paradigm fit; '
                                'coverage reported',
            n_topo_components_95='discrete (2 or 3 in real data); median and coverage reported',
            pm_checks=('± residual exchangeability on the real subjects (wp1.t102_baseline_diag: alternating vs '
                       'random signs, slope of the random-sign ± average); simulated trials are exchangeable by '
                       'construction'),
            shipped_config=('the production ranges (calibration fit) against the 4 validation subjects directly, '
                            'nothing refitted'),
            fold_stability=("each fold's chosen ranges; flagged if an SNR end differs from production by > 3 dB or "
                            'an amplitude end by > 0.3')),
        pending=dict(gfp_peak_uv='WP4 (physical units); never counted as passed'),
        procedure=dict(
            folds=f'leave-one-subject-out over the {n} gate subjects (k = {n}); each subject is held out once',
            fitted_per_fold=('the single-trial SNR range and the pre-event relative-amplitude range, re-chosen '
                             'jointly on the 10 training subjects by the frozen rule wp1.evoked_gate.select (SNR 1 dB '
                             'grid, width >= 10 dB; amplitude 0.1 grid, width >= 0.3; >= 200 rows; score over ± '
                             'residual/evoked, GFP peak/baseline, topographic components and baseline ratio, with '
                             'width terms for the baseline ratio; ties to the larger area)'),
            fixed_from_calibration=('sensor-coloured exponent range 1.24-1.70 (calibration median ± IQR of the real ± '
                                    'residual exponent; 10 % of samples; not refit per fold, so the calibration '
                                    'subjects are mildly favoured on that statistic); pre-event lead 0.3-1.2 s and '
                                    'jitter width 0.05-0.4 s are design ranges'),
            simulation=(f'one shared pool, {POOL_PER_VIEW} samples per gate view, SNR uniform on -25...+15 dB and '
                        'pre-event amplitude uniform on 0...1.5; a fold uses only rows of its training views inside '
                        'its chosen ranges (an exact uniform draw on them); donor residuals come only from the view '
                        "subject, so the held-out subject's EEG never enters its own fold's simulation"),
            donor_banks=("the 4 validation subjects' donor banks are built at the look, by the same code as the "
                         'calibration bank, and are part of the look'),
            g_compose=('pools are generated with the P1-pinned G-Compose version (look-3 libraries); the gate refuses '
                       'others'),
            sample_size=f'each fold needs >= {N_FOLD_MIN} distinct parents, else the fold is report-only and flagged'),
        aggregation=dict(
            together=('every fold holds out one subject, so position and coverage are computed over all 11 held-out '
                      'subjects together, never per fold'),
            position=('d_s = value_s - median_sim(fold s) for each held-out subject s; position = |median over the '
                      '11 subjects of d_s| / S; pass if <= 0.5'),
            width=("IQR of the union of the folds' simulated rows (each fold weighted 1/k) / S; 95 % bootstrap "
                   'interval over parents (2000 resamples)'),
            coverage=(f"subject s is covered if value_s lies in fold s's simulated 2.5-97.5 % quantiles; pass if "
                      f'>= binom.ppf(0.05, {n}, 0.95) = {need} of {n} held-out subjects (5 % false-fail rate)'),
            statistic_pass='position AND width AND coverage, under its class rules'),
        t102_acceptance=('all 5 core evoked statistics pass, or exactly one fails with a written diagnosis attached '
                         '(as gates.final_realism); two or more failures fail T1.02 at the gate'),
        production=('the shipped ranges stay the calibration fit; validation subjects never tune production '
                    '(gates.validation_looks)'),
        look=('evaluated in the single full-P1-gate look together with the ongoing core rules (v3 rules, copied); '
              'the look is recorded in the change log'),
        implementation='wp1.evoked_gate (look mode), tested on calibration-only folds before the freeze')


def build(changelog):
    v3 = json.loads(V3.read_text(encoding='utf-8'))
    if not (v3['frozen'] and v3['rules_sha256'] == V3_HASH and rules_hash_v3(v3) == V3_HASH):
        raise SystemExit('acceptance-v3.json is not the frozen v3 this builder supersedes')
    doc = dict(schema='acceptance-v4', status='proposed', frozen=False,
               supersedes=dict(schema=v3['schema'], rules_sha256=v3['rules_sha256'], frozen_utc=v3['frozen_utc']))
    for k in HASHED_V3:
        doc[k] = copy.deepcopy(v3[k])
    doc['pending'].pop('event_and_evoked')
    doc['pending']['ssvep'] = ('pending until the SSVEP generator exists (T2.03); then SSVEP gates on calibration + '
                               'validation subjects with subject-level k-fold, as the evoked block; test subjects '
                               'stay unread until P4')
    doc['evoked'] = evoked_block()
    doc['changelog'] = changelog
    return doc


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--changelog', type=Path, required=True)
    parser.add_argument('--freeze', action='store_true')
    args = parser.parse_args(argv)
    if V4.exists() and json.loads(V4.read_text(encoding='utf-8')).get('frozen'):
        raise SystemExit('acceptance-v4.json is frozen; it is never rewritten')
    doc = build(json.loads(args.changelog.read_text(encoding='utf-8')))
    if args.freeze:
        doc.update(status='frozen', frozen=True,
                   frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))
    doc['rules_sha256'] = rules_hash(doc)
    doc['rules_sha256_definition'] = (f'sha256 of json.dumps({{{", ".join(HASHED)}}}, sort_keys=True, '
                                      'separators=(",", ":"))')
    V4.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding='utf-8')
    print(doc['status'], doc['rules_sha256'])


if __name__ == '__main__':
    main()
