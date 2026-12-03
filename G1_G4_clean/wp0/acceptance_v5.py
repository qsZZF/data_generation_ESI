"""Build acceptance-v5.json (supersedes the frozen acceptance-v4): the P2 rules. PROPOSED until the owner approves.

Owner, 2026-11-30 (next-step 9): write and freeze v5 before any P2 work is evaluated:
  * MMIDB ERD and lateralization, SSVEP SNR and latency as core event statistics;
  * no worsening (P2 progress rule against the P1 look-4 record);
  * topographic components core (evoked);
  * G1 is now event-only: excluded from the ongoing realism rules, report-only in the event rules.
Everything else is copied verbatim from frozen v4. Event scales S come from CALIBRATION subjects only; no
validation or test value is read by this builder (the P1 reference positions are copied from the recorded look-4
reports, which is not a new look). Refuses to overwrite a frozen v5.

    python -m wp0.acceptance_v5 --changelog reports/wp0/acceptance_v5_changelog.json [--freeze]
"""
from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom

from wp0.acceptance_v4 import HASHED as HASHED_V4, rules_hash as rules_hash_v4

CODE_ROOT = Path(__file__).resolve().parents[1]
V4 = CODE_ROOT / 'acceptance-v4.json'
V5 = CODE_ROOT / 'acceptance-v5.json'
V4_HASH = '769e70b573912c5845754491124e54de7012112a73d671cd7bdfc1a325d4aa0b'
HASHED = HASHED_V4 + ('event', 'p1_reference')

ERD_CORE = ('mu_erd_contra', 'mu_lateralization')
ERD_REPORT = ('mu_erd_ipsi', 'beta_erd_contra', 'beta_lateralization', 'mu_onset_ms')
SSVEP_SIGNAL = ('snr_f_db',)
SSVEP_PROPERTY = ('apparent_latency_ms',)
SSVEP_REPORT = ('snr_2f_db', 'occipital_fraction')
MMIDB_FOLDS = 10


def rules_hash(doc):
    body = {k: doc[k] for k in HASHED}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _calibration(cache):
    return sorted(s for s, v in cache.items() if v.get('split') == 'calibration' and 'error' not in v)


def event_scale():
    """S = max(IQR of the calibration real units, native-unit floor). MMIDB unit: subject x task (exec, imag) x
    hand (left, right) = 4 values per subject; SSVEP unit: one subject value. Calibration only."""
    from stats.real import CACHE
    from wp0.baseline_rr import FLOORS
    out = {}
    cache = json.loads((CACHE / 'eegmmidb_subjects.json').read_text())
    cal = _calibration(cache)
    for k in ERD_CORE + ERD_REPORT:
        v = np.array([cache[s]['erd'][t][h][k] for s in cal for t in ('exec', 'imag') for h in ('left', 'right')
                      if k in cache[s]['erd'][t][h]], float)
        v = v[np.isfinite(v)]
        iqr = float(np.subtract(*np.percentile(v, [75, 25])))
        out[k] = dict(dataset='eegmmidb', S=max(iqr, FLOORS[k]), iqr=iqr, floor=FLOORS[k], n_values=int(len(v)),
                      n_calibration_subjects=len(cal))
    del cache
    cache = json.loads((CACHE / 'ssvep_subjects.json').read_text())
    cal = _calibration(cache)
    for k in SSVEP_SIGNAL + SSVEP_PROPERTY + SSVEP_REPORT:
        v = np.array([cache[s]['ssvep'][k] for s in cal], float)
        v = v[np.isfinite(v)]
        iqr = float(np.subtract(*np.percentile(v, [75, 25])))
        out[k] = dict(dataset='ssvep', S=max(iqr, FLOORS[k]), iqr=iqr, floor=FLOORS[k], n_values=int(len(v)),
                      n_calibration_subjects=len(cal))
    del cache          # validation entries of the caches are never touched
    return out


def _gate_counts():
    """Gate subject counts (subject lists only, no values): SSVEP calibration + validation (leave-one-out),
    MMIDB validation only (v3 style); plus the counts of the report-only views."""
    from stats.real import subjects
    need = lambda k: dict(n=k, need=int(binom.ppf(0.05, k, 0.95)))
    cal = {d: len(subjects(d, splits=('calibration',))) for d in ('eegmmidb', 'ssvep')}
    val = {d: len(subjects(d, splits=('validation',))) for d in ('eegmmidb', 'ssvep')}
    return dict(eegmmidb=need(val['eegmmidb']), ssvep=need(cal['ssvep'] + val['ssvep']),
                report=dict(eegmmidb_kfold=need(cal['eegmmidb'] + val['eegmmidb']),
                            ssvep_validation=need(val['ssvep'])))


def event_block():
    g = _gate_counts()
    return dict(
        phase='P2 (T2.02 MMIDB motor ERD/ERS generator, T2.03 SSVEP generator)',
        datasets=dict(
            eegmmidb=dict(task='single-trial motor execution and imagery (left/right hand)',
                          real_unit=('subject x task (exec, imag) x hand (left, right); a subject value is the median '
                                     'of its 4 values'),
                          simulated_unit='one event sample set (distinct parent) summarized like one subject x task x hand',
                          gate_subjects=f"validation only: {g['eegmmidb']['n']} subjects",
                          procedure=('v3 style: fitted on the calibration subjects (production fit), scored on the '
                                     'validation subjects; no folds in the gate'),
                          reason=('owner 2026-11-30: k-fold protects against parameter fitting but not against the '
                                  'design decisions made while looking at calibration subjects during P2; with 18 '
                                  'validation subjects there is no need to give that protection up'),
                          report_only=(f"subject-level {MMIDB_FOLDS}-fold over calibration + validation "
                                       f"({g['report']['eegmmidb_kfold']['n']} subjects, coverage need "
                                       f"{g['report']['eegmmidb_kfold']['need']}), reported beside the gate")),
            ssvep=dict(task='SSVEP Benchmark, known stimulus frequency',
                       real_unit='subject (cached SSVEP statistics)',
                       simulated_unit='one SSVEP sample set (distinct parent) summarized like one subject',
                       gate_subjects=f"calibration + validation = {g['ssvep']['n']} non-test subjects",
                       procedure='leave-one-subject-out with per-fold refit (as v4 pending.ssvep stated)',
                       reason='7 validation subjects are too few to gate on (owner 2026-11-30)',
                       report_only=(f"the production (calibration) fit scored on the "
                                    f"{g['report']['ssvep_validation']['n']} validation subjects only (coverage need "
                                    f"{g['report']['ssvep_validation']['need']}), reported beside the gate"))),
        scale=dict(definition=('S = max(IQR of the calibration real units, native-unit floor of '
                               'wp0.baseline_rr.FLOORS), fixed'), values=event_scale()),
        core=dict(
            signal=dict(statistics=list(ERD_CORE + SSVEP_SIGNAL),
                        rules=('position (<= 0.5) and coverage as v4 evoked; width fails only if its 95 % bootstrap '
                               'interval lies entirely below 0.75; the upper bound (3.0) is report-only'),
                        reason=('ERD depth, lateralization and SSVEP SNR spread with design ranges (modulation depth, '
                                'SNR), not with one paradigm in these subjects')),
            property=dict(statistics=list(SSVEP_PROPERTY),
                          rules='position, width (both bounds) and coverage, as v4 rules.position/width/coverage',
                          reason='apparent latency is a physiological property, its spread should match')),
        report_only=dict(statistics=list(ERD_REPORT + SSVEP_REPORT),
                         g1=('G1 event rows are scored and reported separately and never counted in a core event '
                             'rule (G1 is event-only since 2026-11-30, but its waveforms are not fitted to MMIDB or '
                             'SSVEP)')),
        procedure=dict(
            fitted=('every generator quantity fitted to real event data is declared in Simulation_Common/tasks.yaml '
                    'with its candidate grid before the look and chosen by a joint rule of the v4 evoked form: '
                    'score = sum over the core statistics of the dataset of |median_sim - median_real| / IQR_real + '
                    'coverage shortfall; ties to the larger normalized area. Production keeps the calibration fit. '
                    'SSVEP: refit per leave-one-out fold on its training subjects. MMIDB: fitted once on the '
                    'calibration subjects (the k-fold report refits per fold)'),
            simulation=('one shared pool per dataset drawn uniformly on the wide candidate ranges, through each gate '
                        "subject's own view; a fold uses only rows of its training views inside its chosen ranges; "
                        "donor material comes only from the view subject, so a held-out subject's EEG never enters "
                        'its own fold. MMIDB gate: rows through calibration views only, inside the production fit'),
            sample_size='each fold needs >= 1000 distinct parents, else the fold is report-only and flagged',
            tested=('the fold code is run on calibration-only folds before the look (no validation value read), '
                    'as wp1.evoked_gate folds')),
        aggregation=dict(
            together='position and coverage over all gate subjects of a dataset together, never per fold',
            position=('SSVEP: d_s = value_s - median_sim(fold of s), position = |median over subjects of d_s| / S. '
                      'MMIDB: position = |median of the validation subject values - median_sim| / S. Pass if <= 0.5'),
            width=("IQR of the union of the folds' simulated rows (each fold weighted 1/k) / S; 95 % bootstrap "
                   'over parents (2000 resamples)'),
            coverage={d: (f"value_s inside the simulated 2.5-97.5 % (its fold's for SSVEP); pass if >= "
                          f"binom.ppf(0.05, {g[d]['n']}, 0.95) = {g[d]['need']} of {g[d]['n']}")
                      for d in ('eegmmidb', 'ssvep')},
            statistic_pass='position AND width AND coverage, under its class rules'),
        acceptance=('P2 event target: all 4 core event statistics pass (T2.02: mu_erd_contra, mu_lateralization on '
                    'MMIDB; T2.03: snr_f_db, apparent_latency_ms on SSVEP), or exactly one fails with a written '
                    'diagnosis; two or more fail the P2 target'))


def evoked_v5(evoked):
    ev = copy.deepcopy(evoked)
    ev['core']['topography'] = dict(
        statistics=['topo_top2_share'],
        definition=('share of the 0-600 ms evoked variance in the top two spatial components (SVD of channels x '
                    'time of the condition average; stats.evoked.condition_measures)'),
        rules='position, width (both bounds) and coverage, as the residual class',
        reason=('owner 2026-11-30: topographic components are core from P2 (spatial content), as a continuous '
                'statistic; the median integer count with S = 1 passes only on exactly equal medians, too coarse to '
                'show progress and fragile at the gate'),
        validation_values=('computed inside the P2 look by stats.real.extend_evoked_cache(..., allow_validation=True), '
                           'which first checks that every cached value is reproduced exactly'))
    ev['scale']['values']['topo_top2_share'] = topo_scale()
    ev['report_only']['n_topo_components_95'] = ('the integer count (2 or 3 in real data); median and coverage '
                                                 'reported; at P1 look 4: simulated 2 vs held-out 3')
    ev['t102_acceptance'] = ('v4 text kept for T1.02 (accepted at the P1 gate); from P2 the 6 core evoked statistics '
                             '(5 v4 core + topo_top2_share) follow gates.progress')
    ev['g_compose'] = 'from P2 the evoked pools use the current G-Compose version recorded by wp0.version_manifest'
    ev['procedure']['fitted_per_fold'] = ev['procedure']['fitted_per_fold'].replace(
        'amplitude 0.1 grid, width >= 0.3', 'amplitude 0.1 grid inside 0-1.1, width >= 0.3')
    ev['procedure']['pre_event_cap'] = (
        'P3 watch (owner 2026-11-30, calibration only): the joint rule chooses the pre-event amplitude range inside '
        '0-1.1 (pool still 0-1.5; wp1.evoked_gate.FIT_REL), and production uses [0.3, 1.1], the 2026-11-28 '
        'calibration fit [0.3, 1.3] with its upper end lowered. On the calibration pool the baseline-ratio width '
        'goes from 2.99 [2.74, 3.27] to 2.63 [2.41, 2.92] (target: 95 % CI upper < 3); calibration LOSO with capped '
        'candidates 2.56 [2.31, 2.82]. The capped rule alone would choose [0.4, 1.1] (2.95 [2.65, 3.28]), so '
        'production keeps the lower end (wp1.p3_watch_baseline_ratio, reports/wp1/p3_watch.md)')
    ev['production'] = ('the shipped ranges are the calibration fit, with the pre-event amplitude upper end lowered '
                        'to 1.1 (procedure.pre_event_cap); validation subjects never tune production')
    ev['procedure']['g_compose'] = ev['g_compose']
    return ev


def topo_scale():
    """S of topo_top2_share: max(IQR of the 21 calibration condition values, floor), as v4 evoked_scale."""
    from stats.real import CACHE, subjects
    from wp0.baseline_rr import FLOORS
    cal = subjects('ds000117', splits=('calibration',))
    cache = json.loads((CACHE / 'ds000117_subjects.json').read_text())
    v = np.array([cache[s]['evoked'][c]['topo_top2_share'] for s in cal for c in sorted(cache[s]['evoked'])], float)
    del cache
    iqr = float(np.subtract(*np.percentile(v, [75, 25])))
    return dict(S=max(iqr, FLOORS['topo_top2_share']), iqr=iqr, floor=FLOORS['topo_top2_share'],
                n_values=int(len(v)), calibration_subjects=cal, calibration_median=float(np.median(v)))


def p1_reference():
    """Positions recorded at the P1 look 4 (copied from the reports; not a new look)."""
    ong = json.loads((CODE_ROOT / 'reports' / 'wp1' / 'p1_gate_r4.json').read_text(encoding='utf-8'))
    ev = json.loads((CODE_ROOT / 'reports' / 'wp1' / 'evoked_gate' / 'look4.json').read_text(encoding='utf-8'))
    return dict(
        source=dict(ongoing='reports/wp1/p1_gate_r4.json (look 4, acceptance-v4)',
                    evoked='reports/wp1/evoked_gate/look4.json (look 4, acceptance-v4)'),
        ongoing={d: {k: float(v['p1']) for k, v in stats.items()} for d, stats in ong['worsening'].items()},
        evoked={k: float(v['position']) for k, v in ev['statistics'].items()},
        note=('the ongoing reference was simulated with G1 at 10 % of the mix; P2 ongoing rows exclude G1. The '
              'reference is kept as recorded (owner 2026-11-30: re-scoring it without G1 would cost a validation '
              'look; the calibration C2ST shows G1 barely matters). topo_top2_share has no P1 value: it is a P2 '
              'target, not under the no-worsening rule'))


def gates_v5(gates):
    gt = copy.deepcopy(gates)
    gt['progress'] = dict(
        phases=['P2'],
        reference='p1_reference (P1 look-4 positions as recorded)',
        rule=('no core statistic (ongoing per dataset, heterogeneous ones pooled as v4; evoked) has a position more '
              'than 0.1 S worse than its p1_reference value; and the P2 targets pass'),
        targets=dict(P2=['event core statistics (event.acceptance)', 'topo_top2_share (evoked core)']),
        gcompose_merge=('before the multiscale G-Compose change (T2.04/T2.05) is merged: on CALIBRATION subjects, '
                        'the four ongoing core statistics are scored with the pinned look-3 version and with the '
                        'merge candidate, same seeds and views; no position may worsen by more than 0.1 S; the '
                        'version manifest records the G-Compose commit and library hashes of both'),
        ongoing_mix='ongoing rows: the production G-Compose ongoing mix without G1 (G1 is event-only)',
        calibration_diagnostics=('REPORT-ONLY, at the merge check and at every P2 calibration step (owner '
                                 '2026-11-30): per dataset (gigadb, lemon, eegmmidb) the correlation-by-distance '
                                 'profile (4 bins) and the eigenvalue levels 1-10, as (sim - real) / IQR_real on '
                                 'calibration subjects, with the change against the previous step and a flag when '
                                 'one dataset moves toward real while another moves away (wp1.spatial_diagnostics; '
                                 'P1 baseline reports/wp1/spatial_diagnostics/p1_ongoing_gate_r4.json). A pooled '
                                 'statistic can hide opposite errors: simulation is too smooth for GigaDB and '
                                 'EEGMMIDB and not smooth enough for LEMON. Nothing gates on it'))
    gt['final_realism'] = dict(gt['final_realism'], t111=(
        'additionally required: the T1.11 decision closed by the owner, and wp1.t111_recheck.status(root) accepted '
        'for every production store (latest recheck passed at the recorded thread pin, all G1 parts covered, no '
        'incident record)'))
    gt['validation_looks'] = dict(gt['validation_looks'], P2=(
        'one look: the single v5 P2 look after T2.01-T2.11 (next-step 16); the G-Compose merge check is '
        'calibration-only and is not a look'))
    return gt


def build(changelog):
    v4 = json.loads(V4.read_text(encoding='utf-8'))
    if not (v4['frozen'] and v4['rules_sha256'] == V4_HASH and rules_hash_v4(v4) == V4_HASH):
        raise SystemExit('acceptance-v4.json is not the frozen v4 this builder supersedes')
    doc = dict(schema='acceptance-v5', status='proposed', frozen=False,
               supersedes=dict(schema=v4['schema'], rules_sha256=v4['rules_sha256'], frozen_utc=v4['frozen_utc']))
    for k in HASHED_V4:
        doc[k] = copy.deepcopy(v4[k])
    doc['core'] = dict(doc['core'], simulated_rows=(
        'production G-Compose ongoing mix WITHOUT G1: G1 is event-only (owner 2026-11-30) and is excluded from the '
        'ongoing realism rules'))
    doc['pending'].pop('ssvep', None)
    doc['evoked'] = evoked_v5(v4['evoked'])
    doc['event'] = event_block()
    doc['gates'] = gates_v5(v4['gates'])
    doc['p1_reference'] = p1_reference()
    doc['report_only'] = list(doc['report_only']) + [
        'P3 watch: GigaDB eig_2to5_share (fails at looks 3 and 4; reports/wp1/p3_watch.md)',
        'P3 watch: evoked baseline-ratio width (look 4: 3.08 [2.84, 3.27]; reports/wp1/p3_watch.md)',
        'C2ST feature weights and per-feature differences (wp1.c2st_features)']
    doc['changelog'] = changelog
    return doc


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--changelog', type=Path, required=True)
    parser.add_argument('--freeze', action='store_true')
    args = parser.parse_args(argv)
    if V5.exists() and json.loads(V5.read_text(encoding='utf-8')).get('frozen'):
        raise SystemExit('acceptance-v5.json is frozen; it is never rewritten')
    doc = build(json.loads(args.changelog.read_text(encoding='utf-8')))
    if args.freeze:
        doc.update(status='frozen', frozen=True,
                   frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))
    doc['rules_sha256'] = rules_hash(doc)
    doc['rules_sha256_definition'] = (f'sha256 of json.dumps({{{", ".join(HASHED)}}}, sort_keys=True, '
                                      'separators=(",", ":"))')
    V5.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding='utf-8')
    print(doc['status'], doc['rules_sha256'])


if __name__ == '__main__':
    main()
