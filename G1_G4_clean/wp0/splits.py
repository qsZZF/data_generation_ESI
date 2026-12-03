"""T0.04: dataset registry (datasets.yaml) and ancestor split (split_manifest.json).

Ancestors are assigned before anything is windowed or combined:

- real subjects (one session each; runs, blocks and windows inherit the subject): exact 50/25/25 per dataset,
  stratified by selection status (selected / excluded by QC / unusable / excluded a priori): subjects are
  shuffled within stratum (fixed seed), strata concatenated, and the pattern cal, val, cal, test is repeated;
- donor records (a subject's recording used as measured sensor nuisance): inherit the subject;
- NMM parent trajectories (G3 TVB runs, G4 bank draws) and spike segments (G2 legacy clips): assigned by a
  keyed hash of the ancestor id, so ids that do not exist yet get a fixed split too (`split_of`).

Localize-MI is a P4 benchmark: all its subjects are `test`; nothing here opens its data.

    python -m wp0.splits          # writes datasets.yaml and split_manifest.json in the code root
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

CODE_ROOT = Path(__file__).resolve().parents[1]
ESI_ROOT = CODE_ROOT.parents[1]
REAL = ESI_ROOT / 'Dataset' / 'RealEEG'
SEED = 20261124
FRACTIONS = dict(calibration=0.50, validation=0.25, test=0.25)
SPLITS = tuple(FRACTIONS)
DERIVATIVE = 'wp0_128hz'

# Subjects whose data were looked at one by one to make a preprocessing decision (RealEEG/README.md).
# Aggregate reviews (bridge-distance histograms, outlier z, ds000117 evoked ratios, the G-Compose 5.4
# prior-predictive check on all GigaDB subjects) touched every subject and are recorded separately.
TOUCHED = dict(
    gigadb=[],
    lemon=['sub-032301', 'sub-032385', 'sub-032419', 'sub-032492', 'sub-032474', 'sub-032371', 'sub-032427',
           'sub-032449'],
    eegmmidb=['sub-001', 'sub-002', 'sub-022', 'sub-077'],
    ssvep=['sub-01', 'sub-06', 'sub-09', 'sub-11', 'sub-17', 'sub-19', 'sub-25'],
    ds000117=['sub-01', 'sub-02', 'sub-07', 'sub-16'],
)
AGGREGATE_REVIEWS = [
    'bridge electrical-distance distributions and the 0.01 cut: all processed subjects of every dataset',
    'within-dataset outlier z (line noise, residual muscle, channel SD, removed ICs): all processed subjects',
    'ds000117 evoked GFP after/before ICA: all 16 subjects',
    'G-Compose 5.4 prior-predictive check (report only, no parameter changed): all 52 GigaDB subjects',
]

DATASETS = {
    'gigadb': dict(
        name='GigaDB resting EEG (Cho et al. 2017)', dir='GigaDB', raw='Dataset/GigaDB', task='ongoing',
        content='eyes-open rest', native_sfreq=512, n_eeg=64, layout='biosemi_64', reference='CMS/DRL, unreferenced',
        uses=['noise donor', 'ongoing yardstick', 'G4 rest calibration'], profile='ongoing',
        notes='values are BioSemi ADC counts; loader scales by 31.25 nV (inferred)'),
    'lemon': dict(
        name='MPI LEMON', dir='LEMON', raw='Dataset/RealEEG/LEMON/raw', task='ongoing',
        content='16 x 1 min blocks, eyes closed / open alternating', native_sfreq=2500, n_eeg=62, layout='lemon_62',
        reference='FCz (restored)', uses=['G4 rest calibration', 'eyes-open/closed alpha', 'block-to-block drift',
                                         'WP5 individual head (needs MRI, not downloaded)'],
        profile='ongoing', notes='digitized positions for 145 of 215 subjects (EEG_Localizer_BIDS_ID)'),
    'eegmmidb': dict(
        name='PhysioNet EEG Motor Movement/Imagery', dir='EEGMMIDB', raw='Dataset/RealEEG/EEGMMIDB/raw',
        task='event', content='baselines (eyes open, closed; ongoing) and executed/imagined fist and feet tasks',
        native_sfreq=160, n_eeg=64, layout='mmidb_64', reference='unreferenced (EDF)',
        uses=['G4 local ERD/ERS calibration', 'resting baseline (ongoing)'], profile='event_erd',
        notes='subjects 088, 089, 092, 100 excluded a priori (sampling rate / annotation timing)'),
    'ssvep': dict(
        name='Tsinghua SSVEP Benchmark (Wang et al. 2017)', dir='SSVEP_Benchmark', raw='Dataset/RealEEG/SSVEP_Benchmark/raw',
        task='event', content='40-target speller, 8-15.8 Hz, epochs -0.5..5.5 s', native_sfreq=250, n_eeg=64,
        layout='ssvep_64', reference='Cz (restored)', uses=['SSVEP generator', 'G4 periodic drive'],
        profile='event_ssvep', notes='distributed epoched and notched at 50 Hz; M1/M2 swapped in the .loc file'),
    'ds000117': dict(
        name='Wakeman-Henson multimodal faces (OpenNeuro ds000117)', dir='ds000117', raw='Dataset/RealEEG/ds000117/raw',
        task='evoked_avg', content='famous, unfamiliar, scrambled faces; ~300 trials per condition', native_sfreq=1100,
        n_eeg=70, layout='wakeman_70', reference='nose (re-referenced to average)',
        uses=['evoked yardstick: +/- average residual, baseline statistics, GFP, topography'], profile='evoked_avg',
        notes='MEG and T1w on disk but unused'),
}
LOCALIZE_MI = dict(
    name='Localize-MI (Mikulan et al. 2020)', path='Dataset/DBSData', task='evoked_avg', layout='localize_mi_256',
    content='intracerebral single-pulse stimulation with 256-channel HD-EEG; 7 subjects, 61 sessions',
    uses=['final localization benchmark (P4 only)'], profile='localize_mi', splits='all test; not opened before P4')
EXCLUDED_THIS_ROUND = ['FACED', 'ERP CORE', 'Tsinghua SSVEP BETA', 'TUH TUEV']


def _key(*parts):
    return int.from_bytes(hashlib.sha256('\0'.join(map(str, (SEED, *parts))).encode()).digest()[:8], 'big')


def split_of(kind, ancestor_id):
    """Split of a synthetic ancestor (nmm_parent, spike_segment) from a keyed hash; stable for unseen ids."""
    u = _key(kind, ancestor_id) / 2 ** 64
    return 'calibration' if u < 0.5 else 'validation' if u < 0.75 else 'test'


def _status(dataset):
    der = REAL / DATASETS[dataset]['dir'] / 'derivatives' / DERIVATIVE
    selection = json.loads((der / 'selection.json').read_text())
    status = {}
    for subject, info in selection['subjects'].items():
        status[subject] = 'selected' if info['passed'] else 'excluded_qc'
    for error in selection.get('errors', []):
        status[error['subject']] = 'unusable'
    if dataset == 'eegmmidb':
        for i in (88, 89, 92, 100):
            status[f'sub-{i:03d}'] = 'excluded_a_priori'
    return status, selection


def real_splits():
    out = {}
    for dataset in DATASETS:
        status, selection = _status(dataset)
        rng = np.random.default_rng(_key('real', dataset) % 2 ** 63)
        ordered = []
        for stratum in ('selected', 'excluded_qc', 'unusable', 'excluded_a_priori'):
            members = sorted(s for s, v in status.items() if v == stratum)
            ordered += [members[i] for i in rng.permutation(len(members))]
        # cal, val, cal, test repeated over the stratum-ordered list: exact 50/25/25 totals, balanced strata
        pattern = ('calibration', 'validation', 'calibration', 'test')
        assignment = {s: pattern[i % 4] for i, s in enumerate(ordered)}
        subjects = {s: dict(split=assignment[s], status=status[s]) for s in sorted(assignment)}
        tests = sorted(s for s, v in subjects.items() if v['split'] == 'test')
        touched = TOUCHED[dataset]
        per = {sp: dict(all=sum(v['split'] == sp for v in subjects.values()),
                        selected=sum(v['split'] == sp and v['status'] == 'selected' for v in subjects.values()))
               for sp in SPLITS}
        out[dataset] = dict(
            subjects=subjects, counts=per,
            test_list_sha256=hashlib.sha256('\n'.join(tests).encode()).hexdigest(),
            selection_json_sha256=hashlib.sha256(
                (REAL / DATASETS[dataset]['dir'] / 'derivatives' / DERIVATIVE / 'selection.json').read_bytes()).hexdigest(),
            touched_in_preprocessing={s: subjects.get(s, {}).get('split') for s in touched})
    return out


def synthetic_ancestors():
    lib = CODE_ROOT / 'generated_simulation_dataset' / 'compose_cache' / 'timecourses'
    out = {}
    for key, kind, field in (('G2', 'spike_segment', 'members'), ('G3', 'nmm_parent', 'labels'), ('G4', 'nmm_parent', 'labels')):
        meta = json.loads(str(np.load(lib / f'{key}.npz')['metadata_json']))
        ids = [f'{key}:{v}' for v in meta[field]]
        assign = {i: split_of(kind, i) for i in ids}
        out[f'compose_timecourses/{key}'] = dict(
            kind=kind, n=len(ids), counts={s: sum(v == s for v in assign.values()) for s in SPLITS}, ancestors=assign)
    return out


def g1_supports():
    """G1 recipes carry their own support-identity split (train/val/test); recorded, not reassigned."""
    path = CODE_ROOT / 'generated_simulation_dataset' / 'compose_cache' / 'G1_recipes' / 'dataset.json'
    manifest = json.loads(path.read_text())
    return dict(policy=manifest.get('split_policy'), support_counts=manifest.get('split_support_counts'),
                note='G1 splits hold out exact foreground supports, not real subjects; synthetic G1 samples have '
                     'no real ancestor. Real-noise donors would inherit the donor subject split.')


def registry(splits):
    out = dict(schema='datasets-v1', created_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
               sampling_hz=128, derivative=DERIVATIVE, derivative_root='Dataset/RealEEG/<dir>/derivatives/wp0_128hz',
               leadfield_library='Dataset/RealEEG/leadfields', datasets={}, localize_mi=LOCALIZE_MI,
               not_included_this_round=EXCLUDED_THIS_ROUND)
    for key, info in DATASETS.items():
        status, selection = _status(key)
        out['datasets'][key] = dict(
            **info,
            n_processed=selection['n_processed'], n_unusable=selection['n_errors'],
            n_selected=selection['n_selected'],
            n_excluded_a_priori=sum(v == 'excluded_a_priori' for v in status.values()),
            leadfield=f'Dataset/RealEEG/leadfields/{key}.npz',
            split_counts=splits[key]['counts'])
    return out


def main():
    splits = real_splits()
    manifest = dict(
        schema='split-manifest-v1', created_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
        seed=SEED, fractions=FRACTIONS,
        rule='ancestors are split first; windows, trials, donors and combinations inherit the ancestor split',
        real=splits, localize_mi=dict(split='test', note='P4 benchmark only'),
        synthetic=synthetic_ancestors(), synthetic_rule='split_of(kind, id): keyed SHA-256 of (seed, kind, id), '
                                                         'u < .5 calibration, < .75 validation, else test',
        g1_recipe_supports=g1_supports(),
        aggregate_reviews=AGGREGATE_REVIEWS,
        access_policy=dict(calibration='fitting, donors, G4 calibration, real-vs-real baselines',
                           validation='gates (acceptance rules)', test='not read before P4'))
    (CODE_ROOT / 'split_manifest.json').write_text(json.dumps(manifest, indent=1), encoding='utf-8')
    (CODE_ROOT / 'datasets.yaml').write_text(yaml.safe_dump(registry(splits), sort_keys=False, allow_unicode=True),
                                            encoding='utf-8')
    for key, v in splits.items():
        touched_test = [s for s, sp in v['touched_in_preprocessing'].items() if sp == 'test']
        print(f"{key}: {v['counts']}  touched in test: {touched_test}")
    for key, v in manifest['synthetic'].items():
        print(key, v['counts'])


if __name__ == '__main__':
    main()
