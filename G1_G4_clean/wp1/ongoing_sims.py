"""Ongoing-task samples through the schema-v2 role layer (T1.04), for T1.08 calibration and the P1 gate.

Per plan section 3.2 and T0.12/T0.13:
  target      every simulated brain component (G-Compose background + local + residual, or G1 total)
  noise       channel-independent instrument noise at the level set in Simulation_Common/tasks.yaml
              (one range for every montage) and the artifact residual (T1.06, view subject's leak-checked
              ICA-removed components, calibration bank); no donor
  foreground  ongoing content only: G-Compose slots from G3/G4 (G2 spikes are event content); G1 recipes whose
              waveforms contain no event family (erp, spike, gaussian_pulse) and no event-locked ERSP
Each sample is assembled as a SampleV2 per observation view (closure and role checks run on every one), then
filtered 1-45 Hz and summarized with the ongoing statistics. Output format matches wp0.baseline_sims, so
wp0.realism_v2 / wp0.baseline_v2_report read it unchanged.

    python -m wp1.ongoing_sims --n 1000 --out p1_ongoing [--background '{"temporal_alpha": [0.3, 1.8]}']
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import time
import traceback
import zlib
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
ESI_ROOT = CODE_ROOT.parents[1]
CACHE = ESI_ROOT / 'Dataset' / 'RealEEG' / 'stats_cache'
COMPOSE_FAMILIES = ('compose_full', 'compose_indep', 'background_only', 'local_only', 'sharp_background',
                    'irregular_local', 'inverted_scale')
ONGOING_SLOT_GENERATORS = ['G3', 'G4']
G1_EVENT_WAVEFORMS = {'erp', 'spike', 'gaussian_pulse', 'ersp'}
SEED = 2026
SFREQ = 128.0
VERSION = 'wp1-ongoing-v2'                # v2: artifact residual (T1.06)
_STATE = {}


def ongoing_overrides(background=None):
    """`background` overrides the G-Compose background block; an optional key `_background_to_local_db` sets
    composition.background_to_local_db (the ongoing local contrast, R_bl = background / local sensor power)."""
    over = {'slots': {'generators': list(ONGOING_SLOT_GENERATORS)}}
    if background:
        background = dict(background)
        r_bl = background.pop('_background_to_local_db', None)
        if background:
            over['background'] = background
        if r_bl is not None:
            over['composition'] = {'background_to_local_db': list(r_bl)}
    return over


def calibrated_background():
    """T1.08 defaults (Simulation_Common/background_field.yaml) in the override form used here."""
    import yaml
    cfg = yaml.safe_load((CODE_ROOT / 'Simulation_Common' / 'background_field.yaml').read_text(encoding='utf-8'))
    if cfg.get('schema') != 'esi-background-field-v1':
        raise ValueError('unsupported background_field config')
    ong = cfg['ongoing']
    if list(ong['slot_generators']) != ONGOING_SLOT_GENERATORS:
        raise ValueError('slot generators in background_field.yaml differ from the ongoing runner')
    return dict(ong['background'], _background_to_local_db=ong['composition']['background_to_local_db'])


def g1_ongoing_indices():
    path = CODE_ROOT / 'generated_simulation_dataset' / 'compose_cache' / 'G1_recipes' / 'recipes-00000.jsonl'
    out = []
    for k, line in enumerate(path.open(encoding='utf-8')):
        fams = {w[0] if isinstance(w, list) else str(w) for w in json.loads(line)['config']['waveform_params']}
        if not fams & G1_EVENT_WAVEFORMS:
            out.append(k)
    return out


def _init(datasets, background_json, view_split, noise_json='', artifact=True):
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    import mne
    mne.set_log_level('ERROR')
    from Simulation_Compose.compose import Composer
    from Simulation_Compose.config import load_config
    from stats.real import subjects
    _STATE['datasets'] = datasets
    _STATE['views'] = {d: subjects(d, splits=(view_split,)) for d in datasets}
    background = json.loads(background_json) if background_json else calibrated_background()
    _STATE['composer'] = Composer(load_config(overrides=ongoing_overrides(background)))
    _STATE['g1_eligible'] = g1_ongoing_indices()
    from Simulation_Common.tasks import tasks_config
    cfg = json.loads(json.dumps(tasks_config()))
    cfg['ongoing'].update(json.loads(noise_json) if noise_json else {})
    if artifact:
        from Simulation_Common.artifact_residual import ArtifactBank
        _STATE['artifact_banks'] = {d: ArtifactBank(d) for d in datasets}
    else:
        cfg.pop('artifact_residual', None)
        _STATE['artifact_banks'] = {}
    _STATE['tasks_cfg'] = cfg


def slot_cells(family, index):
    """T2.09: production-like stratified slots. Each family's indices form blocks of slots.stratify.block_size; the
    block plan (gain stratum x extent bin quotas) is made once per worker and block."""
    composer = _STATE['composer']
    st = composer.cfg['slots'].get('stratify')
    if not st:
        return None
    size = int(st['block_size'])
    block = index // size
    plans = _STATE.setdefault('slot_plans', {})
    if (family, block) not in plans:
        requests = [(i, family, None) for i in range(block * size, (block + 1) * size)]
        plans[(family, block)] = composer.plan_slots(SEED, requests, block)
    return plans[(family, block)].get(int(index))


def _sources(family, index):
    from Simulation_Common import adapters
    composer = _STATE['composer']
    parent = f'{family}:{SEED}:{index}'
    if family == 'G1':
        eligible = _STATE['g1_eligible']
        pick = eligible[int(np.random.default_rng([SEED, 1]).permutation(len(eligible))[index % len(eligible)])]
        sample = composer.g1[int(pick)]
        return (lambda view_id: adapters.g1_components(sample, 'ongoing', projection_id=view_id, version=VERSION,
                                                       parent=f'G1:recipe{pick}', seed=pick)), dict(recipe=int(pick))
    out = composer.generate(SEED, index, family=family, dense=True, slot_cells=slot_cells(family, index))
    params = out['record']['params']
    meta = dict(local_contrast_db=params.get('R_bl_db'), temporal_alpha=params.get('temporal_alpha'),
                alpha_present=params.get('alpha_present'))
    return (lambda view_id: adapters.compose_components(out, 'ongoing', projection_id=view_id, version=VERSION,
                                                        parent=parent, seed=index)), meta


def _bins(dataset, chans):
    from stats import ongoing
    from RealEEG import leadfield as lf
    key = (dataset, chans)
    if key not in _STATE.setdefault('bins', {}):
        with np.load(lf.LIBRARY / f'{dataset}.npz') as z:
            pos = dict(zip([str(c) for c in z['ch_names']], z['ch_pos_head']))
        _STATE['bins'][key] = ongoing.distance_bins(np.array([pos[c] for c in chans]))
    return _STATE['bins'][key]


def _job(job):
    family, index = job
    from Simulation_Common import tasks
    from stats import ongoing
    from wp0.sim_preprocess import bandpass, view_operator
    try:
        t0 = time.time()
        make, meta = _sources(family, index)
        rng = np.random.default_rng([SEED, index, zlib.crc32(family.encode())])
        rows = {}
        for d in _STATE['datasets']:
            subject = _STATE['views'][d][rng.integers(len(_STATE['views'][d]))]
            A, chans = view_operator(d, subject)
            view = dict(A=A, view_id=f'{d}:{subject}', montage=d, subject=subject, profile='ongoing')
            s = tasks.ongoing(make(view['view_id']), view=view, rng=rng, sample_id=f'{family}:{index}:{d}',
                              split='calibration', ancestors={'nmm_parent': [], 'subject_session': []}, index=index,
                              version=VERSION, cfg=_STATE['tasks_cfg'], artifact_bank=_STATE['artifact_banks'].get(d),
                              artifact_rng=np.random.default_rng([SEED, index, zlib.crc32(family.encode()),
                                                                  zlib.crc32(d.encode()), 6]))
            m = ongoing.window_measures(bandpass(s.sensor, 'ongoing'), SFREQ, _bins(d, chans))
            rows[d] = dict(subject_view=subject, stats=[m[k] for k in ongoing.STAT_NAMES],
                           roles=sorted({c.role for c in s.components}),
                           noise_rel_db=s.extra['task_params']['instrument_noise_rel_db'],
                           artifact=s.extra['task_params'].get('artifact_reason'),
                           artifact_rel_db=s.extra['task_params'].get('artifact_rel_db'))
        return dict(family=family, index=index, seconds=time.time() - t0, rows=rows, **meta)
    except Exception as error:
        return dict(family=family, index=index, error=f'{type(error).__name__}: {error}', trace=traceback.format_exc()[-800:])


def run(n, families, jobs, out, datasets=('gigadb', 'lemon', 'eegmmidb'), background=None, view_split='calibration',
        quiet=False, noise=None, artifact=True):
    from stats import ongoing
    target = CACHE / out
    target.mkdir(parents=True, exist_ok=True)
    from wp0.version_manifest import gcompose_provenance
    provenance = gcompose_provenance()             # G-Compose version used by this run (checked again at the end)
    work = [(f, i) for f in families for i in range(n)]
    results = []
    bg = json.dumps(background) if background else ''
    nz = json.dumps(noise) if noise else ''
    with cf.ProcessPoolExecutor(jobs, initializer=_init, initargs=(tuple(datasets), bg, view_split, nz, artifact)) as pool:
        for k, r in enumerate(pool.map(_job, work, chunksize=2)):
            results.append(r)
            if not quiet and ((k + 1) % 200 == 0 or k + 1 == len(work)):
                print(f'{out}: {k + 1}/{len(work)} errors {sum("error" in x for x in results)}', flush=True)
    if gcompose_provenance() != provenance:
        raise RuntimeError('G-Compose code, config or libraries changed during the run')
    doc = dict(stat_names=list(ongoing.STAT_NAMES), seed=SEED, version=VERSION, task='ongoing',
               g_compose=provenance,
               background_override=background if background else dict(calibrated_background(), source='background_field.yaml'),
               noise_override=noise, artifact_residual=artifact, slot_generators=ONGOING_SLOT_GENERATORS,
               g1_excluded_waveforms=sorted(G1_EVENT_WAVEFORMS), datasets=list(datasets), samples=results)
    (target / 'samples.json').write_text(json.dumps(doc, default=float), encoding='utf-8')
    errors = [r for r in results if 'error' in r]
    if errors and not quiet:
        print(errors[0]['error'], errors[0]['trace'][-400:])
    return doc


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=100)
    parser.add_argument('--jobs', type=int, default=12)
    parser.add_argument('--families', nargs='+', default=['G1', *COMPOSE_FAMILIES])
    parser.add_argument('--out', required=True)
    parser.add_argument('--background', default='', help='JSON overrides of the G-Compose background block')
    parser.add_argument('--noise', default='', help='JSON overrides of tasks.yaml ongoing block')
    parser.add_argument('--no-artifact', action='store_true', help='leave out the artifact residual (T1.06 comparison)')
    args = parser.parse_args(argv)
    run(args.n, args.families, args.jobs, args.out, background=json.loads(args.background) if args.background else None,
        noise=json.loads(args.noise) if args.noise else None, artifact=not args.no_artifact)


if __name__ == '__main__':
    main()
