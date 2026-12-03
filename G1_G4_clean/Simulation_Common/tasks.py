"""Task paths with roles (T1.03 single-trial event, T1.04 ongoing). Contract: docs/contracts.md §1, §3.

ongoing  target = all simulated brain activity (every source component is target_source); the only additions
         are instrument noise (tasks.yaml) and the artifact residual (T1.06, Simulation_Common/artifact_residual.py).
         No measured donor can enter (roles.ALLOWED_ROLES).
event    target = event sources; interference is one branch per sample:
           simulated_brain  brain nuisance through A_true + instrument noise, BNR drawn
           measured_donor   a calibration-split recording of the view subject + instrument noise; only the
                            donor/added-noise ratio is reported (no BNR)
           none             instrument noise only
         The summed interference is scaled to the drawn SNR with the contract window (clean target, q = 0.95,
         within support), so cross terms between interference components are inside the definition. Requested
         and realized values are both recorded.
Baseline (T1.05, optional): `baseline_sources` are the generator's paired baseline source components (see
Simulation_Common/baseline.py for the pairings); every sensor-domain mechanism of the window gets a fresh draw of
the same process with the same gain. All baseline draws use `baseline_rng`, so the window is identical with or
without a baseline. `covariance` (an estimator name) also derives C from the baseline.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from wp0 import contract as C

from .roles import Component, SampleV2, condition_inputs

TASKS_CONFIG = Path(__file__).with_name('tasks.yaml')
ESI_ROOT = Path(__file__).resolve().parents[3]
DONOR_DIR = ESI_ROOT / 'Dataset' / 'RealEEG' / 'donor_bank'


@lru_cache(maxsize=4)
def tasks_config(path=str(TASKS_CONFIG)):
    cfg = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if cfg.get('schema') != 'esi-tasks-v1':
        raise ValueError('unsupported tasks config')
    return cfg


def white(shape, rng):
    x = rng.normal(size=shape)
    return x - x.mean(0, keepdims=True)


def coloured(shape, rng, exponent, sfreq=128.0, low_hz=0.5):
    """Channel-independent noise with power spectrum ∝ f^-exponent (0 = white), average-referenced."""
    x = rng.normal(size=shape)
    if exponent:
        f = np.fft.rfftfreq(shape[-1], 1 / sfreq)
        amp = np.maximum(f, low_hz) ** (-exponent / 2.0)
        amp[0] = 0.0
        x = np.fft.irfft(np.fft.rfft(x, axis=-1) * amp, n=shape[-1], axis=-1)
    return x - x.mean(0, keepdims=True)


def scale_to(x, power, reference_power, rel_db):
    """Gain so that power(gain·x) = reference_power · 10^(rel_db/10)."""
    return float(np.sqrt(reference_power * 10 ** (rel_db / 10) / power)) if power > 0 else 0.0


class DonorBank:
    """Good 2 s windows of calibration-split subjects only (cleaned, 1-45 Hz, average reference)."""

    def __init__(self, dataset, directory=DONOR_DIR):
        from stats.real import split_of
        path = Path(directory) / f'{dataset}.npz'
        with np.load(path) as z:
            self.windows = {k: z[k] for k in z.files}
        bad = [s for s in self.windows if split_of(dataset, s) != 'calibration']
        if bad:
            raise PermissionError(f'donor bank {dataset} holds non-calibration subjects: {bad[:3]}')
        self.dataset = dataset

    def draw(self, subject, rng):
        bank = self.windows[subject]
        k = int(rng.integers(len(bank)))
        return np.asarray(bank[k], np.float64), f'{self.dataset}:{subject}:w{k}'


def draw_other(bank, subject, rng, exclude):
    """A window of the same subject other than record `exclude` (the baseline never reuses the window's record)."""
    if len(bank.windows[subject]) < 2:
        raise ValueError(f'{bank.dataset}:{subject} has one window; a distinct baseline window is impossible')
    while True:
        x, record = bank.draw(subject, rng)
        if record != exclude:
            return x, record


def baseline_sensor_component(c, rng, view, donor_bank=None, artifact_bank=None):
    """Baseline counterpart of a window sensor component: a fresh draw of the same process with the same gain."""
    from .baseline import fresh_like
    if c.role == 'instrument_noise':
        if c.component_id == 'instrument_white':
            return fresh_like(c, white(c.data.shape, rng), rng)
        if c.component_id.startswith('instrument_powerlaw_'):
            return fresh_like(c, coloured(c.data.shape, rng, float(c.requested['exponent'])), rng)
    elif c.role in ('measured_sensor_nuisance', 'artifact_residual'):
        bank = donor_bank if c.role == 'measured_sensor_nuisance' else artifact_bank
        x, record = draw_other(bank, view['subject'], rng, c.parent_record_id)
        return fresh_like(c, x - x.mean(0, keepdims=True), rng, record=record)
    raise ValueError(f'no baseline rule for sensor component {c.component_id} ({c.role})')


def _attach_baseline(s, view, sources, rng, *, pairing, donor_bank=None, artifact_bank=None, covariance=None):
    from . import baseline as B
    comps = list(sources) + [baseline_sensor_component(c, rng, view, donor_bank, artifact_bank)
                             for c in s.components if c.domain == 'sensor']
    g1 = pairing == 'g1_joint_background'
    intervals = None if pairing in B.INDEPENDENT else B.G1_INTERVALS if g1 else B.SIBLING_INTERVALS
    B.attach_baseline(s, comps, view['A'], intervals=intervals, pairing=pairing,
                      guard_waiver=B.G1_GUARD_WAIVER if g1 else None)
    if covariance:
        B.attach_covariance(s, covariance)
    return s


def _sample(task, components, *, view, sample_id, split, ancestors, index, extra):
    s = SampleV2(sample_id=sample_id, task_type=task, condition_inputs=condition_inputs(task, view['montage']),
                 observation_view_id=view['view_id'], projection_id=view['view_id'], split=split,
                 ancestors=ancestors, units=dict(source='relative', sensor='projected_relative_model_units'),
                 sampling=dict(sfreq_hz=128, window_s=2.0), preprocessing_id=view.get('profile', task),
                 requested_index=index, resolved_index=index, components=components, extra=extra)
    s.assemble(view['A'])
    return s


def ongoing(source_components, *, view, rng, sample_id, split, ancestors, index, version, cfg=None, artifact_bank=None,
            artifact_rng=None, baseline_sources=None, baseline_rng=None, baseline_pairing='sibling_realization',
            covariance=None):
    """All source components become target_source; instrument noise is added at the configured level, and an
    artifact residual (T1.06) with the configured probability when a bank is given. `artifact_rng` (optional) is a
    separate stream for the artifact draw, so runs with and without it stay paired."""
    full = cfg or tasks_config()
    cfg = full['ongoing']
    A = view['A']
    comps = []
    for c in source_components:
        c.role = 'target_source'
        comps.append(c)
    target = A @ np.sum([c.gain * c.data for c in comps], axis=0)
    rel = cfg['instrument_noise_rel_db']
    if isinstance(rel, dict):
        raise ValueError('instrument_noise_rel_db must be one range for every montage: the training prior may not '
                         'condition on the recording system (T1.08 round 3 design rule)')
    rel_db = float(rng.uniform(*rel)) if isinstance(rel, (list, tuple)) else float(rel)
    exponent = float(cfg.get('instrument_noise_exponent', 0.0))
    noise = coloured(target.shape, rng, exponent)
    gain = scale_to(noise, C.power(noise), C.power(target), rel_db)
    kind = 'white' if exponent == 0 else f'powerlaw_{exponent:g}'
    comps.append(Component(f'instrument_{kind}', 'instrument_noise', 'sensor', noise, version, f'{sample_id}:sensor',
                           int(rng.integers(2 ** 31)), 'projected_relative_model_units', 'none', gain=gain,
                           requested=dict(rel_db=rel_db, exponent=exponent),
                           applied=dict(rel_db=C.db(C.power(gain * noise) / C.power(target)))))
    params = dict(instrument_noise_rel_db=rel_db, instrument_noise_exponent=exponent)
    if full.get('artifact_residual'):
        from . import artifact_residual
        art, art_params = artifact_residual.draw(full['artifact_residual'], view, artifact_rng or rng, artifact_bank,
                                                 C.power(target), version=version, sample_id=sample_id)
        params.update(art_params)
        if art is not None:
            comps.append(art)
    s = _sample('ongoing', comps, view=view, sample_id=sample_id, split=split, ancestors=ancestors, index=index,
                extra=dict(task_params=params))
    if baseline_sources is not None:
        for c in baseline_sources:
            c.role = 'target_source'
        _attach_baseline(s, view, baseline_sources, baseline_rng, pairing=baseline_pairing,
                         artifact_bank=artifact_bank, covariance=covariance)
    return s


def event(target_components, nuisance_components, *, view, rng, sample_id, split, ancestors, index, version,
          donor_bank=None, cfg=None, branch=None, artifact_bank=None, artifact_rng=None, baseline_nuisance=None,
          baseline_rng=None, baseline_pairing='sibling_realization', covariance=None):
    """Event target + one interference branch scaled to the drawn SNR (contract definition). An artifact residual
    (T1.06) joins the interference before the common gain, so the contract SNR includes it."""
    full = cfg or tasks_config()
    cfg = full['event']
    A = view['A']
    for c in target_components:
        c.role = 'target_source'
    target = A @ np.sum([c.gain * c.data for c in target_components], axis=0)
    window = C.power_window(target, cfg['window_quantile'])
    probs = cfg['interference']
    names = list(probs)
    if branch is None:
        branch = names[int(rng.choice(len(names), p=np.array([probs[n] for n in names], float)))]
    if branch == 'simulated_brain' and not nuisance_components:
        branch = 'measured_sensor_donor' if donor_bank is not None else 'none'
    snr_req = float(rng.uniform(*cfg['snr_db']))
    comps = list(target_components)
    params = dict(branch=branch, snr_db_requested=snr_req)
    inst = white(target.shape, rng)
    if branch == 'simulated_brain':
        for c in nuisance_components:
            c.role = 'simulated_brain_nuisance'
        brain = A @ np.sum([c.gain * c.data for c in nuisance_components], axis=0)
        bnr = float(rng.uniform(*cfg['bnr_db']))
        g_inst = scale_to(inst, C.power(inst), C.power(brain), -bnr)
        parts = dict(brain=brain, instrument=g_inst * inst)
        params['bnr_db_requested'] = bnr
        comps += nuisance_components
    elif branch == 'measured_sensor_donor':
        donor, donor_id = donor_bank.draw(view['subject'], rng)
        donor = donor - donor.mean(0, keepdims=True)
        ratio = float(rng.uniform(*cfg['donor_to_added_db']))
        g_inst = scale_to(inst, C.power(inst), C.power(donor), -ratio)
        parts = dict(donor=donor, instrument=g_inst * inst)
        params.update(donor_to_added_db_requested=ratio, donor_record=donor_id)
        comps.append(Component('donor', 'measured_sensor_nuisance', 'sensor', donor, 'real:' + donor_bank.dataset,
                               donor_id, 0, 'uV', 'none', preprocessing_id=view.get('profile', 'event')))
    else:
        g_inst = 1.0
        parts = dict(instrument=inst)
    if full.get('artifact_residual'):
        from . import artifact_residual
        interference = sum(parts.values())
        art, art_params = artifact_residual.draw(full['artifact_residual'], view, artifact_rng or rng, artifact_bank,
                                                 C.power(interference), version=version, sample_id=sample_id)
        params.update(art_params)
        if art is not None:
            comps.append(art)
            parts['artifact'] = art.gain * art.data
    total = sum(parts.values())
    k = scale_to(total, C.power(total, window), C.power(target, window), -snr_req)   # common interference gain
    for c in comps[len(target_components):]:
        c.gain *= k
    comps.append(Component('instrument_white', 'instrument_noise', 'sensor', inst, version, f'{sample_id}:sensor',
                           int(rng.integers(2 ** 31)), 'projected_relative_model_units', 'none', gain=g_inst * k))
    scaled = {n: k * v for n, v in parts.items()}
    report = C.snr_report(target, scaled, quantile=cfg['window_quantile'], window=window)
    params['snr_db_realized'] = report['snr_db']
    if branch == 'simulated_brain':
        params['bnr_db_realized'] = C.bnr_db(scaled['brain'], scaled['instrument'])
    if branch == 'measured_sensor_donor':
        params['donor_to_added_db_realized'] = C.db(C.power(scaled['donor']) / C.power(scaled['instrument']))
    s = _sample('event', comps, view=view, sample_id=sample_id, split=split, ancestors=ancestors, index=index,
                extra=dict(task_params=params, snr=report))
    if baseline_rng is not None:
        sources = []
        if branch == 'simulated_brain':                  # the brain nuisance of the window, same gains
            gains = {c.component_id: c.gain for c in nuisance_components}
            for c in baseline_nuisance or ():
                c.role, c.gain = 'simulated_brain_nuisance', gains[c.component_id]
                sources.append(c)
        _attach_baseline(s, view, sources, baseline_rng, pairing=baseline_pairing, donor_bank=donor_bank,
                         artifact_bank=artifact_bank, covariance=covariance)
    return s
