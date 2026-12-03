"""T1.05: 2 s baseline per sample and the optional covariance derived from it (contract docs/contracts.md §4).

Baseline rules enforced here:
  * length: exactly `baseline_s · sfreq` samples, cut from a continuous realization (`split_continuous`); short
    segments are never tiled (a baseline equal to a repeated block of itself is rejected);
  * timing: the baseline ends at least `guard_s` before the window starts (filter settling time);
  * event: no target_source in the baseline; the baseline carries the same non-target mechanisms (role and
    component name) with the same gains as the window;
  * evoked_avg: the baseline is averaged over the same N trials as the window (`n_trials` must match);
  * ongoing: the baseline is the same process as the window and contains target activity; every window mechanism
    is present with the same gain.
Covariance (optional): derived from the baseline only, with covariance_role, estimation_source, estimator,
regularization and effective rank. Ongoing baselines contain target activity, so their C is `data`, never `noise`.
The simulator's known pure-interference covariance is `oracle_diagnostic` and is flagged not model-usable.

How the task paths obtain a baseline (T1.05, 2026-11-29). The stored 2 s windows are never changed: every baseline
draw uses its own random stream. Plan §4 allows "an independent event-free segment or an explicit interference-only
paired simulation"; the pairing actually used is recorded:
  sibling_realization   G-Compose: the same seed and index generated for 4.5 s. All drawn parameters equal the
                        window's (checked); the baseline is that realization's [0, 2] s, its guard and window are
                        discarded.
  g1_joint_background   G1, event task: the 2 s background segment G1 generates jointly with, and immediately before,
                        the window background (same field, same gain). It has no guard; the waiver is recorded because
                        no target activity is generated there and the segments are stored and filtered separately.
  fresh_realization     G1, ongoing task: G1 generates no foreground in its baseline segment, so the baseline is a fresh
                        realization of the same recipe in which only the waveform, background and sensor random streams
                        change (adapters.g1_fresh_realization checks that nothing else does). G1's ongoing content is
                        stationary, so an independent draw is a valid baseline. There is no shared time axis, hence no
                        guard. Recipes without a background are refused (owner, 2026-11-29).
  averaged_trials       evoked_avg: the same N-trial averaging applied to fresh trials of every residual and noise
                        mechanism of the window, with the same gains. PROTOCOL ASSUMPTION: this baseline stands for a
                        rest or inter-block segment, not for the trials' own pre-stimulus intervals, so the
                        stimulus-locked preceding-event overlap is left out. Wakeman-Henson's interstimulus interval
                        (SOA 3.0-3.4 s) is too short for a 2 s pre-stimulus segment per trial, so rest-like is the
                        realistic case. At deployment the user must supply N 2 s segments from rest or between blocks,
                        averaged like the trials; pre-stimulus intervals would contain the preceding-event response
                        and would not match what the model was trained with.
Sensor-domain mechanisms (instrument noise, donor, artifact residual) are fresh draws of the same process with
the same gain. Components locked to the target stimulus (`event_locked`, e.g. the preceding-event overlap) do not
occur in a segment away from the stimulus; they are excluded from the mechanism match and recorded.
"""
from __future__ import annotations

import numpy as np

from wp0 import contract as C

from .roles import Component, RoleError

BASELINE_S = 2.0
GUARD_S = 0.5                     # ≥ settling time of the 1-45 Hz profile filters at 128 Hz
ROLE_BY_TASK = {'ongoing': 'data', 'event': 'noise', 'evoked_avg': 'noise'}
ESTIMATORS = ('empirical', 'oas', 'shrinkage')


def split_continuous(data, sfreq, *, baseline_s=BASELINE_S, guard_s=GUARD_S, window_s=2.0):
    """Cut one continuous realization [baseline | guard | window] into (baseline, window, intervals in s)."""
    nb, ng, nw = (int(round(x * sfreq)) for x in (baseline_s, guard_s, window_s))
    data = np.asarray(data)
    if data.shape[-1] != nb + ng + nw:
        raise ValueError(f'continuous realization has {data.shape[-1]} samples, needs {nb + ng + nw}')
    return data[..., :nb], data[..., nb + ng:], dict(baseline=[0.0, nb / sfreq], window=[(nb + ng) / sfreq,
                                                                                      (nb + ng + nw) / sfreq])


def _tiled(x, min_period=8):
    """True when x (channels × time) is a repetition of a shorter block (looped short segment)."""
    n = x.shape[-1]
    for p in range(min_period, n // 2 + 1):
        if n % p == 0 and np.array_equal(x, np.tile(x[..., :p], n // p)):
            return True
    return False


PAIRINGS = ('continuous', 'sibling_realization', 'g1_joint_background', 'fresh_realization', 'averaged_trials')
INDEPENDENT = ('fresh_realization',)         # no shared time axis with the window: the guard does not apply


def attach_baseline(sample, components, leadfield, *, intervals, sfreq=128.0, baseline_s=BASELINE_S,
                    guard_s=GUARD_S, n_trials=None, pairing='continuous', guard_waiver=None, event_locked=()):
    """Validate the baseline components against the sample's task rules, assemble them, store in sample.extra.

    `guard_waiver` (a reason) skips the guard check; it is allowed only for the g1_joint_background pairing.
    `event_locked`: component ids of the window locked to the target stimulus (simulated_brain_nuisance only);
    they must be absent from the baseline. `intervals` is None for an independent realization (`INDEPENDENT`)."""
    task = sample.task_type
    nb = int(round(baseline_s * sfreq))
    if pairing not in PAIRINGS:
        raise RoleError(f'unknown baseline pairing {pairing!r}')
    if guard_waiver is not None and pairing != 'g1_joint_background':
        raise RoleError('a guard waiver is allowed only for the G1 joint background baseline')
    if (intervals is None) != (pairing in INDEPENDENT):
        raise RoleError('only an independent realization has no time axis shared with the window')
    gap = None if intervals is None else intervals['window'][0] - intervals['baseline'][1]
    if gap is not None and guard_waiver is None and gap < guard_s - 1e-9:
        raise RoleError(f'baseline ends {gap:.3f} s before the window; guard is {guard_s} s')
    for c in components:
        c.validate()
        if c.data.shape[-1] != nb:
            raise RoleError(f'baseline component {c.component_id}: {c.data.shape[-1]} samples, needs {nb}')
        if _tiled(c.data):
            raise RoleError(f'baseline component {c.component_id} is a looped short segment')
    locked = set(event_locked)
    for c in sample.components:
        if c.component_id in locked and c.role != 'simulated_brain_nuisance':
            raise RoleError(f'{c.component_id}: only simulated brain nuisance can be event-locked')
    if any(c.component_id in locked for c in components):
        raise RoleError('an event-locked component appears in the baseline')
    window_nt = {(c.role, c.component_id): c for c in sample.components
                 if c.role != 'target_source' and c.component_id not in locked}
    base_nt = {(c.role, c.component_id): c for c in components if c.role != 'target_source'}
    has_target = any(c.role == 'target_source' for c in components)
    if task in ('event', 'evoked_avg'):
        if has_target:
            raise RoleError(f'{task} baseline contains a target_source component')
    elif task == 'ongoing':
        if not has_target:
            raise RoleError('ongoing baseline must be the same process as the window (target activity present)')
        window_nt = {(c.role, c.component_id): c for c in sample.components}
        base_nt = {(c.role, c.component_id): c for c in components}
    if set(window_nt) != set(base_nt):
        raise RoleError(f'baseline mechanisms {sorted(base_nt)} differ from the window {sorted(window_nt)}')
    for key, c in base_nt.items():
        if not np.isclose(c.gain, window_nt[key].gain, rtol=1e-12):
            raise RoleError(f'baseline gain of {key} differs from the window')
    if task == 'evoked_avg':
        n_window = round(float(np.exp(sample.condition_inputs['log_n_trials'])))
        if n_trials is None or int(n_trials) != n_window:
            raise RoleError(f'evoked_avg baseline averaged over {n_trials} trials, window over {n_window}')
    sensor = np.sum([sample.sensor_component(c, leadfield) for c in components], axis=0)
    sample.extra['baseline'] = dict(sensor=sensor, interval_s=None if intervals is None else intervals['baseline'],
                                    window_interval_s=None if intervals is None else intervals['window'],
                                    guard_s=None if gap is None else float(gap), pairing=pairing,
                                    guard_waiver=guard_waiver, n_trials=n_trials, event_locked_excluded=sorted(locked),
                                    components=[c.metadata() for c in components])
    sample.sampling = dict(sample.sampling, baseline_s=baseline_s)
    return sensor


def _avg_ref_basis(n_ch):
    """Orthonormal basis of the average-reference subspace (n_ch × (n_ch − 1))."""
    q, _ = np.linalg.qr(np.eye(n_ch) - 1.0 / n_ch)
    return q[:, :n_ch - 1]


def derive_covariance(baseline_sensor, task_type, *, estimator='oas', shrinkage=None, estimation_source='baseline'):
    """C from the baseline segment (channels × time). Average-referenced data are rank n_ch − 1: the estimate is
    formed in that subspace and mapped back, so the structural rank deficiency is not regularized away."""
    if estimator not in ESTIMATORS:
        raise ValueError(f'estimator must be one of {ESTIMATORS}')
    x = np.asarray(baseline_sensor, np.float64)
    x = x - x.mean(1, keepdims=True)
    n_ch, n_t = x.shape
    Q = _avg_ref_basis(n_ch)
    y = Q.T @ (x - x.mean(0, keepdims=True))
    S = y @ y.T / n_t
    p = S.shape[0]
    mu = np.trace(S) / p
    if estimator == 'empirical':
        alpha = 0.0
    elif estimator == 'shrinkage':
        if shrinkage is None or not 0.0 <= shrinkage <= 1.0:
            raise ValueError('shrinkage estimator needs shrinkage in [0, 1]')
        alpha = float(shrinkage)
    else:                                                  # OAS (Chen et al. 2010)
        tr2, trs = np.trace(S @ S), np.trace(S) ** 2
        num = (1 - 2 / p) * tr2 + trs
        den = (n_t + 1 - 2 / p) * (tr2 - trs / p)
        alpha = 1.0 if den <= 0 else float(min(1.0, num / den))
    Sr = (1 - alpha) * S + alpha * mu * np.eye(p)
    cov = Q @ Sr @ Q.T
    return dict(matrix=cov, covariance_role=ROLE_BY_TASK[task_type], estimation_source=estimation_source,
                estimator=estimator, regularization=alpha, effective_rank=C.effective_rank(cov), dtype='float64',
                model_usable=True, n_samples=n_t)


def oracle_covariance(sample, leadfield):
    """Known pure-interference covariance of the window (all non-target components). Diagnostic only."""
    parts = [sample.sensor_component(c, leadfield) for c in sample.components if c.role != 'target_source']
    if not parts:
        raise RoleError('no interference components')
    x = np.sum(parts, axis=0).astype(np.float64)
    x = x - x.mean(1, keepdims=True)
    cov = x @ x.T / x.shape[1]
    return dict(matrix=cov, covariance_role='oracle_diagnostic', estimation_source='simulator interference (window)',
                estimator='empirical', regularization=0.0, effective_rank=C.effective_rank(cov), dtype='float64',
                model_usable=False, n_samples=x.shape[1])


def fresh_like(c: Component, data, rng, record=None) -> Component:
    """The window component's mechanism (id, role, domain, units, projection, gain) with a fresh realization."""
    return Component(c.component_id, c.role, c.domain, np.asarray(data, np.float64), c.generator_version,
                     record or c.parent_record_id + ':baseline', int(rng.integers(2 ** 31)), c.units, c.projection_id,
                     gain=c.gain, preprocessing_id=c.preprocessing_id, requested=dict(c.requested), applied={})


def baseline_noise_like(c: Component, rng, make_noise) -> Component:
    """A fresh draw of the same sensor-noise process with the same gain (instrument noise in the baseline)."""
    return fresh_like(c, make_noise(c.data.shape, rng), rng)


# Time axes of the two generator pairings (s). Sibling: [baseline | guard | discarded window] of a 4.5 s realization.
SIBLING_DURATION_S = BASELINE_S + GUARD_S + 2.0
SIBLING_INTERVALS = dict(baseline=[0.0, BASELINE_S], window=[BASELINE_S + GUARD_S, SIBLING_DURATION_S])
G1_INTERVALS = dict(baseline=[0.0, BASELINE_S], window=[BASELINE_S, BASELINE_S + 2.0])
G1_GUARD_WAIVER = ('G1 generates its 2 s baseline background jointly with and directly before the window background; '
                   'no target activity is generated in it, and baseline and window are stored and filtered as '
                   'separate segments, so no filter can carry the target into the baseline')


def attach_covariance(sample, estimator='oas', shrinkage=None):
    """C from the attached baseline (contract §4), stored in sample.extra['covariance']."""
    if 'baseline' not in sample.extra:
        raise RoleError('covariance needs an attached baseline')
    cov = derive_covariance(sample.extra['baseline']['sensor'], sample.task_type, estimator=estimator,
                            shrinkage=shrinkage, estimation_source=f'baseline ({sample.extra["baseline"]["pairing"]})')
    sample.extra['covariance'] = cov
    return cov
