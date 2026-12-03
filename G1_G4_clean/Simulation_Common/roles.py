"""Component roles and sample schema v2 (T1.01; contract: docs/contracts.md §1, docs/sample_schema_v2.yaml).

Every component of a sample carries exactly one role and its provenance. Only `target_source` components are
returned by `loss_target`, the single accessor training code may use for the regression target. Closure
(Σ components == stored sensor) is checked on assembly.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from wp0.contract import ALLOWED_ROLES, ROLES, TASKS

SCHEMA = 'esi-sample-v2'
SOURCE_ROLES = ('target_source', 'simulated_brain_nuisance')
SENSOR_ROLES = ('measured_sensor_nuisance', 'instrument_noise', 'artifact_residual')
REQUIRED = ('component_id', 'role', 'domain', 'generator_version', 'parent_record_id', 'seed', 'units',
            'projection_id', 'gain', 'preprocessing_id')
CLOSURE_RTOL = 1e-6


class RoleError(ValueError):
    pass


@dataclass
class Component:
    component_id: str
    role: str
    domain: str                       # 'source' (vertices × time) or 'sensor' (channels × time)
    data: np.ndarray
    generator_version: str
    parent_record_id: str
    seed: int
    units: str
    projection_id: str                # observation view for source components, 'none' for sensor components
    gain: float = 1.0
    preprocessing_id: str = 'none'
    requested: dict = field(default_factory=dict)
    applied: dict = field(default_factory=dict)

    def validate(self):
        if self.role not in ROLES:
            raise RoleError(f'{self.component_id}: unknown role {self.role!r}')
        expected = 'source' if self.role in SOURCE_ROLES else 'sensor'
        if self.domain != expected:
            raise RoleError(f'{self.component_id}: role {self.role} lives in the {expected} domain, not {self.domain}')
        if self.domain == 'sensor' and self.projection_id != 'none':
            raise RoleError(f'{self.component_id}: sensor components never pass through a leadfield')
        if self.domain == 'source' and self.projection_id in ('', 'none'):
            raise RoleError(f'{self.component_id}: source components need the projection they were observed with')
        for key in REQUIRED:
            value = getattr(self, key)
            if value is None or (isinstance(value, str) and not value):
                raise RoleError(f'{self.component_id}: missing {key}')
        if self.data.ndim != 2:
            raise RoleError(f'{self.component_id}: data must be 2-D')
        return self

    def metadata(self):
        out = asdict(self)
        out.pop('data')
        out['shape'] = list(self.data.shape)
        return out


@dataclass
class SampleV2:
    sample_id: str
    task_type: str
    condition_inputs: dict
    observation_view_id: str
    projection_id: str
    split: str
    ancestors: dict
    units: dict
    sampling: dict
    preprocessing_id: str
    requested_index: int
    resolved_index: int
    components: list
    sensor: np.ndarray | None = None              # stored sum; set by `assemble`
    extra: dict = field(default_factory=dict)     # snr report, labels, etc.

    # ------------------------------------------------------------------ checks
    def validate(self):
        if self.task_type not in TASKS:
            raise RoleError(f'unknown task {self.task_type!r}')
        if self.resolved_index != self.requested_index:
            raise RoleError('silent substitution: resolved_index differs from requested_index')
        if set(self.condition_inputs) != {'task_type', 'log_n_trials', 'montage'}:
            raise RoleError('condition_inputs must hold task_type, log_n_trials, montage')
        if self.condition_inputs['task_type'] != self.task_type:
            raise RoleError('condition_inputs.task_type differs from task_type')
        ids = [c.component_id for c in self.components]
        if len(ids) != len(set(ids)):
            raise RoleError('duplicate component_id')
        for c in self.components:
            c.validate()
            if c.role not in ALLOWED_ROLES[self.task_type]:
                raise RoleError(f'{c.component_id}: role {c.role} is not allowed in {self.task_type}')
            if c.domain == 'source' and c.projection_id != self.projection_id:
                raise RoleError(f'{c.component_id}: projected with {c.projection_id}, sample uses {self.projection_id}')
        if not any(c.role == 'target_source' for c in self.components):
            raise RoleError('a sample needs at least one target_source component')
        return self

    # ------------------------------------------------------------------ views
    def by_role(self, role):
        return [c for c in self.components if c.role == role]

    def sensor_component(self, c, leadfield):
        return leadfield @ (c.gain * c.data) if c.domain == 'source' else c.gain * c.data

    def assemble(self, leadfield):
        """Sum every component at the sensors and store it; closure is checked against a re-sum."""
        self.validate()
        parts = [self.sensor_component(c, leadfield) for c in self.components]
        self.sensor = np.sum(parts, axis=0)
        check_closure(self, leadfield)
        return self.sensor

    def metadata(self):
        out = {k: v for k, v in asdict(self).items() if k not in ('components', 'sensor', 'extra')}
        out['schema'] = SCHEMA
        out['components'] = [c.metadata() for c in self.components]
        out.update(self.extra)
        return out


def loss_target(sample: SampleV2) -> np.ndarray:
    """The regression target: Σ gain·data over `target_source` components only. Nothing else enters the loss."""
    targets = sample.by_role('target_source')
    if not targets:
        raise RoleError('no target_source component')
    return np.sum([c.gain * c.data for c in targets], axis=0)


def nuisance_source(sample: SampleV2) -> np.ndarray | None:
    """Source truth of simulated brain nuisance; diagnostic only (never a loss target)."""
    parts = [c.gain * c.data for c in sample.by_role('simulated_brain_nuisance')]
    return np.sum(parts, axis=0) if parts else None


def check_closure(sample: SampleV2, leadfield, rtol=CLOSURE_RTOL):
    parts = np.sum([sample.sensor_component(c, leadfield) for c in sample.components], axis=0)
    scale = max(float(np.max(np.abs(parts))), 1e-300)
    # Non-finite values must fail: with NaN, `err > rtol` is False and the check would pass (2026-12-01: rare
    # overflow-to-NaN samples seen in P2 calibration runs, reports/wp2/t206_sampling.md)
    if not (np.isfinite(sample.sensor).all() and np.isfinite(parts).all()):
        raise RoleError('non-finite sensor data or component projection')
    err = float(np.max(np.abs(parts - sample.sensor))) / scale
    if not err <= rtol:
        raise RoleError(f'closure error {err:.2e} > {rtol:.0e}')
    return err


def condition_inputs(task_type: str, montage: str, n_trials: int | None = None) -> dict[str, Any]:
    return dict(task_type=task_type, log_n_trials=float(np.log(n_trials)) if n_trials else 0.0, montage=montage)
