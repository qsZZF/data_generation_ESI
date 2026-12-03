"""G-Compose sample generation: x(t) = x_b(t) + sum_m d_m s_m(t) + r(t).

Each sample is fully determined by (global seed, sample index): every random
stream is ``default_rng([seed, index, stream])``, so results do not depend on
worker count or order. A family override (diagnostics only) is recorded.

The factored record (what is stored) defines the sample: factors are cast to
their storage dtype *before* the dense field is built, so reconstruction from
storage reproduces the generated dense source.
"""
from __future__ import annotations

import time

import numpy as np
from scipy import sparse

from .config import FAMILIES, config_hash, n_times
from .fields import (alpha_topography, draw_lbo_background, draw_voronoi_background, slow_modulation,
                     voronoi_assignment)
from .geometry import Geometry, average_reference
from .strata import eps_in_bin, extent_bin
from .slots import (FrequencyReference, anisotropic_footprint, copula_sigma, depth_strata, draw_centre,
                    gaussian_footprint, lobed_footprint)
from .timecourses import (TimecourseLibrary, band_phase, dominant_frequency, envelope, gabor, pac_measures,
                          unit_power)

STREAMS = dict(family=0, background=1, slots=2, coupling=3, composition=4, residual=5, sensor=6, g1=7, n_slots=8)
SLOT_FAMILIES = {'compose_full', 'compose_indep', 'local_only', 'sharp_background', 'irregular_local',
                 'inverted_scale'}
LBO_FAMILIES = {'compose_full', 'compose_indep', 'background_only', 'irregular_local', 'inverted_scale'}
COUPLED_FAMILIES = {'compose_full', 'inverted_scale', 'irregular_local'}


def stream(seed, index, name):
    return np.random.default_rng([int(seed), int(index), STREAMS[name]])


def stream_seed(seed, index, name):
    return int(np.random.SeedSequence([int(seed), int(index), STREAMS[name]]).generate_state(1)[0])


def residual_field(geometry, seed, std, n_t):
    out = np.zeros((geometry.n_vertices, n_t))
    out[geometry.cortex_index] = np.random.default_rng(seed).standard_normal((len(geometry.cortex_index), n_t)) * std
    return out


def averaging_matrix(geometry, level, exclude_medial_wall):
    """Unweighted child mean: rows = level-l vertices, columns = fs5 vertices."""
    parent = geometry.parents(level)
    keep = geometry.mask if exclude_medial_wall else np.ones(geometry.n_vertices, bool)
    n_parent = int(parent.max()) + 1
    columns = np.flatnonzero(keep)
    counts = np.bincount(parent[columns], minlength=n_parent).astype(float)
    weights = 1.0 / counts[parent[columns]]
    return sparse.csr_matrix((weights, (parent[columns], columns)), shape=(n_parent, geometry.n_vertices))


def row_space(gain, rtol):
    _, singular, right = np.linalg.svd(gain, full_matrices=False)
    rank = int(np.sum(singular > rtol * singular[0]))
    return right[:rank], singular


def rowspace_fraction(basis, field):
    energy = float(np.sum(field ** 2))
    return float(np.sum((basis @ field) ** 2) / energy) if energy > 0 else float('nan')


class G1RecipeRejected(RuntimeError):
    """The requested G1 recipe failed G1's own quality gate; the request fails (no silent substitution)."""


class Composer:
    """Holds geometry, leadfields, libraries and the G1 replay dataset."""

    def __init__(self, cfg, *, geometry=None, leadfields=None, library=None, load_g1=True):
        self.cfg = cfg
        self.config_hash = config_hash(cfg)
        self.geometry = geometry or Geometry(cfg['assets']['geometry_cache'])
        self.geometry.set_distance(cfg['geometry'].get('distance', 'dijkstra'), cfg['geometry'].get('heat_time_factor', 1.0))
        if leadfields is None:
            from Simulation_G2.g2_simulation_core import load_brainstorm_leadfield
            leadfields = {'eeg': load_brainstorm_leadfield(cfg['assets']['leadfield'], n_vertices=self.geometry.n_vertices)}
        self.raw_leadfields = {name: np.asarray(G, np.float64) for name, G in leadfields.items()}
        # Repository noise model is IID white + average reference, so the whitened gain is the
        # average-referenced gain (no separate noise covariance asset exists).
        self.leadfields = {name: average_reference(G) for name, G in self.raw_leadfields.items()}
        rtol = cfg['diagnostics']['rank_rtol']
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=int(cfg['reproducibility']['blas_threads'])):  # same rounding in every worker
            self.rowspaces = {name: row_space(G, rtol)[0] for name, G in self.leadfields.items()}
        self.srate = float(cfg['sampling']['srate_hz'])
        self.n_t = n_times(cfg)
        self.library = library or TimecourseLibrary(cfg['assets']['timecourse_cache_dir'],
                                                    cfg['slots']['generators'], self.srate)
        # gain strata (T2.09): equal-count strata of the EEG gain of the selected forward; 0 = smallest gain
        self.strata, self.strata_edges = depth_strata(self.geometry.depth('eeg_column_norm'), self.geometry.mask,
                                                      cfg['slots']['stratify']['gain_strata'])
        self.stratum_of = np.full(self.geometry.n_vertices, -1)
        for k, members in enumerate(self.strata):
            self.stratum_of[members] = k
        lab = cfg['labels']
        if lab['weighting'] != 'unweighted_mean':
            raise NotImplementedError('Only unweighted child means are implemented (open question 6)')
        self.averaging = {level: averaging_matrix(self.geometry, level, lab['exclude_medial_wall'])
                          for level in lab['levels']}
        self.shares = np.array([cfg['families'][name] for name in FAMILIES], float)
        self._g1 = None
        self._g1_simulator = None
        self.load_g1 = load_g1

    # ------------------------------------------------------------------ helpers
    @property
    def g1_simulator(self):
        if self._g1_simulator is None:
            from Simulation_G1.g1_simulation_core import G1SourceSimulator
            from Simulation_G2.g2_simulation_core import load_brainstorm_cortex
            cortex = load_brainstorm_cortex(self.cfg['assets']['cortex'])
            self._g1_simulator = G1SourceSimulator.from_brainstorm_cortex(self.raw_leadfields['eeg'], cortex)
            from Simulation_Common.g1_guard import install          # T1.11: integrity-checked residual operator
            install(self._g1_simulator)
        return self._g1_simulator

    @property
    def g1(self):
        if self._g1 is None:
            from Simulation_G1.training_recipes import RecipeDataset
            self._g1 = RecipeDataset(self.cfg['assets']['g1_recipes'], self.g1_simulator, split=None)
        return self._g1

    def family(self, seed, index):
        return FAMILIES[int(stream(seed, index, 'family').choice(len(FAMILIES), p=self.shares))]

    def _quantize(self, array, key):
        return np.asarray(array, dtype=self.cfg['storage'][key]).astype(np.float64)

    def labels(self, field):
        return {f'fs{level}': matrix @ field for level, matrix in self.averaging.items()}

    def sensor_power(self, field, modality='eeg'):
        return float(np.mean((self.leadfields[modality] @ field) ** 2))

    def cortex_power(self, field):
        return float(np.mean(field[self.geometry.mask] ** 2))

    # --------------------------------------------------------------- background
    def background_dense(self, record, erd=None):
        """Dense background (vertices x time) from its stored factors."""
        g, bg = self.geometry, record['background']
        if bg['kind'] == 'none':
            return np.zeros((g.n_vertices, self.n_t))
        if bg['kind'] == 'voronoi':
            assignment = voronoi_assignment(g, record['params']['voronoi_seeds'])
            dense = np.zeros((g.n_vertices, self.n_t))
            inside = assignment >= 0
            dense[inside] = bg['region_timecourses'].astype(np.float64)[assignment[inside]]
        else:
            dense = g.phi @ bg['coeff'].astype(np.float64)
            if 'alpha_coeff' in bg:
                topography = alpha_topography(g, bg['alpha_topography_coeff'].astype(np.float64))
                alpha = topography[:, None] * (g.phi @ bg['alpha_coeff'].astype(np.float64))
                if erd is not None:
                    alpha *= erd
                dense += alpha
        return dense * slow_modulation(record['params'], self.n_t, self.srate)[None, :] * bg['gain']

    def erd_field(self, record):
        coupling = record['params'].get('coupling', {})
        if not coupling.get('erd') or not record['slots']:
            return None
        factor = np.ones((self.geometry.n_vertices, self.n_t))
        for slot in record['slots']:
            index = slot['erd_indices']
            factor[index] *= 1.0 - coupling['erd_eta'] * slot['erd_weights'].astype(np.float64)[:, None] \
                * slot['envelope'].astype(np.float64)[None, :]
        return factor

    def _erd_realized(self, record, erd):
        """Applied ERD (T2.06): alpha power with / without the ERD factor over the union of the ERD footprints."""
        g, bg = self.geometry, record['background']
        idx = np.unique(np.concatenate([s['erd_indices'] for s in record['slots']]))
        topography = alpha_topography(g, bg['alpha_topography_coeff'].astype(np.float64))
        a = topography[idx, None] * (g.phi[idx] @ bg['alpha_coeff'].astype(np.float64))
        ratio = float(np.sum((a * erd[idx]) ** 2) / np.sum(a ** 2))
        return dict(erd_alpha_power_ratio_realized=ratio, erd_suppression_realized=1.0 - ratio,
                    erd_footprint_vertices=int(len(idx)))

    def local_dense(self, record):
        dense = np.zeros((self.geometry.n_vertices, self.n_t))
        for slot in record['slots']:
            dense[slot['indices']] += slot['weights'].astype(np.float64)[:, None] * \
                slot['timecourse'].astype(np.float64)[None, :]
        return dense

    def reconstruct(self, record):
        """Dense fs5 total source and components from a factored record."""
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=int(self.cfg['reproducibility']['blas_threads'])):
            return self._reconstruct(record)

    def _reconstruct(self, record):
        if record['family'] == 'G1':
            sample = self.g1[int(record['params']['g1_recipe_index'])]
            return dict(background=np.asarray(sample['source_background'], np.float64),
                        local=np.asarray(sample['source_foreground'], np.float64),
                        residual=np.zeros_like(sample['source_total'], dtype=np.float64),
                        total=np.asarray(sample['source_total'], np.float64))
        background = self.background_dense(record, self.erd_field(record))
        local = self.local_dense(record)
        res = record['residual']
        residual = (residual_field(self.geometry, res['seed'], res['std'], self.n_t)
                    if res['std'] > 0 else np.zeros_like(local))
        return dict(background=background, local=local, residual=residual, total=background + local + residual)

    # -------------------------------------------------------------------- slots
    def _slot_timecourse(self, rng):
        scfg = self.cfg['slots']
        available = self.library.available
        if available:
            name = available[int(rng.integers(len(available)))]
            balance = scfg['library_frequency_balancing']
            series, info = self.library.sample(name, rng, self.n_t, scfg['g2_embed_taper_fraction'],
                                               band_edges=balance['band_edges_hz'] if balance['enabled'] else None)
        else:
            series, info = gabor(rng, self.n_t, self.srate, scfg['gabor']['frequency_hz'], scfg['gabor']['duration_ms'])
        frequency = dominant_frequency(series, self.srate, scfg['dominant_frequency_band_hz'])
        return unit_power(series), frequency, info

    @property
    def frequency_reference(self):
        """Reference distribution of the slot dominant frequency for the sigma-frequency copula (T2.06): REF draws of
        `_slot_timecourse` with a fixed seed, so it follows the library and its frequency balancing."""
        if getattr(self, '_frequency_reference', None) is None:
            ref = self.cfg['slots']['sigma_frequency_joint']['frequency_reference']
            rng = np.random.default_rng(int(ref['seed']))
            self._frequency_reference = FrequencyReference([self._slot_timecourse(rng)[1] for _ in range(int(ref['n']))])
        return self._frequency_reference

    def slot_count(self, rng, family, min_slots=None):
        """M from the explicit categorical on 0..len-1 (T2.06); a family with a minimum, or a request with `min_slots`
        (event tasks need a local slot as target), draws from M | M >= min."""
        ncfg = self.cfg['slots']['n_slots']
        p = np.asarray(ncfg['probabilities'], float)
        low = max(int(ncfg.get('conditional_min', {}).get(family, 0)), int(min_slots or 0))
        p = np.where(np.arange(len(p)) >= low, p, 0.0)
        return int(rng.choice(len(p), p=p / p.sum())), low

    def plan_slots(self, seed, requests, block):
        """T2.09: stratified cells for one block. ``requests`` lists (index, family, min_slots) for every sample of the
        block in order; returns {index: [(gain_stratum, extent_bin), ...]} with exact per-cell quotas over the block.
        The slot count of each sample comes from its own 'n_slots' stream, so the plan matches what generate draws."""
        from .strata import block_rng, plan_cells
        st = self.cfg['slots']['stratify']
        counts = [self.slot_count(stream(seed, i, 'n_slots'), fam, ms)[0] if fam in SLOT_FAMILIES else 0
                  for i, fam, ms in requests]
        cells = plan_cells(counts, int(st['gain_strata']), int(st['extent_bins']), block_rng(seed, block))
        return {int(i): c for (i, _, _), c in zip(requests, cells)}

    def draw_slots(self, rng, family, min_slots=None, count_rng=None, cells=None):
        cfg, scfg, g = self.cfg, self.cfg['slots'], self.geometry
        count, low = self.slot_count(count_rng if count_rng is not None else rng, family, min_slots)
        st = scfg['stratify']
        if cells is not None and len(cells) != count:
            raise ValueError(f'slot plan has {len(cells)} cells for {count} slots')
        joint = scfg['sigma_frequency_joint']
        if joint['kind'] != 'gaussian_copula':
            raise ValueError(f"unknown sigma_frequency_joint kind {joint['kind']}")
        if family == 'inverted_scale':
            scale_coupled = True
        else:
            scale_coupled = bool(rng.random() < joint['probability'])
        slots = []
        for k in range(count):
            if cells is None:
                centre, stratum = draw_centre(rng, self.strata)
                eps, planned = float(rng.standard_normal()), None
            else:                                                       # T2.09: planned gain stratum and extent bin
                stratum, planned = cells[k]
                centre = int(rng.choice(self.strata[stratum]))
                eps = eps_in_bin(rng, planned, int(st['extent_bins']))
            sigma0, _ = copula_sigma(eps, 0.5, 0.0, scfg['sigma_mm'])     # the uncoupled draw (rho = 0)
            series, frequency, info = self._slot_timecourse(rng)
            slot = dict(centre=centre, gain_stratum=stratum, extent_bin_planned=planned, sigma0_mm=sigma0,
                        sigma_eps=eps, dominant_hz=frequency, source=info,
                        gain=float(g.depth('eeg_column_norm')[centre]), depth_sulc=float(g.data['sulc'][centre]))
            if scale_coupled:
                rho = float(rng.uniform(*(joint['inverted_rho'] if family == 'inverted_scale' else joint['rho'])))
                v = float(rng.random())
                u_f = self.frequency_reference.u(frequency, v)
                sigma, u_s = copula_sigma(eps, u_f, rho, scfg['sigma_mm'])
                slot.update(rho=rho, freq_v=v, freq_u=u_f, sigma_u=u_s)
            else:
                sigma, slot['rho'] = sigma0, None
            slot['sigma_mm'] = sigma
            slot['extent_bin'] = extent_bin(sigma, scfg['sigma_mm'], int(st['extent_bins']))
            sign = 1.0 if rng.random() < scfg['sign_probability_positive'] else -1.0
            shape = dict(kind='gaussian')
            if family == 'irregular_local':
                irr = scfg['irregular']
                if rng.random() < irr['anisotropic_probability']:
                    index, weight, extra = anisotropic_footprint(g, centre, sigma, scfg['truncate_sigma'],
                                                                 rng.uniform(*irr['elongation']), rng)
                    shape = dict(kind='anisotropic', **extra)
                else:
                    n_lobes = int(rng.integers(irr['n_lobes'][0], irr['n_lobes'][1] + 1))
                    index, weight, extra = lobed_footprint(g, centre, sigma, scfg['truncate_sigma'], n_lobes,
                                                           irr['lobe_offset_sigma'], rng)
                    shape = dict(kind='lobes', **extra)
            else:
                index, weight = gaussian_footprint(g, centre, sigma, scfg['truncate_sigma'])
            slot.update(sign=sign, shape=shape, indices=index.astype(np.int32), weights=sign * weight,
                        timecourse=series)
            slots.append(slot)
        return slots, dict(n_slots=count, n_slots_min=low, scale_frequency_coupling=scale_coupled,
                           slots_stratified=cells is not None)

    # ------------------------------------------------------------------- sample
    def generate(self, seed, index, *, family=None, dense=False, min_slots=None, slot_cells=None):
        """Return ``dict(record=..., dense=...)``; ``dense`` holds float64 components when requested.

        BLAS rounding depends on the thread count, so generation runs with a fixed number of BLAS
        threads (YAML ``reproducibility.blas_threads``); results are then identical in any worker.
        """
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=int(self.cfg['reproducibility']['blas_threads'])):
            return self._generate(seed, index, family, dense, min_slots, slot_cells)

    def _generate(self, seed, index, family, dense, min_slots=None, slot_cells=None):
        start = time.perf_counter()
        chosen = family or self.family(seed, index)
        if chosen not in FAMILIES:
            raise ValueError(f'Unknown family {chosen}')
        if chosen == 'G1':
            result = self._generate_g1(seed, index, dense)
        else:
            result = self._generate_composed(seed, index, chosen, dense, min_slots, slot_cells)
        record = result['record']
        record['params'].update(seed=int(seed), index=int(index), family=chosen,
                                family_forced=family is not None, config_sha256=self.config_hash,
                                geometry_sha256=self.geometry.sha256)
        record['params']['seconds'] = time.perf_counter() - start
        return result

    def _generate_composed(self, seed, index, family, want_dense, min_slots=None, slot_cells=None):
        cfg, g, n_t, srate = self.cfg, self.geometry, self.n_t, self.srate
        params = dict(family=family)
        record = dict(family=family, params=params, slots=[])
        # Background.
        brng = stream(seed, index, 'background')
        if family in LBO_FAMILIES:
            bparams, factors = draw_lbo_background(brng, g, cfg, n_t, srate)
            background = dict(kind='lbo', **{key: self._quantize(value, 'coefficient_dtype')
                                              for key, value in factors.items()})
        elif family == 'sharp_background':
            bparams, factors = draw_voronoi_background(brng, g, cfg, n_t, srate)
            background = dict(kind='voronoi', region_timecourses=self._quantize(
                factors['region_timecourses'], 'coefficient_dtype'))
        else:
            bparams, background = {}, dict(kind='none')
        background['gain'] = 1.0
        params.update(bparams)
        record['background'] = background
        # Slots.
        if family in SLOT_FAMILIES:
            slots, slot_params = self.draw_slots(stream(seed, index, 'slots'), family, min_slots,
                                                 count_rng=stream(seed, index, 'n_slots'), cells=slot_cells)
        else:
            slots, slot_params = [], dict(n_slots=0)
        params.update(slot_params)
        # Coupling (4.4): each mechanism independently with its probability.
        crng = stream(seed, index, 'coupling')
        ccfg = cfg['coupling']
        coupling = dict(erd=False, pac=False)
        if family in COUPLED_FAMILIES and slots and background['kind'] == 'lbo':
            # T2.06: ERD is requested per band and applied only where that band's carrier is in the background with
            # enough power (peak height >= min_height_db); requested and applied are both recorded.
            bands = {}
            for band, bcfg in ccfg['erd']['bands'].items():
                requested = bool(crng.random() < ccfg['probability'])
                present = bool(params.get(f"{bcfg['carrier']}_present", False))
                height = params.get(f"{bcfg['carrier']}_height_db") if present else None
                applied = requested and present and height >= bcfg['min_height_db']
                reason = (None if applied else 'not requested' if not requested else
                          f"no {bcfg['carrier']} rhythm in the background" if not present else
                          f"{bcfg['carrier']} peak {height:.1f} dB < {bcfg['min_height_db']} dB")
                bands[band] = dict(requested=requested, carrier_present=present, carrier_height_db=height,
                                   applied=applied, reason=reason)
            coupling['erd_bands'] = bands
            coupling['pac_requested'] = bool(crng.random() < ccfg['probability'])
            coupling['pac'] = coupling['pac_requested']
            applied = [b for b, x in bands.items() if x['applied']]
            if len(applied) > 1 or (applied and applied[0] != 'alpha'):
                raise NotImplementedError(f'ERD on {applied}: the background carries alpha only')
            coupling['erd'] = bool(applied)
        if coupling['erd']:
            coupling.update(erd_band='alpha', erd_eta=float(crng.uniform(*ccfg['erd']['eta'])),
                            erd_radius_mm=float(crng.uniform(*ccfg['erd']['radius_mm'])))
            for slot in slots:
                radius = coupling['erd_radius_mm']
                idx, w = gaussian_footprint(g, slot['centre'], radius, ccfg['erd']['truncate_radius'])
                slot.update(erd_indices=idx.astype(np.int32),
                            erd_weights=w, envelope=envelope(slot['timecourse'], srate,
                                                             ccfg['erd']['envelope_smoothing_s']))
        params['coupling'] = coupling
        record['slots'] = slots
        for slot in slots:  # quantize ERD factors before they shape the background
            for key in ('erd_weights', 'envelope'):
                if key in slot:
                    slot[key] = self._quantize(slot[key], 'coefficient_dtype')
        erd = self.erd_field(record)
        x_b = self.background_dense(record, erd)
        if coupling['erd']:
            coupling.update(self._erd_realized(record, erd))
        if coupling['pac']:
            coupling['pac_mu'] = float(crng.uniform(*ccfg['pac']['mu']))
            coupling['pac_band_hz'] = list(ccfg['pac']['band_hz'])
            realized = []
            for slot in slots:
                phase = band_phase(x_b[slot['centre']], srate, ccfg['pac']['band_hz'])
                before = slot['timecourse']
                slot['timecourse'] = slot['timecourse'] * (1.0 + coupling['pac_mu'] * np.cos(phase))
                realized.append(pac_measures(x_b[slot['centre']], before, slot['timecourse'], phase, srate,
                                             ccfg['pac']['band_hz']))
            coupling['pac_realized'] = {k: float(np.mean([r[k] for r in realized])) for k in realized[0]}
        # Composition: background-to-local sensor power ratio, then a common source normalization.
        comp = cfg['composition']
        corng = stream(seed, index, 'composition')
        local_unit = np.zeros((g.n_vertices, n_t))
        for slot in slots:
            local_unit[slot['indices']] += slot['weights'][:, None] * slot['timecourse'][None, :]
        local_gain = 1.0
        if slots and background['kind'] != 'none':
            ratio_db = float(corng.uniform(*comp['background_to_local_db']))
            pb, pl = self.sensor_power(x_b), self.sensor_power(local_unit)
            local_gain = float(np.sqrt(pb / (pl * 10 ** (ratio_db / 10))))
            params['R_bl_db'] = ratio_db
        else:
            params['R_bl_db'] = None
        total = x_b + local_gain * local_unit
        norm = comp['normalize_source_rms'] / np.sqrt(self.cortex_power(total))
        background['gain'] = float(norm)
        for slot in slots:
            slot['timecourse'] = self._quantize(slot['timecourse'] * local_gain * norm, 'coefficient_dtype')
            slot['weights'] = self._quantize(slot['weights'], 'coefficient_dtype')
        x_b = self.background_dense(record, erd)
        x_l = self.local_dense(record)
        if slots and background['kind'] != 'none':
            params['R_bl_db_sensor_realized'] = 10 * np.log10(self.sensor_power(x_b) / self.sensor_power(x_l))
            params['R_bl_db_source'] = 10 * np.log10(self.cortex_power(x_b) / self.cortex_power(x_l))
        # Residual.
        residual_std = float(np.sqrt(10 ** (comp['residual_db'] / 10) * self.cortex_power(x_b + x_l)))
        record['residual'] = dict(seed=stream_seed(seed, index, 'residual'), std=residual_std)
        residual = residual_field(g, record['residual']['seed'], residual_std, n_t)
        x = x_b + x_l + residual
        dense = dict(background=x_b, local=x_l, residual=residual, total=x)
        self._finish(record, dense, seed, index)
        if coupling['erd']:
            record['background_fs3_modulated'] = self.averaging[3] @ x_b
        return dict(record=record, dense=dense if want_dense else None)

    def _finish(self, record, dense, seed, index):
        """Labels, sensors (clean and noisy), observability."""
        from Simulation_G1.noise_covariance import sensor_noise_with_baseline
        scfg = self.cfg['sensor']
        params = record['params']
        component_level = self.cfg['labels']['component_level']
        record['labels'] = self.labels(dense['total'])
        record['labels'][f'background_fs{component_level}'] = self.averaging[component_level] @ dense['background']
        record['labels'][f'local_fs{component_level}'] = self.averaging[component_level] @ dense['local']
        record['sensors'], record['observability'] = {}, {}
        if 'sensor_snr_db' not in params:
            srng = stream(seed, index, 'sensor')
            params['sensor_snr_db'] = float(srng.uniform(*scfg['snr_db']))
            params['sensor_noise_seed'] = stream_seed(seed, index, 'sensor')
            for name, G in self.leadfields.items():
                clean = G @ dense['total']
                noise, _, info = sensor_noise_with_baseline(
                    self.g1_simulator, clean, srate=self.srate, sensor_noise_type=scfg['noise_type'],
                    snr_db=params['sensor_snr_db'], seed=params['sensor_noise_seed'],
                    baseline_samples=self.n_t, average_reference=scfg['average_reference'],
                    snr_mode=scfg['snr_mode'], clip_quantile=scfg['clip_quantile'], reference_signal=clean)
                record['sensors'][name] = dict(clean=clean, noisy=clean + noise)
                params[f'{name}_noise_gain'] = info['shared_noise_gain']
                params[f'{name}_realized_snr_db'] = float(10 * np.log10(np.mean(clean ** 2) / np.mean(noise ** 2)))
                local = G @ dense['local']
                interference = G @ (dense['background'] + dense['residual']) + noise
                if np.any(local):
                    params[f'{name}_local_effective_snr_db'] = float(
                        10 * np.log10(np.mean(local ** 2) / np.mean(interference ** 2)))
        for name, basis in self.rowspaces.items():
            record['observability'][name] = {key: rowspace_fraction(basis, dense[key])
                                             for key in ('background', 'local', 'total') if np.any(dense[key])}

    def _generate_g1(self, seed, index, want_dense):
        rng = stream(seed, index, 'g1')
        # No substitution (contracts §7, T1.10): the first recipe drawn is the requested one. A failure of G1's own
        # quality gate is raised with the requested index and recipe, never replaced by the next recipe. The config
        # key g1.max_recipe_attempts is no longer read; it stays in compose.default.yaml until the next config
        # version so the config hash and stored datasets stay valid.
        rejected = []
        recipe_index = int(rng.integers(len(self.g1)))
        try:
            sample = self.g1[recipe_index]
        except ValueError as error:
            raise G1RecipeRejected(f'G-Compose request (seed {seed}, index {index}) -> G1 recipe {recipe_index}: '
                                   f'{error}') from error
        manifest = sample['manifest']
        params = dict(family='G1', g1_recipe_index=recipe_index, g1_rejected_recipes=rejected, g1_recipe_set=self.g1.manifest.get('schema'),
                      g1_support_id=manifest.get('support_id'), g1_difficulty=manifest.get('difficulty'),
                      sensor_snr_db=manifest.get('sensor_snr_db'), sensor_snr_mode=manifest.get('sensor_snr_mode'),
                      source_snr_db=manifest.get('source_snr_db'), n_slots=None, R_bl_db=None,
                      coupling=dict(erd=False, pac=False))
        dense = dict(background=np.asarray(sample['source_background'], np.float64),
                     local=np.asarray(sample['source_foreground'], np.float64),
                     residual=np.zeros_like(np.asarray(sample['source_total'], np.float64)),
                     total=np.asarray(sample['source_total'], np.float64))
        if dense['total'].shape[1] != self.n_t:
            raise ValueError('G1 recipe set and G-Compose use different window lengths')
        record = dict(family='G1', params=params, slots=[], background=dict(kind='g1_recipe', gain=1.0),
                      residual=dict(seed=0, std=0.0))
        self._finish(record, dense, seed, index)
        record['sensors'] = {'eeg': dict(clean=np.asarray(sample['clean_sensor'], np.float64),
                                         noisy=np.asarray(sample['sensor'], np.float64))}
        return dict(record=record, dense=dense if want_dense else None)
