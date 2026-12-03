"""Section 5.1 checks; each returns dict(passed, value, threshold, ...).

Used both by tests/test_compose.py and scripts/run_compose_checks.py so the
report and the unit tests evaluate the same code.
"""
from __future__ import annotations

import copy

import numpy as np
from scipy.signal import welch

from .fields import draw_lbo_background, spatial_spectrum
from .slots import gaussian_footprint
from .storage import flatten_record, unflatten_record
from .timecourses import aperiodic_amplitude, spectral_process


def lbo_orthogonality(geometry):
    worst = 0.0
    for hemi in range(2):
        columns = np.flatnonzero(geometry.mode_hemisphere == hemi)
        phi = geometry.phi[:, columns]
        gram = phi.T @ (geometry.mass[:, None] * phi)
        worst = max(worst, float(np.max(np.abs(gram - np.eye(len(columns))))))
    cross = geometry.phi[:, geometry.mode_hemisphere == 0].T @ (
        geometry.mass[:, None] * geometry.phi[:, geometry.mode_hemisphere == 1])
    worst = max(worst, float(np.max(np.abs(cross))))
    return dict(passed=worst < 1e-6, value=worst, threshold=1e-6)


def lbo_eigenvalues(geometry):
    ok, ratios, min_step = True, [], np.inf
    for hemi in range(2):
        values = geometry.eigenvalues[geometry.mode_hemisphere == hemi]
        min_step = min(min_step, float(np.min(np.diff(values))))
        ratios.append(float(abs(values[0]) / values.max()))
        ok &= bool(np.all(np.diff(values) >= 0)) and ratios[-1] < 1e-8
    return dict(passed=ok, value=max(ratios), threshold=1e-8, min_eigenvalue_step=min_step,
                max_eigenvalue_mm2=[float(geometry.eigenvalues[geometry.mode_hemisphere == h].max()) for h in range(2)])


def background_spatial_spectrum(composer, beta, ell0, draws, seed):
    """Regress log modal variance (projected back from the dense field) on log(1 + lambda/lambda0)."""
    g = composer.geometry
    cfg = copy.deepcopy(composer.cfg)
    cfg['background'].update(beta=[beta, beta], ell0_mm=[ell0, ell0])
    cfg['background']['alpha_peak']['probability'] = 0.0
    cfg['background']['slow_modulation']['enabled'] = False
    variance = np.zeros(g.phi.shape[1])
    weighted = g.mass[:, None] * g.phi
    for draw in range(draws):
        rng = np.random.default_rng([seed, draw])
        _, factors = draw_lbo_background(rng, g, cfg, composer.n_t, composer.srate)
        dense = g.phi @ factors['coeff']
        variance += np.mean((weighted.T @ dense) ** 2, axis=1)
    variance /= draws
    x = np.log1p(np.maximum(g.eigenvalues, 0) / (2 * np.pi / ell0) ** 2)
    slope = float(np.polyfit(x, np.log(variance), 1)[0])
    expected = np.log(spatial_spectrum(g.eigenvalues, beta, ell0))
    return dict(passed=abs(slope + beta) <= 0.1, value=slope + beta, threshold=0.1, slope=slope, beta=beta,
                ell0_mm=ell0, draws=draws, max_abs_log_variance_error=float(np.max(np.abs(np.log(variance) - expected))))


def background_temporal_spectrum(composer, exponent, n_series, band, seed):
    rng = np.random.default_rng(seed)
    amplitude = aperiodic_amplitude(composer.n_t, composer.srate, exponent,
                                    composer.cfg['background']['low_frequency_hz'])
    series = spectral_process(rng, n_series, amplitude, composer.n_t)
    freqs, power = welch(series, fs=composer.srate, nperseg=composer.n_t, window='hann', axis=1)
    power = power.mean(axis=0)
    inside = (freqs >= band[0]) & (freqs <= band[1])
    slope = float(np.polyfit(np.log(freqs[inside]), np.log(power[inside]), 1)[0])
    return dict(passed=abs(-slope - exponent) <= 0.15, value=-slope - exponent, threshold=0.15,
                fitted_exponent=-slope, alpha=exponent, n_series=n_series, band_hz=list(band))


def footprint_width(composer, sigma_mm, n_centres, seed):
    """Area-equivalent half-maximum width: 2 sqrt(A(d >= 1/2) / pi) / (2.355 sigma)."""
    g = composer.geometry
    rng = np.random.default_rng(seed)
    centres = rng.choice(g.cortex_index, n_centres, replace=False)
    ratios = []
    for centre in centres:
        index, weight = gaussian_footprint(g, int(centre), sigma_mm, composer.cfg['slots']['truncate_sigma'])
        area = float(np.sum(g.mass[index[weight >= 0.5]]))
        ratios.append(2 * np.sqrt(area / np.pi) / (2 * np.sqrt(2 * np.log(2)) * sigma_mm))
    ratios = np.asarray(ratios)
    spacing = g.metadata['mean_edge_length_mm']
    gated = sigma_mm >= 2 * spacing
    median = float(np.median(ratios))
    return dict(passed=(0.85 <= median <= 1.15) if gated else None, value=median, threshold=[0.85, 1.15],
                sigma_mm=sigma_mm, gated=gated, p10=float(np.percentile(ratios, 10)),
                p90=float(np.percentile(ratios, 90)), n_centres=n_centres)


def hierarchy(geometry):
    meta = geometry.metadata['hierarchy']
    has_parent = all(meta[key]['every_vertex_has_parent'] for key in meta if '_to_' in key)
    nested = {key: meta[key]['index_nested'] for key in meta if 'is_first' in key}
    parents = geometry.parents(2)
    return dict(passed=bool(has_parent and parents.min() >= 0 and len(parents) == geometry.n_vertices),
                value=max(meta[key]['max_parent_distance_mm_on_100mm_sphere'] for key in meta if '_to_' in key),
                threshold=None, nested=nested,
                max_parent_angle_deg={key: meta[key]['max_parent_angle_deg'] for key in meta if '_to_' in key})


def _strip_time(record):
    record = copy.deepcopy(record)
    record['params'].pop('seconds', None)
    return record


def reproducibility(composer, seed, indices, families):
    mismatched = []
    for index, family in zip(indices, families):
        first = flatten_record(_strip_time(composer.generate(seed, index, family=family)['record']),
                               composer.cfg['storage'])
        second = flatten_record(_strip_time(composer.generate(seed, index, family=family)['record']),
                                composer.cfg['storage'])
        if set(first) != set(second) or any(not np.array_equal(first[k], second[k]) for k in first):
            mismatched.append(family)
    return dict(passed=not mismatched, value=len(mismatched), threshold=0, checked=list(families),
                mismatched=mismatched)


def reconstruction_and_forward(composer, seed, indices, families):
    worst_reconstruction, worst_forward = 0.0, 0.0
    for index, family in zip(indices, families):
        result = composer.generate(seed, index, family=family, dense=True)
        record = unflatten_record(flatten_record(result['record'], composer.cfg['storage']))
        rebuilt = composer.reconstruct(record)
        for key in ('total', 'background', 'local'):
            reference = result['dense'][key]
            if np.any(reference):
                worst_reconstruction = max(worst_reconstruction, float(
                    np.linalg.norm(rebuilt[key] - reference) / np.linalg.norm(reference)))
        for name, gain in composer.leadfields.items():
            projected = gain @ rebuilt['total']
            stored = record['sensors'][name]['clean'].astype(np.float64)
            worst_forward = max(worst_forward, float(np.linalg.norm(stored - projected) / np.linalg.norm(projected)))
    return (dict(passed=worst_reconstruction < 1e-6, value=worst_reconstruction, threshold=1e-6),
            dict(passed=worst_forward < 1e-5, value=worst_forward, threshold=1e-5))
