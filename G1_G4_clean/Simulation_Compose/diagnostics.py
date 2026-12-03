"""Sections 5.2-5.4: family statistics, observability on the real leadfield, prior predictive."""
from __future__ import annotations

import numpy as np
from scipy.signal import resample_poly, welch, detrend

from .compose import rowspace_fraction
from .slots import gaussian_footprint

QUANTILES = (10, 50, 90)


def quantiles(values, q=QUANTILES):
    values = np.asarray([v for v in values if v is not None and np.isfinite(v)], float)
    if not len(values):
        return None
    return {f'p{p}': float(np.percentile(values, p)) for p in q}


# ------------------------------------------------------------------ prior predictive
def window_measures(window, srate, band, n_eigen, angles, angle_bins, alpha_band, aperiodic_exclusion):
    """Measures of one channels x time window after linear detrend + average reference."""
    x = detrend(np.asarray(window, np.float64), axis=1, type='linear')
    x = x - x.mean(axis=0, keepdims=True)
    covariance = x @ x.T / x.shape[1]
    eigen = np.sort(np.linalg.eigvalsh(covariance))[::-1]
    eigen = eigen / eigen.sum()
    freqs, power = welch(x, fs=srate, nperseg=int(srate), axis=1)
    psd = power.mean(axis=0)
    inside = (freqs >= band[0]) & (freqs <= band[1])
    aperiodic_fit = inside & ~((freqs >= aperiodic_exclusion[0]) & (freqs <= aperiodic_exclusion[1]))
    slope, intercept = np.polyfit(np.log10(freqs[aperiodic_fit]), np.log10(psd[aperiodic_fit]), 1)
    alpha = (freqs >= alpha_band[0]) & (freqs <= alpha_band[1])
    peak = float(np.max(10 * (np.log10(psd[alpha]) - (intercept + slope * np.log10(freqs[alpha])))))
    std = x.std(axis=1)
    corr = (x @ x.T / x.shape[1]) / np.outer(std, std)
    upper = np.triu_indices(len(x), 1)
    binned = []
    for low, high in zip(angle_bins[:-1], angle_bins[1:]):
        chosen = (angles[upper] >= low) & (angles[upper] < high)
        binned.append(float(np.mean(corr[upper][chosen])))
    return dict(eigen=eigen[:n_eigen], aperiodic_exponent=float(-slope), alpha_peak_db=peak,
                correlation_by_angle=np.asarray(binned), psd=psd[inside], freqs=freqs[inside])


def electrode_angles(positions):
    unit = positions / np.linalg.norm(positions, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.clip(unit @ unit.T, -1, 1)))


def load_chanlocs(path):
    import h5py
    with h5py.File(path, 'r') as handle:
        group = handle['chanlocs']
        return np.array([[float(np.asarray(handle[ref]).ravel()[0]) for ref in np.asarray(group[key]).ravel()]
                         for key in ('X', 'Y', 'Z')]).T


def real_windows(gigadb_dir, subjects, srate, n_t):
    """GigaDB eyes-open rest (64 EEG rows, Biosemi order = leadfield order), resampled once, cut into windows."""
    import scipy.io as sio
    from fractions import Fraction
    windows, used = [], []
    for subject in subjects:
        path = gigadb_dir / f's{subject:02d}.mat'
        if not path.exists():
            continue
        eeg = sio.loadmat(path, squeeze_me=True, struct_as_record=False)['eeg']
        ratio = Fraction(int(srate), int(eeg.srate))
        data = resample_poly(np.asarray(eeg.rest, float)[:64], ratio.numerator, ratio.denominator, axis=1)
        for start in range(0, data.shape[1] - n_t + 1, n_t):
            windows.append(data[:, start:start + n_t])
        used.append(subject)
    return windows, used


def summarize_measures(measures):
    out = dict(eigen=np.array([m['eigen'] for m in measures]),
               aperiodic_exponent=np.array([m['aperiodic_exponent'] for m in measures]),
               alpha_peak_db=np.array([m['alpha_peak_db'] for m in measures]),
               correlation_by_angle=np.array([m['correlation_by_angle'] for m in measures]),
               psd=np.array([m['psd'] for m in measures]))
    return out


def compare_to_real(sim, real, eigen_report=(1, 2, 3, 5, 10, 20), n_bins=None):
    """Simulated 10/50/90 percentiles and the percentile rank of the real median within the simulated values."""
    def row(sim_values, real_values):
        sim_values = np.asarray(sim_values, float)
        real_median = float(np.median(real_values))
        return dict(sim=quantiles(sim_values), real_median=real_median,
                    real_percentile_in_sim=float(np.mean(sim_values <= real_median) * 100))
    table = {}
    for k in eigen_report:
        table[f'eigen_{k}'] = row(sim['eigen'][:, k - 1], real['eigen'][:, k - 1])
    table['aperiodic_exponent'] = row(sim['aperiodic_exponent'], real['aperiodic_exponent'])
    table['alpha_peak_db'] = row(sim['alpha_peak_db'], real['alpha_peak_db'])
    for b in range(sim['correlation_by_angle'].shape[1]):
        table[f'corr_angle_bin{b}'] = row(sim['correlation_by_angle'][:, b], real['correlation_by_angle'][:, b])
    return table


# --------------------------------------------------------------------- observability
def mode_observability(composer, modality, groups):
    g, basis, gain = composer.geometry, composer.rowspaces[modality], composer.leadfields[modality]
    fractions = np.array([rowspace_fraction(basis, g.phi[:, j]) for j in range(g.phi.shape[1])])
    gains = np.linalg.norm(gain @ g.phi, axis=0)
    rank = g.mode_rank + 1
    rows = {}
    for low, high in groups:
        chosen = (rank >= low) & (rank <= high) if low == 1 else (rank > low) & (rank <= high)
        rows[f'{low}-{high}'] = dict(n_modes=int(chosen.sum()), rowspace_fraction_mean=float(fractions[chosen].mean()),
                                     sensor_gain_median=float(np.median(gains[chosen])))
    return rows, fractions, gains


def background_span(composer, modality, m):
    order = np.argsort(composer.geometry.eigenvalues, kind='stable')[:m]
    topographies = composer.leadfields[modality] @ composer.geometry.phi[:, order]
    left, singular, _ = np.linalg.svd(topographies, full_matrices=False)
    return left[:, singular > composer.cfg['diagnostics']['rank_rtol'] * singular[0]]


def local_background_overlap(composer, modality, sigmas, n_centres, modes, seed):
    g = composer.geometry
    rng = np.random.default_rng(seed)
    spans = {m: background_span(composer, modality, m) for m in modes}
    table = {}
    for sigma in sigmas:
        centres = rng.choice(g.cortex_index, n_centres, replace=False)
        topographies = []
        for centre in centres:
            index, weight = gaussian_footprint(g, int(centre), sigma, composer.cfg['slots']['truncate_sigma'])
            topographies.append(composer.leadfields[modality][:, index] @ weight)
        topographies = np.array(topographies).T
        energy = np.sum(topographies ** 2, axis=0)
        table[f'sigma_{sigma:g}mm'] = {f'm{m}': quantiles(np.sum((spans[m].T @ topographies) ** 2, axis=0) / energy)
                                       for m in modes}
    return table


def depth_extent_ambiguity(composer, modality, deep_sigmas, shallow_sigmas, n_deep, n_shallow, seed):
    g = composer.geometry
    rng = np.random.default_rng(seed)
    gain = composer.leadfields[modality]
    truncate = composer.cfg['slots']['truncate_sigma']

    def topography(centre, sigma):
        index, weight = gaussian_footprint(g, int(centre), sigma, truncate)
        vector = gain[:, index] @ weight
        return vector / np.linalg.norm(vector)

    shallow_centres = rng.choice(composer.strata[-1], n_shallow, replace=False)
    shallow = np.array([topography(c, s) for s in shallow_sigmas for c in shallow_centres])
    deep_centres = rng.choice(composer.strata[0], n_deep, replace=False)
    table = {}
    for sigma in deep_sigmas:
        best = np.array([np.max(np.abs(shallow @ topography(c, sigma))) for c in deep_centres])
        table[f'deep_sigma_{sigma:g}mm'] = dict(**quantiles(best, (10, 50, 90)), max=float(best.max()),
                                                 fraction_above_0p95=float(np.mean(best > 0.95)),
                                                 fraction_above_0p99=float(np.mean(best > 0.99)))
    return table


# ------------------------------------------------------------------------- 5.2 table
def family_table(summaries, n_strata):
    rows = {}
    families = sorted({s['family'] for s in summaries})
    for family in families:
        chosen = [s for s in summaries if s['family'] == family]
        slots = [slot for s in chosen for slot in s['slots']]
        counts = np.bincount([s['n_slots'] for s in chosen if s['n_slots'] is not None], minlength=7)
        strata = np.bincount([slot['stratum'] for slot in slots], minlength=n_strata) if slots else None
        coupling = [s['coupling'] for s in chosen]
        rows[family] = dict(
            n_samples=len(chosen),
            slot_count_distribution=(counts.tolist() if any(s['n_slots'] is not None for s in chosen) else None),
            sigma_mm=quantiles([slot['sigma_mm'] for slot in slots], (10, 25, 50, 75, 90)),
            gain_stratum_counts=(strata.tolist() if strata is not None else None),
            R_bl_db=quantiles([s['R_bl_db'] for s in chosen]),
            R_bl_db_source=quantiles([s['R_bl_db_source'] for s in chosen]),
            erd_fraction=float(np.mean([c.get('erd', False) for c in coupling])),
            pac_fraction=float(np.mean([c.get('pac', False) for c in coupling])),
            scale_frequency_fraction=float(np.mean([bool(s['scale_frequency']) for s in chosen])),
            sensor_snr_requested_db=quantiles([s['sensor_snr_db'] for s in chosen]),
            sensor_snr_realized_db=quantiles([s['realized_snr_db'] for s in chosen]),
            local_effective_snr_db=quantiles([s['local_effective_snr_db'] for s in chosen]),
            slot_sources=dict(zip(*np.unique([slot['source'] for slot in slots], return_counts=True)))
            if slots else {},
        )
        rows[family]['slot_sources'] = {str(k): int(v) for k, v in rows[family]['slot_sources'].items()}
    return rows


def observability_by_family(summaries, modality):
    out = {}
    for family in sorted({s['family'] for s in summaries}):
        chosen = [s['observability'].get(modality, {}) for s in summaries if s['family'] == family]
        out[family] = {key: quantiles([o[key] for o in chosen if key in o]) for key in ('background', 'local', 'total')}
    return out
