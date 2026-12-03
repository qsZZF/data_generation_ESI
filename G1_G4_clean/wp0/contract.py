"""Executable definitions behind docs/contracts.md (T0.03). Pure NumPy; no generator imports.

Every number a sample reports about roles, SNR, units and closure must be reproducible with these functions
from the sample's stored arrays. `python -m wp0.contract_check` applies them to fixed G1 and G-Compose samples.
"""
from __future__ import annotations

import numpy as np

ROLES = ('target_source', 'simulated_brain_nuisance', 'measured_sensor_nuisance', 'instrument_noise',
         'artifact_residual')
TASKS = ('evoked_avg', 'event', 'ongoing')
# Which roles may appear in which task (plan section 3.2, Agent rule 12).
ALLOWED_ROLES = dict(
    evoked_avg=('target_source', 'simulated_brain_nuisance', 'measured_sensor_nuisance', 'instrument_noise',
                'artifact_residual'),
    event=('target_source', 'simulated_brain_nuisance', 'measured_sensor_nuisance', 'instrument_noise',
           'artifact_residual'),
    ongoing=('target_source', 'instrument_noise', 'artifact_residual'),
)
COVARIANCE_ROLES = ('noise', 'reference', 'data', 'oracle_diagnostic')
TIE_RTOL = 1e-6           # GFP ties at the window quantile, relative to max GFP (G1 rule since 2026-11-22)
SNR_CLOSURE_DB = 0.002    # recomputation tolerance (G1 gate; not relaxed)

# ----------------------------------------------------------------------------------------------- units
NAM_PER_MM2_TO_AM_PER_M2 = 1e-3     # 1 nA·m/mm² = 1e-9 A·m / 1e-6 m²
V_TO_UV = 1e6


def dipole_moment(area_mm2, density_nam_per_mm2):
    """q [A·m] per vertex = area [m²] × density [A·m/m²]; inputs in mm² and nA·m/mm²."""
    return np.asarray(area_mm2, float) * 1e-6 * np.asarray(density_nam_per_mm2, float) * NAM_PER_MM2_TO_AM_PER_M2


def sensor_uv(leadfield_v_per_am, q_am):
    """Sensor potential in µV from a leadfield in V/(A·m) and moments in A·m."""
    return V_TO_UV * (np.asarray(leadfield_v_per_am) @ np.asarray(q_am))


# ------------------------------------------------------------------------------------------- operators
def average_reference(x, axis=0):
    x = np.asarray(x, float)
    return x - x.mean(axis=axis, keepdims=True)


def reference_operator(n_channels):
    """P = I - 11ᵀ/n; applied identically to data and leadfield rows (after dropping channels)."""
    return np.eye(n_channels) - np.full((n_channels, n_channels), 1.0 / n_channels)


def gfp(x):
    """Global field power (RMS over channels) per time point of a referenced (channels × time) array."""
    return np.sqrt(np.mean(np.asarray(x, float) ** 2, axis=0))


def power_window(target_sensor, quantile=0.95, tie_rtol=TIE_RTOL, within_support=True):
    """W = {t : GFP_target(t) >= Q_q − tie_rtol·max} ∩ {t : GFP_target(t) > tie_rtol·max}; set by the clean target.

    The support condition keeps W inside the target's activity: for an event shorter than (1 − q)·T the
    quantile lies in the zero floor and, without it, W would silently become the whole window (G1 since
    2026-11-22 includes the floor; `within_support=False` reproduces that legacy rule)."""
    g = gfp(target_sensor)
    peak = float(g.max(initial=0.0))
    threshold = float(np.quantile(g, float(np.clip(quantile, 0.5, 0.999))))
    window = g >= threshold - tie_rtol * peak
    if within_support:
        window &= g > tie_rtol * peak
    return window


def power(x, window=None):
    x = np.asarray(x, float)
    return float(np.mean(x[:, window] ** 2)) if window is not None else float(np.mean(x ** 2))


def db(ratio):
    return float(10.0 / np.log(10.0) * np.log(ratio))


def snr_report(target, interferences, *, quantile=0.95, window=None):
    """Main SNR = 10 log10 [P_W(target) / P_W(Σ interference)], cross terms included.

    `interferences` maps component name -> sensor array (same reference as target). Also returns the
    full-window SNR, per-component powers in W, and the cross term P_W(Σ) − Σ P_W(i)."""
    window = power_window(target, quantile) if window is None else window
    total = sum(np.asarray(v, float) for v in interferences.values())
    p_target, p_total = power(target, window), power(total, window)
    per = {k: power(v, window) for k, v in interferences.items()}
    return dict(
        snr_db=db(p_target / p_total) if p_total > 0 else float('inf'),
        snr_full_window_db=db(power(target) / power(total)) if power(total) > 0 else float('inf'),
        window_samples=int(window.sum()), window_quantile=quantile,
        target_power_w=p_target, interference_power_w=p_total, component_power_w=per,
        cross_term_w=p_total - sum(per.values()))


def bnr_db(simulated_background, instrument_noise, window=None):
    """Background-to-noise ratio; defined only when both parts are simulated (no donor in the mix)."""
    return db(power(simulated_background, window) / power(instrument_noise, window))


def closure_error(total, parts):
    """max |total − Σ parts| / max |total|."""
    total = np.asarray(total, float)
    residual = total - sum(np.asarray(p, float) for p in parts)
    return float(np.max(np.abs(residual)) / max(np.max(np.abs(total)), 1e-300))


def projection_error(sensor, leadfield, source, *, reference=True):
    """max |sensor − P L s| / max |sensor| (P = average reference when `reference`)."""
    predicted = np.asarray(leadfield, float) @ np.asarray(source, float)
    if reference:
        predicted = average_reference(predicted)
    return closure_error(sensor, [predicted])


def evoked_residual_covariance(trial_noise_cov_blocks):
    """Cov(mean of N trials) = N⁻² Σ_i Σ_j Cov(n_i, n_j); input is the N×N grid of C×C blocks."""
    blocks = np.asarray(trial_noise_cov_blocks, float)
    n = blocks.shape[0]
    return blocks.sum(axis=(0, 1)) / n ** 2


def effective_rank(cov, rtol=1e-10):
    w = np.linalg.eigvalsh(np.asarray(cov, float))
    return int(np.sum(w > rtol * w.max(initial=0.0)))
