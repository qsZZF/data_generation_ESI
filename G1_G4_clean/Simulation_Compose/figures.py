"""Report figures (at most six PNGs)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from .config import FAMILIES
from .fields import draw_lbo_background, spatial_spectrum
from .geometry import N_HEMI


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def level_to_fs5(level):
    n = N_HEMI[level]
    return np.concatenate([np.arange(n), N_HEMI[5] + np.arange(n)])


def family_examples(cfg, composer, path):
    plt = _plt()
    g = composer.geometry
    positions = g.vertices[level_to_fs5(3)]
    n = N_HEMI[3]
    fig, axes = plt.subplots(2, 4, figsize=(16, 6.4))
    from .compose import SLOT_FAMILIES
    for k, (ax, family) in enumerate(zip(axes.ravel(), FAMILIES)):
        # Distinct index per family (streams depend on the index only); first draw with >= 1 slot.
        index = (k + 1) * 1000
        while True:
            record = composer.generate(cfg['diagnostics']['seed'], index, family=family)['record']
            if family not in SLOT_FAMILIES or record['params']['n_slots']:
                break
            index += 1
        labels = record['labels']['fs3']
        t = int(np.argmax(np.mean(labels ** 2, axis=0)))
        values = labels[:, t]
        limit = np.max(np.abs(values)) or 1.0
        left, right = positions[:n], positions[n:]
        x = np.concatenate([left[:, 1], -right[:, 1] + 2.2 * (left[:, 1].max() - left[:, 1].min())])
        z = np.concatenate([left[:, 2], right[:, 2]])
        ax.scatter(x, z, c=values, cmap='RdBu_r', vmin=-limit, vmax=limit, s=9, linewidths=0)
        slots = record['params'].get('n_slots')
        ax.set_title(f'{family}\nt={t / composer.srate:.2f} s, M={slots}', fontsize=10)
        ax.set_aspect('equal')
        ax.axis('off')
    fig.suptitle('fs3 labels at the time of maximum label power (left: LH lateral, right: RH lateral)')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def background_spectrum(cfg, composer, path, draws):
    plt = _plt()
    g = composer.geometry
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    weighted = g.mass[:, None] * g.phi
    for beta, ell0 in ((1.0, 20.0), (2.5, 40.0), (4.0, 80.0)):
        local = copy.deepcopy(cfg)
        local['background'].update(beta=[beta, beta], ell0_mm=[ell0, ell0])
        local['background']['alpha_peak']['probability'] = 0.0
        local['background']['slow_modulation']['enabled'] = False
        variance = np.zeros(g.phi.shape[1])
        for draw in range(draws):
            _, factors = draw_lbo_background(np.random.default_rng([11, draw]), g, local, composer.n_t, composer.srate)
            variance += np.mean((weighted.T @ (g.phi @ factors['coeff'])) ** 2, axis=1)
        variance /= draws
        x = np.log1p(np.maximum(g.eigenvalues, 0) / (2 * np.pi / ell0) ** 2)
        slope = np.polyfit(x, np.log(variance), 1)[0]
        ax.plot(x, np.log(variance), '.', ms=2, label=f'beta={beta}, l0={ell0:g} mm: slope {slope:.3f}')
        ax.plot(x, np.log(spatial_spectrum(g.eigenvalues, beta, ell0)), 'k-', lw=0.8)
    ax.set_xlabel('log(1 + lambda/lambda0)')
    ax.set_ylabel('log modal variance (projected back from fs5)')
    ax.set_title(f'Background spatial spectrum, {draws} draws (black: P(lambda))')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def observability(stage_dir, path):
    plt = _plt()
    data = np.load(stage_dir / 'mode_observability_eeg.npz')
    obs = json.loads((stage_dir / 'observability.json').read_text(encoding='utf-8'))['eeg']
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    rank = data['rank'] + 1
    for hemi, marker in ((0, '.'), (1, 'x')):
        chosen = np.arange(len(rank)) < len(rank) // 2 if hemi == 0 else np.arange(len(rank)) >= len(rank) // 2
        axes[0].plot(rank[chosen], data['fractions'][chosen], marker, ms=3, label=('LH', 'RH')[hemi])
        axes[1].semilogy(rank[chosen], data['gains'][chosen], marker, ms=3, label=('LH', 'RH')[hemi])
    axes[0].set(xlabel='LBO mode (per hemisphere)', ylabel='row-space energy fraction', title='EEG row space of phi_j')
    axes[1].set(xlabel='LBO mode (per hemisphere)', ylabel='||G phi_j||', title='Sensor gain per mode')
    for ax in axes[:2]:
        ax.legend()
    overlap = obs['local_in_background_span']
    for sigma, rows in overlap.items():
        modes = [int(key[1:]) for key in rows]
        axes[2].plot(modes, [rows[key]['p50'] for key in rows], 'o-', label=sigma)
        axes[2].fill_between(modes, [rows[key]['p10'] for key in rows], [rows[key]['p90'] for key in rows], alpha=0.15)
    axes[2].set(xscale='log', xlabel='background modes m (lowest eigenvalues, both hemispheres)',
                ylabel='fraction of ||Gd||^2 in span(G phi_1..m)', title='Local topography inside background span')
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def prior_predictive(cfg, stage_dir, path):
    plt = _plt()
    real_path = stage_dir / 'real_measures.npz'
    if not real_path.exists():
        return False
    real = np.load(real_path)
    sim = np.load(stage_dir / 'family_measures.npz')
    band = cfg['diagnostics']['prior_predictive_band_hz']
    freqs = np.arange(int(np.ceil(band[0])), int(np.floor(band[1])) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, data, colour in (('simulated (all families)', sim, 'C0'), ('GigaDB rest', real, 'C3')):
        psd = np.log10(data['psd'] / data['psd'].sum(axis=1, keepdims=True))
        axes[0].plot(freqs, np.median(psd, 0), color=colour, label=name)
        axes[0].fill_between(freqs, *np.percentile(psd, [10, 90], axis=0), color=colour, alpha=0.2)
        eigen = np.log10(data['eigen'])
        k = np.arange(1, eigen.shape[1] + 1)
        axes[1].plot(k, np.median(eigen, 0), 'o-', color=colour, ms=3, label=name)
        axes[1].fill_between(k, *np.percentile(eigen, [10, 90], axis=0), color=colour, alpha=0.2)
    axes[0].set(xlabel='Hz', ylabel='log10 normalized channel-mean PSD', title='PSD (median, 10-90%)')
    axes[1].set(xlabel='eigenvalue index', ylabel='log10 normalized eigenvalue', title='Sensor covariance spectrum')
    for ax in axes:
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return True


def make_all(cfg, composer, stage_dir, report_dir, include_prior=True):
    report_dir.mkdir(parents=True, exist_ok=True)
    made = []
    family_examples(cfg, composer, report_dir / 'fig1_family_examples_fs3.png')
    made.append('fig1_family_examples_fs3.png')
    background_spectrum(cfg, composer, report_dir / 'fig2_background_spatial_spectrum.png',
                        cfg['diagnostics']['spectrum_draws'] // 4)
    made.append('fig2_background_spatial_spectrum.png')
    if (stage_dir / 'observability.json').exists():
        observability(stage_dir, report_dir / 'fig3_observability_eeg.png')
        made.append('fig3_observability_eeg.png')
    if include_prior and prior_predictive(cfg, stage_dir, report_dir / 'fig4_prior_predictive.png'):
        made.append('fig4_prior_predictive.png')
    return dict(figures=made)
