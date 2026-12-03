"""Plot one sample from each of G1-G4: cortical maps and time series of the activated patch and the background.

Each generator is called through its own code path with its current defaults:
  G1  production patch recipe (training_recipe.production.json: 128 Hz, summed_active source SNR, spectral_rest
      LBO background), replayed by RecipeDataset.
  G2  legacy spike library (G2SourceSimulator, FS_994nmm_to_20k, 500 Hz, 1 s clip). G2 has no source background:
      only the active regions are kept; the rest of the clip is discarded.
  G3  unified NMM interface (TVB Jansen-Rit, aal78, spike_origin, selected regions) with an independently seeded
      rest_control background mixed at source_snr_db (vertex_mean metric).
  G4  dual-timescale JR regional PSP draw (G-Compose time-course cache, produced by Simulation_G4.bank.generate_bank),
      projected with the AAL78 cortical membership map. G4 has no patch/background split: the whole network is the
      signal.

Rendering uses Dataset/Visualize/plot_source.py (smoothed lateral views).

    python scripts/plot_generator_samples.py --work-dir <scratch dir> [--output-dir reports/generator_samples]
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
ESI = ROOT.parents[1]
ANATOMY = ESI / 'Dataset' / 'Anatomy'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ESI / 'Dataset' / 'Visualize'))


def _support(foreground):
    return np.flatnonzero(np.ptp(foreground, axis=1) > 0)


def _distant_vertex(vertices, support, mask):
    centre = vertices[support].mean(0)
    distance = np.linalg.norm(vertices - centre, axis=1)
    distance[~mask] = -1
    return int(np.argmax(distance))


def g1_sample(work, seed):
    from Simulation_G1.training_recipes import RecipeDataset, main as build
    out = work / 'g1_recipes'
    if not out.exists():
        build(['--config', str(ROOT / 'Simulation_G1/training_recipe.production.json'), '--output-dir', str(out),
               '--cortex', str(ANATOMY / 'Cortex_FS_20k.mat'), '--leadfield', str(ANATOMY / 'Gain_20k_FS.mat'),
               '--n-supports', '10', '--variants-per-support', '4', '--eval-variants-per-support', '2',
               '--seed', str(seed)])
    from Simulation_G2.g2_simulation_core import load_brainstorm_cortex, load_brainstorm_leadfield
    from Simulation_G1.g1_simulation_core import G1SourceSimulator
    cortex = load_brainstorm_cortex(ANATOMY / 'Cortex_FS_20k.mat')
    gain = load_brainstorm_leadfield(ANATOMY / 'Gain_20k_FS.mat', n_vertices=np.asarray(cortex['Vertices']).shape[-1])
    sim = G1SourceSimulator.from_brainstorm_cortex(gain, cortex)
    dataset = RecipeDataset(out, sim, split=None)
    # First medium-tier recipe with a background and at least two sources.
    index = next(i for i in range(len(dataset)) if dataset.recipe(i)[1]['difficulty'] == 'medium'
                 and dataset.recipe(i)[0].source_background_type and len(dataset.recipe(i)[0].patch_vertices) >= 2)
    config, row = dataset.recipe(index)
    sample = dataset[index]
    m = sample['manifest']
    families = ', '.join(w[0] for w in config.waveform_params)
    return dict(name='G1', srate=config.srate, fg=sample['source_foreground'], bg=sample['source_background'],
                mask=np.asarray(sim.cortex_mask, bool),
                title=f"G1 production patch recipe ({row['difficulty']}, {len(config.patch_vertices)} patches: {families})",
                note=(f"spectral_rest LBO background, summed_active source SNR {config.source_snr_db:.1f} dB, "
                      f"local contrast {m['local_source_snr_region']['local_contrast_db']:.1f} dB; "
                      f"{config.srate:.0f} Hz"))


def g2_sample(work, seed):
    from Simulation_G2.g2_simulation_core import G2SimulationConfig, G2SourceSimulator
    sim = G2SourceSimulator.from_paths(ANATOMY / 'Gain_20k_FS.mat', ANATOMY / 'Cortex_FS_20k.mat',
                                       ANATOMY / 'FS_994nmm_to_20k.mat', ESI / 'Dataset' / 'nmm_spikes')
    config = G2SimulationConfig(sample_id='plot_g2', random_seed=seed)
    source, region, manifest = sim.generate_source(config)
    regions = [int(r) for r in np.flatnonzero(np.ptp(region, axis=1) > 0)]
    mask = np.ones(source.shape[0], bool)
    return dict(name='G2', srate=config.srate, fg=source, bg=None, mask=mask,
                title=f'G2 legacy spike library ({len(regions)} active regions of 994: {regions})',
                note=(f'no source background (the other regions of the NMM clip are discarded); '
                      f'Gaussian decay {config.weight_decay_mm:.0f} mm; {config.srate:.0f} Hz, 1 s clip'))


def g3_sample(work, seed):
    from nmm_simulation import NMMSimulationConfig, NMMSourceSimulator
    config = NMMSimulationConfig(sample_id='plot_g3', atlas='aal78', anatomy_dir=str(ANATOMY), preset='spike_origin',
                                 provider='cache', bank_dir=str(work / 'g3_bank'), n_active_regions=2,
                                 source_mode='selected', duration_s=2., srate=128., random_seed=seed,
                                 background_seed=seed + 1, source_snr_db=10., sensor_seed=seed + 2,
                                 sensor_snr_db=10.)
    sample = NMMSourceSimulator().generate_sample(config)
    m = sample['manifest']
    meta = m.get('metadata', m)
    regions = [int(r) for r in meta.get('projected_regions', [])]
    names = meta.get('region_names') or []
    regions = ', '.join(f'{r} {names[r]}' if r < len(names) else str(r) for r in regions)
    mask = np.ptp(sample['source_background'], axis=1) > 0
    return dict(name='G3', srate=config.srate, fg=sample['source_foreground'], bg=sample['source_background'],
                mask=mask, title=f'G3 TVB Jansen-Rit, unified NMM interface (aal78, spike_origin; active regions {regions})',
                note=(f'independent rest_control TVB background, source SNR {config.source_snr_db:.0f} dB '
                      f'(whole-mesh vertex mean); {config.srate:.0f} Hz'))


def g4_sample(work, seed):
    cache = ROOT / 'generated_simulation_dataset/compose_cache/timecourses/G4.npz'
    with np.load(cache, allow_pickle=False) as archive:
        data = np.asarray(archive['data'], float)
        info = json.loads(str(archive['metadata_json']))
    srate = float(info['srate_hz'])
    draw = int(np.random.default_rng(seed).integers(len(data)))
    start = int(2 * srate)
    region = data[draw][:, start:start + int(2 * srate)]
    region = region - region.mean(axis=1, keepdims=True)
    with np.load(ANATOMY / 'G4_AAL_cortical_membership/projection.npz', allow_pickle=False) as z:
        projection = sp.csc_matrix((z['data'], z['indices'], z['indptr']), shape=tuple(z['shape']))
    field = np.asarray(projection @ region)
    return dict(name='G4', srate=srate, fg=field, bg=None, mask=np.asarray(projection.sum(1)).ravel() > 0,
                region=region, title=f'G4 dual-timescale Jansen-Rit network (AAL78 membership, draw {draw})',
                note=(f'whole network is the signal: no activated patch and no separate background; '
                      f'PSP in mV, demeaned; 2 s window from 2 s; {srate:.0f} Hz (resampled from 256 Hz)'))


VIEWS = ('left', 'right', 'left_medial', 'right_medial', 'dorsal', 'ventral')


def _maps(fig, spec, columns, vertices_model):
    """Each component gets a 3 x 2 block of views (lateral, medial, dorsal/ventral)."""
    from plot_source import plot_source
    for block, (label, values, kw) in enumerate(columns):
        kw = dict(kw)
        # Fields spread over the whole cortex use the 99th percentile so a few peak vertices do not wash them out.
        robust = kw.pop('robust', False)
        limit = float(np.percentile(np.abs(values), 99) if robust else np.max(np.abs(values))) or 1.
        for k, view in enumerate(VIEWS):
            row, col = k // 2, 2 * block + k % 2
            ax = fig.add_subplot(spec[row, col], projection='3d')
            plot_source(values, vertices_model, view=view, ax=ax, background='w', smooth=30,
                        colormap='RdBu_r', clim=(-limit, limit), **kw)
            half = [np.diff(lim)[0] / 2 for lim in (ax.get_xlim(), ax.get_ylim(), ax.get_zlim())]
            ax.set_box_aspect(half, zoom=1.2)
            ax.text2D(.5, .02, view.replace('_', ' '), transform=ax.transAxes, ha='center', fontsize=8,
                      color='0.4')
            if k == 0:
                scale = f'colour limit ±{limit:.3g} (99th pct of |x|)' if robust else f'max |x| = {limit:.3g}'
                ax.text2D(1., 1.04, f'{label}   ({scale})', transform=ax.transAxes,
                          ha='center', fontsize=10.5, weight='bold')


def plot(sample, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from plot_source import load_brain_model
    model = load_brain_model(str(ANATOMY / 'Cortex_FS_20k.mat'))
    fg, bg = np.asarray(sample['fg'], float), sample['bg']
    bg = None if bg is None else np.asarray(bg, float)
    srate = sample['srate']
    time = np.arange(fg.shape[1]) / srate
    support = _support(fg) if sample['name'] != 'G4' else np.flatnonzero(sample['mask'])
    if sample['name'] == 'G4':
        t = int(np.argmax(np.mean(fg ** 2, axis=0)))
        columns = [('Network activity (all regions)', fg[:, t], dict(thresh=0.02, robust=True))]
    else:
        t = int(np.argmax(np.mean(fg[support] ** 2, axis=0)))
        columns = [('Activated patch (foreground)', fg[:, t], {})]
        if bg is not None:
            columns += [('Background', bg[:, t], dict(thresh=0.02, robust=True)),
                        ('Total source', fg[:, t] + bg[:, t], dict(thresh=0.02))]
    ncols = 2 * len(columns)
    n = len(VIEWS) // 2
    width = max(3.4 * ncols, 11.)
    height = 2.9 * n + 6.6
    fig = plt.figure(figsize=(width, height), facecolor='w')
    grid = GridSpec(n + 2, ncols, figure=fig, height_ratios=[1] * n + [.95, .95], hspace=.32, wspace=.0,
                    top=1 - 1.45 / height, bottom=.05, left=.06, right=.95)
    _maps(fig, grid, columns, model)

    ax = fig.add_subplot(grid[n, :])
    if sample['name'] == 'G4':
        region = sample['region']
        order = np.argsort(np.var(region, axis=1))[::-1][:4]
        for r in order:
            ax.plot(time, region[r], lw=1, label=f'AAL78 region {r}')
        ax.set_title('Regional PSP of the four highest-variance regions', fontsize=10)
    else:
        ax.plot(time, fg[support].mean(0), color='C3', lw=1.2, label=f'foreground, mean over patch ({len(support)} vertices)')
        if bg is not None:
            far = _distant_vertex(model.vertices, support, sample['mask'])
            lines = [(bg[support].mean(0), 'C0', 'background, mean over patch'),
                     (bg[far], 'C2', f'background, distant vertex {far}')]
            ratio = np.max(np.abs(fg[support].mean(0))) / max(np.max(np.abs(bg[support])), 1e-30)
            # A much weaker background gets its own axis so its time course stays visible.
            twin = ax.twinx() if ratio > 20 else ax
            for values, color, label in lines:
                twin.plot(time, values, color=color, lw=.9, alpha=.85, label=label)
            if twin is not ax:
                twin.set_ylabel('background (right axis)', color='C0')
                twin.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
                # Put zero at the same height on both axes, with dashed zero lines.
                left = 1.05 * np.max(np.abs(fg[support].mean(0)))
                right = 1.05 * max(np.max(np.abs(v)) for v, _, _ in lines)
                ax.set_ylim(-left, left)
                twin.set_ylim(-right, right)
                ax.axhline(0, color='C3', ls='--', lw=.6)
                twin.axhline(0, color='C0', ls='--', lw=.6)
                handles = ax.get_legend_handles_labels()
                extra = twin.get_legend_handles_labels()
                ax.legend(handles[0] + extra[0], handles[1] + extra[1], fontsize=8, loc='upper right')
        ax.set_title('Time series on the patch', fontsize=10)
    ax.axvline(time[t], color='k', ls=':', lw=.8)
    ax.set_ylabel('a.u.' if sample['name'] != 'G4' else 'mV')
    if ax.get_legend() is None:
        ax.legend(fontsize=8, loc='upper right')
    ax.set_xlim(time[0], time[-1])

    ax = fig.add_subplot(grid[n + 1, :])
    mask = sample['mask']
    ax.plot(time, np.sqrt(np.mean(fg[mask] ** 2, axis=0)), color='C3', lw=1.2,
            label='foreground' if sample['name'] != 'G4' else 'network field')
    if bg is not None:
        ax.plot(time, np.sqrt(np.mean(bg[mask] ** 2, axis=0)), color='C0', lw=1, label='background')
    ax.axvline(time[t], color='k', ls=':', lw=.8)
    ax.set_title('Spatial RMS over the cortex' + (' (log scale)' if bg is not None else ''), fontsize=10)
    ax.set_xlabel('time (s)')
    ax.set_ylabel('RMS')
    if bg is not None:
        ax.set_yscale('log')
    ax.legend(fontsize=8, loc='upper right')
    ax.set_xlim(time[0], time[-1])
    import textwrap
    note = textwrap.fill(sample['note'], 110)
    fig.suptitle(f"{sample['title']}\n{note}\nmaps at t = {time[t]:.3f} s (dotted line), smoothed surface, "
                 'colour scale symmetric per column', fontsize=11)
    fig.savefig(path, dpi=110, facecolor='w')
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--work-dir', type=Path, help='scratch directory for recipes and the G3 trajectory cache')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'reports/generator_samples')
    parser.add_argument('--generators', nargs='*', default=['G1', 'G2', 'G3', 'G4'])
    parser.add_argument('--seed', type=int, default=7)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        work = args.work_dir or Path(temporary)
        work.mkdir(parents=True, exist_ok=True)
        for name in args.generators:
            sample = dict(G1=g1_sample, G2=g2_sample, G3=g3_sample, G4=g4_sample)[name](work, args.seed)
            path = args.output_dir / f'{name}_sample.png'
            plot(sample, path)
            print(name, '->', path, flush=True)


if __name__ == '__main__':
    main()
