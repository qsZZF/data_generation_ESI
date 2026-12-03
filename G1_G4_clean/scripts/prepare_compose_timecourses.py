"""Prepare the G2/G3/G4 regional time-course libraries used by G-Compose slots.

Each generator is called through its own unchanged code path; recordings are
resampled once (whole recording, resample_poly) to the G-Compose rate before
any window is cut, following DATA_GENERATION_PLAN.md section 1.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Simulation_Compose.config import load_config
from Simulation_Compose.timecourses import dominant_frequency


def _resample(data, native, target):
    ratio = Fraction(int(round(target)), int(round(native)))
    return resample_poly(data, ratio.numerator, ratio.denominator, axis=-1, padtype='line')


def _save(path, data, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.partial.npz')
    np.savez_compressed(temporary, data=np.asarray(data, np.float32), metadata_json=json.dumps(metadata))
    temporary.replace(path)


def prepare_g2(cfg, rng, srate):
    from Simulation_G2.g2_simulation_core import NMM_SRATE_HZ, NMMRegionSignalRepository
    repo = NMMRegionSignalRepository(cfg['assets']['nmm_spikes'])
    regions = repo.available_regions()
    clips, chosen, members = [], [], []
    for _ in range(cfg['timecourse_library']['g2_clips']):
        region = int(rng.choice(regions))
        trace, info = repo.sample_signal(region, rng)
        clips.append(_resample(np.asarray(trace[region], float), NMM_SRATE_HZ, srate))
        chosen.append(region)
        members.append(f"{info['zip_path']}:{info['member_name']}")
    return np.stack(clips), dict(generator='G2 legacy spike library (NMMRegionSignalRepository)',
                                 srate_hz=srate, native_srate_hz=NMM_SRATE_HZ, regions=chosen, members=members,
                                 note='row of the active region; 1 s clips are embedded in the event window')


def prepare_g3(cfg, rng, srate):
    from Simulation_G3.g3_tvb_core import TVBSignalConfig, TVBSourceGenerator
    from Simulation_G3.nmm_sources import PRESETS
    lib = cfg['timecourse_library']
    connectivity = cfg['assets']['g3_connectivity']
    presets = {'spike_jr': 'spike_origin', 'alpha_jr': 'alpha_candidate', 'resting_jr': 'rest_control'}
    recordings, labels = [], []
    native = 500.0
    plan = [kind for kind, count in lib['g3_recordings_by_type'].items() for _ in range(int(count))]
    for index, signal_type in enumerate(plan):
        parameters = dict(PRESETS[presets[signal_type]]['parameters']) if signal_type in presets else {}
        parameters.pop('signal_type', None)
        config = TVBSignalConfig(sample_id=f'compose_g3_{index}', signal_type=signal_type,
                                 connectivity_path=connectivity, active_regions=[int(rng.integers(78))],
                                 simulation_length_ms=lib['g3_length_ms'], warmup_ms=lib['g3_warmup_ms'],
                                 output_srate_hz=native, random_seed=int(rng.integers(2**31)),
                                 reshape_to_994=False, normalize=False, **parameters)
        source, _, _ = TVBSourceGenerator(connectivity).generate(config)
        recordings.append(_resample(np.asarray(source, float), native, srate))
        labels.append(f'{signal_type}:active{config.active_regions[0]}:seed{config.random_seed}')
    return np.stack(recordings), dict(generator='G3 TVB (TVBSourceGenerator, aal78)', srate_hz=srate,
                                      native_srate_hz=native, labels=labels)


def prepare_g4(cfg, rng, srate):
    from Simulation_G4.atlas import load_atlas
    from Simulation_G4.bank import generate_bank
    from Simulation_G4.resources import load_cortical_connectivity
    lib = cfg['timecourse_library']
    atlas_dir = Path(cfg['assets']['g4_connectivity']).parents[1] / 'G4_AAL_cortical'
    atlas = load_atlas(atlas_dir)
    connectivity = load_cortical_connectivity(Path(cfg['assets']['g4_connectivity']).parent, atlas['aal_roi_numbers'])
    native = 256.0
    with tempfile.TemporaryDirectory(prefix='compose_g4_') as temporary:
        bank = Path(temporary) / 'bank'
        generate_bank(connectivity, bank, n_draws=lib['g4_draws'], duration_s=lib['g4_duration_s'],
                      sampling_rate_hz=native, warmup_s=lib['g4_warmup_s'], dt_ms=0.5,
                      seed=int(rng.integers(2**31)), workers=min(8, lib['g4_draws']),
                      atlas_id=atlas['manifest']['atlas_id'], atlas_hash=atlas['manifest']['bundle_sha256'],
                      drive_mode='independent')
        recordings, labels = [], []
        for i, path in enumerate(sorted(bank.glob('sample_*.npz'))):
            with np.load(path, allow_pickle=False) as archive:
                recordings.append(_resample(np.asarray(archive['source'], float), native, srate))
            labels.append(f'prior_draw{i}')
    # Fast-kinetics draws: same G4 simulator and settings as the bank, parameters overridden in-bounds.
    from Simulation_G4.simulator import sample_parameters, simulate
    for variant, spec in lib.get('g4_fast_variants', {}).items():
        for i in range(int(spec['draws'])):
            parameters = sample_parameters(rng, len(connectivity))
            for name, value in spec['overrides'].items():
                parameters[name] = np.full(len(connectivity), float(value))
            source, _, _ = simulate(parameters, connectivity, duration_s=lib['g4_duration_s'],
                                    warmup_s=lib['g4_warmup_s'], sampling_rate_hz=native, dt_ms=0.5,
                                    seed=int(rng.integers(2**31)), drive_mode='independent')
            recordings.append(_resample(np.asarray(source, float), native, srate))
            labels.append(f'{variant}{i}')
    return np.stack(recordings), dict(generator='G4 dual-timescale JR: bank draws + in-bound fast-kinetics draws '
                                                '(Simulation_G4.simulator.simulate)',
                                      srate_hz=srate, native_srate_hz=native, labels=labels,
                                      fast_variants=lib.get('g4_fast_variants', {}))


def prepare_g4_esi(cfg, rng, srate):
    """T2.05 G4 ESI mode (Simulation_G4.esi_mode): latents from the calibrated empirical proposal distribution
    (T2.11 g4_prior_v1), exact rate scaling for beta, regime labels, and the prominence gate as a row mask
    (metadata row_valid; rejected rows are kept for the record but never drawn by TimecourseLibrary)."""
    import hashlib
    from Simulation_G4.atlas import load_atlas
    from Simulation_G4 import esi_mode as E
    from Simulation_G4.resources import load_cortical_connectivity
    from stats.spectral import peak_prominence, psd
    lib = cfg['timecourse_library']
    esi = lib['g4_esi']
    atlas_dir = Path(cfg['assets']['g4_connectivity']).parents[1] / 'G4_AAL_cortical'
    atlas = load_atlas(atlas_dir)
    connectivity = load_cortical_connectivity(Path(cfg['assets']['g4_connectivity']).parent, atlas['aal_roi_numbers'])
    prior_path = Path(cfg['_root']) / esi['prior']
    prior = np.load(prior_path)

    def prominence(row):
        f, p = psd(row, srate, nperseg=int(2 * srate))
        return peak_prominence(f, p)[1]

    recordings, records, labels = [], [], []
    for k, count in sorted((float(a), int(b)) for a, b in esi['rate_factors'].items()):
        for u in E.draw_latents(prior, rng, count):
            rows, rec = E.esi_recording(u, connectivity, k, rng, duration_s=lib['g4_duration_s'],
                                        warmup_s=lib['g4_warmup_s'], target_hz=srate,
                                        limit=float(esi['prominence_limit']),
                                        median_ref=float(esi['prominence_median_ref']),
                                        cycle_std_mv=float(esi['cycle_std_mv']), prominence_fn=prominence)
            recordings.append(rows)
            records.append(rec)
            labels.append(f'esi_k{k:g}_{len(labels)}')
    valid = [r['valid'] for r in records]
    regimes = [r['regime'] for r in records]
    flat = np.concatenate(regimes)
    composition = {name: float(np.mean(flat == name)) for name in ('noise_driven', 'near_bifurcation', 'limit_cycle')}
    admitted = np.concatenate(valid)
    return np.stack(recordings), dict(
        generator='G4 dual-timescale JR, ESI mode (Simulation_G4.esi_mode; T2.05/T2.11)', srate_hz=srate,
        native_srate_hz=256.0, labels=labels, row_valid=valid, regimes=regimes,
        prominence=[r['prominence'] for r in records], rate_factor=[r['rate_factor'] for r in records],
        latents=[r['u'] for r in records], effective_dt_ms=[r['effective_dt_ms'] for r in records],
        prior=str(esi['prior']), prior_sha256=hashlib.sha256(prior_path.read_bytes()).hexdigest(),
        prominence_limit=float(esi['prominence_limit']), regime_composition=composition,
        admitted_fraction=float(admitted.mean()),
        admitted_regime_composition={name: float(np.mean(flat[admitted] == name))
                                     for name in ('noise_driven', 'near_bifurcation', 'limit_cycle')})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--generators', nargs='*', default=['G2', 'G3', 'G4'])
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    srate = float(cfg['sampling']['srate_hz'])
    out = Path(cfg['assets']['timecourse_cache_dir'])
    report = {}
    for name in args.generators:
        # Stream fixed per generator name, so rebuilding one library does not change the others.
        rng = np.random.default_rng([cfg['timecourse_library']['seed'], ['G2', 'G3', 'G4'].index(name)])
        start = time.perf_counter()
        g4 = prepare_g4_esi if cfg['timecourse_library'].get('g4_mode', 'legacy') == 'esi' else prepare_g4
        data, metadata = dict(G2=prepare_g2, G3=prepare_g3, G4=g4)[name](cfg, rng, srate)
        metadata['seconds'] = time.perf_counter() - start
        metadata['shape'] = list(data.shape)
        # Dominant frequency of every stored row (same definition as the slots), for reporting.
        rows = data.reshape(-1, data.shape[-1])
        band = cfg['slots']['dominant_frequency_band_hz']
        dominant = np.array([dominant_frequency(row, srate, band) for row in rows]).reshape(data.shape[:-1])
        metadata['dominant_hz_percentiles'] = dict(zip(('p10', 'p50', 'p90', 'p99'),
                                                       np.percentile(dominant, [10, 50, 90, 99]).tolist()))
        metadata['dominant_hz'] = dominant.tolist()
        _save(out / f'{name}.npz', data, metadata)
        report[name] = {key: metadata[key] for key in ('generator', 'shape', 'seconds', 'dominant_hz_percentiles')}
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
