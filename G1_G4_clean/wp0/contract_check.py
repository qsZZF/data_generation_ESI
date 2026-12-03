"""T0.03 acceptance: recompute SNR, units and component sums of fixed samples with wp0.contract.

Fixed samples: G1 recipes 0-7 of the current 1,152-recipe set, and G-Compose index 0 of each compose family
(seed 2026). Writes reports/wp0/contract_check.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from wp0 import contract as C

CODE_ROOT = Path(__file__).resolve().parents[1]
ESI_ROOT = CODE_ROOT.parents[1]
FLOAT32_CLOSURE = 1e-5      # arrays are exported as float32


def g1_checks(indices=range(8)):
    from Simulation_G1.g1_simulation_core import G1SourceSimulator
    from Simulation_G1.training_recipes import RecipeDataset
    from Simulation_G2.g2_simulation_core import load_brainstorm_cortex, load_brainstorm_leadfield
    anatomy = ESI_ROOT / 'Dataset' / 'Anatomy'
    L = load_brainstorm_leadfield(str(anatomy / 'Gain_20k_FS.mat'), 20484)
    sim = G1SourceSimulator.from_brainstorm_cortex(L, load_brainstorm_cortex(str(anatomy / 'Cortex_FS_20k.mat')))
    ds = RecipeDataset(CODE_ROOT / 'generated_simulation_dataset' / 'compose_cache' / 'G1_recipes', sim, split=None)
    rows = []
    for i in indices:
        s = ds[i]
        m = s['manifest']
        q = float(m.get('config', {}).get('sensor_snr_clip_quantile', .95))
        clean, fg, bg, noise = (s[k].astype(float) for k in ('clean_sensor', 'foreground_sensor', 'background_sensor', 'sensor_noise'))
        # legacy G1 selected SNR: window from the reference GFP (foreground or clean, per manifest), reference
        # power in W over measurement-noise power over the whole window
        reference = fg if m.get('sensor_snr_reference') == 'foreground' else clean
        legacy = C.db(C.power(reference, C.power_window(reference, q, within_support=False)) / C.power(noise))
        recorded = m.get('realized_sensor_snr_reference_db')
        contract = C.snr_report(fg, {'simulated_brain_nuisance': bg, 'instrument_noise': noise}, quantile=q)
        rows.append(dict(
            generator='G1', recipe_index=i, family=m.get('temporal_group'), snr_reference=m.get('sensor_snr_reference'),
            array_units=m.get('array_units'),
            closure_sensor=C.closure_error(s['sensor'], [fg, bg, noise]),
            closure_clean=C.closure_error(clean, [fg, bg]),
            closure_source=C.closure_error(s['source_total'], [s['source_foreground'], s['source_background']]),
            projection_foreground=C.projection_error(fg, L, s['source_foreground']),
            projection_background=C.projection_error(bg, L, s['source_background']),
            recorded_selected_snr_db=recorded, recomputed_legacy_snr_db=legacy,
            legacy_snr_matches=bool(recorded is not None and abs(recorded - legacy) <= C.SNR_CLOSURE_DB),
            contract_snr=contract,
            contract_minus_legacy_db=contract['snr_db'] - legacy))
    return rows


def compose_checks(seed=2026):
    from Simulation_Compose.compose import FAMILIES, Composer
    from Simulation_Compose.config import load_config
    composer = Composer(load_config())
    G = composer.leadfields['eeg']             # average-referenced
    rows = []
    for family in FAMILIES:
        if family == 'G1':
            continue
        out = composer.generate(seed, 0, family=family, dense=True)
        rec, dense = out['record'], out['dense']
        eeg = rec['sensors']['eeg']
        clean, noisy = eeg['clean'].astype(float), eeg['noisy'].astype(float)
        noise = noisy - clean
        parts = [G @ dense[k] for k in ('background', 'local', 'residual')]
        target = clean                          # ongoing contract: all simulated brain is target
        full = C.snr_report(target, {'instrument_noise': noise}, quantile=composer.cfg['sensor']['clip_quantile'])
        rows.append(dict(
            generator='G-Compose', family=family,
            closure_source=C.closure_error(dense['total'], [dense['background'], dense['local'], dense['residual']]),
            closure_sensor=C.closure_error(clean, parts),
            projection_total=C.closure_error(clean, [G @ dense['total']]),
            recorded_full_window_snr_db=rec['params'].get('eeg_realized_snr_db'),
            recomputed_full_window_snr_db=full['snr_full_window_db'],
            full_window_matches=abs(rec['params'].get('eeg_realized_snr_db', np.nan) - full['snr_full_window_db']) <= C.SNR_CLOSURE_DB,
            requested_snr_db=rec['params'].get('sensor_snr_db'), contract_snr_db=full['snr_db']))
    return rows


def unit_checks():
    q = C.dipole_moment(1.0, 10.0)             # 1 mm² at 10 nA·m/mm² = 10 nA·m
    lf = np.array([[1e-3], [2e-3]])             # V/(A·m)
    return dict(dipole_moment_10nAm=float(q), expected=1e-8, ok=bool(np.isclose(q, 1e-8, rtol=1e-12)),
                sensor_uv=C.sensor_uv(lf, [q]).tolist(), sensor_uv_expected=[1e-5, 2e-5],
                sensor_ok=bool(np.allclose(C.sensor_uv(lf, [q]), [1e-5, 2e-5], rtol=1e-12)))


def main():
    g1, comp, units = g1_checks(), compose_checks(), unit_checks()
    result = dict(g1=g1, compose=comp, units=units, tolerances=dict(float32_closure=FLOAT32_CLOSURE,
                                                                    snr_db=C.SNR_CLOSURE_DB))
    ok = dict(
        g1_closure=all(max(r['closure_sensor'], r['closure_clean'], r['closure_source']) < FLOAT32_CLOSURE for r in g1),
        g1_projection=all(max(r['projection_foreground'], r['projection_background']) < FLOAT32_CLOSURE for r in g1),
        g1_snr=all(r['legacy_snr_matches'] for r in g1),
        compose_closure=all(max(r['closure_source'], r['closure_sensor'], r['projection_total']) < FLOAT32_CLOSURE for r in comp),
        compose_snr=all(r['full_window_matches'] for r in comp),
        units=units['ok'] and units['sensor_ok'])
    result['passed'] = ok
    out = CODE_ROOT / 'reports' / 'wp0' / 'contract_check.json'
    out.write_text(json.dumps(result, indent=1, default=float), encoding='utf-8')
    for r in g1:
        print(f"G1 {r['recipe_index']} {r['family']}: closure {r['closure_sensor']:.1e} proj {r['projection_foreground']:.1e} "
              f"legacy {r['recomputed_legacy_snr_db']:.4f} vs recorded {r['recorded_selected_snr_db']:.4f}; "
              f"contract {r['contract_snr']['snr_db']:.2f} dB (cross {r['contract_snr']['cross_term_w']:.2e})")
    for r in comp:
        print(f"{r['family']}: closure {r['closure_sensor']:.1e} full-window {r['recomputed_full_window_snr_db']:.4f} vs "
              f"{r['recorded_full_window_snr_db']:.4f}; requested {r['requested_snr_db']:.2f}, contract W {r['contract_snr_db']:.2f}")
    print(ok)


if __name__ == '__main__':
    main()
