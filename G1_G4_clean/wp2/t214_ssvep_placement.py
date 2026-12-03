"""SSVEP primary-centre options (2026-12-01 fix): noise-free occipital fraction on the 14 calibration views.

    python -m wp2.t214_ssvep_placement
Options: V1-area (pericalcarine/cuneus/lingual) or V1-area + lateral occipital; uniform, top-decile occipital gain
energy, or top-decile occipital gain share. Calibration views only. Result in reports/wp2/t214_events.md section 5.
Uses the pre-fix region list explicitly, so it reproduces the comparison independently of tasks.yaml.
"""
import numpy as np
from Simulation_Common import event_families as EF
from Simulation_Common.tasks import tasks_config
from Simulation_Compose.compose import Composer
from Simulation_Compose.config import load_config
from stats.real import subjects, SSVEP_OCCIPITAL
from wp0.sim_preprocess import view_operator
from wp1.ongoing_sims import calibrated_background, ongoing_overrides
cfg = tasks_config()['event_families']['ssvep']
comp = Composer(load_config(overrides=ongoing_overrides(calibrated_background())), load_g1=False)
PRIM = ('pericalcarine', 'cuneus', 'lingual'); LO = ('lateraloccipital',)
cands = {h: {'v1': EF.region_vertices(comp, PRIM, h), 'v1lo': EF.region_vertices(comp, PRIM + LO, h)} for h in (0, 1)}
sec = {h: EF.region_vertices(comp, EF.SECONDARY_VISUAL_LABELS, h) for h in (0, 1)}
def pick(rng, A, occ, h, labels, rule):
    c = cands[h][labels]
    if rule == 'top10':
        g = np.sum(A[occ][:, c] ** 2, 0); c = c[g >= np.quantile(g, 0.9)]
    elif rule == 'focus10':
        g = np.sum(A[occ][:, c] ** 2, 0) / np.sum(A[:, c] ** 2, 0); c = c[g >= np.quantile(g, 0.9)]
    return int(rng.choice(c))
opts = [('v1', 'uniform'), ('v1', 'top10'), ('v1', 'focus10'), ('v1lo', 'uniform'), ('v1lo', 'top10')]
res = {o: [] for o in opts}
for s in subjects('ssvep', splits=('calibration',)):
    A, ch = view_operator('ssvep', s); occ = [ch.index(c) for c in SSVEP_OCCIPITAL if c in ch]
    for o in opts:
        rng = np.random.default_rng(11)
        for _ in range(40):
            t = np.zeros(A.shape[0], complex)
            for h in (0, 1):
                idx, w = EF._patch(comp, pick(rng, A, occ, h, *o), EF.loguniform(rng, cfg['sigma_mm']))
                amp = 1.0 if h == 0 else rng.uniform(*cfg['hemisphere_ratio'])
                lag = rng.uniform(*cfg['interhemispheric_lag_ms']) / 1000 if h else 0.0
                t += amp * (A[:, idx] @ w) * np.exp(-2j * np.pi * 12.0 * lag)
            if rng.random() < cfg['secondary_probability']:
                h = int(rng.integers(2)); idx, w = EF._patch(comp, int(rng.choice(sec[h])), EF.loguniform(rng, cfg['sigma_mm']))
                t += rng.uniform(*cfg['secondary_amplitude']) * (A[:, idx] @ w) * np.exp(-2j * np.pi * 12.0 * rng.uniform(*cfg['propagation_lag_ms']) / 1000)
            a = np.abs(t); res[o].append(np.sum(a[occ] ** 2) / np.sum(a ** 2))
for o, v in res.items():
    print(o, np.round(np.percentile(v, [10, 25, 50, 75, 90]), 3))
