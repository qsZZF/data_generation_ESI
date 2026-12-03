"""T0.13 frequency diagnosis of the G-Compose slot time courses (G2, G3, G4 libraries) and of G1's waveforms.

For every series, descriptors are kept side by side (the plan forbids replacing the dominant frequency by the
centroid):
  peak_raw_hz        Welch peak in 1-60 Hz without removing the mean (what an undemeaned series shows)
  peak_hz            Welch peak in 1-60 Hz after removing the mean (G-Compose's own `dominant_frequency` rule)
  peak_periodic_hz   peak of the residual above an aperiodic fit (2-40 Hz fit), with its height in dB
  centroid_hz        spectral centroid in 1-45 Hz
  band fractions     delta/theta/alpha/beta/gamma_low over 1-45 Hz
  width_ms, duty     for transients: FWHM of the largest deflection, fraction of time the envelope > 0.5

Strata locate the cause: G3 per signal type and active vs non-active region; G4 per draw; G2 clip vs the
2 s embedded window; the 2 s analysis window vs the full 10 s recording (frequency resolution).

    python -m wp0.t013_freq
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.signal import hilbert, welch

from stats.spectral import BANDS, aperiodic_fit

CODE_ROOT = Path(__file__).resolve().parents[1]
LIB = CODE_ROOT / 'generated_simulation_dataset' / 'compose_cache' / 'timecourses'
OUT = CODE_ROOT / 'reports' / 'wp0' / 'freq_diagnosis.json'
SRATE = 128.0
BAND = (1.0, 60.0)
SEED = 20261125


def describe(x, srate=SRATE, nperseg=None):
    x = np.asarray(x, float)
    nper = int(min(len(x), nperseg or srate))
    f, p_raw = welch(x, srate, nperseg=nper, detrend=False)
    _, p = welch(x - x.mean(), srate, nperseg=nper, detrend='constant')
    inside = (f >= BAND[0]) & (f <= BAND[1])
    out = dict(peak_raw_hz=float(f[inside][np.argmax(p_raw[inside])]), peak_hz=float(f[inside][np.argmax(p[inside])]))
    m = (f >= 1) & (f <= 45)
    tot = p[m].sum()
    out['centroid_hz'] = float((f[m] * p[m]).sum() / tot) if tot > 0 else float('nan')
    out.update({f'band_{k}': float(p[(f >= lo) & (f < hi)].sum() / tot) if tot > 0 else float('nan')
                for k, (lo, hi) in BANDS.items()})
    try:
        exponent, offset = aperiodic_fit(f, p)
        r = (f >= 2) & (f <= 45) & (p > 0)
        resid = 10 * (np.log10(p[r]) - (offset - exponent * np.log10(f[r])))
        out.update(aperiodic_exponent=exponent, peak_periodic_hz=float(f[r][np.argmax(resid)]),
                   peak_periodic_db=float(resid.max()))
    except (ValueError, np.linalg.LinAlgError, TypeError):
        out.update(aperiodic_exponent=float('nan'), peak_periodic_hz=float('nan'), peak_periodic_db=float('nan'))
    env = np.abs(hilbert(x - x.mean()))
    out['duty'] = float(np.mean(env > 0.5 * env.max())) if env.max() > 0 else float('nan')
    k = int(np.argmax(np.abs(x - np.median(x))))
    half = 0.5 * abs(x[k] - np.median(x))
    above = np.abs(x - np.median(x)) >= half
    lo = hi = k
    while lo > 0 and above[lo - 1]:
        lo -= 1
    while hi < len(x) - 1 and above[hi + 1]:
        hi += 1
    out['width_ms'] = float((hi - lo + 1) / srate * 1000)
    return out


def summarize(rows, keys=('peak_raw_hz', 'peak_hz', 'peak_periodic_hz', 'peak_periodic_db', 'centroid_hz',
                          'aperiodic_exponent', 'band_delta', 'band_theta', 'band_alpha', 'band_beta',
                          'band_gamma_low', 'width_ms', 'duty')):
    out = dict(n=len(rows))
    for k in keys:
        v = np.array([r[k] for r in rows], float)
        v = v[np.isfinite(v)]
        out[k] = dict(median=float(np.median(v)), p10=float(np.percentile(v, 10)), p90=float(np.percentile(v, 90))) if len(v) else None
    peaks = np.array([r['peak_hz'] for r in rows])
    out['peak_below_3hz_fraction'] = float(np.mean(peaks < 3))
    return out


def windows(series, n, rng, count):
    starts = rng.integers(0, len(series) - n + 1, size=count)
    return [series[s:s + n] for s in starts]


def main():
    rng = np.random.default_rng(SEED)
    n2 = int(2 * SRATE)
    report = {}
    # G2: 1 s spike clips; G-Compose embeds them (demeaned, Tukey 0.1) at a random onset in a 2 s window.
    from scipy.signal.windows import tukey
    g2 = np.load(LIB / 'G2.npz')['data'].astype(float)
    clip_rows = [describe(c) for c in g2]
    emb = []
    for c in g2:
        s = np.zeros(n2)
        o = int(rng.integers(n2 - len(c) + 1))
        s[o:o + len(c)] = (c - c.mean()) * tukey(len(c), 0.1)
        emb.append(describe(s))
    report['G2'] = dict(clip_1s=summarize(clip_rows), embedded_2s=summarize(emb))
    # G3: 6 TVB recordings (2 per preset), 78 regions; G-Compose draws a uniform region and a 2 s window.
    z = np.load(LIB / 'G3.npz')
    g3, info = z['data'].astype(float), json.loads(str(z['metadata_json']))
    g3_out = {}
    for r, label in enumerate(info['labels']):
        kind, active = label.split(':')[0], int(label.split(':')[1].replace('active', ''))
        for region_kind, regions in (('active', [active]), ('other', [k for k in range(g3.shape[1]) if k != active])):
            key = f'{kind}/{region_kind}'
            full = [describe(g3[r, k], nperseg=512) for k in regions]
            win = [describe(w) for k in regions for w in windows(g3[r, k], n2, rng, 4)]
            prev = g3_out.setdefault(key, dict(full_10s=[], window_2s=[]))
            prev['full_10s'] += full
            prev['window_2s'] += win
    report['G3'] = {k: {kk: summarize(vv) for kk, vv in v.items()} for k, v in g3_out.items()}
    report['G3_sampling_note'] = ('G-Compose samples a uniform region of 78, so 77/78 of G3 slot draws are a '
                                  'non-active region')
    # G4: 16 draws × 78 regions, 10 s each.
    g4 = np.load(LIB / 'G4.npz')['data'].astype(float)
    full = [describe(g4[d, k], nperseg=512) for d in range(g4.shape[0]) for k in range(g4.shape[1])]
    win = [describe(w) for d in range(g4.shape[0]) for k in range(g4.shape[1]) for w in windows(g4[d, k], n2, rng, 2)]
    report['G4'] = dict(full_10s=summarize(full), window_2s=summarize(win),
                        per_draw_peak_hz=[float(np.median([describe(g4[d, k], nperseg=512)['peak_hz'] for k in range(78)]))
                                          for d in range(g4.shape[0])])
    # What G-Compose actually used: the dominant frequency recorded for every slot of the T0.12 samples' families.
    report['slot_draw_mix'] = slot_mix()
    OUT.write_text(json.dumps(report, indent=1), encoding='utf-8')
    print(json.dumps({k: (v if k.startswith('slot') else '...') for k, v in report.items()}, indent=1))


def slot_mix(n=300, seed=2026):
    """Re-draw slot time courses exactly as Composer._slot_timecourse does and record source and frequency."""
    from Simulation_Compose.compose import Composer
    from Simulation_Compose.config import load_config
    cfg = load_config()
    composer = Composer(cfg, load_g1=False)
    rows = []
    for i in range(n):
        rng = np.random.default_rng([seed, i, 13])
        series, freq, meta = composer._slot_timecourse(rng)
        rows.append(dict(source=meta.get('source'), frequency=freq, **describe(series)))
    out = {}
    for src in sorted({r['source'] for r in rows}):
        sel = [r for r in rows if r['source'] == src]
        out[src] = dict(share=len(sel) / n, recorded_dominant_hz=summarize([dict(r, peak_hz=r['frequency']) for r in sel])['peak_hz'],
                        descriptors=summarize(sel))
    return out


if __name__ == '__main__':
    main()
