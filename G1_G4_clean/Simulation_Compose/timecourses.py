"""Temporal processes for G-Compose.

* ``spectral_process``: stationary Gaussian series shaped in the Fourier domain,
  normalized by the theoretical variance (unit expected variance; no per-draw
  rescaling, so spectral tests see the generator, not a normalization artifact).
* ``TimecourseLibrary``: single regional time courses taken unchanged from the
  G2 legacy spike clips, a G3 TVB library and a G4 bank, all at the repository
  rate (resampled once, before cropping). Missing libraries fall back to Gabor
  pulses, which is recorded per slot.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.signal import hilbert, welch
from scipy.signal.windows import tukey


def _frequencies(n_times, srate):
    return np.fft.rfftfreq(n_times, 1.0 / srate)


def _full_spectrum_mean(amplitude, n_times):
    """(1/N) sum over the full two-sided spectrum of |A|^2 = variance factor."""
    weights = np.full(len(amplitude), 2.0)
    weights[0] = 1.0
    if n_times % 2 == 0:
        weights[-1] = 1.0
    return float(np.sum(weights * amplitude ** 2) / n_times)


def aperiodic_amplitude(n_times, srate, exponent, low_hz):
    freqs = _frequencies(n_times, srate)
    amplitude = np.maximum(freqs, low_hz) ** (-exponent / 2.0)
    amplitude[0] = 0.0
    return amplitude / np.sqrt(_full_spectrum_mean(amplitude, n_times))


def bump_amplitude(n_times, srate, peak_hz, width_hz):
    freqs = _frequencies(n_times, srate)
    amplitude = np.exp(-(freqs - peak_hz) ** 2 / (4.0 * width_hz ** 2))
    amplitude[0] = 0.0
    return amplitude / np.sqrt(_full_spectrum_mean(amplitude, n_times))


def spectral_process(rng, n_series, amplitude, n_times):
    """Real series with E|X(f)|^2 proportional to amplitude^2 and unit expected variance."""
    white = rng.standard_normal((n_series, n_times))
    return np.fft.irfft(np.fft.rfft(white, axis=1) * amplitude, n=n_times, axis=1)


def alpha_scale(n_times, srate, aperiodic, bump, peak_hz, height_db):
    """Gain of the unit-variance bump so that (aperiodic + alpha)/aperiodic = height at the peak."""
    index = int(np.argmin(np.abs(_frequencies(n_times, srate) - peak_hz)))
    excess = 10.0 ** (height_db / 10.0) - 1.0
    return float(np.sqrt(excess * aperiodic[index] ** 2 / max(bump[index] ** 2, np.finfo(float).tiny)))


def gabor(rng, n_times, srate, frequency_hz, duration_ms):
    """Gaussian-windowed cosine; ``duration`` spans +-2 standard deviations of the window."""
    f = rng.uniform(*frequency_hz)
    duration = rng.uniform(*duration_ms) / 1000.0
    width = duration / 4.0
    t = np.arange(n_times) / srate
    centre = rng.uniform(min(2 * width, t[-1] / 2), max(t[-1] - 2 * width, t[-1] / 2))
    phase = rng.uniform(0, 2 * np.pi)
    series = np.cos(2 * np.pi * f * (t - centre) + phase) * np.exp(-(t - centre) ** 2 / (2 * width ** 2))
    return series, dict(source='gabor', frequency_hz=float(f), duration_ms=float(duration * 1000),
                        centre_s=float(centre), phase=float(phase))


def dominant_frequency(series, srate, band):
    n = len(series)
    freqs, power = welch(series, fs=srate, nperseg=min(n, int(srate)), noverlap=None, detrend='constant')
    inside = (freqs >= band[0]) & (freqs <= band[1])
    return float(freqs[inside][np.argmax(power[inside])])


def envelope(series, srate, smoothing_s):
    """Hilbert envelope, moving-average smoothed, scaled to [0, 1]."""
    amplitude = np.abs(hilbert(series))
    width = max(1, int(round(smoothing_s * srate)))
    kernel = np.ones(width) / width
    smoothed = np.convolve(np.pad(amplitude, (width, width), mode='edge'), kernel, mode='same')[width:-width]
    peak = smoothed.max()
    return smoothed / peak if peak > 0 else smoothed


def band_phase(series, srate, band):
    spectrum = np.fft.rfft(series - series.mean())
    freqs = _frequencies(len(series), srate)
    spectrum[(freqs < band[0]) | (freqs > band[1])] = 0
    return np.angle(hilbert(np.fft.irfft(spectrum, n=len(series))))


def modulation_depth(series, phase):
    """Depth of the amplitude modulation of `series` by `phase`: the Hilbert envelope regressed on [1, cos, sin],
    sqrt(b1² + b2²) / b0 (= mu for x·(1 + mu·cos(phase)) with a flat carrier envelope)."""
    amplitude = np.abs(hilbert(series - series.mean()))
    X = np.column_stack([np.ones_like(phase), np.cos(phase), np.sin(phase)])
    b = np.linalg.lstsq(X, amplitude, rcond=None)[0]
    return float(np.hypot(b[1], b[2]) / b[0]) if b[0] > 0 else float('nan')


def pac_measures(carrier, before, after, phase, srate, band):
    """T2.06 PAC record: phase reliability (share of the phase signal's power inside the phase band) and the
    realized modulation depth of the slot time course, with the same measure before modulation as its null."""
    spectrum = np.abs(np.fft.rfft(carrier - carrier.mean())) ** 2
    freqs = _frequencies(len(carrier), srate)
    inside = (freqs >= band[0]) & (freqs <= band[1])
    total = spectrum[1:].sum()
    return dict(phase_band_power_fraction=float(spectrum[inside].sum() / total) if total > 0 else 0.0,
                depth_realized=modulation_depth(after, phase), depth_null=modulation_depth(before, phase))


def unit_power(series):
    series = np.asarray(series, np.float64) - np.mean(series)
    power = float(np.mean(series ** 2))
    if power <= 0:
        raise ValueError('Time course has zero power')
    return series / np.sqrt(power)


class TimecourseLibrary:
    """Lazily loaded regional time courses keyed by generator name."""

    def __init__(self, directory, generators, srate):
        self.directory = Path(directory)
        self.srate = float(srate)
        self.entries, self.missing = {}, {}
        for name in generators:
            path = self.directory / f'{name}.npz'
            if not path.exists():
                self.missing[name] = f'{path.name} not prepared'
                continue
            with np.load(path, allow_pickle=False) as archive:
                data = archive['data']
                info = json.loads(str(archive['metadata_json']))
            if not np.isclose(info['srate_hz'], self.srate):
                self.missing[name] = f'library rate {info["srate_hz"]} Hz differs from {self.srate} Hz'
                continue
            self.entries[name] = dict(data=data, info=info)

    @property
    def available(self):
        return sorted(self.entries)

    def _rows_by_band(self, name, band_edges):
        """Library rows grouped by the dominant-frequency band of the whole stored row."""
        entry = self.entries[name]
        key = tuple(band_edges)
        if entry.get('band_key') != key:
            if 'dominant_hz' not in entry['info']:
                raise ValueError(f'{name} library has no dominant_hz; rebuild it to use frequency balancing')
            dominant = np.asarray(entry['info']['dominant_hz'], float).ravel()
            band = np.digitize(dominant, band_edges) - 1
            band[~self.valid_rows(name)] = -1                      # T2.05: rows outside the ESI mode never drawn
            entry['bands'] = {int(b): np.flatnonzero(band == b) for b in np.unique(band)
                              if 0 <= b < len(band_edges) - 1}
            entry['band_key'] = key
        return entry['bands']

    def valid_rows(self, name):
        """Flat boolean per stored row: metadata 'row_valid' (T2.05 ESI-mode prominence gate), else all True."""
        entry = self.entries[name]
        n = int(np.prod(entry['data'].shape[:-1]))
        valid = entry['info'].get('row_valid')
        return np.ones(n, bool) if valid is None else np.asarray(valid, bool).ravel()

    def sample(self, name, rng, n_times, taper_fraction, band_edges=None):
        """One time course. With ``band_edges``, a band is drawn uniformly among the bands this
        library covers, then a row inside it; otherwise every row is equally likely."""
        entry = self.entries[name]
        data, info = entry['data'], entry['info']
        chosen_band, row = None, None
        if band_edges is not None:
            bands = self._rows_by_band(name, band_edges)
            keys = sorted(bands)
            chosen_band = keys[int(rng.integers(len(keys)))]
            row = int(bands[chosen_band][int(rng.integers(len(bands[chosen_band])))])
        if data.ndim == 2:  # G2: one-second clips of the active region, embedded in the window
            index = int(rng.integers(len(data))) if row is None else row
            clip = data[index] - data[index].mean()
            clip = clip * tukey(len(clip), taper_fraction)
            if len(clip) > n_times:
                raise ValueError('G2 clip longer than the event window')
            onset = int(rng.integers(n_times - len(clip) + 1))
            series = np.zeros(n_times)
            series[onset:onset + len(clip)] = clip
            return series, dict(source=name, clip=index, onset_sample=onset,
                                region=int(info['regions'][index]), embedded=True, library_band=chosen_band)
        if row is None and info.get('row_valid') is not None:
            valid = np.flatnonzero(self.valid_rows(name))
            row = int(valid[int(rng.integers(len(valid)))])
        if row is None:                                            # no mask: unchanged draw order
            recording = int(rng.integers(data.shape[0]))
            region = int(rng.integers(data.shape[1]))
        else:
            recording, region = divmod(row, data.shape[1])
        start = int(rng.integers(data.shape[2] - n_times + 1))
        series = np.asarray(data[recording, region, start:start + n_times], np.float64)
        return series, dict(source=name, recording=int(recording), region=int(region), start_sample=start,
                            label=info.get('labels', [None] * data.shape[0])[recording], library_band=chosen_band)
