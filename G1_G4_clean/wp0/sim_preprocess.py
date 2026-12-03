"""Simulated data through a real dataset's observation view (T0.06, simulation side).

Given fsaverage5 sources, a dataset and one of its processed subjects, produce what the real pipeline would
have saved: the subject's kept channels (bad and bridge-merged dropped, bridged groups averaged in the
leadfield), average reference, the profile's band filter, µV-free (relative) or µV (physical) units.
No ICA is applied to simulated data.
"""
from __future__ import annotations

from functools import lru_cache

import mne
import numpy as np
import yaml
from pathlib import Path

from RealEEG import leadfield as lf

CODE_ROOT = Path(__file__).resolve().parents[1]
PROFILES = yaml.safe_load((CODE_ROOT / 'profiles.yaml').read_text(encoding='utf-8'))
DATASET_PROFILE = dict(gigadb='ongoing', lemon='ongoing', eegmmidb='event_erd', ssvep='event_ssvep',
                       ds000117='evoked_avg')
SFREQ = 128.0


def band(profile):
    return tuple(PROFILES['profiles'][profile]['band_hz'])


@lru_cache(maxsize=None)
def subject_channels(dataset):
    good, _ = lf.subject_channels(dataset)
    return good


@lru_cache(maxsize=512)
def view_operator(dataset, subject):
    """Average-referenced leadfield rows (kept channels, bridged groups averaged) for one real subject."""
    chans = subject_channels(dataset)[subject]
    return lf.subject_leadfield(dataset, chans, subject=subject), tuple(chans)


def bandpass(x, profile, sfreq=SFREQ):
    lo, hi = band(profile)
    return mne.filter.filter_data(np.asarray(x, np.float64), sfreq, lo, hi, phase='zero', fir_design='firwin',
                                  pad='reflect_limited', verbose='ERROR')


def project(source, dataset, subject, *, profile=None, noise=None):
    """Sources (20484 × T) → filtered, referenced sensors on the subject's view. `noise` (n_kept × T) is added
    after projection (sensor-domain components), then everything is filtered together."""
    A, chans = view_operator(dataset, subject)
    y = A @ np.asarray(source, np.float64)
    if noise is not None:
        y = y + noise - noise.mean(0, keepdims=True)
    return bandpass(y, profile or DATASET_PROFILE[dataset]), chans
