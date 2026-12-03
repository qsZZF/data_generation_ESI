"""T2.09 stratified slot sampling: quotas per block over gain stratum x extent bin.

- Gain strata: equal-count strata of the EEG gain of the selected forward (column norm of the average-referenced
  leadfield); stratum 0 has the smallest gain. Anatomical depth is recorded separately (sulc at the centre).
- Extent bins: equal bins of log sigma on [sigma_min, sigma_max], applied to the uncoupled draw sigma0 through its
  innovation: eps is drawn from N(0, 1) restricted to the bin, so sigma0 is log-uniform inside the bin. For a slot
  coupled to its frequency (T2.06 copula), sigma = copula(eps, u_f, rho): stratifying eps keeps the copula exact,
  but the realized sigma can leave the bin; the realized counts are reported next to the planned ones.
- Bands are not quota'd: the slot band follows library frequency balancing, and a band quota would fight the copula.

Each block has n_cells = gain_strata x extent_bins cells with equal shares. The block's slots (sum of the slot counts
of its samples) get largest-remainder counts per cell, shuffled with a block rng, and are dealt to the samples in order.
"""
from __future__ import annotations

import zlib

import numpy as np
from scipy.stats import norm


def extent_edges(sigma_mm, n_bins):
    lo, hi = np.log(sigma_mm[0]), np.log(sigma_mm[1])
    return np.exp(np.linspace(lo, hi, n_bins + 1))


def extent_bin(sigma, sigma_mm, n_bins):
    lo, hi = np.log(sigma_mm[0]), np.log(sigma_mm[1])
    return int(np.clip(np.floor((np.log(sigma) - lo) / (hi - lo) * n_bins), 0, n_bins - 1))


def eps_in_bin(rng, b, n_bins):
    """Innovation eps ~ N(0, 1) | Phi(eps) in [b / n, (b + 1) / n): sigma0 is then log-uniform inside extent bin b."""
    u = (b + rng.random()) / n_bins
    return float(norm.ppf(min(max(u, 1e-12), 1 - 1e-12)))


def cell_counts(total, n_cells):
    """Largest-remainder counts for equal shares (ties broken by cell order)."""
    base = np.full(n_cells, total // n_cells)
    base[: total - base.sum()] += 1
    return base


def plan_cells(slot_counts, n_gain, n_extent, rng):
    """Deal (gain stratum, extent bin) cells to the slots of a block. ``slot_counts`` is the slot count of each sample
    in order; returns one list of (gain, extent) per sample."""
    n_cells = n_gain * n_extent
    total = int(np.sum(slot_counts))
    cells = np.repeat(np.arange(n_cells), cell_counts(total, n_cells))
    cells = cells[rng.permutation(total)]
    out, k = [], 0
    for m in slot_counts:
        out.append([(int(c // n_extent), int(c % n_extent)) for c in cells[k:k + int(m)]])
        k += int(m)
    return out


def block_rng(seed, block, tag='slot_strata'):
    return np.random.default_rng([int(seed), int(block), zlib.crc32(tag.encode())])
