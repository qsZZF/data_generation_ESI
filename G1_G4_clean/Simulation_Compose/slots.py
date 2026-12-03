"""Local slots (4.3): centres stratified by depth, geodesic Gaussian footprints.

Footprints are stored sparsely (vertex indices, float32 weights); the sign is
folded into the weights. Distances are mesh-edge Dijkstra over cortex vertices.
"""
from __future__ import annotations

import numpy as np


def depth_strata(depth_proxy, mask, n_strata):
    """Equal-count strata over cortex vertices; stratum 0 = smallest proxy (deepest)."""
    cortex = np.flatnonzero(mask)
    edges = np.quantile(depth_proxy[cortex], np.linspace(0, 1, n_strata + 1))
    labels = np.clip(np.searchsorted(edges, depth_proxy[cortex], side='right') - 1, 0, n_strata - 1)
    return [cortex[labels == k] for k in range(n_strata)], edges


def draw_centre(rng, strata):
    stratum = int(rng.integers(len(strata)))
    return int(rng.choice(strata[stratum])), stratum


def gaussian_footprint(geometry, centre, sigma_mm, truncate):
    distance = geometry.geodesic(centre, truncate * sigma_mm)
    index = np.flatnonzero(np.isfinite(distance) & (distance <= truncate * sigma_mm))
    return index, np.exp(-distance[index] ** 2 / (2 * sigma_mm ** 2))


def anisotropic_footprint(geometry, centre, sigma_mm, truncate, elongation, rng):
    """Gaussian stretched by ``elongation`` along a random tangent direction at the centre."""
    distance = geometry.geodesic(centre, truncate * sigma_mm * elongation)
    index = np.flatnonzero(np.isfinite(distance))
    normal = geometry.normals[centre]
    direction = rng.standard_normal(3)
    direction -= normal * direction.dot(normal)
    direction /= np.linalg.norm(direction)
    offset = geometry.vertices[index] - geometry.vertices[centre]
    offset -= np.outer(offset @ normal, normal)
    norm = np.linalg.norm(offset, axis=1)
    cosine = np.divide(offset @ direction, norm, out=np.zeros(len(index)), where=norm > 0)
    effective = distance[index] ** 2 * (cosine ** 2 / elongation ** 2 + (1 - cosine ** 2))
    keep = effective <= (truncate * sigma_mm) ** 2
    return index[keep], np.exp(-effective[keep] / (2 * sigma_mm ** 2)), dict(
        direction=direction.tolist(), elongation=float(elongation))


def lobed_footprint(geometry, centre, sigma_mm, truncate, n_lobes, offset_sigma, rng):
    """Sum of 2-3 Gaussian lobes whose centres are 1-2 sigma (geodesic) from the main centre."""
    if offset_sigma[1] > truncate:
        raise ValueError('lobe offsets must stay inside the truncation radius')
    reach = geometry.geodesic(centre, truncate * sigma_mm)
    candidates = rng.permutation(np.flatnonzero(np.isfinite(reach) & (reach > 0)))
    lobes = [centre]
    for _ in range(n_lobes - 1):
        target = rng.uniform(*offset_sigma) * sigma_mm
        lobes.append(int(candidates[np.argmin(np.abs(reach[candidates] - target))]))
    total = np.zeros(geometry.n_vertices)
    for lobe in lobes:
        index, weight = gaussian_footprint(geometry, lobe, sigma_mm, truncate)
        total[index] += weight
    index = np.flatnonzero(total)
    return index, total[index] / total.max(), dict(lobe_centres=lobes)


class FrequencyReference:
    """Empirical distribution of the slot dominant frequency (T2.06). Frequencies are Welch bins, so the distribution
    is discrete; `u(f, v)` is the randomized probability integral transform F(f-) + v·P(f), uniform on (0, 1) when f
    follows the reference and v ~ U(0, 1)."""

    def __init__(self, frequencies):
        values, counts = np.unique(np.asarray(frequencies, float), return_counts=True)
        self.values, self.pmf = values, counts / counts.sum()
        self.cdf_below = np.concatenate([[0.0], np.cumsum(self.pmf)[:-1]])
        self.n = int(counts.sum())

    def u(self, frequency_hz, v):
        i = int(np.searchsorted(self.values, frequency_hz))
        if i < len(self.values) and np.isclose(self.values[i], frequency_hz):
            u = self.cdf_below[i] + v * self.pmf[i]
        else:                                    # outside the reference support: the CDF at f, no mass of its own
            u = self.cdf_below[i] if i < len(self.values) else 1.0
        return float(np.clip(u, 1e-9, 1 - 1e-9))


def copula_sigma(eps, u_frequency, rho, sigma_mm):
    """T2.06 explicit bounded joint of (dominant frequency, footprint sigma): a Gaussian copula with correlation rho
    between z_f = Phi^-1(u_f) and the sigma score, and a log-uniform sigma marginal on `sigma_mm` for every rho (no
    clipping, no redraw, so no mass piles up at the bounds). rho = 0 gives the uncoupled draw from eps alone.
    Returns (sigma_mm, u_sigma)."""
    from scipy.stats import norm
    z = rho * float(norm.ppf(u_frequency)) + np.sqrt(1.0 - rho * rho) * eps
    u = float(norm.cdf(z))
    lo, hi = np.log(sigma_mm[0]), np.log(sigma_mm[1])
    return float(np.exp(lo + u * (hi - lo))), u
