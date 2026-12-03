"""Simulation-vs-real divergence measures (T0.09, plan WP0.3).

1. Per statistic: 1-D Wasserstein distance in units of the real between-subject IQR, with an absolute floor.
2. Joint: MMD (RBF, median-heuristic bandwidth from calibration) and energy distance on standardized
   statistics; SPD distance between covariance means after projection onto the average-reference subspace
   and shrinkage, with shape (trace-normalized) and absolute power reported separately.
3. Grouped C2ST: logistic regression, folds grouped by real subject / simulated ancestor, AUC with a
   group-level bootstrap interval and the features the classifier leans on.
4. Embedding distance needs a pretrained EEG encoder that is not on this machine; not implemented.

Real-data weights: every subject contributes equally, whatever its number of windows.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import wasserstein_distance


def subject_weights(groups):
    groups = np.asarray(groups)
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    w = 1.0 / counts[inverse]
    return w / w.sum()


def weighted_quantile(values, weights, q):
    order = np.argsort(values)
    v, w = np.asarray(values)[order], np.asarray(weights)[order]
    c = np.cumsum(w) - 0.5 * w
    return np.interp(q, c / w.sum(), v)


def w1_scaled(real, sim, *, real_groups=None, floor):
    """W1(real, sim) / max(IQR_real, floor). Real values weighted equally per subject."""
    real, sim = np.asarray(real, float), np.asarray(sim, float)
    keep_r, keep_s = np.isfinite(real), np.isfinite(sim)
    w = subject_weights(np.asarray(real_groups)[keep_r]) if real_groups is not None else None
    r = real[keep_r]
    iqr = (weighted_quantile(r, w, 0.75) - weighted_quantile(r, w, 0.25)) if w is not None else np.subtract(*np.percentile(r, [75, 25]))
    d = wasserstein_distance(r, sim[keep_s], u_weights=w)
    return float(d / max(iqr, floor)), float(iqr)


def standardizer(reference):
    """Median/IQR scaling fitted on calibration real data only."""
    reference = np.asarray(reference, float)
    med = np.nanmedian(reference, axis=0)
    iqr = np.nanpercentile(reference, 75, axis=0) - np.nanpercentile(reference, 25, axis=0)
    iqr = np.where(iqr > 0, iqr, 1.0)
    return lambda x: (np.asarray(x, float) - med) / iqr


def _sqdist(a, b):
    return np.maximum(np.sum(a ** 2, 1)[:, None] + np.sum(b ** 2, 1)[None] - 2 * a @ b.T, 0.0)


def median_bandwidth(x, max_n=2000, rng=None):
    rng = rng or np.random.default_rng(0)
    x = x[rng.choice(len(x), min(len(x), max_n), replace=False)]
    d = _sqdist(x, x)
    return float(np.sqrt(np.median(d[np.triu_indices(len(x), 1)]) / 2))


def mmd_rbf(x, y, bandwidth):
    """Unbiased MMD² with k(a, b) = exp(−|a−b|² / (2 h²))."""
    g = 1.0 / (2 * bandwidth ** 2)
    kxx, kyy, kxy = np.exp(-g * _sqdist(x, x)), np.exp(-g * _sqdist(y, y)), np.exp(-g * _sqdist(x, y))
    n, m = len(x), len(y)
    return float((kxx.sum() - np.trace(kxx)) / (n * (n - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                 - 2 * kxy.mean())


def energy_distance(x, y):
    dxy = np.sqrt(_sqdist(x, y)).mean()
    dxx = np.sqrt(_sqdist(x, x)).mean()
    dyy = np.sqrt(_sqdist(y, y)).mean()
    return float(2 * dxy - dxx - dyy)


# ------------------------------------------------------------------------------------------------ SPD
def reference_basis(n):
    """Orthonormal basis (n × n−1) of the subspace orthogonal to the all-ones vector."""
    u, _, _ = np.linalg.svd(np.eye(n) - 1.0 / n)
    return u[:, :n - 1]


def oas(cov, n_samples):
    """Oracle approximating shrinkage toward μI (Chen et al. 2010; same formula as scikit-learn)."""
    p = cov.shape[0]
    mu = np.trace(cov) / p
    alpha = np.mean(cov ** 2)
    den = (n_samples + 1.0) * (alpha - mu ** 2 / p)
    shrink = 1.0 if den == 0 else min((alpha + mu ** 2) / den, 1.0)
    return (1 - shrink) * cov + shrink * mu * np.eye(p)


def _logm(c):
    w, v = np.linalg.eigh(c)
    return (v * np.log(np.maximum(w, 1e-300))) @ v.T


def _expm(c):
    w, v = np.linalg.eigh(c)
    return (v * np.exp(w)) @ v.T


def log_euclidean_mean(covs):
    return _expm(np.mean([_logm(c) for c in covs], axis=0))


def spd_distance(a, b):
    """Affine-invariant Riemannian distance ‖log(A^{-1/2} B A^{-1/2})‖_F."""
    w, v = np.linalg.eigh(a)
    ais = (v / np.sqrt(w)) @ v.T
    return float(np.linalg.norm(_logm(ais @ b @ ais)))


def covariance_divergence(real_windows, sim_windows, n_samples):
    """real/sim windows: lists of (channels × samples) arrays of one layout and channel set."""
    n = real_windows[0].shape[0]
    B = reference_basis(n)
    def covs(ws):
        out = []
        for x in ws:
            z = B.T @ (x - x.mean(1, keepdims=True))
            out.append(oas(z @ z.T / z.shape[1], n_samples))
        return out
    cr, cs = covs(real_windows), covs(sim_windows)
    mr, ms = log_euclidean_mean(cr), log_euclidean_mean(cs)
    shape = spd_distance(mr / np.trace(mr) * (n - 1), ms / np.trace(ms) * (n - 1))
    return dict(spd_shape=shape, log_power_ratio=float(np.log(np.trace(ms) / np.trace(mr))), dim=n - 1)


# ----------------------------------------------------------------------------------------------- C2ST
def c2st_grouped(x_real, g_real, x_sim, g_sim, *, n_splits=5, n_boot=200, seed=0, feature_names=None):
    """Grouped two-sample classifier test. Returns AUC, group-bootstrap 95 % interval, top features."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    X = np.vstack([x_real, x_sim])
    y = np.r_[np.zeros(len(x_real)), np.ones(len(x_sim))]
    groups = np.r_[[f'r:{g}' for g in g_real], [f's:{g}' for g in g_sim]]
    w = np.r_[subject_weights(g_real) * 0.5, subject_weights(g_sim) * 0.5] * len(y)
    score = np.full(len(y), np.nan)
    coefs = []
    for train, test in GroupKFold(n_splits=min(n_splits, len(set(groups)))).split(X, y, groups):
        clf = LogisticRegression(C=1.0, max_iter=2000)
        clf.fit(X[train], y[train], sample_weight=w[train])
        score[test] = clf.decision_function(X[test])
        coefs.append(clf.coef_[0])
    auc = float(roc_auc_score(y, score, sample_weight=w))
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    members = {g: np.nonzero(groups == g)[0] for g in uniq}
    real_g = [g for g in uniq if g.startswith('r:')]
    sim_g = [g for g in uniq if g.startswith('s:')]
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.choice(real_g, len(real_g))] +
                             [members[g] for g in rng.choice(sim_g, len(sim_g))])
        if len(set(y[idx])) == 2:
            boots.append(roc_auc_score(y[idx], score[idx], sample_weight=w[idx]))
    coef = np.mean(coefs, axis=0)
    order = np.argsort(-np.abs(coef))[:5]
    names = feature_names or [f'f{i}' for i in range(X.shape[1])]
    return dict(auc=auc, auc_ci95=np.percentile(boots, [2.5, 97.5]).tolist(),
                top_features=[(names[i], float(coef[i])) for i in order])


def embedding_distance(*_, **__):
    raise NotImplementedError('needs a pretrained EEG encoder; none is on this machine (download needs approval)')
