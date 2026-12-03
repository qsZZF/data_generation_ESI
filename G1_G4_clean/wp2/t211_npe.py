"""T2.11 first G4 calibration round (resting state): amortized NPE on the T2.10 reference table, SBC, calibration
posteriors, the empirical proposal distribution g4_prior_v1 and a calibration-only predictive check.

    python -m wp2.t211_npe train          # fit the posterior network, SBC / recovery on held-out simulations
    python -m wp2.t211_npe posterior      # per calibration subject posteriors -> g4_prior_v1.npz
    python -m wp2.t211_npe ppc --per-subject 40 --jobs 20   # leave-one-subject-out predictive check (calibration)

Method (plan WP7: NPE with SBC on the matched simulator; real data only for posteriors and predictive checks):
* theta = the 8 latents kept by the T2.10 screen (THETA), in logit space; the other 4 latents vary in the table and
  are marginalized (prior, uniform). x = 15 statistics (X_STATS; band_gamma_low, peak_hz and alpha_width_hz left out:
  out of G4's reach, redundant, or discrete) / their scale, plus the dataset of the view (one-hot).
* q(theta | x): MLP (2 x 128) -> mixture of 8 full-covariance Gaussians. Table split 90 / 5 / 5 (train / early-stop /
  SBC), fixed seed.
* SBC (Talts et al. 2018): rank of the true theta among 200 posterior draws for every held-out simulation; per latent
  a chi-square test on 20 rank bins and the coverage of the central 50 % and 90 % intervals. Pass: every latent
  p >= 0.01 / 8 (Bonferroni) and 90 % coverage in [0.85, 0.95]. Recovery: correlation of posterior mean and truth,
  posterior / prior sd ('shrinkage'). Identifiable: correlation >= 0.5 and median shrinkage <= 0.7.
* g4_prior_v1 ('empirical proposal distribution', not a population posterior): an equal-weight mixture over the
  calibration subjects of their posteriors, 200 draws each, per dataset and pooled; the 4 screened-out latents uniform.
* Predictive check (calibration only, report-only; v5 has no frozen G4 rule): subject s against simulations from the
  mixture of the OTHER subjects of its dataset, through s's own view; coverage of s's value by the simulated
  2.5-97.5 % band, needed binom.ppf(0.05, n, 0.95) of n; position |median real - median sim| / S.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[1]
T210 = CODE_ROOT / 'reports' / 'wp2' / 't210'
OUT = CODE_ROOT / 'reports' / 'wp2' / 't211'
THETA = ('tau_e1_ms', 'tau_e2_ms', 'tau_i2_ratio', 'rmax', 'C1', 'C2', 'C3', 'C4')
X_STATS = ('aperiodic_exponent', 'alpha_peak_hz', 'alpha_peak_db', 'band_delta', 'band_theta', 'band_alpha',
           'band_beta', 'eig_1', 'eig_2to5_share', 'participation_ratio', 'corr_0_40mm', 'corr_40_80mm',
           'corr_80_120mm', 'corr_120_1000mm', 'log10_prominence')
SEED = 20261205
EPS = 1e-4


def load_table():
    from wp2.t210_g4 import DATASETS, LATENTS
    rows = []
    for path in sorted(T210.glob('table*.json')):
        rows += [r for r in json.loads(path.read_text(encoding='utf-8'))['rows'] if 'stats' in r]
    U = np.array([r['u'] for r in rows])
    X = np.array([[r['stats'][k] for k in X_STATS] for r in rows])
    D = np.array([DATASETS.index(r['dataset']) for r in rows])
    ok = np.isfinite(X).all(1)
    return U[ok][:, [LATENTS.index(t) for t in THETA]], X[ok], D[ok], U[ok]


def logit(u):
    u = np.clip(u, EPS, 1 - EPS)
    return np.log(u / (1 - u))


def expit(z):
    return 1 / (1 + np.exp(-z))


def features(X, D, scale):
    from wp2.t210_g4 import DATASETS
    onehot = np.eye(len(DATASETS))[D]
    return np.hstack([X / scale, onehot]).astype(np.float32)


class MDN:
    def __init__(self, n_in, n_out, k=8, hidden=128, seed=SEED):
        import torch
        torch.manual_seed(seed)
        self.k, self.d = k, n_out
        self.tril = torch.tril_indices(n_out, n_out)
        n_tril = self.tril.shape[1]
        self.net = torch.nn.Sequential(torch.nn.Linear(n_in, hidden), torch.nn.SiLU(), torch.nn.Linear(hidden, hidden),
                                       torch.nn.SiLU(), torch.nn.Linear(hidden, k * (1 + n_out + n_tril)))

    def dist(self, x):
        import torch
        from torch import distributions as td
        h = self.net(x)
        k, d = self.k, self.d
        logits, mu, tri = h[:, :k], h[:, k:k + k * d].reshape(-1, k, d), h[:, k + k * d:].reshape(-1, k, self.tril.shape[1])
        L = torch.zeros(x.shape[0], k, d, d)
        L[:, :, self.tril[0], self.tril[1]] = tri
        diag = torch.nn.functional.softplus(torch.diagonal(L, dim1=-2, dim2=-1)) + 1e-3
        L = torch.tril(L, -1) + torch.diag_embed(diag)
        return td.MixtureSameFamily(td.Categorical(logits=logits), td.MultivariateNormal(mu, scale_tril=L))

    def state(self):
        return {k: v.detach().numpy() for k, v in self.net.state_dict().items()}

    def load(self, state):
        import torch
        self.net.load_state_dict({k: torch.tensor(v) for k, v in state.items()})


def train(epochs=400, patience=25):
    import torch
    from wp2.t210_g4 import real_table, scales
    T, X, D, _ = load_table()
    S = scales(real_table())
    scale = np.array([S[k] for k in X_STATS])
    F, Z = features(X, D, scale), logit(T).astype(np.float32)
    idx = np.random.default_rng(SEED).permutation(len(F))
    n_val = n_test = len(F) // 20
    test, val, tr = idx[:n_test], idx[n_test:n_test + n_val], idx[n_test + n_val:]
    mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-6
    norm = lambda a: torch.tensor((a - mu) / sd)
    model = MDN(F.shape[1], Z.shape[1])
    opt = torch.optim.Adam(model.net.parameters(), lr=1e-3)
    xt, zt, xv, zv = norm(F[tr]), torch.tensor(Z[tr]), norm(F[val]), torch.tensor(Z[val])
    best, best_state, wait, history = np.inf, None, 0, []
    g = torch.Generator().manual_seed(SEED)
    for epoch in range(epochs):
        perm = torch.randperm(len(xt), generator=g)
        for b in range(0, len(xt), 256):
            j = perm[b:b + 256]
            loss = -model.dist(xt[j]).log_prob(zt[j]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            v = float(-model.dist(xv).log_prob(zv).mean())
        history.append(v)
        if v < best - 1e-4:
            best, best_state, wait = v, model.state(), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load(best_state)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / 'npe_model.npz', mu=mu, sd=sd, scale=scale, test=test,
                        **{f'w_{k}': v for k, v in best_state.items()})
    sbc = calibrate(model, norm(F[test]), Z[test])
    res = dict(n_table=len(F), n_train=len(tr), n_val=len(val), n_sbc=len(test), epochs=len(history),
               val_nll=best, theta=THETA, x_stats=X_STATS, sbc=sbc)
    (OUT / 'npe_sbc.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
    return res


def load_model():
    import torch
    z = np.load(OUT / 'npe_model.npz')
    state = {k[2:]: z[k] for k in z.files if k.startswith('w_')}
    model = MDN(len(z['mu']), len(THETA))
    model.load(state)
    norm = lambda a: torch.tensor(((a - z['mu']) / z['sd']).astype(np.float32))
    return model, norm, z['scale']


def sample(model, xn, n, seed=SEED):
    import torch
    torch.manual_seed(seed)
    with torch.no_grad():
        return model.dist(xn).sample((n,)).numpy()            # n x batch x d (logit space)


def calibrate(model, xn, z_true, L=200):
    from scipy.stats import chi2
    draws = sample(model, xn, L)
    ranks = (draws < z_true[None]).sum(0)                    # batch x d, 0..L
    u_draws, u_true = expit(draws), expit(z_true)
    out = {}
    for j, name in enumerate(THETA):
        counts = np.histogram(ranks[:, j], bins=20, range=(0, L + 1))[0]
        expected = len(ranks) / 20
        p = float(1 - chi2.cdf(np.sum((counts - expected) ** 2 / expected), 19))
        lo50, hi50 = np.percentile(u_draws[:, :, j], [25, 75], axis=0)
        lo90, hi90 = np.percentile(u_draws[:, :, j], [5, 95], axis=0)
        mean = u_draws[:, :, j].mean(0)
        out[name] = dict(chi2_p=p, cover50=float(np.mean((u_true[:, j] >= lo50) & (u_true[:, j] <= hi50))),
                         cover90=float(np.mean((u_true[:, j] >= lo90) & (u_true[:, j] <= hi90))),
                         recovery_r=float(np.corrcoef(mean, u_true[:, j])[0, 1]),
                         shrinkage=float(np.median(u_draws[:, :, j].std(0)) / np.sqrt(1 / 12)),
                         rank_counts=counts.tolist())
        out[name]['sbc_pass'] = bool(p >= 0.01 / len(THETA) and 0.85 <= out[name]['cover90'] <= 0.95)
        out[name]['identifiable'] = bool(out[name]['recovery_r'] >= 0.5 and out[name]['shrinkage'] <= 0.7)
    return out


def posterior(n_draws=200):
    from stats.real import subjects
    from wp2.t210_g4 import DATASETS, LATENTS, STATS, real_table
    model, norm, scale = load_model()
    real = real_table()
    cols = [STATS.index(k) for k in X_STATS]
    per = {}
    rng = np.random.default_rng(SEED)
    for di, d in enumerate(DATASETS):
        subs = [s for s in subjects(d, splits=('calibration',))]
        X = real[d][:, cols]
        F = features(X, np.full(len(X), di), scale)
        draws = expit(sample(model, norm(F), n_draws, seed=SEED + di))      # n x subjects x 8
        for k in range(X.shape[0]):
            full = rng.random((n_draws, len(LATENTS)))                          # screened-out latents: prior
            full[:, [LATENTS.index(t) for t in THETA]] = draws[:, k]
            per.setdefault(d, []).append(full)
    # real_table keeps subjects in subjects() order that have cache + prominence; record their ids
    ids = {d: _real_ids(d) for d in DATASETS}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / 'g4_prior_v1.npz', latents=np.array(LATENTS), theta=np.array(THETA),
                        **{f'{d}_u': np.array(per[d]) for d in DATASETS},
                        **{f'{d}_subjects': np.array(ids[d]) for d in DATASETS})
    summary = {}
    for d in DATASETS:
        a = np.array(per[d])                                                    # subjects x draws x 12
        summary[d] = {t: dict(mean=float(a[:, :, LATENTS.index(t)].mean()),
                              between_subject_sd=float(a[:, :, LATENTS.index(t)].mean(1).std()),
                              within_subject_sd=float(np.median(a[:, :, LATENTS.index(t)].std(1))))
                      for t in THETA}
    (OUT / 'g4_prior_v1_summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    return summary


def _real_ids(d):
    from stats.real import CACHE, subjects
    prom = {(r['dataset'], r['subject']) for r in
            json.loads((T210.parent / 't215' / 'real_prominence.json').read_text(encoding='utf-8'))['subjects']}
    cache = json.loads((CACHE / f'{d}_subjects.json').read_text())
    return [s for s in subjects(d, splits=('calibration',)) if 'median' in cache.get(s, {}) and (d, s) in prom]


def ppc(per_subject, jobs):
    from scipy.stats import binom
    from wp2 import t210_g4 as T
    prior = np.load(OUT / 'g4_prior_v1.npz')
    real = T.real_table()
    S = T.scales(real)
    rng = np.random.default_rng(SEED + 1)
    work = []
    for d in T.DATASETS:
        U, ids = prior[f'{d}_u'], list(prior[f'{d}_subjects'])
        for k, s in enumerate(ids):
            others = np.concatenate([U[j] for j in range(len(ids)) if j != k])
            for i in range(per_subject):
                work.append(((d, s, i), others[int(rng.integers(len(others)))], int(rng.integers(2 ** 31)), d, s))
    rows = T.run(work, jobs)
    groups = {}
    for r in rows:
        if 'stats' in r:
            groups.setdefault(tuple(r['key'][:2]), []).append(r['stats'])
    out = {}
    for d in T.DATASETS:
        ids = list(prior[f'{d}_subjects'])
        R = real[d]
        res = {}
        for j, st in enumerate(T.STATS):
            covered, diffs = 0, []
            for k, s in enumerate(ids):
                v = np.array([x[st] for x in groups[(d, s)]])
                lo, med, hi = np.nanpercentile(v, [2.5, 50, 97.5])
                covered += bool(lo <= R[k, j] <= hi)
                diffs.append(R[k, j] - med)
            n = len(ids)
            res[st] = dict(covered=covered, n=n, need=int(binom.ppf(0.05, n, 0.95)),
                           position=float(abs(np.median(diffs)) / S[st]))
        out[d] = res
    lim = np.log10(json.loads((T210.parent / 't215' / 'real_prominence.json').read_text())['limit'])
    pr = np.array([r['stats']['log10_prominence'] for r in rows if 'stats' in r])
    return dict(n_runs=len(rows), n_errors=sum('error' in r for r in rows), per_dataset=out,
                sensor_prominence_over_limit=float(np.mean(pr > lim)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('part', choices=('train', 'posterior', 'ppc'))
    ap.add_argument('--per-subject', type=int, default=40)
    ap.add_argument('--jobs', type=int, default=20)
    a = ap.parse_args(argv)
    if a.part == 'train':
        res = train()
        print('table', res['n_table'], 'epochs', res['epochs'], 'val nll', round(res['val_nll'], 3))
        for t, v in res['sbc'].items():
            print(f"{t:14s} chi2 p {v['chi2_p']:.3f} cover50 {v['cover50']:.2f} cover90 {v['cover90']:.2f} "
                  f"r {v['recovery_r']:.2f} shrink {v['shrinkage']:.2f} sbc {v['sbc_pass']} ident {v['identifiable']}")
    elif a.part == 'posterior':
        print(json.dumps(posterior(), indent=1))
    else:
        res = ppc(a.per_subject, a.jobs)
        (OUT / 'ppc_calibration.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
        print('runs', res['n_runs'], 'errors', res['n_errors'], 'sensor prominence over limit',
              round(res['sensor_prominence_over_limit'], 3))
        for d, r in res['per_dataset'].items():
            print(d, {k: f"{v['covered']}/{v['n']}({v['need']}) {v['position']:.2f}" for k, v in r.items()})


if __name__ == '__main__':
    main()
