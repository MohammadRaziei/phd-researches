"""RESCUE2: residual-scaled thresholding with a continuous, self-adjusting aggressiveness.  Needs neither the sparsity K nor the noise level sigma.

Pass 1 ("A") is the standard RESCUE core (threshold  tau = kappa * ||r||) followed by a clean-up pipeline.  The clean-up also yields rho = RSS/||y||^2, an estimate of the
fraction of the data that the found model leaves unexplained (~ sigma^2 (m-s)/||y||^2).  rho is bimodal in practice: ~noise level when the support is right, ~1 when the
core stopped with far too few coefficients.  The threshold of a second pass is lowered continuously with rho:

    beta*(rho) = 1 - (1 - beta_min) * S(clip((rho - lo)/(hi - lo), 0, 1)),     S(x) = 3x^2 - 2x^3     (beta* = 1 for rho <= lo, beta_min for rho >= hi)

Pass 2 runs the core with tau_k = kappa * max(beta*, exp(-0.1 (k-1))) * ||r|| and the support capped at m/2, then the same clean-up (its grow step uses kappa*beta*).
beta* = 1 reproduces pass 1 exactly, so the second pass is skipped (output identical).  Clean-up pipeline = floored sigma-hat^2 (RSS >= (tol ||y||)^2), repeated batch F-test,
gated exact backward step, up to 3 grow rounds.

Constants (all fixed): a = 5 (F-test level a ln(N/s)), CG tol 1e-3, beta_min = 0.5, (lo, hi) = (0.3, 0.6), cap m/2, gate 5.
"""
import numpy as np
from core import cg_support


def kappa_of(prob, nu=1.0):
    k = nu * np.sqrt(2 * np.log(prob.N)) * np.sqrt((1 - prob.p) / prob.N)
    if 0.5 < prob.p < 1: k *= np.sqrt(0.7 / (1 - prob.p))          # dense sampling: the sqrt(1-p) leakage factor is dropped (calibrated at p = 0.3)
    return k


def beta_star(rho, beta_min=0.5, lo=0.3, hi=0.6):
    x = min(max((rho - lo) / (hi - lo), 0.0), 1.0)
    return 1.0 - (1.0 - beta_min) * (3 * x * x - 2 * x ** 3)


def _core(prob, bstar, lam=1.0, tol=0.01, ncg=30, xi=1e-3, maxit=150, cap_frac=0.5, ramp=0.1):
    """RESCUE core; bstar < 1 turns on the annealed threshold and the m/2 support cap.  Returns c, stopped.
    ramp: rate of the iteration-index decay exp(-ramp (k-1)) of the second pass (0.1 = the paper); None or 0 = no ramp, beta_k = bstar from the first iteration (ablation only)."""
    N, m = prob.N, prob.m; c = np.zeros(N); S = np.zeros(N, bool); stable, solved, bfull, stopped = 0, False, None, False
    kap = kappa_of(prob); cap = int(m * cap_frac); agg = bstar < 1.0
    for k in range(1, maxit + 1):
        g, r = prob.grad(c); u = c + lam * g; bk = (max(bstar, np.exp(-ramp * (k - 1))) if ramp else bstar) if agg else 1.0
        keep = np.abs(u) > kap * bk * np.linalg.norm(r)
        if agg and keep.sum() > cap:
            keep = np.zeros(N, bool); keep[np.argpartition(-np.abs(u), cap)[:cap]] = True
        c_new = np.where(keep, u, 0.0)
        if not np.isfinite(u).all(): break
        S_new = c_new != 0
        if (S_new != S).any(): stable, solved = 0, False
        else: stable += 1
        c_prev, c, S = c, c_new, S_new; idx = np.flatnonzero(S)
        if stable >= 1 and len(idx) and not solved:
            g, _ = prob.grad(c)
            if bfull is None: bfull = prob.At(prob.y)
            x, _, _ = cg_support(prob, idx, c[idx], g[idx], xi, ncg, np.linalg.norm(bfull[idx])); c[idx] = x; solved = True
        if ((not agg) or bk <= bstar + 1e-12) and np.linalg.norm(c - c_prev) / (np.linalg.norm(prob.y) / np.sqrt(prob.p)) < tol: stopped = True; break
        if np.linalg.norm(r) <= 1e-12 * np.linalg.norm(prob.y): break
    return c, stopped


def _make_fit(prob, tol_cg, ncg):
    b = prob.At(prob.y); yy = float(prob.y @ prob.y)
    def fit(idx, x):
        bS = b[idx]; r = bS - prob.Fmv(idx, x)
        x, r, _ = cg_support(prob, idx, x, r, tol_cg, ncg, max(np.linalg.norm(bS), 1e-300))
        return x, float(yy - x @ bS - x @ r)
    return fit


def _batch(prob, fit, idx, x, rss, flr, a, maxround=10):
    N, m = prob.N, prob.m
    for _ in range(maxround):
        s = len(idx); sig2 = max(rss, flr) / max(m - s, 1)
        if sig2 <= 0: break
        drop = m / N * x ** 2 / sig2 <= a * np.log(N / s)
        if not drop.any() or drop.all(): break
        idx, x = idx[~drop], x[~drop]; x, rss = fit(idx, x)
    return idx, x, rss


def _exact(prob, fit, idx, x, rss, flr, a, fmax=60.0, gate=5.0):
    N, m = prob.N, prob.m; s = len(idx); sig2 = max(rss, flr) / max(m - s, 1)
    if s < 2 or sig2 <= 0 or (m / N * x ** 2 / sig2).min() / (a * np.log(N / s)) > gate: return idx, x, rss     # gate: weakest coefficient clearly significant
    while len(idx) > 1:
        thr = a * np.log(N / len(idx)); j = int(np.argmin(np.abs(x))); keep = np.arange(len(idx)) != j
        idx2, x2 = idx[keep], x[keep]; sig2 = max(rss, flr) / max(m - len(idx), 1)
        x2, rss2 = fit(idx2, x2); F = (rss2 - rss) / sig2 if sig2 > 0 else np.inf
        if F > min(thr, fmax): break
        idx, x, rss = idx2, x2, rss2
    return idx, x, rss


def _cleanup(prob, c0, bstar, tol_cg, ncg, a, rounds=3):
    """floor + batch + gated exact + grow.  Returns the cleaned coefficient vector and its RSS."""
    N = prob.N; fit = _make_fit(prob, tol_cg, ncg); flr = (tol_cg * np.linalg.norm(prob.y)) ** 2; kap = kappa_of(prob) * bstar
    idx = np.flatnonzero(c0); x, rss = fit(idx, c0[idx].copy())
    idx, x, rss = _batch(prob, fit, idx, x, rss, flr, a); idx, x, rss = _exact(prob, fit, idx, x, rss, flr, a)
    for _ in range(rounds):
        c = np.zeros(N); c[idx] = x; g, r = prob.grad(c)
        cand = np.flatnonzero((np.abs(g) > kap * np.linalg.norm(r)) & (c == 0))
        if len(cand) == 0: break
        idx2 = np.concatenate([idx, cand]); x2 = np.concatenate([x, g[cand]]); x2, rss2 = fit(idx2, x2)
        idx2, x2, rss2 = _batch(prob, fit, idx2, x2, rss2, flr, a); idx2, x2, rss2 = _exact(prob, fit, idx2, x2, rss2, flr, a)
        same = np.array_equal(np.sort(idx2), np.sort(idx)); idx, x, rss = idx2, x2, rss2
        if same: break
    c = np.zeros(N); c[idx] = x; return c, rss


def rescue2(prob, tol_cg=1e-3, ncg=80, a=5.0, beta_min=0.5, lo=0.3, hi=0.6, maxit=150, ramp=0.1):
    """Returns (c, info).  info: pairs (total A/A^T applications incl. a possible second pass), rho, beta_star, second_pass, stopped."""
    yy = float(prob.y @ prob.y)
    prob.pairs = 0.0; c0, stopped = _core(prob, 1.0, maxit=maxit)
    if np.count_nonzero(c0) >= 2: c, rss = _cleanup(prob, c0, 1.0, tol_cg, ncg, a)
    else: c = c0; rss = float(((prob.y - prob.A(c0)) ** 2).sum()) if hasattr(prob, "A") else yy
    pairs = prob.pairs; rho = min(max(rss / yy, 0.0), 1.0); bs = beta_star(rho, beta_min, lo, hi); second = 1.0 - bs >= 1e-3
    if second:
        prob.pairs = 0.0; c0b, stopped = _core(prob, bs, maxit=maxit, ramp=ramp)
        if np.count_nonzero(c0b) >= 2: c, _ = _cleanup(prob, c0b, bs, tol_cg, ncg, a)
        else: c = c0b
        pairs += prob.pairs
    prob.pairs = pairs
    return c, dict(pairs=pairs, rho=rho, beta_star=bs, second_pass=second, stopped=stopped)
