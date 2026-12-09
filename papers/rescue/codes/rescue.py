"""IMAT (as published: fixed step, exponential threshold) and RESCUE = residual-scaled threshold + conjugate gradients on a repeated support
+ relative-change stop + backward pruning.  Neither needs K or sigma.  Cost unit: transform pairs (core.Problem counts every call)."""
import numpy as np
from core import Result, cg_support


def imat(prob, lam=1.0, alpha=0.1, t0frac=0.9, maxit=300, target_db=None, stop_rel=None, track=True):
    """IMAT: c <- H_tau( c + lam A^T (y - A c) ),  tau_k = T0 exp(-alpha (k-1)),  T0 = t0frac * max|u_1|.
    target_db: oracle stop (benchmark only).  stop_rel: stop when ||c_k - c_{k-1}|| / (||y||/sqrt(p)) < stop_rel."""
    N = prob.N; prob.pairs = 0.0
    c = np.zeros(N); T0 = None; res = Result(c); res.info = dict(stopped=False)
    for k in range(1, maxit + 1):
        g, r = prob.grad(c); u = c + lam * g
        if T0 is None: T0 = t0frac * np.abs(u).max()
        c_prev, c = c, np.where(np.abs(u) > T0 * np.exp(-alpha * (k - 1)), u, 0.0)
        if not np.isfinite(u).all(): res.hist.append((prob.pairs, -np.inf)); break
        res.hist.append((prob.pairs, prob.snr(c) if track else np.nan))
        if target_db is not None and res.hist[-1][1] >= target_db: break
        if stop_rel and np.linalg.norm(c - c_prev) / (np.linalg.norm(prob.y) / np.sqrt(prob.p)) < stop_rel: res.info["stopped"] = True; break
        if np.linalg.norm(r) <= 1e-12 * np.linalg.norm(prob.y): break
    res.info["stop_pairs"] = prob.pairs; res.c = c; return res


def rescue_core(prob, nu=1.0, lam=1.0, tol=0.01, ncg=30, xi=1e-3, maxit=150, target_db=None, track=True, use_cg=True, nu_rule=False):
    """Residual-scaled threshold + CG + stop_rel, no pruning.
    tau_k = nu sqrt(2 ln N) lam sqrt((1-p)/N) ||r_{k-1}||;  when the support repeats, CG on F_S c = A_S^T y (at most ncg steps, relative tolerance xi)."""
    N = prob.N; prob.pairs = 0.0
    c = np.zeros(N); S = np.zeros(N, bool); stable, solved, bfull = 0, False, None
    res = Result(c); info = dict(stopped=False, cg_calls=0); res.info = info
    kappa = nu * np.sqrt(2 * np.log(N)) * lam * np.sqrt((1 - prob.p) / N)
    # nu_rule: False (default of rescue_core) | True | "auto" (= True only when p > 0.5).  When active, kappa *= sqrt(0.7/(1-p)), i.e. the sqrt(1-p) factor is removed:
    # kappa = nu sqrt(0.7) sqrt(2 ln N / N) lam.  Evidence: exp_nu.py, exp_nu_val.py, exp_nu_val2.py (needed for p >= 0.6) and exp_ablate.py (no effect or slightly worse for p <= 0.5).
    if (nu_rule is True or (nu_rule == "auto" and prob.p > 0.5)) and prob.p < 1: kappa *= np.sqrt(0.7 / (1 - prob.p))
    for k in range(1, maxit + 1):
        g, r = prob.grad(c); u = c + lam * g
        c_new = np.where(np.abs(u) > kappa * np.linalg.norm(r), u, 0.0)
        if not np.isfinite(u).all(): res.hist.append((prob.pairs, -np.inf)); break
        S_new = c_new != 0
        if (S_new != S).any(): stable, solved = 0, False
        else: stable += 1
        c_prev, c, S = c, c_new, S_new
        idx = np.flatnonzero(S)
        if use_cg and stable >= 1 and len(idx) and not solved:
            g, _ = prob.grad(c); bS = g[idx]
            if bfull is None: bfull = prob.At(prob.y)
            cb = (lambda x: res.hist.append((prob.pairs, prob.snr(_embed(N, idx, x))))) if track else None
            x, _, _ = cg_support(prob, idx, c[idx], bS, xi, ncg, np.linalg.norm(bfull[idx]), cb)
            c[idx] = x; solved = True; info["cg_calls"] += 1
        res.hist.append((prob.pairs, prob.snr(c) if track else np.nan))
        if target_db is not None and res.hist[-1][1] >= target_db: break
        if np.linalg.norm(c - c_prev) / (np.linalg.norm(prob.y) / np.sqrt(prob.p)) < tol: info["stopped"] = True; break
        if np.linalg.norm(r) <= 1e-12 * np.linalg.norm(prob.y): break
    info["stop_pairs"] = prob.pairs; res.c = c; return res


def _embed(N, idx, x):
    c = np.zeros(N); c[idx] = x; return c


def prune(prob, c, a=5.0, tol=1e-9, ncg=80, fmax=60.0):
    """Backward pruning without K and sigma.  After one CG fit on the support S (s = |S|):
       RSS = ||y - A_S x||^2,  sigma_hat^2 = RSS/(m-s).
    Batch step: drop every j with F~_j = (m/N) x_j^2 / sigma_hat^2 <= a ln(N/s), refit once.
    Exact step: remove the weakest coefficient, refit by CG (warm start), F = (RSS_{s-1} - RSS_s)/sigma_hat^2; stop at the first removal with F > a ln(N/s_current).
    RSS needs no extra transform:  RSS = ||y||^2 - x.b_S - x.r  with the CG residual r.  Pairs are counted in prob.pairs.
    Returns (pruned c, number dropped in the batch step, number dropped in the exact step)."""
    N = prob.N; idx = np.flatnonzero(c)
    if len(idx) < 2: return c, 0, 0
    b = prob.At(prob.y); yy = float(prob.y @ prob.y)

    def fit(idx, x):
        bS = b[idx]; r = bS - prob.Fmv(idx, x)
        x, r, _ = cg_support(prob, idx, x, r, tol, ncg, max(np.linalg.norm(bS), 1e-300))
        return x, float(yy - x @ bS - x @ r)

    x, rss = fit(idx, c[idx].copy()); nb = 0
    s = len(idx); sig2 = rss / max(prob.m - s, 1)
    drop = (prob.m / N * x ** 2 / sig2 <= a * np.log(N / s)) if sig2 > 0 else np.zeros(s, bool)
    if drop.any() and (~drop).sum() >= 1:
        idx, x = idx[~drop], x[~drop]; nb = int(drop.sum()); x, rss = fit(idx, x)
    ne = 0
    while len(idx) > 1:
        thr = a * np.log(N / len(idx)); j = int(np.argmin(np.abs(x))); keep = np.arange(len(idx)) != j
        idx2, x2 = idx[keep], x[keep]; sig2 = rss / max(prob.m - len(idx), 1)
        x2, rss2 = fit(idx2, x2); F = (rss2 - rss) / sig2 if sig2 > 0 else np.inf
        if F > min(thr, fmax): break               # the rejected removal was fitted (counted) but is not kept
        idx, x, rss = idx2, x2, rss2; ne += 1
    out = np.zeros(N); out[idx] = x
    return out, nb, ne


def rescue(prob, nu=1.0, lam=1.0, tol=0.01, a=5.0, maxit=150, do_prune=True, use_cg=True, nu_rule="auto", prune_tol=1e-3):
    """RESCUE with the fixed defaults nu = 1, lam = 1.0, tol = 0.01, a = 5: no K, no sigma, no per-problem tuning.
    do_prune=False skips the pruning (residual-scaled threshold + CG + stop only); everything else is unchanged.
    Two defaults differ from the first version of this code: prune_tol=1e-3 (was 1e-9; exp_tol.py, exp_val.py, exp_scen.py, exp_ablate.py) and nu_rule="auto" (kappa is rescaled only when p > 0.5; unchanged for p <= 0.5).
    The first version is rescue(prob, prune_tol=1e-9, nu_rule=False).
    Returns a Result with .c, .info['stopped'], .info['pairs'] (total transform pairs including pruning), .info['n_batch'], .info['n_exact']."""
    R = rescue_core(prob, nu=nu, lam=lam, tol=tol, maxit=maxit, track=False, use_cg=use_cg, nu_rule=nu_rule)
    info = R.info; info.update(n_batch=0, n_exact=0, pairs=info["stop_pairs"])
    if do_prune and info["stopped"] is not None and np.count_nonzero(R.c) >= 2:
        R.c, info["n_batch"], info["n_exact"] = prune(prob, R.c, a=a, tol=prune_tol); info["pairs"] = prob.pairs
    return R
