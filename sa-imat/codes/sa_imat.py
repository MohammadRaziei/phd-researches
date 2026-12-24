"""IMAT, first-order (O1) and second-order (O2) Richardson IMAT, and SA-IMAT, with a common driver.

A(c), AH(r): forward operator and adjoint, p: fraction of observed samples, s = ||c_{i-1}||_0 / N.
One iteration = one transform pair (one A and one AH); the driver counts the calls.

  imat   : u = c + AH r                                        threshold T0 exp(-alpha (i-1))
  order1 : u = c + g1 AH r,            g1 = 1 / (p + s - 2 p s)  same threshold
  order2 : u = c + (1+b) g1 AH r + b (c - c_prev),  b = s (1-p) / (p (1-s))   same threshold
  sa     : the SA-IMAT iteration of the article (sections 5), no alpha

T0 = 0.9 max|u_1| for all methods.
"""
import time
from functools import lru_cache

import numpy as np
from scipy.stats import norm

METHODS = ("imat", "order1", "order2", "sa")


@lru_cache(maxsize=None)
def rho_dt(d):
    """Donoho-Tanner l1 weak transition k/m at d = m/N."""
    z = np.linspace(1e-4, 8, 80000)
    q = (1 + z * z) * norm.cdf(-z) - z * norm.pdf(z)
    return float(np.max((1 - 2 * q / d) / (1 + z * z - 2 * q)))


def step_params(method, p, s, eta=0.85):
    """Return (step, momentum beta, rho) for the current support density s."""
    if method == "imat":
        return 1.0, 0.0, None
    if method == "order1":
        return 1.0 / (p + s - 2 * p * s), 0.0, None
    if method == "order2":
        beta = s * (1 - p) / (p * (1 - s))
        return (1 + beta) / (p + s - 2 * p * s), beta, None
    mu_lo = (np.sqrt(p * (1 - s)) - np.sqrt(s * (1 - p))) ** 2
    mu_hi = 1.0 if p + s > 1 else (np.sqrt(p * (1 - s)) + np.sqrt(s * (1 - p))) ** 2
    gamma = 2 / (mu_lo + mu_hi)
    rho = (np.sqrt(mu_hi) - np.sqrt(mu_lo)) / (np.sqrt(mu_hi) + np.sqrt(mu_lo))
    bt = 2 * rho ** 2 / (1 + rho ** 2)                   # beta~ = 2 beta / (1 + beta) < 1 for beta < 1
    return eta * (1 + bt) * gamma, bt, rho


def solve(method, prob, alpha=None, max_it=200, target=None, min_it=60, kappa=0.14, alpha_max=0.8, t0frac=0.9, cap=False):
    """cap (default off): SA-IMAT keeps at most floor(m * rho_dt(p)) entries after thresholding.

    Run until the target SNR is hit (and at least min_it iterations were done) or max_it is reached.

    Returns dict: hit (iterations to target or None), snr (list, dB, after each iteration), c_min (iterate after min_it iterations),
    t_hit / t_all (seconds spent in the iteration, excluding SNR bookkeeping), iters, pairs.
    """
    if method not in METHODS:
        raise ValueError(method)
    p, y, A, AH, c_true = prob.p, prob.y, prob.A, prob.AH, prob.c_true
    c = prev = np.zeros(prob.N)
    tau = None
    nc, hit, t_acc, t_hit, snr, c_min = np.linalg.norm(c_true), None, 0.0, None, [], None
    calls0 = prob.calls
    k_dt = int(prob.m * rho_dt(prob.p)) if cap and method == "sa" else prob.N
    with np.errstate(all="ignore"):
        for i in range(1, max_it + 1):
            t = time.perf_counter()
            g = AH(y - A(c))
            s = np.count_nonzero(c) / prob.N
            gamma, beta, rho = step_params(method, p, s)
            u = c + gamma * g + beta * (c - prev)
            if tau is None:
                tau = t0frac * np.abs(u).max()
            elif method == "sa":
                tau *= np.exp(-(alpha_max if rho <= 0 else min(alpha_max, kappa * np.log(1 / rho))))
            else:
                tau *= np.exp(-alpha)
            prev, c = c, np.where(np.abs(u) > tau, u, 0.0)
            if np.count_nonzero(c) > k_dt:  # keep only the k_dt largest
                c[np.argpartition(np.abs(c), prob.N - k_dt)[:prob.N - k_dt]] = 0.0
            t_acc += time.perf_counter() - t
            e = np.linalg.norm(c - c_true)
            v = 20 * np.log10(nc / e) if (e > 0 and np.isfinite(e)) else (300.0 if e == 0 else -300.0)
            snr.append(v)
            if i == min_it: c_min = c.copy()
            if target is not None and hit is None and v >= target:
                hit, t_hit = i, t_acc
            if hit is not None and i >= min_it:
                break
    return dict(hit=hit, snr=snr, t_hit=t_hit, t_all=t_acc, iters=len(snr), pairs=(prob.calls - calls0) / 2, c_min=c_min)
