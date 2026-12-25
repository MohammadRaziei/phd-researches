"""IMAT, Richardson-1, Richardson-2, Chebyshev, and SA-IMAT, with a common driver.

A(c), AH(r): forward operator and adjoint, p: fraction of observed samples, s = ||c_{i-1}||_0 / N.
One iteration = one transform pair (one A and one AH); the driver counts the calls.

  imat   : u = c + AH r                                        threshold T0 exp(-alpha (i-1))
  order1 : u = c + g1 AH r,            g1 = 1 / (p + s - 2 p s)  same threshold
  order2 : u = c + (1+b) g1 AH r + b (c - c_prev),  b = s (1-p) / (p (1-s))   same threshold
  sa     : the SA-IMAT iteration of the article (sections 5), no alpha

T0 = 0.9 max|u_1| for all methods.
"""
import time

import numpy as np

METHODS = ("imat", "order1", "order2", "cheb", "sa")


def cap_ratio(d, complex_coef=False):
    """Cap ratio k/m = 1/(1 + b ln(1/d)), b = 2 for real and 1 for complex coefficients (small-d weak transition)."""
    return 1.0 / (1.0 + (1.0 if complex_coef else 2.0) * np.log(1.0 / d))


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
    bt = 2 * rho ** 2 / (1 + rho ** 4)                   # T0/T2 (Chebyshev momentum), beta = rho^2
    if method == "cheb":                                 # no safety factor; alpha is tuned and there is no cap
        eta = 1.0
    return eta * (1 + bt) * gamma, bt, rho


def solve(method, prob, alpha=None, max_it=200, target=None, min_it=60, kappa=0.14, alpha_max=0.8, t0frac=0.9, cap=True, stop=False,
          res_tol=1e-3, stall_tol=1e-2, window=5):
    """cap (default on): SA-IMAT keeps at most ceil(m / (1 + 2 ln(1/p))) entries after thresholding.

    Run until the target SNR is hit (and at least min_it iterations were done) or max_it is reached.

    stop=True: ignore min_it and stop by a rule that does not use c_true: ||r|| < res_tol ||y||, or
    ||r_i - r_{i-window}|| <= stall_tol ||r_{i-window}||, with r_i = y - A c_i.

    Returns dict: stopped (True if the rule fired), hit (iterations to target or None), snr (list, dB, after each iteration), c_min (iterate after min_it iterations),
    t_hit / t_all (seconds spent in the iteration, excluding SNR bookkeeping), iters, pairs.
    """
    if method not in METHODS:
        raise ValueError(method)
    p, y, A, AH, c_true = prob.p, prob.y, prob.A, prob.AH, prob.c_true
    c = prev = np.zeros(prob.N)
    tau = None
    nc, hit, t_acc, t_hit, snr, c_min = np.linalg.norm(c_true), None, 0.0, None, [], None
    calls0 = prob.calls
    k_dt = int(np.ceil(prob.m * cap_ratio(prob.p, np.iscomplexobj(prob.c_true)))) if cap and method == "sa" else prob.N
    res, stopped, ny = [], False, np.linalg.norm(y)
    with np.errstate(all="ignore"):
        for i in range(1, max_it + 1):
            t = time.perf_counter()
            r = y - A(c)
            if stop and i > 1:  # r is the residual of the previous iterate
                res.append(r)
                stalled = len(res) > window and np.linalg.norm(res[-1] - res[-1 - window]) <= stall_tol * np.linalg.norm(res[-1 - window]) + 1e-12 * ny
                if np.linalg.norm(res[-1]) < res_tol * ny or stalled:
                    stopped = True
                    break
            g = AH(r)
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
            if not stop and hit is not None and i >= min_it:
                break
    return dict(stopped=stopped, hit=hit, snr=snr, t_hit=t_hit, t_all=t_acc, iters=len(snr), pairs=(prob.calls - calls0) / 2, c_min=c_min)
