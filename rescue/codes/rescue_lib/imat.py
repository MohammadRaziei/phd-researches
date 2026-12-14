"""IMAT: iterative method with adaptive thresholding (Marvasti et al.), with the exponential threshold schedule."""
from __future__ import annotations

import numpy as np

from .problem import Problem, Result


def imat(prob: Problem, *, alpha=0.1, step=1.0, t0_frac=0.9, max_iter=300, stop_tol=None, target_db=None,
         history=None) -> Result:
    """IMAT in the coefficient domain.

        u_i = c_{i-1} + step * A^T (y - A c_{i-1}),    c_i = H_{tau_i}(u_i),    tau_i = T0 exp(-alpha (i-1)),

    with T0 = t0_frac * max_j |u_1j|.  Stopping rules (all optional, none needs K or sigma):

    stop_tol   stop when ||c_i - c_{i-1}|| / (||y|| / sqrt(p)) < stop_tol (``stopped`` is then True);
    target_db  oracle stop when the SNR against the true coefficients reaches target_db (benchmark only).

    ``history``, if a list, receives ``(pairs, snr_db)`` after every iteration.
    """
    prob.reset_cost()
    n = prob.N
    c = np.zeros(n)
    t0 = None
    stopped = False
    y_scale = np.linalg.norm(prob.y) / np.sqrt(prob.p)
    track = history is not None or target_db is not None
    for k in range(1, max_iter + 1):
        g, r = prob.gradient(c)
        u = c + step * g
        if t0 is None:
            t0 = t0_frac * np.abs(u).max()
        c_prev, c = c, np.where(np.abs(u) > t0 * np.exp(-alpha * (k - 1)), u, 0.0)
        if not np.isfinite(u).all():
            if history is not None:
                history.append((prob.pairs, -np.inf))
            break
        snr = prob.snr(c) if track else np.nan
        if history is not None:
            history.append((prob.pairs, snr))
        if target_db is not None and snr >= target_db:
            break
        if stop_tol and np.linalg.norm(c - c_prev) / y_scale < stop_tol:
            stopped = True
            break
        if np.linalg.norm(r) <= 1e-12 * np.linalg.norm(prob.y):
            break
    return Result(c=c, stopped=stopped, pairs=prob.pairs)
