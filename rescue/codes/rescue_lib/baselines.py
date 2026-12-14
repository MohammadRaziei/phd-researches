"""Reference algorithms that need the sparsity K (and here also the noise level for stopping).

NIHT, HTP, CGIHT and restarted CGIHT follow Blumensath-Davies (NIHT), Foucart (HTP) and Blanchard-Tanner-Wei
(CGIHT, Algs. 1, 2, 6, 7 of Inf. Inference 2015).  They are written on the same ``Problem`` / pair-counting protocol as
IMAT and RESCUE.  Stopping: discrepancy principle  ||y - A x|| <= eta * sigma * sqrt(m - K)  with the true sigma
(``eta = 1.1``), so they are given both K and sigma, which IMAT and RESCUE do not have.  The NIHT step-size safeguard
of the original paper is not implemented (Alg. 6 of the CGIHT paper has none).
"""
from __future__ import annotations

import numpy as np

from .problem import Problem, Result


def _top_k(v, k):
    return np.sort(np.argpartition(-np.abs(v), k - 1)[:k])


def _restrict(v, support):
    out = np.zeros_like(v)
    out[support] = v[support]
    return out


def _start(prob: Problem, k):
    """x_0 = H_K(A^T y); returns (A^T y, support, x_0)."""
    prob.reset_cost()
    w = prob.adjoint(prob.y)
    support = _top_k(w, k)
    return w, support, _restrict(w, support)


def _discrepancy_met(prob, residual, k, sigma, eta=1.1):
    return bool(sigma) and np.linalg.norm(residual) <= eta * sigma * np.sqrt(max(prob.m - k, 1))


def _ls_by_cg(prob, support, rhs, x0, steps=30, tol=1e-3):
    """Least squares on ``support`` by CG started at x0 (one pair per step, plus one for the initial residual)."""
    v = x0[support].copy()
    b_s = rhs[support]
    b_norm = np.linalg.norm(b_s)
    r = b_s - prob.gram_apply(support, v)
    direction = r.copy()
    rr = r @ r
    for _ in range(steps):
        if np.sqrt(rr) <= tol * b_norm:
            break
        gd = prob.gram_apply(support, direction)
        curvature = direction @ gd
        if not (np.isfinite(curvature) and curvature > 0):
            break
        alpha = rr / curvature
        v += alpha * direction
        r -= alpha * gd
        rr_new = r @ r
        direction = r + (rr_new / rr) * direction
        rr = rr_new
    out = np.zeros(prob.N)
    out[support] = v
    return out


def _result(prob, x, stopped):
    return Result(c=x, stopped=stopped, pairs=prob.pairs)


def niht(prob: Problem, k: int, sigma: float, max_iter=150, history=None) -> Result:
    """Normalized IHT (1.5 pairs per iteration)."""
    _, support, x = _start(prob, k)
    stopped = False
    for _ in range(max_iter):
        residual = prob.y - prob.forward(x)
        if _discrepancy_met(prob, residual, k, sigma):
            stopped = True
            break
        g = prob.adjoint(residual)
        g_s = _restrict(g, support)
        den = np.linalg.norm(prob.forward(g_s)) ** 2
        if not (np.isfinite(den) and den > 0):
            break
        w = x + (g_s @ g_s) / den * g
        support = _top_k(w, k)
        x = _restrict(w, support)
        if history is not None:
            history.append((prob.pairs, prob.snr(x)))
        if not np.isfinite(x).all():
            break
    return _result(prob, x, stopped)


def htp(prob: Problem, k: int, sigma: float, max_iter=150, history=None) -> Result:
    """Hard thresholding pursuit: NIHT step, then least squares on the new support by CG."""
    rhs, support, x = _start(prob, k)
    stopped = False
    for _ in range(max_iter):
        residual = prob.y - prob.forward(x)
        if _discrepancy_met(prob, residual, k, sigma):
            stopped = True
            break
        g = prob.adjoint(residual)
        g_s = _restrict(g, support)
        den = np.linalg.norm(prob.forward(g_s)) ** 2
        if not (np.isfinite(den) and den > 0):
            break
        w = x + (g_s @ g_s) / den * g
        support = _top_k(w, k)
        x = _ls_by_cg(prob, support, rhs, w)
        if history is not None:
            history.append((prob.pairs, prob.snr(x)))
        if not np.isfinite(x).all():
            break
    return _result(prob, x, stopped)


def cgiht(prob: Problem, k: int, sigma: float, max_iter=150, restarted=True, history=None) -> Result:
    """CGIHT (restarted=False: beta from conjugacy, 2 pairs per iteration) or restarted CGIHT (restarted=True:
    beta = ||P_T r||^2 / ||P_T r_prev||^2 while the support does not change, else 0; 1.5 pairs per iteration)."""
    _, support, x = _start(prob, k)
    direction_prev = support_prev = rt2_prev = None
    stopped = False
    for it in range(1, max_iter + 1):
        residual = prob.y - prob.forward(x)
        if _discrepancy_met(prob, residual, k, sigma):
            stopped = True
            break
        g = prob.adjoint(residual)
        g_s = _restrict(g, support)
        if not restarted:
            a_g = prob.forward(g_s)
            if it == 1:
                beta, a_dir = 0.0, a_g
            else:
                a_prev = prob.forward(_restrict(direction_prev, support))
                den = a_prev @ a_prev
                if not (np.isfinite(den) and den > 0):
                    break
                beta = -(a_g @ a_prev) / den
                a_dir = a_g + beta * a_prev          # A P_T p = A P_T r + beta A P_T p_prev
            direction = g + beta * direction_prev if it > 1 else g
            den2 = a_dir @ a_dir
            if not (np.isfinite(den2) and den2 > 0):
                break
            alpha = (g_s @ _restrict(direction, support)) / den2
        else:
            rt2 = g_s @ g_s
            same = it > 1 and support_prev is not None and np.array_equal(support, support_prev)
            beta = rt2 / rt2_prev if same else 0.0
            direction = g + beta * direction_prev if it > 1 else g
            den2 = np.linalg.norm(prob.forward(_restrict(direction, support))) ** 2
            if not (np.isfinite(den2) and den2 > 0):
                break
            alpha = rt2 / den2
            rt2_prev = rt2
        w = x + alpha * direction
        support_prev, support = support, _top_k(w, k)
        x = _restrict(w, support)
        direction_prev = direction
        if history is not None:
            history.append((prob.pairs, prob.snr(x)))
        if not np.isfinite(x).all():
            break
    return _result(prob, x, stopped)


def cgiht_restarted(prob: Problem, k: int, sigma: float, **kwargs) -> Result:
    return cgiht(prob, k, sigma, restarted=True, **kwargs)
