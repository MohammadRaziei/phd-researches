"""Single-pass alternatives to RESCUE's second pass (Appendix app:alt of the paper).  None of them is part of RESCUE.

  rescue3  event-driven threshold: tau = kappa * beta * ||r||.  When the core settles (repeated support, CG solved, small change) and the unexplained
           fraction rho = RSS/||y||^2 of the current fit (free from the CG residual) exceeds rho_thr, the stop is not taken: beta <- gamma * beta and the
           iteration continues (restart=True resets the coefficients to zero).  beta_min = 1 reproduces RESCUE2's first pass.
  rescue_f threshold scaled by f(x_i), x_i = ||r_{i-1} - r_i|| / ||r_{i-1}||  (kind: lin, hyp = x/(x+fa), hypfloor = (x+fa*fb)/(x+fa), sig).
  rescue_h f(x_i) applied only through a smooth rho gate:  beta_i = 1 - g(rho_last) * (1 - f(x_i)),  gate limits [lo, hi].
All three use the same clean-up as RESCUE2 (rescue2._cleanup).  Tests: test_rescue3.py.  Experiments: exp_rescue3.py, exp_rescue3_full.py."""
import numpy as np
from core import cg_support
from rescue2 import kappa_of, _cleanup


def _core_event(prob, rho_thr=0.3, gamma=0.8, beta_min=0.5, lam=1.0, tol=0.01, ncg=30, xi=1e-3, maxit=150, cap_frac=0.5, restart=False):
    N, m = prob.N, prob.m; c = np.zeros(N); S = np.zeros(N, bool); stable, solved, bfull, stopped = 0, False, None, False
    kap = kappa_of(prob); cap = int(m * cap_frac); yy = float(prob.y @ prob.y); beta = 1.0; rss = None; events = 0
    for k in range(1, maxit + 1):
        g, r = prob.grad(c); u = c + lam * g
        keep = np.abs(u) > kap * beta * np.linalg.norm(r)
        if beta < 1.0 and keep.sum() > cap:
            keep = np.zeros(N, bool); keep[np.argpartition(-np.abs(u), cap)[:cap]] = True
        c_new = np.where(keep, u, 0.0)
        if not np.isfinite(u).all(): break
        S_new = c_new != 0
        if (S_new != S).any(): stable, solved, rss = 0, False, None
        else: stable += 1
        c_prev, c, S = c, c_new, S_new; idx = np.flatnonzero(S)
        if stable >= 1 and len(idx) and not solved:
            g2, _ = prob.grad(c)
            if bfull is None: bfull = prob.At(prob.y)
            x, rc, _ = cg_support(prob, idx, c[idx], g2[idx], xi, ncg, np.linalg.norm(bfull[idx])); c[idx] = x; solved = True
            rss = float(yy - x @ bfull[idx] - x @ rc)
        if np.linalg.norm(c - c_prev) / (np.linalg.norm(prob.y) / np.sqrt(prob.p)) < tol:
            if solved and rss is not None and rss / yy > rho_thr and beta > beta_min + 1e-12:
                beta = max(beta_min, beta * gamma); stable, solved, events = 0, False, events + 1
                if restart: c = np.zeros(N); S = np.zeros(N, bool)          # cold restart at the event (as RESCUE2's second pass)
                continue     # EVENT: stuck and unexplained -> lower
            stopped = True; break
        if np.linalg.norm(r) <= 1e-12 * np.linalg.norm(prob.y): break
    return c, stopped, beta, events


def rescue3(prob, tol_cg=1e-3, ncg=80, a=5.0, rho_thr=0.3, gamma=0.8, beta_min=0.5, maxit=150, restart=False):
    """Returns (c, info); info: pairs, beta, events, rho, stopped."""
    yy = float(prob.y @ prob.y); prob.pairs = 0.0
    c0, stopped, beta, events = _core_event(prob, rho_thr, gamma, beta_min, maxit=maxit, restart=restart)
    if np.count_nonzero(c0) >= 2: c, rss = _cleanup(prob, c0, beta, tol_cg, ncg, a)
    else: c = c0; rss = yy
    return c, dict(pairs=prob.pairs, beta=beta, events=events, rho=min(max(rss / yy, 0.0), 1.0), stopped=stopped)


# ---------------------------------------------------------------------------------------------------------------------------------------
# variant F: threshold multiplied by a smooth function of the relative step  x_i = ||r_{i-1} - r_i|| / ||r_{i-1}||  (= ||A (c_i - c_{i-1})|| / ||r_{i-1}||)
def make_f(kind, fa=0.1, x0=0.05, s=0.02, fb=0.5):
    if kind == "lin": return lambda x: x
    if kind == "hyp": return lambda x: x / (x + fa)
    if kind == "hypfloor": return lambda x: (x + fa * fb) / (x + fa)      # smooth floor: f(0) = fb, f(inf) = 1; fb = 0 gives x/(x+fa)
    if kind == "sig": return lambda x: 1.0 / (1.0 + np.exp(-(x - x0) / s))
    raise ValueError(kind)


def _core_f(prob, f, beta_min=0.5, lam=1.0, tol=0.01, ncg=30, xi=1e-3, maxit=150, cap_frac=0.5, trace=None):
    N, m = prob.N, prob.m; c = np.zeros(N); S = np.zeros(N, bool); stable, solved, bfull, stopped = 0, False, None, False
    kap = kappa_of(prob); cap = int(m * cap_frac); r_prev = None; b = 1.0
    for k in range(1, maxit + 1):
        g, r = prob.grad(c); u = c + lam * g; nr = np.linalg.norm(r)
        if r_prev is not None:
            x = np.linalg.norm(r_prev - r) / max(np.linalg.norm(r_prev), 1e-300); b = float(min(1.0, max(beta_min, f(x))))
            if trace is not None: trace.append((k, x, b, nr))
        r_prev = r
        keep = np.abs(u) > kap * b * nr
        if b < 1.0 and keep.sum() > cap:
            keep = np.zeros(N, bool); keep[np.argpartition(-np.abs(u), cap)[:cap]] = True
        c_new = np.where(keep, u, 0.0)
        if not np.isfinite(u).all(): break
        S_new = c_new != 0
        if (S_new != S).any(): stable, solved = 0, False
        else: stable += 1
        c_prev, c, S = c, c_new, S_new; idx = np.flatnonzero(S)
        if stable >= 1 and len(idx) and not solved:
            g2, _ = prob.grad(c)
            if bfull is None: bfull = prob.At(prob.y)
            xx, _, _ = cg_support(prob, idx, c[idx], g2[idx], xi, ncg, np.linalg.norm(bfull[idx])); c[idx] = xx; solved = True
        if np.linalg.norm(c - c_prev) / (np.linalg.norm(prob.y) / np.sqrt(prob.p)) < tol: stopped = True; break
        if nr <= 1e-12 * np.linalg.norm(prob.y): break
    return c, stopped, b


def rescue_f(prob, kind="hyp", beta_min=0.5, tol_cg=1e-3, ncg=80, a=5.0, maxit=150, **fkw):
    yy = float(prob.y @ prob.y); prob.pairs = 0.0
    c0, stopped, b = _core_f(prob, make_f(kind, **fkw), beta_min, maxit=maxit)
    if np.count_nonzero(c0) >= 2: c, rss = _cleanup(prob, c0, b, tol_cg, ncg, a)
    else: c = c0; rss = yy
    return c, dict(pairs=prob.pairs, beta=b, events=0, rho=min(max(rss / yy, 0.0), 1.0), stopped=stopped)


# ---------------------------------------------------------------------------------------------------------------------------------------
# variant H: f(x) acts only when the last CG fit left much unexplained (smooth rho gate, same [lo,hi] as RESCUE2's second-pass gate):
#   beta_i = 1 - g(rho_last) * (1 - f(x_i)),   rho_last = RSS/||y||^2 of the most recent CG solve (0 before the first one).
def _smooth(x): x = min(max(x, 0.0), 1.0); return 3 * x * x - 2 * x ** 3


def _core_h(prob, f, lo=0.3, hi=0.6, lam=1.0, tol=0.01, ncg=30, xi=1e-3, maxit=150, cap_frac=0.5, rho0=0.0):
    N, m = prob.N, prob.m; c = np.zeros(N); S = np.zeros(N, bool); stable, solved, bfull, stopped = 0, False, None, False
    kap = kappa_of(prob); cap = int(m * cap_frac); r_prev = None; b = 1.0; yy = float(prob.y @ prob.y); rho = rho0
    for k in range(1, maxit + 1):
        g, r = prob.grad(c); u = c + lam * g; nr = np.linalg.norm(r)
        if r_prev is not None:
            x = np.linalg.norm(r_prev - r) / max(np.linalg.norm(r_prev), 1e-300); b = float(1.0 - _smooth((rho - lo) / (hi - lo)) * (1.0 - min(1.0, max(0.0, f(x)))))
        r_prev = r
        keep = np.abs(u) > kap * b * nr
        if b < 1.0 and keep.sum() > cap:
            keep = np.zeros(N, bool); keep[np.argpartition(-np.abs(u), cap)[:cap]] = True
        c_new = np.where(keep, u, 0.0)
        if not np.isfinite(u).all(): break
        S_new = c_new != 0
        if (S_new != S).any(): stable, solved = 0, False
        else: stable += 1
        c_prev, c, S = c, c_new, S_new; idx = np.flatnonzero(S)
        if stable >= 1 and len(idx) and not solved:
            g2, _ = prob.grad(c)
            if bfull is None: bfull = prob.At(prob.y)
            xx, rc, _ = cg_support(prob, idx, c[idx], g2[idx], xi, ncg, np.linalg.norm(bfull[idx])); c[idx] = xx; solved = True
            rho = min(max(float(yy - xx @ bfull[idx] - xx @ rc) / yy, 0.0), 1.0)
        if np.linalg.norm(c - c_prev) / (np.linalg.norm(prob.y) / np.sqrt(prob.p)) < tol: stopped = True; break
        if nr <= 1e-12 * np.linalg.norm(prob.y): break
    return c, stopped, b


def rescue_h(prob, fa=0.02, lo=0.3, hi=0.6, tol_cg=1e-3, ncg=80, a=5.0, maxit=150, rho0=0.0):
    yy = float(prob.y @ prob.y); prob.pairs = 0.0
    c0, stopped, b = _core_h(prob, make_f("hypfloor", fa=fa, fb=0.0), lo, hi, maxit=maxit, rho0=rho0)
    if np.count_nonzero(c0) >= 2: c, rss = _cleanup(prob, c0, b, tol_cg, ncg, a)
    else: c = c0; rss = yy
    return c, dict(pairs=prob.pairs, beta=b, events=0, rho=min(max(rss / yy, 0.0), 1.0), stopped=stopped)
