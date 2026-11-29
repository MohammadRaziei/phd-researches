"""Reference algorithms from the literature, on the same Problem / pair-counting protocol as imat_accel.run.

NIHT, HTP, CGIHT, CGIHT restarted: Blanchard, Tanner, Wei, "CGIHT: Conjugate gradient iterative hard thresholding for compressed
sensing and matrix completion", Inf. Inference 2015, Algs. 6, 7, 1, 2 (written from the pseudo-code of that paper).
AMP: Donoho, Maleki, Montanari, PNAS 2009, soft threshold  tau_t = theta * ||z_t|| / sqrt(m)  (residual-proportional, the standard AMP rule).

All of them need the sparsity K (AMP needs theta instead); IMAT / T2 do not. Every call of A / At / Fmv adds its half / half / one pair to
prob.pairs, so the costs below are counted, not estimated.  Each run appends (pairs, SNR) after every iteration and can stop at target_db.
Not the original NIHT step-size safeguard: Alg. 6 of the CGIHT paper (no safeguard when the support changes) is implemented."""
import numpy as np
from imat_accel import Result


def _topk(v, K):
    return np.sort(np.argpartition(-np.abs(v), K - 1)[:K])


def _proj(v, T):
    out = np.zeros_like(v); out[T] = v[T]; return out


def _init(prob, K):
    prob.pairs = 0.0
    w = prob.At(prob.y)                                   # w_{-1} = A^* y  (0.5 pair)
    T = _topk(w, K); x = _proj(w, T)
    return w, T, x


def _discrepancy(prob, resid_vec, S_size, stop_sigma, eta, stop_dof):
    """Discrepancy principle (as in run(stop_sigma=...)): ||y - A x|| <= eta sigma sqrt(m - |S|); needs no knowledge of the true signal."""
    return bool(stop_sigma) and np.linalg.norm(resid_vec) <= eta * stop_sigma * np.sqrt(max(prob.m - (S_size if stop_dof else 0), 1))


def _finish(prob, res, x, stopped):
    res.c = x; res.info = dict(stopped=stopped, stop_pairs=prob.pairs); return res


def _record(prob, res, x, target_db):
    s = prob.snr(x); res.hist.append((prob.pairs, s))
    return (target_db is not None and s >= target_db) or not np.isfinite(x).all()


def run_niht(prob, K, maxit=300, target_db=None, stop_sigma=None, eta=1.1, stop_dof=True):
    """Alg. 6: omega = ||P_T r||^2 / ||A P_T r||^2 with r = A^*(y - A x).  1.5 pairs / iteration."""
    _, T, x = _init(prob, K); res = Result(x); stopped = False
    for _ in range(maxit):
        rv = prob.y - prob.A(x)
        if _discrepancy(prob, rv, len(T), stop_sigma, eta, stop_dof): stopped = True; break
        r = prob.At(rv); rT = _proj(r, T)
        den = np.linalg.norm(prob.A(rT)) ** 2
        if not (np.isfinite(den) and den > 0): break
        w = x + (rT @ rT) / den * r
        T = _topk(w, K); x = _proj(w, T)
        if _record(prob, res, x, target_db): break
    return _finish(prob, res, x, stopped)


def _cg_ls(prob, T, b, x0, ncg, xi):
    """Least squares on support T: (A_T^T A_T) v = b_T by CG, started at x0_T.  1 pair per mat-vec (+1 for the initial residual)."""
    v = x0[T].copy(); bT = b[T]; nb = np.linalg.norm(bT)
    r = bT - prob.Fmv(T, v); pdir = r.copy(); rs = r @ r
    for _ in range(ncg):
        if np.sqrt(rs) <= xi * nb: break
        Fp = prob.Fmv(T, pdir); den = pdir @ Fp
        if not (np.isfinite(den) and den > 0): break
        a = rs / den; v += a * pdir; r -= a * Fp; rs_new = r @ r
        pdir = r + (rs_new / rs) * pdir; rs = rs_new
    out = np.zeros(prob.N); out[T] = v; return out


def run_htp(prob, K, maxit=300, target_db=None, ncg=30, xi=1e-3, stop_sigma=None, eta=1.1, stop_dof=True):
    """Alg. 7: NIHT step, then x = argmin ||y - A_T x_T|| on the new support by CG (ncg, xi as for M2 of the report)."""
    b, T, x = _init(prob, K); res = Result(x); stopped = False
    for _ in range(maxit):
        rv = prob.y - prob.A(x)
        if _discrepancy(prob, rv, len(T), stop_sigma, eta, stop_dof): stopped = True; break
        r = prob.At(rv); rT = _proj(r, T)
        den = np.linalg.norm(prob.A(rT)) ** 2
        if not (np.isfinite(den) and den > 0): break
        w = x + (rT @ rT) / den * r
        T = _topk(w, K); x = _cg_ls(prob, T, b, w, ncg, xi)
        if _record(prob, res, x, target_db): break
    return _finish(prob, res, x, stopped)


def run_cgiht(prob, K, maxit=300, target_db=None, restarted=False, stop_sigma=None, eta=1.1, stop_dof=True):
    """Alg. 1 (restarted=False; beta from conjugacy, 2 pairs / iteration) or Alg. 2 (restarted=True; beta = ||P_T r||^2 / ||P_T r_prev||^2 if the
    support did not change, else 0; 1.5 pairs / iteration)."""
    _, T, x = _init(prob, K); res = Result(x)
    p_prev = None; T_prev = None; rT2_prev = None; stopped = False
    for l in range(1, maxit + 1):
        rv = prob.y - prob.A(x)
        if _discrepancy(prob, rv, len(T), stop_sigma, eta, stop_dof): stopped = True; break
        r = prob.At(rv); rT = _proj(r, T)
        if not restarted:
            ArT = prob.A(rT)
            if l == 1: beta = 0.0; ApT = ArT
            else:
                Apprev = prob.A(_proj(p_prev, T)); den = Apprev @ Apprev
                if not (np.isfinite(den) and den > 0): break
                beta = -(ArT @ Apprev) / den; ApT = ArT + beta * Apprev        # A P_T p = A P_T r + beta A P_T p_prev (linearity)
            p = r + beta * p_prev if l > 1 else r
            den2 = ApT @ ApT
            if not (np.isfinite(den2) and den2 > 0): break
            alpha = (rT @ _proj(p, T)) / den2
        else:
            rT2 = rT @ rT
            beta = rT2 / rT2_prev if (l > 1 and T_prev is not None and np.array_equal(T, T_prev)) else 0.0
            p = r + beta * p_prev if l > 1 else r
            den2 = np.linalg.norm(prob.A(_proj(p, T))) ** 2
            if not (np.isfinite(den2) and den2 > 0): break
            alpha = rT2 / den2; rT2_prev = rT2
        w = x + alpha * p
        T_prev = T; T = _topk(w, K); x = _proj(w, T); p_prev = p
        if _record(prob, res, x, target_db): break
    return _finish(prob, res, x, stopped)


def run_amp(prob, theta, maxit=300, target_db=None, stop_sigma=None, eta=1.1, stop_dof=True, debias=False):
    """First-order AMP with soft threshold tau = theta ||z|| / sqrt(m), A scaled by 1/sqrt(p) so that columns have unit norm.  1 pair / iteration."""
    prob.pairs = 0.0; s = 1.0 / np.sqrt(prob.p); m = prob.m
    yt = s * prob.y; x = np.zeros(prob.N); z = yt.copy(); res = Result(x); stopped = False
    if debias: b = prob.At(prob.y); prev = None                                # debias: once the support has not changed, least squares on it (CG, counted) and the discrepancy test on that estimate
    for _ in range(maxit):
        u = x + s * prob.At(z)
        xn = np.sign(u) * np.maximum(np.abs(u) - theta * np.linalg.norm(z) / np.sqrt(m), 0.0)
        rt = yt - s * prob.A(xn); z = rt + (np.count_nonzero(xn) / m) * z       # Onsager term
        x = xn
        if _record(prob, res, x, target_db): break
        if debias and stop_sigma:
            sup = np.flatnonzero(xn)
            if 0 < len(sup) < m and prev is not None and np.array_equal(sup, prev):
                xl = _cg_ls(prob, sup, b, xn, 30, 1e-3)
                if _discrepancy(prob, prob.y - prob.A(xl), len(sup), stop_sigma, eta, stop_dof):
                    x = xl; _record(prob, res, x, target_db); stopped = True; break
            prev = sup
        elif _discrepancy(prob, rt / s, int(np.count_nonzero(xn)), stop_sigma, eta, stop_dof): stopped = True; break      # true residual y - A x_n (raw AMP)
        if not np.isfinite(z).all(): break
    return _finish(prob, res, x, stopped)


RUNNERS = {"niht": run_niht, "htp": run_htp, "cgiht": run_cgiht, "cgiht_r": lambda pr, **kw: run_cgiht(pr, restarted=True, **kw), "amp": run_amp}


def run_baseline(name, prob, target_db=None, maxit=300, **kw):
    with np.errstate(all="ignore"): return RUNNERS[name](prob, maxit=maxit, target_db=target_db, **kw)
