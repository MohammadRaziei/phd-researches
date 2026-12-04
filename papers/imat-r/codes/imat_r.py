"""IMAT with a step that follows the current support (IMAT-R) next to IMAT with the fixed step.
Step rules:  lam = 1.8 (fixed, as published)  |  lam = 'richardson':  gamma_S = 1/(p + s - 2ps),  s = |S_{k-1}|/N  (closed form, no transform, no estimate)
             lam = 'exact':  gamma_S = 2/(a_S + b_S) from the extreme eigenvalues of F_S  (diagnostic: dense eigenvalues, NOT counted in the pairs)."""
import numpy as np
from core import Result


def richardson_step(p, s):
    s = min(s, 0.95)
    return 1.0 / (p + s - 2 * p * s)


def _psi(prob):
    """Dense synthesis matrix of the transform (cached; diagnostic use only)."""
    if not hasattr(prob, "_Psi"):
        prob._Psi = np.column_stack([prob._syn(e) for e in np.eye(prob.N)])
    return prob._Psi


def restricted_operator(prob, idx):
    """Dense A_S = M Psi D restricted to the columns idx (diagnostic only; no transform pairs are counted)."""
    return (prob.mask[:, None] * _psi(prob))[:, idx] * prob.d[idx]


def spectral_edges(prob, idx):
    """Extreme eigenvalues (a_S, b_S) of F_S = A_S^T A_S on the range of F_S (zero eigenvalues of a rank-deficient F_S are ignored: with consistent data the error has no
    component there that the iteration could change).  Diagnostic only."""
    AS = restricted_operator(prob, idx); ev = np.linalg.eigvalsh(AS.T @ AS); ev = ev[ev > 1e-9 * ev[-1]]
    return ev[0], ev[-1]


def imat_r(prob, lam="richardson", alpha=0.1, t0frac=0.9, maxit=300, target_db=None, track=True):
    """c <- H_tau( c + lam_k A^T (y - A c) ),  tau_k = T0 exp(-alpha (k-1)),  T0 = t0frac * max|u_1|.  One pair per iteration for every step rule."""
    N = prob.N; prob.pairs = 0.0
    c = np.zeros(N); S = np.zeros(N, bool); T0 = None; res = Result(c); res.info = dict(steps=[])
    for k in range(1, maxit + 1):
        g, r = prob.grad(c); idx = np.flatnonzero(S)
        if lam == "richardson": lk = richardson_step(prob.p, len(idx) / N)
        elif lam == "exact" and len(idx):
            a, b = spectral_edges(prob, idx); lk = 2.0 / (a + b)
        elif lam == "exact": lk = 1.0 / prob.p          # empty support: no operator to inspect
        else: lk = float(lam)
        res.info["steps"].append(lk)
        u = c + lk * g
        if T0 is None: T0 = t0frac * np.abs(u).max()
        c = np.where(np.abs(u) > T0 * np.exp(-alpha * (k - 1)), u, 0.0); S = c != 0
        if not np.isfinite(u).all(): res.hist.append((prob.pairs, -np.inf)); break
        res.hist.append((prob.pairs, prob.snr(c) if track else np.nan))
        if target_db is not None and res.hist[-1][1] >= target_db: break
        if np.linalg.norm(r) <= 1e-12 * np.linalg.norm(prob.y): break
    res.info["stop_pairs"] = prob.pairs; res.c = c; return res
