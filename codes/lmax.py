"""Hill-climb / ILS maximising the spectral norm ||A_S|| (= sigma_max of the skew
Legendre submatrix; delta_S = ||X_S||/sqrt(q)). Objective reported as ||A_S||^4 / k^3."""
import numpy as np
from common import sub


def lam2(A):
    """top eigenvalue of -A^2 = sigma_max^2 (A skew), plus top-2 eigenvectors."""
    w, V = np.linalg.eigh(-(A @ A))
    return float(w[-1]), V[:, -2:]


def climb_l(X, k, steps, rng, cand=15, S0=None, patience=4):
    q = X.shape[0]
    S = rng.choice(q, k, replace=False) if S0 is None else S0.copy()
    cur, U = lam2(sub(X, S))
    stall = 0
    for _ in range(steps):
        wS = (U ** 2).sum(1)
        out = np.setdiff1d(np.arange(q), S)
        ov = (((X[np.ix_(out, S)].astype(np.float64) @ U)) ** 2).sum(1)
        cs = out[np.argsort(-ov)[:cand]]
        drop = np.argsort(wS)[:cand]
        for _ in range(cand):
            T = S.copy()
            T[rng.choice(drop)] = rng.choice(cs)
            val, U2 = lam2(sub(X, T))
            if val > cur:
                cur, S, U = val, T, U2
                stall = 0
                break
        else:
            stall += 1
            if stall >= patience:
                break
    return cur, S


def ils_l(X, k, rng, rounds=20, kick=3, steps=300, cand=15):
    q = X.shape[0]
    best, S = climb_l(X, k, steps, rng, cand)
    for _ in range(rounds):
        T = S.copy()
        pos = rng.choice(k, kick, replace=False)
        T[pos] = rng.choice(np.setdiff1d(np.arange(q), T), kick, replace=False)
        v, T = climb_l(X, k, steps, rng, cand, S0=T)
        if v > best:
            best, S = v, T
    return best, S          # best = sigma_max^2
