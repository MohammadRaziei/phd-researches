"""Shared helpers: Legendre skew matrix of Z_q, tr(A_S^4), hill-climb search."""
import numpy as np


def legendre_matrix(q):
    """X[a,b] = chi(b-a) (Legendre symbol), int8, skew-symmetric when q = 3 mod 4."""
    qr = np.full(q, -1, dtype=np.int8)
    qr[0] = 0
    qr[(np.arange(1, q, dtype=np.int64) ** 2) % q] = 1
    idx = (np.arange(q)[None, :] - np.arange(q)[:, None]) % q
    return qr[idx]


def sub(X, S):
    return X[np.ix_(S, S)].astype(np.float64)


def tr4(A):
    """tr(A^4) = ||A^2||_F^2 for A skew (A^2 symmetric)."""
    B = A @ A
    return float((B * B).sum())


def climb(X, k, steps, rng, cand=15, S0=None, patience=4):
    """Greedy swap hill-climb maximising tr(A_S^4). Returns (value/k^3, S).
    Stops after `patience` consecutive steps without an improving swap."""
    q = X.shape[0]
    S = rng.choice(q, k, replace=False) if S0 is None else S0.copy()
    cur = tr4(sub(X, S))
    stall = 0
    for _ in range(steps):
        A = sub(X, S)
        A2 = A @ A
        d = (A2 * A2).sum(1)                       # (A^4)_ii
        out = np.setdiff1d(np.arange(q), S)
        sc = np.abs(X[np.ix_(out, S)].astype(np.float64) @ (A2 @ np.ones(k)))
        cs = out[np.argsort(-sc)[:cand]]
        drop = np.argsort(d)[:cand]
        for _ in range(cand):
            i = rng.choice(drop)
            v = rng.choice(cs)
            T = S.copy()
            T[i] = v
            val = tr4(sub(X, T))
            if val > cur:
                cur, S = val, T
                stall = 0
                break
        else:
            stall += 1
            if stall >= patience:
                break
    return cur / k ** 3, S


def ils(X, k, rng, rounds=40, kick=3, steps=400, cand=15):
    """Iterated local search: climb, then kick `kick` random vertices and
    re-climb; keep the better of the two. Returns (best value/k^3, S)."""
    q = X.shape[0]
    best, S = climb(X, k, steps, rng, cand)
    for _ in range(rounds):
        T = S.copy()
        pos = rng.choice(k, kick, replace=False)
        pool = np.setdiff1d(np.arange(q), T)
        T[pos] = rng.choice(pool, kick, replace=False)
        v, T = climb(X, k, steps, rng, cand, S0=T)
        if v > best:
            best, S = v, T
    return best, S
