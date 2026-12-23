"""Reference methods that do not need the sparsity K, on the same cost counting as sa_imat.py (one A or AH call = half a pair).

Each method is a generator that yields its current estimate; solve_gen() records the pairs spent and the SNR after every yield.
  fista_c : FISTA for the LASSO with continuation of lambda  (parameters: decay q, floor f)           [Beck-Teboulle 2009]
  amp     : approximate message passing, soft threshold tau = theta ||z|| / sqrt(m)                   [Donoho-Maleki-Montanari 2009]
  sl0     : smoothed-l0 with projection onto {x : A x = y}  (parameters: sigma decay c, sigma_min)  [Mohimani et al. 2009]
For A = M Psi (mask M, orthonormal Psi) the pseudo-inverse of A is A^H on the observed samples, so the SL0 projection costs one pair.
In S4 the transfer-domain filter D breaks this; there the projection is replaced by one Landweber step x - A^H(Ax - y).
"""
import time
import numpy as np


def fista_c(prob, q, f, max_pairs=200):
    A, AH, y = prob.A, prob.AH, prob.y
    z = x = np.zeros(prob.N); t = 1.0
    lam0 = 0.9 * np.abs(AH(y)).max(); lam = lam0                      # ||A||_2 <= 1: step 1
    for _ in range(max_pairs):
        u = z + AH(y - A(z))
        xn = np.sign(u) * np.maximum(np.abs(u) - lam, 0.0)
        tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = xn + (t - 1) / tn * (xn - x)
        x, t = xn, tn
        lam = max(f * lam0, lam * q)
        yield x


def amp(prob, theta, max_pairs=200):
    A, AH, y = prob.A, prob.AH, prob.y
    s, m = 1 / np.sqrt(prob.p), prob.m
    yt = s * y; x = np.zeros(prob.N); z = yt.copy()
    for _ in range(max_pairs):
        u = x + s * AH(z)
        xn = np.sign(u) * np.maximum(np.abs(u) - theta * np.linalg.norm(z) / np.sqrt(m), 0.0)
        z = yt - s * A(xn) + (np.count_nonzero(xn) / m) * z              # Onsager term
        x = xn
        yield x


def sl0(prob, c, sigma_min, L=3, mu=2.0, max_pairs=200):
    A, AH, y = prob.A, prob.AH, prob.y
    x = AH(y)
    sigma = 2 * np.abs(x).max()
    yield x
    while True:
        for _ in range(L):
            x = x - mu * x * np.exp(-x * x / (2 * sigma * sigma))
            x = x - AH(A(x) - y)
            yield x
        sigma = max(sigma_min, sigma * c)


def solve_gen(gen, prob, target, max_pairs=200, min_pairs=60):
    """Drive a generator; x-axis = pairs spent (calls / 2). Returns hit (pairs to the target or None), snr60, t_hit, t_all."""
    c_true, nc = prob.c_true, np.linalg.norm(prob.c_true)
    calls0, t_acc, hit, t_hit, snr60 = prob.calls, 0.0, None, None, None
    with np.errstate(all="ignore"):
        while True:
            t = time.perf_counter()
            x = next(gen)
            t_acc += time.perf_counter() - t
            pairs = (prob.calls - calls0) / 2
            e = np.linalg.norm(x - c_true)
            v = 20 * np.log10(nc / e) if (e > 0 and np.isfinite(e)) else (300.0 if e == 0 else -300.0)
            if hit is None and v >= target: hit, t_hit = pairs, t_acc
            if snr60 is None and pairs >= min_pairs: snr60 = v
            if pairs >= max_pairs or (hit is not None and snr60 is not None): break
    return dict(hit=hit, snr60=snr60 if snr60 is not None else v, t_hit=t_hit, t_all=t_acc)
