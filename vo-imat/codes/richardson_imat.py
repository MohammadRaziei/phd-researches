"""IMAT, first-order and second-order Richardson IMAT (see ../article/vo-imat.tex).

A(c), AH(r): forward operator and adjoint; p: fraction of observed samples; s = ||c_{i-1}||_0 / N.
method: 'imat' (constant step lam) | 'order1' (gamma_1) | 'order2' (step (1+beta) gamma_1 = gamma_2, beta = s (1-p) / (p (1-s))).
Constants: lam (imat only), T0 = t0frac * max|u_1| and alpha for the threshold. Nothing else.
ponytail: the formulas assume s < p (random mask and support); there is no guard for s >= p. Upgrade path if that bites: clip beta below 1.
"""
import numpy as np


def richardson_imat(y, A, AH, p, alpha, n_iter, method="order2", lam=1.0, t0frac=0.9):
    if method not in ("imat", "order1", "order2"):
        raise ValueError(f"unknown method {method!r}")
    if not 0 < p <= 1:
        raise ValueError("p must be in (0, 1]")
    c = prev = np.zeros_like(AH(y))
    T0 = None
    for i in range(1, n_iter + 1):
        s = np.count_nonzero(c) / c.size
        beta = s * (1 - p) / (p * (1 - s)) if method == "order2" else 0.0
        gamma = lam if method == "imat" else (1 + beta) / (p + s - 2 * p * s)
        u = c + gamma * AH(y - A(c)) + beta * (c - prev)
        if T0 is None:
            T0 = t0frac * np.abs(u).max()
        prev, c = c, np.where(np.abs(u) > T0 * np.exp(-alpha * (i - 1)), u, 0.0)
    return c


if __name__ == "__main__":
    from scipy.fft import dct, idct

    rng = np.random.default_rng(0)
    N, K = 1024, 30
    c_true = np.zeros(N)
    c_true[rng.choice(N, K, replace=False)] = rng.choice([-1, 1], K) * rng.uniform(1, 2, K)
    mask = rng.random(N) < 0.3
    A = lambda c: mask * idct(c, norm="ortho")
    AH = lambda r: dct(mask * r, norm="ortho")
    y = A(c_true)
    for method in ("imat", "order1", "order2"):
        c = richardson_imat(y, A, AH, mask.mean(), alpha=0.2, n_iter=30, method=method)
        print(f"{method:7s} SNR after 30 iterations: {-20 * np.log10(np.linalg.norm(c - c_true) / np.linalg.norm(c_true)):6.2f} dB")
