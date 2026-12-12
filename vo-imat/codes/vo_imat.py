"""VO-IMAT and its building blocks (see ../article/vo-imat.tex).

A(c) and AH(r) are the forward operator and its adjoint, p is the fraction of observed samples.
method: 'imat' (constant step lam) | 'order1' | 'order2' | 'vo' (continuous, the paper's method) | 'vo-hard' (variant with if-switches)
"""
import numpy as np


def vo_imat(y, A, AH, p, alpha, n_iter, method="vo", lam=1.0, t0frac=0.9):
    c = prev = np.zeros_like(AH(y))
    r_old, eta, good, theta, T0 = np.inf, 1.0, 0, 0.0, None
    for i in range(1, n_iter + 1):
        r = y - A(c)
        g = AH(r)
        s = np.count_nonzero(c) / c.size
        beta, order2 = 0.0, method == "order2"

        if method == "vo-hard":
            r_norm = np.linalg.norm(r)
            bad = r_norm > r_old
            r_old = r_norm
            eta = 0.5 * eta if bad else min(1.0, 1.2 * eta)
            good = 0 if bad else good + 1
            order2 = good > 3 and s < 0.8 * p

        if method == "vo":
            r_norm = np.linalg.norm(r)
            q = 1.0 if not np.isfinite(r_old) else float(np.clip((1.1 - r_norm / r_old) / 0.1, 0.0, 1.0))
            r_old = r_norm
            eta = min(1.0, eta * (0.5 + 0.7 * q))
            theta += 0.5 * (q - theta)
            s_t = min(s, 0.8 * p)
            kappa = float(np.clip((0.8 * p - s) / (0.4 * p), 0.0, 1.0))
            beta = theta * kappa * s_t * (1 - p) / (p * (1 - s_t))
            s = min(s, 0.95)
            gamma = (1 + beta) / (p + s - 2 * p * s)

        if method == "imat":
            gamma = lam
        elif method == "vo":
            pass
        elif order2:
            s = min(s, 0.8 * p)
            gamma = 1 / (p * (1 - s))
            beta = s * (1 - p) / (p * (1 - s))
        else:
            s = min(s, 0.95)
            gamma = 1 / (p + s - 2 * p * s)

        u = c + eta * gamma * g + beta * (c - prev)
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
    for method in ("imat", "order1", "order2", "vo", "vo-hard"):
        c = vo_imat(y, A, AH, mask.mean(), alpha=0.2, n_iter=30, method=method)
        err = np.linalg.norm(c - c_true) / np.linalg.norm(c_true)
        print(f"{method:7s} SNR after 30 iterations: {-20 * np.log10(err):6.2f} dB")
