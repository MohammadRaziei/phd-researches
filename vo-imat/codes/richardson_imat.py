"""IMAT, first-order and second-order Richardson IMAT, and vo_new, the frozen tuning-free variant (see ../article/vo-imat.tex).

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


def vo_new(y, A, AH, p, n_iter, eta=0.85, kappa=0.14, alpha_max=0.8, t0frac=0.9, tol=None):
    """vo-new: frozen second-order Richardson IMAT, nothing tuned per scenario (see ../article/vo-imat.tex, section vo-new).

    Per iteration i, with s = ||c_{i-1}||_0 / N:
      a = (sqrt(p(1-s)) - sqrt(s(1-p)))^2,  b = (sqrt(p(1-s)) + sqrt(s(1-p)))^2 if p + s <= 1 else 1
      gamma = 2 / (a + b),  rho = (sqrt(b) - sqrt(a)) / (sqrt(b) + sqrt(a)),  beta = rho^2,  beta~ = beta / (1 + beta)
      u = c + eta (1 + beta~) gamma A^H(y - A c) + beta~ (c - c_prev)
      tau_1 = t0frac max|u_1|;  tau_i = tau_{i-1} exp(-alpha_i),  alpha_i = min(alpha_max, kappa ln(1/rho_i))   (i >= 2)
      c = H_tau(u)
    Constants: eta = 0.85, kappa = 0.14, alpha_max = 0.8 (no effect above 0.8 in the tests), t0frac = 0.9.
    tol: optional stop when ||y - A c_k|| / ||y|| < tol (k >= 1); 3e-3 was the useful value. It detects convergence, not correctness of the support.
    For s > p the edges a, b are not meaningful (A_S has more columns than rows); the formulas are then a heuristic.
    """
    if not 0 < p <= 1:
        raise ValueError("p must be in (0, 1]")
    c = prev = np.zeros_like(AH(y))
    yn, tau = np.linalg.norm(y), None
    for i in range(1, n_iter + 1):
        r = y - A(c)
        if tol is not None and i >= 2 and np.linalg.norm(r) < tol * yn:
            break
        s = np.count_nonzero(c) / c.size
        a = (np.sqrt(p * (1 - s)) - np.sqrt(s * (1 - p))) ** 2
        b = 1.0 if p + s > 1 else (np.sqrt(p * (1 - s)) + np.sqrt(s * (1 - p))) ** 2
        gamma = 2 / (a + b)
        rho = (np.sqrt(b) - np.sqrt(a)) / (np.sqrt(b) + np.sqrt(a))
        beta = rho ** 2
        bt = beta / (1 + beta)
        u = c + eta * (1 + bt) * gamma * AH(r) + bt * (c - prev)
        if tau is None:
            tau = t0frac * np.abs(u).max()
        else:
            tau *= np.exp(-(alpha_max if rho <= 0 else min(alpha_max, kappa * np.log(1 / rho))))
        prev, c = c, np.where(np.abs(u) > tau, u, 0.0)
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
    c = vo_new(y, A, AH, mask.mean(), n_iter=30)
    print(f"{'vo_new':7s} SNR after 30 iterations: {-20 * np.log10(np.linalg.norm(c - c_true) / np.linalg.norm(c_true)):6.2f} dB (no alpha)")
