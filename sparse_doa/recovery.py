"""Grid-based sparse recovery (candidate generation)."""
import numpy as np


def imat(y, A, iters=85, alpha=0.05, mult=1.0):
    """Iterative Method with Adaptive Thresholding (Marvasti et al.), exponential threshold schedule.

    z_k = s + lam * A^H (y - A s);  s <- hard_threshold(z_k, tau0 * exp(-alpha k)),  lam = mult / ||A||_2^2.
    tau0 is the largest magnitude of the first gradient step, so only one entry survives at k = 0.
    """
    lam = mult / np.linalg.norm(A, 2) ** 2
    s = np.zeros(A.shape[1], complex)
    tau0 = np.abs(lam * (A.conj().T @ y)).max()
    for k in range(iters):
        z = s + lam * (A.conj().T @ (y - A @ s))
        z[np.abs(z) < tau0 * np.exp(-alpha * k)] = 0
        s = z
    return s


def peaks_all(s):
    """Indices of local maxima of |s| (non-zero), sorted by decreasing magnitude."""
    a = np.abs(s)
    ap = np.r_[0, a, 0]
    idx = np.where((a > ap[:-2]) & (a >= ap[2:]) & (a > 0))[0]
    return idx[np.argsort(a[idx])[::-1]]
