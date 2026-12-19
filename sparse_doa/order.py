"""Model-order selection on the refined residual energies e_k (k = 1..kmax).

n = 2M real observations (M complex measurements), 3 real parameters per atom (complex amplitude + angle).
    bic : n ln e + 3k ln n
    ebic: bic + 2*gamma*ln C(G,k)                       (Chen & Chen, search-space penalty)
    v1  : n ln(e/(M-1.5k)) + 3k ln n + 2*gamma*ln C(G,k)
    v2  : n ln e + n(n+p)/(n-p-2) + 2*gamma*ln C(G,k),  p = 3k+1   (AICc-type penalty + search penalty)
"""
from math import lgamma
import numpy as np


def lnC(n, k):
    return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)


def scores(e, ks, M, G, gamma=1.0):
    n = 2 * M
    ks = np.asarray(ks)
    e = np.maximum(np.asarray(e, float), 1e-12)
    lc = np.array([lnC(G, int(k)) for k in ks])
    bic = n * np.log(e) + 3 * ks * np.log(n)
    dof = np.maximum(M - 1.5 * ks, 1e-3)
    v1 = n * np.log(e / dof) + 3 * ks * np.log(n) + 2 * gamma * lc
    p = 3 * ks + 1
    den = n - p - 2.0
    pen = np.where(den > 0, n * (n + p) / np.where(den > 0, den, 1), np.inf)
    v2 = n * np.log(e) + pen + 2 * gamma * lc
    return {"bic": bic, "ebic": bic + 2 * gamma * lc, "v1": v1, "v2": v2}


def pick_disc(e, ks, sig2, M):
    """Discrepancy rule (noise variance sig2 known): first k with e_k <= sig2 (d + 2.5 sqrt d), d = M - 1.5k."""
    d = np.maximum(M - 1.5 * np.asarray(ks), 1.0)
    for k in ks:
        if e[k - 1] <= sig2 * (d[k - 1] + 2.5 * np.sqrt(d[k - 1])):
            return int(k)
    return int(ks[-1])
