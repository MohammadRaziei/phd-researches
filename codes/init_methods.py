"""Data-driven initializations for K-graphs (the random-subset initialization breaks down at m>=120).
All return initial second-moment matrices S0_k for kgraphs_batch / kgraphs_prune.
  random   : K disjoint random subsets (original)
  eigpow   : k-means(++) on the signal's power in the eigenbasis of the global second moment, whitened by the eigenvalues
  sketch   : k-means(++) on q random quadratic features (r_j^T x)^2
Cluster -> S0: second moment of (up to nmax) random members; falls back to a random subset if a cluster has < m members."""
import numpy as np, time
from sklearn.cluster import KMeans
from kg import init_stats

def _std(F): return (F - F.mean(0)) / (F.std(0) + 1e-12)

def features(X, method, rng, q=128):
    N, m = X.shape
    if method == "eigpow":
        Xd = X.astype(np.float64); S = Xd.T @ Xd / N; lam, U = np.linalg.eigh(S); lam = np.maximum(lam, 1e-12)
        return _std(((X @ U.astype(np.float32)) ** 2) / lam.astype(np.float32))
    if method == "sketch":
        R = (rng.standard_normal((m, q)) / np.sqrt(m)).astype(np.float32); return _std((X @ R) ** 2)
    raise ValueError(method)

def labels_from(X, K, method, rng, q=128):
    F = features(X, method, rng, q)
    return KMeans(n_clusters=K, n_init=3, random_state=int(rng.integers(1 << 30))).fit_predict(F)

def stats_from_labels(X, K, lab, n0, rng, nmax=2000):
    N, m = X.shape; out = []
    for k in range(K):
        idx = np.nonzero(lab == k)[0]
        if len(idx) < m: idx = rng.permutation(N)[:n0]            # degenerate cluster: random fallback
        idx = rng.permutation(idx)[:nmax]; Xk = X[idx].astype(np.float64); out.append(Xk.T @ Xk / len(idx))
    return out

def init_data_driven(X, K, n0, rng, method="eigpow", q=128):
    t = time.perf_counter(); lab = labels_from(X, K, method, rng, q); S0 = stats_from_labels(X, K, lab, n0, rng)
    return S0, lab, time.perf_counter() - t
