"""Route 2 for eigendecomposition-free coherence: Hutchinson probing of the Chebyshev moments.
m_n(t) = [T_n(L-I)]_tt is estimated by mean_s z_s[t] * (T_n(L-I) z_s)[t] with S Rademacher probes
(cost S*M*|E|, no N x N matrices). Same protocol as kpm.py (RGG N=500 r=0.09, K=30, p=0.4, eta=0.5,
same graphs/supports/masks for every method). Reports Spearman and top-5% recall vs exact mu_t^2 as well.
Run: python3 kpm_hutch.py TRIALS"""
import numpy as np, networkx as nx, scipy.sparse as sp, sys
from scipy.stats import spearmanr
import phase as P
N = P.N; p, K = 0.4, 30; T = int(sys.argv[1])
rng = np.random.default_rng(44); prng = np.random.default_rng(7)   # prng: probes only, so masks/supports match across configs

def norm_adj(A):
    d = np.asarray(A.sum(1)).ravel(); Dm = sp.diags(d ** -0.5)
    return (-(Dm @ A @ Dm)).tocsr()                            # L - I, spectrum in [-1, 1]

def kpm_dense(Lt, M):                                          # reference from kpm.py (dense N x N)
    T0 = np.eye(N); T1 = Lt @ T0; m = [np.ones(N), T1.diagonal()]
    for _ in range(2, M + 1):
        T0, T1 = T1, 2 * (Lt @ T1) - T0; m.append(T1.diagonal())
    return np.array(m)

def kpm_hutch(Lt, M, S):                                       # [M+1, N], O(S*M*|E|)
    Z = prng.choice([-1.0, 1.0], size=(N, S))
    T0 = Z; T1 = Lt @ Z; m = [np.ones(N), (Z * T1).mean(1)]
    for _ in range(2, M + 1):
        T0, T1 = T1, 2 * (Lt @ T1) - T0; m.append((Z * T1).mean(1))
    return np.array(m)

def window_peak(m, c):                                         # identical to kpm.py
    M = m.shape[0] - 1; n = np.arange(M + 1)
    g = ((M - n + 1) * np.cos(np.pi * n / (M + 1)) + np.sin(np.pi * n / (M + 1)) / np.tan(np.pi / (M + 1))) / (M + 1)
    th = np.linspace(0, np.pi, 4 * M + 1); dth = th[1] - th[0]
    f = g[:, None] * m * np.where(n == 0, 1, 2)[:, None]
    rho = np.cos(np.outer(th, n)) @ f / np.pi
    w = max(1, int(round(c * np.pi / M / dth)))
    cs = np.vstack([np.zeros((1, N)), np.cumsum(rho, 0) * dth])
    return (cs[w:] - cs[:-w]).max(0)

def probs_from(w, eta, m_target):                              # identical to kpm.py
    w = np.maximum(w, 0)
    s = (1 - eta) / N + eta * w / w.sum(); lo, hi = 0.0, 1e7
    for _ in range(60):
        a = (lo + hi) / 2
        if np.minimum(1, a * s).sum() < m_target: lo = a
        else: hi = a
    return np.minimum(1, a * s)

Ms, Ss, CW = (200, 300), (10, 50, 200), 2.0
methods = [("uniform", None, None), ("exact", None, None)] + [(f"det M={M}", M, None) for M in Ms] + [(f"hutch M={M} S={S}", M, S) for M in Ms for S in Ss]
succ = {k[0]: [] for k in methods}; sp_ = {k[0]: [] for k in methods}; top = {k[0]: [] for k in methods}
for i in range(T):
    while True:
        G = nx.random_geometric_graph(N, 0.09, seed=int(rng.integers(1 << 30)))
        if nx.is_connected(G): break
    U, d = P.basis(G); A = sp.csr_matrix(nx.to_numpy_array(G)); Lt = norm_adj(A); mu2 = (U ** 2).max(1)
    S_ = rng.choice(N, K, replace=False); c = np.zeros(N); c[S_] = rng.uniform(0.5, 1.5, K) * rng.choice([-1, 1], K)
    x = U @ c; u = rng.random(N); ref = set(np.argsort(mu2)[-N // 20:])
    dets = {M: kpm_dense(Lt, M) for M in Ms}
    for name, M, S in methods:
        if name == "uniform": pt = np.full(N, p)
        elif name == "exact": pt = probs_from(mu2, 0.5, p * N)
        else:
            w = window_peak(dets[M] if S is None else kpm_hutch(Lt, M, S), CW)
            pt = probs_from(w, 0.5, p * N)
            sp_[name].append(spearmanr(w, mu2)[0]); top[name].append(len(ref & set(np.argsort(w)[-N // 20:])) / len(ref))
        succ[name].append(P.snr(x, P.imat(U, x, (u < pt).astype(float), p)) > 30)
    if i % 5 == 0: print(i, flush=True)
print(f"\n{T} RGG graphs (N={N}, r=0.09, K={K}, p={p}, eta=0.5, window {CW:.0f}*pi/M)")
print(f"{'method':22s} {'IMATGI success':>15s} {'Spearman':>9s} {'top5% recall':>13s}")
for name, _, _ in methods:
    s = np.array(succ[name], float); se = s.std() / np.sqrt(len(s))
    print(f"{name:22s} {s.mean():6.2f} +-{se:4.2f}   " + (f"{np.mean(sp_[name]):9.2f} {np.mean(top[name]):13.2f}" if sp_[name] else f"{'-':>9s} {'-':>13s}"))
