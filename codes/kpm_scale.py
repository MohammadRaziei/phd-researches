"""Quality of Hutchinson-KPM coherence at larger N (same protocol as kpm_hutch.py, N-agnostic).
RGG with constant mean degree r = 0.09*sqrt(500/N); M scaled with N so that a window holds ~ the same number of eigenvalues.
Run: python3 kpm_scale.py N K TRIALS "M1,M2" S"""
import numpy as np, networkx as nx, scipy.sparse as sp, sys, time
from scipy.stats import spearmanr
import phase as P
N, K, T = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); Ms = [int(v) for v in sys.argv[4].split(",")]; S = int(sys.argv[5])
p = 0.4; r = 0.09 * np.sqrt(500 / N); rng = np.random.default_rng(44); prng = np.random.default_rng(7)

def hutch(Lt, M, S):
    Z = prng.choice([-1.0, 1.0], size=(N, S)); T0 = Z; T1 = Lt @ Z; m = [np.ones(N), (Z * T1).mean(1)]
    for _ in range(2, M + 1): T0, T1 = T1, 2 * (Lt @ T1) - T0; m.append((Z * T1).mean(1))
    return np.array(m)

def window_peak(m, c=2.0):
    M = m.shape[0] - 1; n = np.arange(M + 1)
    g = ((M - n + 1) * np.cos(np.pi * n / (M + 1)) + np.sin(np.pi * n / (M + 1)) / np.tan(np.pi / (M + 1))) / (M + 1)
    th = np.linspace(0, np.pi, 4 * M + 1); dth = th[1] - th[0]
    rho = np.cos(np.outer(th, n)) @ (g[:, None] * m * np.where(n == 0, 1, 2)[:, None]) / np.pi
    w = max(1, int(round(c * np.pi / M / dth))); cs = np.vstack([np.zeros((1, N)), np.cumsum(rho, 0) * dth])
    return (cs[w:] - cs[:-w]).max(0)

def probs_from(w, eta, m_target):
    w = np.maximum(w, 0); s = (1 - eta) / N + eta * w / w.sum(); lo, hi = 0.0, 1e7
    for _ in range(60):
        a = (lo + hi) / 2
        if np.minimum(1, a * s).sum() < m_target: lo = a
        else: hi = a
    return np.minimum(1, a * s)

names = ["uniform", "exact"] + [f"hutch M={M} S={S}" for M in Ms]
succ = {k: [] for k in names}; sp_ = {k: [] for k in names[2:]}; top = {k: [] for k in names[2:]}; t0 = time.time()
for i in range(T):
    while True:
        G = nx.random_geometric_graph(N, r, seed=int(rng.integers(1 << 30)))
        if nx.is_connected(G): break
    A = sp.csr_matrix(nx.to_scipy_sparse_array(G)); d = np.asarray(A.sum(1)).ravel(); Dm = sp.diags(d ** -0.5)
    Lt = (-(Dm @ A @ Dm)).tocsr(); U = np.linalg.eigh(np.eye(N) + Lt.toarray())[1]; mu2 = (U ** 2).max(1)
    S_ = rng.choice(N, K, replace=False); c = np.zeros(N); c[S_] = rng.uniform(0.5, 1.5, K) * rng.choice([-1, 1], K)
    x = U @ c; u = rng.random(N); ref = set(np.argsort(mu2)[-N // 20:])
    for name in names:
        if name == "uniform": pt = np.full(N, p)
        elif name == "exact": pt = probs_from(mu2, 0.5, p * N)
        else:
            w = window_peak(hutch(Lt, int(name.split("M=")[1].split()[0]), S)); pt = probs_from(w, 0.5, p * N)
            sp_[name].append(spearmanr(w, mu2)[0]); top[name].append(len(ref & set(np.argsort(w)[-N // 20:])) / len(ref))
        succ[name].append(P.snr(x, P.imat(U, x, (u < pt).astype(float), p)) > 30)
    print(i, f"{time.time()-t0:.0f}s", flush=True)
print(f"\n{T} RGG graphs N={N} r={r:.3f} K={K} p={p} eta=0.5")
print(f"{'method':22s} {'IMATGI success':>15s} {'Spearman':>9s} {'top5% recall':>13s}")
for n in names:
    s = np.array(succ[n], float); se = s.std() / np.sqrt(len(s))
    print(f"{n:22s} {s.mean():6.2f} +-{se:4.2f}   " + (f"{np.mean(sp_[n]):9.2f} {np.mean(top[n]):13.2f}" if n in sp_ else f"{'-':>9s} {'-':>13s}"))
