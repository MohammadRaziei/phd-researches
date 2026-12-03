"""Feasibility: eigendecomposition-free recovery of a K-sparse-in-GFT signal from RANDOM vertex samples via an annihilating polynomial q(L) x = 0
(q of degree K, Chebyshev basis on Lt = L - I in [-1,1]); alternate  x-step: min_x ||q(L)x||^2 s.t. x_S = y  and  q-step: q = smallest right singular vector of [T_n(Lt) x].
Variants: oracle q (x-step only: is the problem well posed?), perturbed oracle q (basin), zero-fill init (what a real algorithm would have).
Run: python3 annih.py K TRIALS"""
import numpy as np, networkx as nx, sys
from numpy.polynomial import chebyshev as C
K, T = int(sys.argv[1]), int(sys.argv[2]); N, p = 500, 0.4; rng = np.random.default_rng(11); IT = 60

def cheb_mats(Lt, deg):
    Ts = [np.eye(N), Lt.copy()]
    for _ in range(2, deg + 1): Ts.append(2 * Lt @ Ts[-1] - Ts[-2])
    return Ts[:deg + 1]
def snr(x, f): return 10 * np.log10((x @ x) / max((x - f) @ (x - f), 1e-30))
def xstep(Ts, q, m, y):
    Q = sum(qi * Ti for qi, Ti in zip(q, Ts)); s, u = np.where(m)[0], np.where(~m)[0]
    x = np.zeros(N); x[s] = y[s]; x[u] = np.linalg.lstsq(Q[:, u], -Q[:, s] @ y[s], rcond=None)[0]; return x
def qstep(Ts, x):
    H = np.stack([Ti @ x for Ti in Ts], 1); return np.linalg.svd(H, full_matrices=False)[2][-1]
res = {k: [] for k in ["oracle q", "oracle q + noise 0.3", "zero-fill init"]}; ann = []
for i in range(T):
    while True:
        G = nx.random_geometric_graph(N, 0.09, seed=int(rng.integers(1 << 30)))
        if nx.is_connected(G): break
    A = nx.to_numpy_array(G); d = A.sum(1); Dm = np.diag(d ** -0.5); Lt = -(Dm @ A @ Dm); lam, U = np.linalg.eigh(Lt)
    S = rng.choice(N, K, replace=False); c = np.zeros(N); c[S] = rng.uniform(0.5, 1.5, K) * rng.choice([-1, 1], K); x = U @ c
    m = rng.random(N) < p; y = np.where(m, x, 0.0); Ts = cheb_mats(Lt, K)
    q0 = C.chebfromroots(lam[S]); q0 /= np.linalg.norm(q0); ann.append(np.linalg.norm(sum(qi * Ti @ x for qi, Ti in zip(q0, Ts))) / np.linalg.norm(x))
    res["oracle q"].append(snr(x, xstep(Ts, q0, m, y)))
    q = q0 + 0.3 * np.linalg.norm(q0) * rng.standard_normal(K + 1) / np.sqrt(K + 1)
    for _ in range(IT): xh = xstep(Ts, q, m, y); q = qstep(Ts, xh)
    res["oracle q + noise 0.3"].append(snr(x, xh))
    q = qstep(Ts, y)
    for _ in range(IT): xh = xstep(Ts, q, m, y); q = qstep(Ts, xh)
    res["zero-fill init"].append(snr(x, xh))
print(f"N={N} RGG r=0.09, K={K}, p={p}, {T} graphs, {IT} alternations; check ||q0(L)x||/||x|| = {np.mean(ann):.1e}")
for k, v in res.items(): v = np.array(v); print(f"{k:22s} median SNR {np.median(v):6.1f} dB   success(>30dB) {np.mean(v > 30):.2f}")
