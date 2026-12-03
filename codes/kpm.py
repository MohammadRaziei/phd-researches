"""Can local coherence mu_t^2 = max_j U_tj^2 be estimated WITHOUT an eigendecomposition?
Kernel polynomial method: local density of states rho_t(theta) from Chebyshev moments m_n(t) = [T_n(L - I)]_tt (sparse matvec recursion).
Estimator W_t = largest mass of the Jackson-smoothed LDOS in a sliding window (a localized eigenvector = a tall peak at its vertices)."""
import numpy as np, networkx as nx, scipy.sparse as sp, sys
from scipy.stats import spearmanr
import phase as P
N = P.N; p, K = 0.4, 30; T = int(sys.argv[1])
rng = np.random.default_rng(44)

def kpm_diag(A, M):
    d = np.asarray(A.sum(1)).ravel(); Dm = sp.diags(d ** -0.5)
    Lt = (-(Dm @ A @ Dm)).tocsr()                          # L - I, spectrum in [-1, 1]
    T0 = np.eye(N); T1 = Lt @ T0; m = [np.ones(N), T1.diagonal()]
    for _ in range(2, M + 1):
        T0, T1 = T1, 2 * (Lt @ T1) - T0; m.append(T1.diagonal())
    return np.array(m)                                       # [M+1, N]

def window_peak(m, c):
    M = m.shape[0] - 1; n = np.arange(M + 1)
    g = ((M - n + 1) * np.cos(np.pi * n / (M + 1)) + np.sin(np.pi * n / (M + 1)) / np.tan(np.pi / (M + 1))) / (M + 1)   # Jackson kernel
    th = np.linspace(0, np.pi, 4 * M + 1); dth = th[1] - th[0]
    f = (g[:, None] * m * np.where(n == 0, 1, 2)[:, None])      # [M+1, N]
    rho = np.cos(np.outer(th, n)) @ f / np.pi                 # [grid, N]: density w.r.t. theta
    w = max(1, int(round(c * np.pi / M / dth)))
    cs = np.vstack([np.zeros((1, N)), np.cumsum(rho, 0) * dth])
    return (cs[w:] - cs[:-w]).max(0)                          # [N] max windowed mass

def probs_from(w, eta, m_target):
    s = (1 - eta) / N + eta * w / w.sum(); lo, hi = 0.0, 1e7
    for _ in range(60):
        a = (lo + hi) / 2
        if np.minimum(1, a * s).sum() < m_target: lo = a
        else: hi = a
    return np.minimum(1, a * s)

Ms, cs_ = (100, 300), (1.0, 2.0)
corr = {(M, c): [] for M in Ms for c in cs_}; top = {k: [] for k in corr}
succ = {s: [] for s in ["uniform", "exact", "kpm100", "kpm300"]}
for i in range(T):
    while True:
        G = nx.random_geometric_graph(N, 0.09, seed=int(rng.integers(1 << 30)))
        if nx.is_connected(G): break
    U, d = P.basis(G); A = sp.csr_matrix(nx.to_numpy_array(G)); mu2 = (U ** 2).max(1)
    est = {M: kpm_diag(A, M) for M in Ms}
    W = {(M, c): window_peak(est[M], c) for M in Ms for c in cs_}
    for k, w in W.items():
        corr[k].append(spearmanr(w, mu2)[0]); a = set(np.argsort(mu2)[-N // 20:]); b = set(np.argsort(w)[-N // 20:]); top[k].append(len(a & b) / len(a))
    S = rng.choice(N, K, replace=False); c = np.zeros(N); c[S] = rng.uniform(0.5, 1.5, K) * rng.choice([-1, 1], K); x = U @ c; u = rng.random(N)
    use = {"uniform": np.full(N, p), "exact": probs_from(mu2, 0.5, p * N), "kpm100": probs_from(W[(100, 2.0)], 0.5, p * N), "kpm300": probs_from(W[(300, 2.0)], 0.5, p * N)}
    for s_, pt in use.items(): succ[s_].append(P.snr(x, P.imat(U, x, (u < pt).astype(float), p)) > 30)
    if i % 5 == 0: print(i, flush=True)
print(f"\n{T} RGG graphs (N={N}, r=0.09).  Agreement of KPM estimate with exact mu_t^2:")
for k in corr: print(f"  M={k[0]:3d}, window={k[1]:.0f}*pi/M:  Spearman {np.mean(corr[k]):.2f}   overlap of top-5% vertices {np.mean(top[k]):.2f}")
print("Downstream IMATGI success (K=30, p=0.4, mix 0.5, same graphs/supports/masks):", {k: round(float(np.mean(v)), 2) for k, v in succ.items()})
