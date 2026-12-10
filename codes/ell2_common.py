import numpy as np, networkx as nx, scipy.sparse as sp
from scipy.linalg import eigh_tridiagonal
import phase as P
N = P.N

def make_rgg(rng, r=0.09):
    while True:
        G = nx.random_geometric_graph(N, r, seed=int(rng.integers(1 << 30)))
        if nx.is_connected(G): return G

def basis(G):
    A = nx.to_numpy_array(G); d = A.sum(1); Dm = np.diag(d ** -0.5)
    w, U = np.linalg.eigh(np.eye(N) - Dm @ A @ Dm)
    Lt = (-(sp.diags(d ** -0.5) @ sp.csr_matrix(A) @ sp.diags(d ** -0.5))).tocsr()   # L - I
    return U, w, Lt, sp.csr_matrix(A), d

def jackson(M):
    n = np.arange(M + 1)
    return ((M - n + 1) * np.cos(np.pi * n / (M + 1)) + np.sin(np.pi * n / (M + 1)) / np.tan(np.pi / (M + 1))) / (M + 1)

def hutch(Lt, M, S, prng):                      # per-vertex moments m_n(t), [M+1, N]
    Z = prng.choice([-1.0, 1.0], size=(N, S))
    T0 = Z; T1 = Lt @ Z; m = [np.ones(N), (Z * T1).mean(1)]
    for _ in range(2, M + 1):
        T0, T1 = T1, 2 * (Lt @ T1) - T0; m.append((Z * T1).mean(1))
    return np.array(m)

def density(mom, M, th):                        # Jackson-damped density on grid th; mom [M+1, ncols]
    n = np.arange(M + 1); g = jackson(M)
    f = g[:, None] * mom * np.where(n == 0, 1, 2)[:, None]
    return np.cos(np.outer(th, n)) @ f / np.pi

def window_peak(mom, M, cw=2.0):                # paper's estimator: max window mass of smoothed LDOS
    th = np.linspace(0, np.pi, 4 * M + 1); dth = th[1] - th[0]
    rho = density(mom, M, th)
    w = max(1, int(round(cw * np.pi / M / dth)))
    cs = np.vstack([np.zeros((1, rho.shape[1])), np.cumsum(rho, 0) * dth])
    return (cs[w:] - cs[:-w]).max(0)

def probs_from(w, eta, m_target):
    w = np.maximum(w, 0); s = (1 - eta) / N + eta * w / w.sum(); lo, hi = 0.0, 1e7
    for _ in range(60):
        a = (lo + hi) / 2
        if np.minimum(1, a * s).sum() < m_target: lo = a
        else: hi = a
    return np.minimum(1, a * s)

def lanczos_batch(Lt, k):                       # k Lanczos steps from every e_t at once (no reorth)
    Q = np.eye(N); Qp = np.zeros((N, N)); al = np.zeros((k, N)); be = np.zeros((k - 1, N))
    for j in range(k):
        W = Lt @ Q - (be[j - 1] * Qp if j > 0 else 0)
        al[j] = (Q * W).sum(0); W = W - al[j] * Q
        if j < k - 1:
            b = np.linalg.norm(W, axis=0); be[j] = b
            Qp, Q = Q, W / np.maximum(b, 1e-12)
    return al, be

def lanczos_weights(al, be, delta):             # w_t = max window mass (in theta) of the Gauss quadrature
    k = al.shape[0]; out = np.zeros(N)
    for t in range(N):
        e = be[:, t].copy(); kk = k
        bad = np.where(e < 1e-9)[0]
        if len(bad): kk = bad[0] + 1
        nodes, V = eigh_tridiagonal(al[:kk, t], e[:kk - 1])
        wt = V[0] ** 2; th = np.arccos(np.clip(nodes, -1, 1))
        if delta == 0: out[t] = wt.max()
        else:
            D = th[None, :] - th[:, None]; out[t] = (((D >= -1e-12) & (D <= delta)) * wt[None, :]).sum(1).max()
    return out

def exact_window(U, lam_t, delta):              # same, from exact eigenpairs (ideal target)
    th = np.arccos(np.clip(lam_t, -1, 1)); o = np.argsort(th); th = th[o]; W = U[:, o] ** 2
    D = th[None, :] - th[:, None]; Mk = ((D >= -1e-12) & (D <= delta)).astype(float)   # [j, j']
    return (W @ Mk.T).max(1)

def success(U, x, mask, p):
    return P.snr(x, P.imat(U, x, mask, p)) > 30
