"""Timing: Hutchinson-KPM coherence estimate (S probes, M moments, windowed LDOS peak) vs numpy.linalg.eigh on RGG graphs
with constant mean degree (r = 0.09*sqrt(500/N)). Timing only, no quality check at this N. Run: python3 kpm_timing.py"""
import numpy as np, networkx as nx, scipy.sparse as sp, time
rng = np.random.default_rng(5)
def window_peak(m, c, N):
    M = m.shape[0] - 1; n = np.arange(M + 1)
    g = ((M - n + 1) * np.cos(np.pi * n / (M + 1)) + np.sin(np.pi * n / (M + 1)) / np.tan(np.pi / (M + 1))) / (M + 1)
    th = np.linspace(0, np.pi, 4 * M + 1); dth = th[1] - th[0]
    f = g[:, None] * m * np.where(n == 0, 1, 2)[:, None]
    rho = np.cos(np.outer(th, n)) @ f / np.pi
    w = max(1, int(round(c * np.pi / M / dth)))
    cs = np.vstack([np.zeros((1, N)), np.cumsum(rho, 0) * dth])
    return (cs[w:] - cs[:-w]).max(0)
for N in (2000, 5000):
    r = 0.09 * np.sqrt(500 / N)
    while True:
        G = nx.random_geometric_graph(N, r, seed=int(rng.integers(1 << 30)))
        if nx.is_connected(G): break
    A = sp.csr_matrix(nx.to_scipy_sparse_array(G)); d = np.asarray(A.sum(1)).ravel(); Lt = (-(sp.diags(d ** -0.5) @ A @ sp.diags(d ** -0.5))).tocsr()
    t = time.time(); Ld = np.eye(N) + Lt.toarray(); np.linalg.eigh(Ld); te = time.time() - t
    out = [f"N={N} mean deg {d.mean():.1f} nnz {A.nnz}: eigh {te:6.1f}s"]
    for M, S in ((300, 10), (300, 50)):
        t = time.time(); Z = rng.choice([-1.0, 1.0], size=(N, S)); T0 = Z; T1 = Lt @ Z; m = [np.ones(N), (Z * T1).mean(1)]
        for _ in range(2, M + 1): T0, T1 = T1, 2 * (Lt @ T1) - T0; m.append((Z * T1).mean(1))
        tm = time.time() - t; window_peak(np.array(m), 2.0, N); tt = time.time() - t
        out.append(f"M={M} S={S}: moments {tm:5.1f}s total {tt:5.1f}s")
    print(" | ".join(out), flush=True)
