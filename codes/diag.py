import numpy as np, networkx as nx
rng = np.random.default_rng(2)
N, K, p, TR, NIT, DEC = 500, 30, 0.5, 100, 300, 0.05

def lap_basis(G):
    A = nx.to_numpy_array(G); d = A.sum(1); d[d == 0] = 1
    Dm = np.diag(d ** -0.5)
    return np.linalg.eigh(np.eye(len(A)) - Dm @ A @ Dm)[1]

def connected(gen):
    while True:
        G = gen()
        if nx.is_connected(G): return G

GEN = {
    "Random geometric": lambda: connected(lambda: nx.random_geometric_graph(N, 0.09, seed=int(rng.integers(1e9)))),
    "Barabasi-Albert": lambda: nx.barabasi_albert_graph(N, 2, seed=int(rng.integers(1e9))),
}

def imat(U, x, m, lam=1.0):
    y = m * x; f = y.copy(); T0 = np.abs(U.T @ y).max() / p
    for k in range(NIT):
        c = U.T @ f
        c = np.where(np.abs(c) > T0 * np.exp(-DEC * k), c, 0.0)
        g = U @ c
        f = (1 - lam * m) * g + lam * y
    return f

def snr(x, f): return 10 * np.log10((x @ x) / max(((x - f) @ (x - f)), 1e-30))

def probs_from_coherence(U, mix, m_target):
    mu2 = (U ** 2).max(1)                       # local coherence of vertex t: max_j |U_tj|^2
    s = (1 - mix) * np.ones(N) / N + mix * mu2 / mu2.sum()
    lo, hi = 0.0, 1e6
    for _ in range(60):                         # scale so that sum(min(1,a*s)) = m_target
        a = (lo + hi) / 2
        if np.minimum(1, a * s).sum() < m_target: lo = a
        else: hi = a
    return np.minimum(1, a * s)

for gname, gen in GEN.items():
    print("=" * 70); print(gname)
    rows = []
    for _ in range(TR):
        U = lap_basis(gen())
        S = rng.choice(N, K, replace=False)
        c = np.zeros(N); c[S] = rng.uniform(0.5, 1.5, K) * rng.choice([-1, 1], K)
        x = U @ c
        m = (rng.random(N) < p).astype(float)
        smin = np.linalg.svd(U[:, S][m > 0], compute_uv=False).min()
        ok = snr(x, imat(U, x, m)) > 30
        rows.append((smin, ok, U, S, x))
    sm = np.array([r[0] for r in rows]); ok = np.array([r[1] for r in rows])
    print(f"[Diagnosis, uniform sampling, K={K}] success rate {ok.mean():.2f}")
    qs = np.quantile(sm, [0, .25, .5, .75, 1])
    print("  sigma_min(M U_S) quartile edges:", np.round(qs, 3))
    for lo_, hi_ in zip(qs[:-1], qs[1:]):
        sel = (sm >= lo_) & (sm <= hi_)
        print(f"   sigma_min in [{lo_:.3f},{hi_:.3f}]: success {ok[sel].mean():.2f}  (n={sel.sum()})")
    bad = sm < 0.05
    print(f"  sigma_min<0.05 (support practically unidentifiable): {bad.sum()} cases, algorithm succeeded in {ok[bad].sum()}")
    print(f"  failures with sigma_min>=0.05 (algorithm's fault, not information): {int(((~ok) & (~bad)).sum())}")

    print(f"[Non-uniform vertex sampling, same expected #samples = {int(p*N)}]")
    print(f"  {'mix':>5s} {'success':>8s} {'median sigma_min':>17s}")
    for mix in [0.0, 0.5, 1.0]:
        succ, sms = [], []
        for (_, _, U, S, x) in rows:
            pt = probs_from_coherence(U, mix, p * N)
            m = (rng.random(N) < pt).astype(float)
            sms.append(np.linalg.svd(U[:, S][m > 0], compute_uv=False).min())
            succ.append(snr(x, imat(U, x, m)) > 30)
        print(f"  {mix:5.1f} {np.mean(succ):8.2f} {np.median(sms):17.3f}")
