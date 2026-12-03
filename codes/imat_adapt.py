import numpy as np, networkx as nx
rng = np.random.default_rng(1)
N, p, TRIALS, NIT = 500, 0.5, 20, 150

def lap_basis(G):
    A = nx.to_numpy_array(G); d = A.sum(1); d[d == 0] = 1
    Dm = np.diag(d ** -0.5)
    return np.linalg.eigh(np.eye(len(A)) - Dm @ A @ Dm)[1]

def connected(gen):
    while True:
        G = gen()
        if nx.is_connected(G): return G

GR = {
    "Erdos-Renyi": lambda: connected(lambda: nx.erdos_renyi_graph(N, 0.03, seed=int(rng.integers(1e9)))),
    "Barabasi-Albert": lambda: nx.barabasi_albert_graph(N, 2, seed=int(rng.integers(1e9))),
    "Random geometric": lambda: connected(lambda: nx.random_geometric_graph(N, 0.09, seed=int(rng.integers(1e9)))),
}

def run(U, x, m, mode, decay, x_true=None, lam=1.0):
    """IMATGI iteration f <- (I - lam S) g + lam f_s, g = U T(U^T f).  mode in {global, iter, oracle}."""
    y = m * x
    f = y.copy()
    T0 = np.abs(U.T @ y).max() / p          # same start for all methods
    U2 = U ** 2
    for k in range(NIT):
        tau = T0 * np.exp(-decay * k)
        c = U.T @ f
        if mode == "global":
            thr = tau
        else:
            ref = f if mode == "iter" else x_true
            v = U2.T @ (ref ** 2)
            w = np.sqrt(v / v.mean())
            thr = tau * np.clip(w, 0.5, 3.0)
        c = np.where(np.abs(c) > thr, c, 0.0)
        g = U @ c
        f = (1 - lam * m) * g + lam * y
    return f

def snr(x, f): return 10 * np.log10((x @ x) / max(((x - f) @ (x - f)), 1e-30))

decays = [0.03, 0.06, 0.1, 0.2]
Ks = [10, 20, 30, 40]
print(f"p={p}, N={N}, {TRIALS} trials per cell, {NIT} iterations; decay tuned per (graph,K,method) on the mean over trials")
print("cell = median SNR dB / success rate (SNR>30dB)\n")
for gname, gen in GR.items():
    print(gname)
    print(f"  {'K':>3s} | {'global':>16s} | {'adaptive(iter)':>16s} | {'adaptive(oracle)':>16s}")
    for K in Ks:
        # fixed set of problems for fairness
        probs = []
        for _ in range(TRIALS):
            U = lap_basis(gen())
            S = rng.choice(N, K, replace=False)
            c = np.zeros(N); c[S] = rng.uniform(0.5, 1.5, K) * rng.choice([-1, 1], K)
            x = U @ c
            m = (rng.random(N) < p).astype(float)
            probs.append((U, x, m))
        out = {}
        for mode in ["global", "iter", "oracle"]:
            best = None
            for d in decays:
                s = [snr(x, run(U, x, m, mode, d, x_true=x)) for U, x, m in probs]
                score = np.mean(np.minimum(s, 80))
                if best is None or score > best[0]: best = (score, d, np.array(s))
            s = best[2]
            out[mode] = f"{np.median(s):6.1f} / {np.mean(s > 30):4.2f}"
        print(f"  {K:3d} | {out['global']:>16s} | {out['iter']:>16s} | {out['oracle']:>16s}")
    print()
