import numpy as np, networkx as nx
from scipy.fft import dct

rng = np.random.default_rng(0)
N, K, p, DRAWS = 500, 20, 0.5, 200

def lap_basis(G):
    A = nx.to_numpy_array(G)
    d = A.sum(1); d[d == 0] = 1
    Dm = np.diag(d ** -0.5)
    L = np.eye(len(A)) - Dm @ A @ Dm
    w, U = np.linalg.eigh(L)
    return U

def connected(gen):
    while True:
        G = gen()
        if nx.is_connected(G): return G

graphs = {
    "DCT (reference)": None,
    "Ring": lambda: nx.cycle_graph(N),
    "Grid 25x20": lambda: nx.convert_node_labels_to_integers(nx.grid_2d_graph(25, 20)),
    "Erdos-Renyi": lambda: connected(lambda: nx.erdos_renyi_graph(N, 0.03, seed=int(rng.integers(1e9)))),
    "Watts-Strogatz": lambda: connected(lambda: nx.watts_strogatz_graph(N, 6, 0.1, seed=int(rng.integers(1e9)))),
    "Random geometric": lambda: connected(lambda: nx.random_geometric_graph(N, 0.09, seed=int(rng.integers(1e9)))),
    "Barabasi-Albert": lambda: nx.barabasi_albert_graph(N, 2, seed=int(rng.integers(1e9))),
}

def basis(name):
    if graphs[name] is None:
        return dct(np.eye(N), norm="ortho", axis=0).T  # columns = DCT synthesis atoms
    G = graphs[name]()
    return lap_basis(G)

print(f"{'graph':18s} {'IPR*N':>7s} {'maxVar/meanVar':>15s} {'p95/median':>11s} {'CV':>6s}  (off-support, avg over {DRAWS} sparse signals)")
res = {}
for name in graphs:
    U = basis(name)
    n = U.shape[0]
    ipr = (U ** 4).sum(0).mean() * n   # 1 = perfectly flat, large = localized
    mx, r95, cv = [], [], []
    for _ in range(DRAWS):
        S = rng.choice(n, K, replace=False)
        c = np.zeros(n); c[S] = rng.standard_normal(K)
        x = U @ c
        var = ((U ** 2).T @ (x ** 2))        # = diag(U^T diag(x^2) U), Var_j / (p(1-p))
        off = np.setdiff1d(np.arange(n), S)
        v = var[off]
        mx.append(v.max() / v.mean()); r95.append(np.percentile(v, 95) / np.median(v)); cv.append(v.std() / v.mean())
    res[name] = (ipr, np.mean(mx), np.mean(r95), np.mean(cv))
    print(f"{name:18s} {ipr:7.2f} {np.mean(mx):15.2f} {np.mean(r95):11.2f} {np.mean(cv):6.2f}")

# sanity check of the variance formula by Monte Carlo on one graph
name = "Random geometric"
U = basis(name); n = U.shape[0]
S = rng.choice(n, K, replace=False)
c = np.zeros(n); c[S] = rng.standard_normal(K); x = U @ c
pred = p * (1 - p) * ((U ** 2).T @ (x ** 2))
M = 20000
acc = np.zeros(n); mean = np.zeros(n)
samples = np.empty((M, n))
for i in range(M):
    m = (rng.random(n) < p).astype(float)
    samples[i] = U.T @ (m * x)
emp = samples.var(0)
off = np.setdiff1d(np.arange(n), S)
print("\nMonte-Carlo check of Var_j formula (random geometric): corr =", np.corrcoef(pred[off], emp[off])[0, 1].round(4),
      " mean ratio emp/pred =", (emp[off] / pred[off]).mean().round(3))
