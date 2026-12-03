import numpy as np, networkx as nx
from scipy.fft import dct
rng = np.random.default_rng(3); N = 500
def lap(G):
    A = nx.to_numpy_array(G); d = A.sum(1); d[d == 0] = 1; Dm = np.diag(d ** -0.5)
    return np.linalg.eigh(np.eye(len(A)) - Dm @ A @ Dm)[1]
def conn(g):
    while True:
        G = g()
        if nx.is_connected(G): return G
gens = {"DCT": None,
 "Erdos-Renyi": lambda: conn(lambda: nx.erdos_renyi_graph(N, .03, seed=int(rng.integers(1e9)))),
 "Watts-Strogatz": lambda: conn(lambda: nx.watts_strogatz_graph(N, 6, .1, seed=int(rng.integers(1e9)))),
 "Barabasi-Albert": lambda: nx.barabasi_albert_graph(N, 2, seed=int(rng.integers(1e9))),
 "Random geometric": lambda: conn(lambda: nx.random_geometric_graph(N, .09, seed=int(rng.integers(1e9))))}
print(f"{'graph':18s} {'uniform: N*max U^2':>20s} {'weighted: sum_t max_j U^2':>27s} {'ratio':>6s}")
for n, g in gens.items():
    r = []
    for _ in range(10 if g else 1):
        U = dct(np.eye(N), norm='ortho', axis=0).T if g is None else lap(g())
        mu2 = (U ** 2).max(1)
        r.append((N * mu2.max(), mu2.sum()))
    a, b = np.mean(r, 0)
    print(f"{n:18s} {a:20.1f} {b:27.1f} {a/b:6.1f}")
