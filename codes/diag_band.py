import numpy as np, networkx as nx, scipy.sparse as sp
rng = np.random.default_rng(3); N, K, p = 500, 30, 0.4
for _ in range(4):
    G = nx.random_geometric_graph(N, 0.09, seed=int(rng.integers(1 << 30)))
    if not nx.is_connected(G): continue
    A = sp.csr_matrix(nx.to_scipy_sparse_array(G)); d = np.asarray(A.sum(1)).ravel(); Dm = sp.diags(d ** -0.5); Lt = (-(Dm @ A @ Dm)).tocsr()
    mu, U = np.linalg.eigh(np.eye(N) + Lt.toarray()); S_ = rng.choice(N, K, replace=False); c = np.zeros(N); c[S_] = rng.uniform(.5, 1.5, K) * rng.choice([-1, 1], K); x = U @ c
    m = (rng.random(N) < p).astype(float); g = m * x / p; ct = U.T @ g
    act = np.zeros(N, bool); act[S_] = True; noise = ct[~act]
    top = np.argsort(-np.abs(ct))[:K]; print(f"noise std {noise.std():.2f} (pred {np.sqrt((1/p-1)*(x@x)/N):.2f}); active |c~| mean {np.abs(ct[act]).mean():.2f}; top-K recall {act[top].mean():.2f}; top-3K {act[np.argsort(-np.abs(ct))[:3*K]].mean():.2f}; top-5K {act[np.argsort(-np.abs(ct))[:5*K]].mean():.2f}")
