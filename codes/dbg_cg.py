import sys; sys.argv = ["x", "500", "30", "0", "300", "50", "3,6"]
src = open("bandcgiht.py").read(); exec(src.split("keys = ")[0])
IT = 150
G = nx.random_geometric_graph(N, r, seed=5)
while not nx.is_connected(G): r *= 1.05; G = nx.random_geometric_graph(N, r, seed=5)
A = sp.csr_matrix(nx.to_scipy_sparse_array(G)); d = np.asarray(A.sum(1)).ravel(); Dm = sp.diags(d ** -0.5); Lt = (-(Dm @ A @ Dm)).tocsr()
U = np.linalg.eigh(np.eye(N) + Lt.toarray())[1]; S_ = rng.choice(N, K, replace=False); c0 = np.zeros(N); c0[S_] = rng.uniform(.5, 1.5, K) * rng.choice([-1, 1], K); x = U @ c0
m = (rng.random(N) < p).astype(float); y = m * x
for cg in (False, True):
    f = cgiht_exact(U, y, m, K, cg=cg); print("exact", "CGIHT" if cg else "IHT", "snr", round(P.snr(x, f), 1))
# trace CG internals
c = np.zeros(N); r_ = y.copy(); pprev = gprev = None; S = None; restarts = 0
for it in range(60):
    g = U.T @ (m * r_)
    if S is None: S = set(np.argsort(-np.abs(g))[:K])
    gs = np.zeros(N); idx = list(S); gs[idx] = g[idx]
    if pprev is None: a = (gs @ gs) / np.sum((m * (U @ gs)) ** 2); cn = c + a * g; pd = gs; restarts += 1
    else:
        pd = gs + (gs @ gs) / (gprev @ gprev) * pprev; Mp = m * (U @ pd); a = (gs @ pd) / (Mp @ Mp); cn = c + a * pd
    c = topk(cn, K); Sn = set(np.nonzero(c)[0]); r_ = y - m * (U @ c)
    pprev, gprev = (pd, gs) if Sn == S else (None, None); S = Sn
    if it % 10 == 0: print(it, f"res {np.linalg.norm(r_):.3e} snr {P.snr(x, U @ c):.1f} restarts {restarts} |S&true| {len(S & set(S_))}")
