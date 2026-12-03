import sys; sys.argv = ["x", "500", "30", "0", "300", "50", "3,6"]
exec(open("bandcgiht.py").read().split("keys = ")[0])
for gi in range(3):
    while True:
        G = nx.random_geometric_graph(N, r, seed=int(rng.integers(1 << 30)))
        if nx.is_connected(G): break
    A = sp.csr_matrix(nx.to_scipy_sparse_array(G)); d = np.asarray(A.sum(1)).ravel(); Dm = sp.diags(d ** -0.5); Lt = (-(Dm @ A @ Dm)).tocsr()
    mu_, U = np.linalg.eigh(np.eye(N) + Lt.toarray()); thj = np.arccos(np.clip(mu_ - 1, -1, 1))
    S_ = rng.choice(N, K, replace=False); c0 = np.zeros(N); c0[S_] = rng.uniform(.5, 1.5, K) * rng.choice([-1, 1], K); x = U @ c0
    m = (rng.random(N) < p).astype(float); y = m * x
    bidx = np.clip(np.searchsorted(edges, thj[S_]) - 1, 0, B - 1); cnt_true = np.bincount(np.clip(np.searchsorted(edges, thj) - 1, 0, B - 1), minlength=B)
    for pad in (0, 1, 2):
        S = np.unique(np.concatenate([bidx + k for k in range(-pad, pad + 1)]).clip(0, B - 1)); coef = C[S].sum(0)
        leak = np.linalg.norm(proj(Lt, x, coef) - x) / np.linalg.norm(x)
        # solve LS restricted to the oracle subspace by CG on normal equations (operator f -> P(m*P f))
        Pf = lambda v: proj(Lt, v, coef); b = Pf(y); f = np.zeros(N); rr = b.copy(); pp = rr.copy()
        for _ in range(200):
            Ap = Pf(m * Pf(pp)); al = (rr @ rr) / max(pp @ Ap, 1e-300); f = f + al * pp; rn = rr - al * Ap
            if np.linalg.norm(rn) < 1e-10 * np.linalg.norm(b): break
            pp = rn + (rn @ rn) / (rr @ rr) * pp; rr = rn
        print(f"graph {gi} pad {pad}: bands {len(S)}, eigs in bands {cnt_true[S].sum()}, leakage ||Px-x||/||x|| {leak:.3f} ({20*np.log10(leak+1e-16):.0f} dB), oracle-LS snr {P.snr(x, Pf(f)):.1f} dB")
