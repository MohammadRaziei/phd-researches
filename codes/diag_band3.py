"""Is weak band detection a bug in the moment-based window energy, or inherent to window-level aggregation? Compare with exact window energy from true coefficients."""
import sys; sys.argv = ["x", "500", "30", "0", "300", "50", "2"]
exec(open("bandrec.py").read().split("keys = ")[0])          # reuse definitions only (no experiment loop)
for g_ in range(3):
    while True:
        G = nx.random_geometric_graph(N, r, seed=int(rng.integers(1 << 30)))
        if nx.is_connected(G): break
    A = sp.csr_matrix(nx.to_scipy_sparse_array(G)); d = np.asarray(A.sum(1)).ravel(); Dm = sp.diags(d ** -0.5); Lt = (-(Dm @ A @ Dm)).tocsr()
    mu_, U = np.linalg.eigh(np.eye(N) + Lt.toarray()); lam = mu_ - 1; thj = np.arccos(np.clip(lam, -1, 1))
    S_ = rng.choice(N, K, replace=False); c = np.zeros(N); c[S_] = rng.uniform(0.5, 1.5, K) * rng.choice([-1, 1], K); x = U @ c; u = rng.random(N)
    m = (u < p).astype(float); y = m * x; g = y / p; ct = U.T @ g
    Zd = prng.choice([-1.0, 1.0], size=(N, 20)); dens = win(cheb_vec(Lt, Zd).mean(1) / N)
    e_mom = win(cheb_vec(Lt, g[:, None])[:, 0]); noise = ((y ** 2) * (1 - p) / p ** 2).sum()
    # exact window energy and exact count on the same grid positions
    cum = np.concatenate([[0], np.cumsum(np.bincount(np.clip(np.searchsorted(th, thj), 0, len(th) - 1), weights=ct ** 2, minlength=len(th)))])
    cnt = np.concatenate([[0], np.cumsum(np.bincount(np.clip(np.searchsorted(th, thj), 0, len(th) - 1), minlength=len(th)))])
    e_ex = cum[wpos:] - cum[:-wpos]; n_ex = cnt[wpos:] - cnt[:-wpos]
    print(f"graph {g_}: corr(moment energy, exact energy)={np.corrcoef(e_mom, e_ex)[0,1]:.3f}  corr(est count, exact count)={np.corrcoef(dens*N, n_ex)[0,1]:.3f}  mean eigenvalues/window {n_ex.mean():.1f}, max {n_ex.max()}, bulk-median {np.median(n_ex):.1f}")
    for nm, e0 in (("moment/count", (e_mom - noise * dens) / np.maximum(dens * N, 1)), ("moment/sqrt", (e_mom - noise * dens) / np.sqrt(np.maximum(dens * N, 1))), ("exact/count", (e_ex - noise * n_ex / N) / np.maximum(n_ex, 1))):
        for kap in (2, 4, 8):
            sel = pick(e0, n_ex / N, kap * K); inside = np.zeros(N, bool)
            for s in sel: inside |= (thj >= th[s]) & (thj <= th[min(s + wpos, len(th) - 1)])
            print(f"   {nm:12s} kappa={kap}: D={inside.sum():4d} recall={inside[S_].mean():.2f}")
