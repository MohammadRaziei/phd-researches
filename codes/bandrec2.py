"""Iterative band-restricted recovery: lazy dictionary of spectral windows + OMP, residual-driven window detection (no dense eigenbasis; eigh only SIMULATES the partial eigensolve here).
round r: OMP(K) on current V -> residual r on sampled rows -> window energies of g_r = r/p_t via Chebyshev moments -> add best windows (energy per eigenvalue, noise-corrected) -> repeat until residual ~ 0.
Run: python3 bandrec2.py N K TRIALS M S kappa_per_round"""
import sys, numpy as np, networkx as nx, scipy.sparse as sp, time
argv = sys.argv; exec(open("bandrec.py").read().split("keys = ")[0].replace("kappas = [float(v) for v in sys.argv[6].split(\",\")]", "kap = float(sys.argv[6])"))
MAXR, TOL = 10, 1e-6
def pick2(e, cnt, budget, blocked):                         # greedy by (noise-corrected energy)/(eigenvalue count), non-overlapping, skipping blocked positions
    sc = e / np.maximum(cnt, 1); sc[blocked] = -np.inf; sel = []; tot = 0.0
    while tot < budget and np.isfinite(sc).any():
        i = int(np.argmax(sc)); sel.append(i); tot += cnt[i]; sc[max(0, i - wpos + 1): i + wpos] = -np.inf
    return sel
def omp_V(V, y, m, K):                                      # OMP on rows m of V; returns coefficient vector over V's columns and the residual on the sampled rows
    A = V[m > 0]; ys = y[m > 0]; nrm = np.linalg.norm(A, axis=0) + 1e-12; S, r = [], ys.copy()
    for _ in range(K):
        j = int(np.argmax(np.abs(A.T @ r) / nrm)); S.append(j); z = np.linalg.lstsq(A[:, S], ys, rcond=None)[0]; r = ys - A[:, S] @ z
    c = np.zeros(V.shape[1]); c[S] = z; return c, r
keys = [(sm, rec) for sm in ("uniform", "hutch-coh") for rec in ("full OMP", "lazy OMP")]
succ = {k: [] for k in keys}; Dfin = {k: [] for k in keys if k[1] == "lazy OMP"}; rnds = {k: [] for k in Dfin}; rec_ = {k: [] for k in Dfin}; t0 = time.time()
for i in range(T):
    while True:
        G = nx.random_geometric_graph(N, r, seed=int(rng.integers(1 << 30)))
        if nx.is_connected(G): break
    A = sp.csr_matrix(nx.to_scipy_sparse_array(G)); d = np.asarray(A.sum(1)).ravel(); Dm = sp.diags(d ** -0.5); Lt = (-(Dm @ A @ Dm)).tocsr()
    mu_, U = np.linalg.eigh(np.eye(N) + Lt.toarray()); thj = np.arccos(np.clip(mu_ - 1, -1, 1))
    S_ = rng.choice(N, K, replace=False); c0 = np.zeros(N); c0[S_] = rng.uniform(0.5, 1.5, K) * rng.choice([-1, 1], K); x = U @ c0; u = rng.random(N)
    Zd = prng.choice([-1.0, 1.0], size=(N, 20)); dens = win(cheb_vec(Lt, Zd).mean(1) / N)
    pts = {"uniform": np.full(N, p), "hutch-coh": probs_from(coh_w(Lt, 50), 0.5, p * N)}
    for sm, pt in pts.items():
        m = (u < pt).astype(float); y = m * x
        cf, _ = omp_V(U, y, m, K); succ[(sm, "full OMP")].append(P.snr(x, U @ cf) > 30)
        inside = np.zeros(N, bool); blocked = np.zeros(len(dens), bool); res = y.copy(); xh = np.zeros(N)
        for rd in range(MAXR):
            e = win(cheb_vec(Lt, (res / pt)[:, None])[:, 0]) - ((res ** 2) * (1 - pt) / pt ** 2).sum() * dens
            for s in pick2(e, dens * N, kap * K, blocked):
                sel = (thj >= th[s]) & (thj <= th[min(s + wpos, len(th) - 1)]); inside |= sel; blocked[max(0, s - wpos + 1): s + wpos] = True
            V = U[:, inside]; cz, rs = omp_V(V, y, m, K); xh = V @ cz; res = np.zeros(N); res[m > 0] = rs
            if np.linalg.norm(rs) < TOL * np.linalg.norm(y[m > 0]): break
        k2 = (sm, "lazy OMP"); succ[k2].append(P.snr(x, xh) > 30); Dfin[k2].append(inside.sum()); rnds[k2].append(rd + 1); rec_[k2].append(inside[S_].mean())
    if i % 5 == 0: print(i, f"{time.time()-t0:.0f}s", flush=True)
print(f"\n{T} RGG graphs N={N} K={K} p={p} M={M} kappa/round={kap:g}, <= {MAXR} rounds")
print(f"{'sampling':10s} {'recovery':10s} {'success':>8s} {'D final':>8s} {'rounds':>7s} {'active eig. covered':>20s}")
for k in keys:
    s = np.array(succ[k], float)
    print(f"{k[0]:10s} {k[1]:10s} {s.mean():5.2f}+-{s.std()/np.sqrt(len(s)):4.2f}" + (f" {np.mean(Dfin[k]):8.0f} {np.mean(rnds[k]):7.1f} {np.mean(rec_[k]):20.2f}" if k in Dfin else f" {N:8d} {'-':>7s} {'-':>20s}"))
