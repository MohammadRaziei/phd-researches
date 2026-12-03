"""CGIHT without a dense eigenbasis: the transform domain is a bank of B polynomial spectral bands (partition of the Chebyshev/theta axis, Jackson-damped).
 band energy e_b = x^T P_b x = sum_n C[b,n] mu_n(x), mu_n = x^T T_n(Lt) x          (M matvecs, memory O(N))
 hard threshold = keep bands by energy-per-eigenvalue until the KPM eigenvalue count reaches kappa*K; projector P_S x = sum_n (sum_{b in S} C[b,n]) T_n(Lt) x   (M matvecs, memory O(N)).
Baselines with the exact GFT U: IHT and CGIHT (K-sparse). Same protocol as the other scripts (RGG N=500, K=30, p=0.4, uniform and Hutchinson-coherence sampling).
Run: python3 bandcgiht.py N K TRIALS M S "kappa1,kappa2" """
import sys, numpy as np, networkx as nx, scipy.sparse as sp, time
exec(open("bandrec.py").read().split("def pick(")[0])           # reuse definitions (win, cheb_vec, coh_w, probs_from, globals)
B = M // 2; edges = np.linspace(0, np.pi, B + 1); nn = np.arange(1, M + 1)
C = np.zeros((B, M + 1)); C[:, 0] = (edges[1:] - edges[:-1]) / np.pi
C[:, 1:] = 2 * (np.sin(np.outer(edges[1:], nn)) - np.sin(np.outer(edges[:-1], nn))) / (np.pi * nn); C *= jack[None, :]     # Jackson-damped indicator coefficients of each band
IT = 150
def mu_of(Lt, x):                                               # x^T T_n(Lt) x, n=0..M
    T0, T1 = x, Lt @ x; m_ = [x @ T0, x @ T1]
    for _ in range(2, M + 1): T0, T1 = T1, 2 * (Lt @ T1) - T0; m_.append(x @ T1)
    return np.array(m_)
def proj(Lt, x, coef):                                          # sum_n coef_n T_n(Lt) x, memory O(N)
    T0, T1 = x, Lt @ x; out = coef[0] * T0 + coef[1] * T1
    for n in range(2, M + 1): T0, T1 = T1, 2 * (Lt @ T1) - T0; out = out + coef[n] * T1
    return out
def select(e, cnt, budget):                                     # keep bands by energy per eigenvalue until count >= budget
    order = np.argsort(-e / np.maximum(cnt, 1)); tot = np.cumsum(cnt[order]); k = int(np.searchsorted(tot, budget)) + 1; return np.sort(order[:k])
def band_cgiht(Lt, y, m, cnt, budget, cg=True):
    """restarted CGIHT: if the plain IHT step would change the kept bands, take it (restart); otherwise take a CG step restricted to the kept bands"""
    f = np.zeros(N); r = y.copy(); S = None; pprev = gprev = None
    for it in range(IT):
        gv = m * r
        if S is None: S = select(C @ mu_of(Lt, gv), cnt, budget)
        gS = proj(Lt, gv, C[S].sum(0)); a = (gS @ gS) / max((m * gS) @ (m * gS), 1e-300)
        fn = f + a * gv; Sn = select(C @ mu_of(Lt, fn), cnt, budget)                     # plain IHT candidate
        if (not cg) or not np.array_equal(Sn, S) or pprev is None: pds = gS
        else:
            pd = gS + (gS @ gS) / max(gprev @ gprev, 1e-300) * pprev; Mp = m * pd; a = (gS @ pd) / max(Mp @ Mp, 1e-300); fn = f + a * pd; Sn = select(C @ mu_of(Lt, fn), cnt, budget); pds = pd
        f = proj(Lt, fn, C[Sn].sum(0)); r = y - m * f; pprev, gprev = pds, gS
        S = Sn
        if np.linalg.norm(r) < 1e-8 * np.linalg.norm(y): break
    return f, cnt[S].sum(), it + 1
def topk(c, K): c = c.copy(); c[np.argsort(np.abs(c))[:-K]] = 0; return c
def cgiht_exact(U, y, m, K, cg=True):
    c = np.zeros(N); r = y.copy(); pprev = gprev = None; S = None
    for it in range(IT):
        g = U.T @ (m * r)
        if S is None: S = set(np.argsort(-np.abs(g))[:K])
        gs = np.zeros(N); idx = list(S); gs[idx] = g[idx]; a = (gs @ gs) / max(np.sum((m * (U @ gs)) ** 2), 1e-300)
        cn = topk(c + a * g, K); Sn = set(np.nonzero(cn)[0])                              # plain IHT candidate
        if cg and Sn == S and pprev is not None:
            pd = gs + (gs @ gs) / max(gprev @ gprev, 1e-300) * pprev; Mp = m * (U @ pd); a = (gs @ pd) / max(Mp @ Mp, 1e-300); cn = topk(c + a * pd, K); Sn = set(np.nonzero(cn)[0]); pds = pd
        else: pds = gs
        c = cn; r = y - m * (U @ c); pprev, gprev = (pds, gs) if Sn == S else (pds, gs); S = Sn
        if np.linalg.norm(r) < 1e-8 * np.linalg.norm(y): break
    return U @ c
keys = [(sm, rec) for sm in ("uniform", "hutch-coh") for rec in ["exact IHT", "exact CGIHT"] + [f"band CGIHT k={k:g}" for k in kappas] + [f"band IHT k={kappas[-1]:g}"]]
succ = {k: [] for k in keys}; its = {k: [] for k in keys if k[1].startswith("band")}; Dm_ = {k: [] for k in its}; t0 = time.time()
for i in range(T):
    while True:
        G = nx.random_geometric_graph(N, r, seed=int(rng.integers(1 << 30)))
        if nx.is_connected(G): break
    A = sp.csr_matrix(nx.to_scipy_sparse_array(G)); d = np.asarray(A.sum(1)).ravel(); Dm = sp.diags(d ** -0.5); Lt = (-(Dm @ A @ Dm)).tocsr()
    U = np.linalg.eigh(np.eye(N) + Lt.toarray())[1]; S_ = rng.choice(N, K, replace=False); c0 = np.zeros(N); c0[S_] = rng.uniform(0.5, 1.5, K) * rng.choice([-1, 1], K); x = U @ c0; u = rng.random(N)
    cnt = C @ cheb_vec(Lt, prng.choice([-1.0, 1.0], size=(N, 20))).mean(1)                    # estimated eigenvalue count per band (Hutchinson, no eigenvectors)
    pts = {"uniform": np.full(N, p), "hutch-coh": probs_from(coh_w(Lt, 50), 0.5, p * N)}
    for sm, pt in pts.items():
        m = (u < pt).astype(float); y = m * x
        succ[(sm, "exact IHT")].append(P.snr(x, cgiht_exact(U, y, m, K, cg=False)) > 30); succ[(sm, "exact CGIHT")].append(P.snr(x, cgiht_exact(U, y, m, K)) > 30)
        for k in kappas:
            f, D, nit = band_cgiht(Lt, y, m, cnt, k * K); key = (sm, f"band CGIHT k={k:g}"); succ[key].append(P.snr(x, f) > 30); its[key].append(nit); Dm_[key].append(D)
        f, D, nit = band_cgiht(Lt, y, m, cnt, kappas[-1] * K, cg=False); key = (sm, f"band IHT k={kappas[-1]:g}"); succ[key].append(P.snr(x, f) > 30); its[key].append(nit); Dm_[key].append(D)
    print(i, f"{time.time()-t0:.0f}s", flush=True)
print(f"\n{T} RGG graphs N={N} K={K} p={p} M={M} B={B} bands, <= {IT} iterations")
print(f"{'sampling':10s} {'method':20s} {'success':>8s} {'iters':>6s} {'D (est. eig. in kept bands)':>28s}")
for k in keys:
    s = np.array(succ[k], float)
    print(f"{k[0]:10s} {k[1]:20s} {s.mean():5.2f}+-{s.std()/np.sqrt(len(s)):4.2f}" + (f" {np.mean(its[k]):6.0f} {np.mean(Dm_[k]):28.0f}" if k in its else ""))
