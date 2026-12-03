"""Band-restricted recovery without the dense N x N eigenbasis (feasibility; eigh is used here only to SIMULATE the partial eigensolve and for ground truth).
1) sampling design by Hutchinson-KPM (as kpm_scale.py);  2) band detection: unbiased g = y/p_t, spectral energy of g in sliding windows from Chebyshev moments g^T T_n(Lt) g
   (O(M|E|), no eigenvectors); greedy pick of non-overlapping top-energy windows until the estimated eigenvalue count (KPM density, Hutchinson) reaches kappa*K;
3) eigenpairs inside the chosen windows only -> V (N x D), run IMAT on V.   Reports: fraction of active eigenvalues inside the windows, D, success.
Run: python3 bandrec.py N K TRIALS M S "kappa1,kappa2" """
import numpy as np, networkx as nx, scipy.sparse as sp, sys, time
import phase as P
N, K, T, M, S = [int(v) for v in sys.argv[1:6]]; kappas = [float(v) for v in sys.argv[6].split(",")]
p = 0.4; r = 0.09 * np.sqrt(500 / N); rng = np.random.default_rng(44); prng = np.random.default_rng(7); CW = 2.0
n_ = np.arange(M + 1); jack = ((M - n_ + 1) * np.cos(np.pi * n_ / (M + 1)) + np.sin(np.pi * n_ / (M + 1)) / np.tan(np.pi / (M + 1))) / (M + 1)
th = np.linspace(0, np.pi, 4 * M + 1); dth = th[1] - th[0]; COS = np.cos(np.outer(th, n_)); wpos = max(1, int(round(CW * np.pi / M / dth)))

def cheb_vec(Lt, Z):                                            # moments m_n = mean_cols  z^T T_n z (Z: N x s)
    T0 = Z; T1 = Lt @ Z; m = [(Z * T0).sum(0), (Z * T1).sum(0)]
    for _ in range(2, M + 1): T0, T1 = T1, 2 * (Lt @ T1) - T0; m.append((Z * T1).sum(0))
    return np.array(m)                                          # [M+1, s]
def win(m):                                                     # window energy for every window position, from moments m [M+1]
    rho = COS @ (jack * m * np.where(n_ == 0, 1, 2)) / np.pi; cs = np.concatenate([[0], np.cumsum(rho) * dth]); return cs[wpos:] - cs[:-wpos]
def coh_w(Lt, S_):                                              # per-vertex window peak (design), as kpm_scale.py
    Z = prng.choice([-1.0, 1.0], size=(N, S_)); T0 = Z; T1 = Lt @ Z; m = [np.ones(N), (Z * T1).mean(1)]
    for _ in range(2, M + 1): T0, T1 = T1, 2 * (Lt @ T1) - T0; m.append((Z * T1).mean(1))
    f = jack[:, None] * np.array(m) * np.where(n_ == 0, 1, 2)[:, None]; rho = COS @ f / np.pi; cs = np.vstack([np.zeros((1, N)), np.cumsum(rho, 0) * dth])
    return (cs[wpos:] - cs[:-wpos]).max(0)
def probs_from(w, eta, mt):
    w = np.maximum(w, 0); s = (1 - eta) / N + eta * w / w.sum(); lo, hi = 0.0, 1e7
    for _ in range(60):
        a = (lo + hi) / 2
        if np.minimum(1, a * s).sum() < mt: lo = a
        else: hi = a
    return np.minimum(1, a * s)
def pick(e, dens, budget):                                      # greedy non-overlapping windows by energy until estimated eigenvalue count >= budget
    e = e.copy(); sel = []; tot = 0.0
    while tot < budget and np.isfinite(e).any() and e.max() > -np.inf:
        i = int(np.argmax(e)); sel.append(i); tot += N * dens[i]; e[max(0, i - wpos + 1): i + wpos] = -np.inf
    return sel

keys = [(sm, rec) for sm in ("uniform", "hutch-coh") for rec in ["full"] + [f"band k={k:g}" for k in kappas]]
succ = {k: [] for k in keys}; recall = {k: [] for k in keys if "band" in k[1]}; dsz = {k: [] for k in keys if "band" in k[1]}; t0 = time.time()
for i in range(T):
    while True:
        G = nx.random_geometric_graph(N, r, seed=int(rng.integers(1 << 30)))
        if nx.is_connected(G): break
    A = sp.csr_matrix(nx.to_scipy_sparse_array(G)); d = np.asarray(A.sum(1)).ravel(); Dm = sp.diags(d ** -0.5); Lt = (-(Dm @ A @ Dm)).tocsr()
    mu_, U = np.linalg.eigh(np.eye(N) + Lt.toarray()); lam = mu_ - 1; thj = np.arccos(np.clip(lam, -1, 1))
    S_ = rng.choice(N, K, replace=False); c = np.zeros(N); c[S_] = rng.uniform(0.5, 1.5, K) * rng.choice([-1, 1], K); x = U @ c; u = rng.random(N)
    Zd = prng.choice([-1.0, 1.0], size=(N, 20)); dens = win(cheb_vec(Lt, Zd).mean(1) / N)        # estimated fraction of eigenvalues per window
    pts = {"uniform": np.full(N, p), "hutch-coh": probs_from(coh_w(Lt, 50), 0.5, p * N)}
    for sm, pt in pts.items():
        m = (u < pt).astype(float); y = m * x
        succ[(sm, "full")].append(P.snr(x, P.imat(U, x, m, p)) > 30)
        e = win(cheb_vec(Lt, (y / pt)[:, None])[:, 0]) - ((y ** 2) * (1 - pt) / pt ** 2).sum() * dens   # subtract expected sampling-noise energy per window
        for k in kappas:
            sel = pick(e, dens, k * K); inside = np.zeros(N, bool)
            for s in sel: inside |= (thj >= th[s]) & (thj <= th[min(s + wpos, len(th) - 1)])
            V = U[:, inside]; key = (sm, f"band k={k:g}")
            recall[key].append(inside[S_].mean()); dsz[key].append(inside.sum()); succ[key].append(P.snr(x, P.imat(V, x, m, p)) > 30)
    if i % 5 == 0: print(i, f"{time.time()-t0:.0f}s", flush=True)
print(f"\n{T} RGG graphs N={N} r={r:.3f} K={K} p={p} M={M} (window {CW:.0f}*pi/M)")
print(f"{'sampling':10s} {'recovery':12s} {'success':>8s} {'active eig. in windows':>23s} {'D (mean)':>9s}")
for k in keys:
    s = np.array(succ[k], float)
    print(f"{k[0]:10s} {k[1]:12s} {s.mean():5.2f}+-{s.std()/np.sqrt(len(s)):4.2f}" + (f" {np.mean(recall[k]):23.2f} {np.mean(dsz[k]):9.0f}" if k in recall else f" {'-':>23s} {N:9d}"))
