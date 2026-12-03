"""Polynomial-band CGIHT (no eigenvectors) vs exact-GFT CGIHT, for three support models (N=500 RGG, K=30, p=0.4, uniform sampling, M=300, B=150):
 random   : 30 eigenvalue indices drawn uniformly (bulk-heavy; the earlier test)
 interval : 30 CONSECUTIVE eigenvalues, random start (band-limited to one spectral interval)
 lowpass  : the 30 lowest-frequency eigenvectors (classical bandlimited signals)
Run: python3 bandmodels.py N K TRIALS M S "kappa1,kappa2" """
import sys, numpy as np, networkx as nx, scipy.sparse as sp, time
src = open("bandcgiht.py").read().split("keys = ")[0]; exec(src)
models = ["random", "interval", "lowpass"]; meths = ["exact CGIHT"] + [f"band CGIHT k={k:g}" for k in kappas]
succ = {(mo, me): [] for mo in models for me in meths}; Dk = {(mo, me): [] for mo in models for me in meths if me.startswith("band")}; snrs = {k: [] for k in succ}; t0 = time.time()
for i in range(T):
    while True:
        G = nx.random_geometric_graph(N, r, seed=int(rng.integers(1 << 30)))
        if nx.is_connected(G): break
    A = sp.csr_matrix(nx.to_scipy_sparse_array(G)); d = np.asarray(A.sum(1)).ravel(); Dm = sp.diags(d ** -0.5); Lt = (-(Dm @ A @ Dm)).tocsr()
    mu_, U = np.linalg.eigh(np.eye(N) + Lt.toarray()); lamL = mu_; order = np.argsort(lamL)           # ascending Laplacian eigenvalue = frequency
    cnt = C @ cheb_vec(Lt, prng.choice([-1.0, 1.0], size=(N, 20))).mean(1); u = rng.random(N); m = (u < p).astype(float)
    for mo in models:
        if mo == "random": S_ = rng.choice(N, K, replace=False)
        elif mo == "interval": s0 = int(rng.integers(0, N - K)); S_ = order[s0:s0 + K]
        else: S_ = order[:K]
        c0 = np.zeros(N); c0[S_] = rng.uniform(0.5, 1.5, K) * rng.choice([-1, 1], K); x = U @ c0; y = m * x
        f = cgiht_exact(U, y, m, K); v = P.snr(x, f); succ[(mo, "exact CGIHT")].append(v > 30); snrs[(mo, "exact CGIHT")].append(v)
        for k in kappas:
            f, D, nit = band_cgiht(Lt, y, m, cnt, k * K); v = P.snr(x, f); key = (mo, f"band CGIHT k={k:g}"); succ[key].append(v > 30); snrs[key].append(v); Dk[key].append(D)
    print(i, f"{time.time()-t0:.0f}s", flush=True)
print(f"\n{T} RGG graphs N={N} K={K} p={p} M={M} B={B}, uniform sampling, <= {IT} iterations")
print(f"{'model':9s} {'method':18s} {'success':>8s} {'median SNR dB':>14s} {'D':>5s}")
for mo in models:
    for me in meths:
        k = (mo, me); s = np.array(succ[k], float)
        print(f"{mo:9s} {me:18s} {s.mean():5.2f}+-{s.std()/np.sqrt(len(s)):4.2f} {np.median(snrs[k]):14.1f}" + (f" {np.mean(Dk[k]):5.0f}" if k in Dk else ""))
