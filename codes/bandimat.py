"""IMAT with the transform domain = polynomial spectral bands (no eigenvectors, memory O(N)).
 f_{k+1} = y + (1-m) * P_{S_k} f_k,   S_k = { bands b : sqrt(e_b(f_k)/max(cnt_b,1)) > T0 exp(-DEC k) }   (band score = rms amplitude per eigenvalue; e_b from moments f^T T_n f)
Compared with exact-GFT IMAT (same schedule) and with the exact IMAT of phase.py (300 its, DEC=0.05), on the three support models of bandmodels.py (uniform sampling, p=0.4).
Run: python3 bandimat.py N K TRIALS M S "unused" """
import os, sys, numpy as np, networkx as nx, scipy.sparse as sp, time
exec(open("bandcgiht.py").read().split("keys = ")[0])
NIT2, DEC2 = 150, 0.1
def band_imat(Lt, y, p, cnt):
    f = y.copy(); sc = lambda v: np.sqrt(np.maximum(C @ mu_of(Lt, v), 0) / np.maximum(cnt, 1)); T0 = sc(y).max() / p; nb = 0
    for k in range(NIT2):
        keep = np.nonzero(sc(f) > T0 * np.exp(-DEC2 * k))[0]; nb = len(keep)
        if nb == 0: g = np.zeros(N)
        else: g = proj(Lt, f, C[keep].sum(0))
        f = (1 - m_) * g + y
    return f, cnt[keep].sum() if nb else 0
def imat_same(U, y, p):
    f = y.copy(); T0 = np.abs(U.T @ y).max() / p
    for k in range(NIT2):
        c = U.T @ f; c[np.abs(c) <= T0 * np.exp(-DEC2 * k)] = 0; f = (1 - m_) * (U @ c) + y
    return f
models = os.environ.get("MODELS", "random,interval,lowpass").split(","); TM = {"band": [], "dense": []}; meths = ["exact IMAT (phase.py)", "exact IMAT (same schedule)", "band IMAT"]
succ = {(mo, me): [] for mo in models for me in meths}; snrs = {k: [] for k in succ}; Dk = {mo: [] for mo in models}; t0 = time.time()
for i in range(T):
    while True:
        G = nx.random_geometric_graph(N, r, seed=int(rng.integers(1 << 30)))
        if nx.is_connected(G): break
    A = sp.csr_matrix(nx.to_scipy_sparse_array(G)); d = np.asarray(A.sum(1)).ravel(); Dm = sp.diags(d ** -0.5); Lt = (-(Dm @ A @ Dm)).tocsr()
    mu_, U = np.linalg.eigh(np.eye(N) + Lt.toarray()); order = np.argsort(mu_)
    cnt = C @ cheb_vec(Lt, prng.choice([-1.0, 1.0], size=(N, 20))).mean(1); u = rng.random(N); pt = probs_from(coh_w(Lt, 50), 0.5, p * N) if os.environ.get('SAMPLING') == 'hutch' else np.full(N, p); m_ = (u < pt).astype(float)
    for mo in models:
        if mo == "random": S_ = rng.choice(N, K, replace=False)
        elif mo == "interval": s0 = int(rng.integers(0, N - K)); S_ = order[s0:s0 + K]
        else: S_ = order[:K]
        c0 = np.zeros(N); c0[S_] = rng.uniform(0.5, 1.5, K) * rng.choice([-1, 1], K); x = U @ c0; y = m_ * x
        t1 = time.time(); fd = imat_same(U, y, p); TM['dense'].append(time.time() - t1); outs = {"exact IMAT (phase.py)": P.imat(U, x, m_, p), "exact IMAT (same schedule)": fd}
        t1 = time.time(); f, D = band_imat(Lt, y, p, cnt); TM['band'].append(time.time() - t1); outs["band IMAT"] = f; Dk[mo].append(D)
        for me, f in outs.items(): v = P.snr(x, f); succ[(mo, me)].append(v > 30); snrs[(mo, me)].append(v)
    print(i, f"{time.time()-t0:.0f}s", flush=True)
print(f"\n{T} RGG graphs N={N} K={K} p={p} M={M} B={B}, {'Hutchinson-coherence' if os.environ.get('SAMPLING') == 'hutch' else 'uniform'} sampling")
print(f"{'model':9s} {'method':27s} {'success':>8s} {'median SNR dB':>14s}")
for mo in models:
    for me in meths:
        k = (mo, me); s = np.array(succ[k], float); print(f"{mo:9s} {me:27s} {s.mean():5.2f}+-{s.std()/np.sqrt(len(s)):4.2f} {np.median(snrs[k]):14.1f}" + (f"   (final kept eigenvalues ~{np.mean(Dk[mo]):.0f})" if me == "band IMAT" else ""))
print(f"mean recovery time per signal: band IMAT {np.mean(TM['band']):.1f}s, dense IMAT iterations (U given, eigh excluded) {np.mean(TM['dense']):.1f}s; last eigh not timed here")
