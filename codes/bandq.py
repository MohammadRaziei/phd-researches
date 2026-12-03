"""End-to-end quality with the memory-lean code (bandfast.py): Hutchinson-coherence design -> mask -> band IMAT, vs exact-GFT IMAT (same schedule, uses eigh) on the same mask.
Models: interval (K consecutive eigenvalues, random start), lowpass (K lowest). RGG with constant mean degree, p=0.4, K=0.06 N, M=0.6 N, S=50.
Run: python3 bandq.py N TRIALS SEED   (appends one JSON line per graph/model to bandq_N.jsonl)"""
import os, sys, json, time, numpy as np, networkx as nx, scipy.sparse as sp
import bandfast as bf
N, T, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); M = int(0.6 * N); K = int(0.06 * N); p = 0.4; r = 0.09 * np.sqrt(500 / N)
rng = np.random.default_rng(seed); prng = np.random.default_rng(seed + 1); Bn = bf.Bands(N, M); NIT, DEC = 150, 0.1
snr = lambda x, f: 10 * np.log10((x @ x) / max((x - f) @ (x - f), 1e-30))
def probs_from(w, eta, mt):
    w = np.maximum(w, 0); s = (1 - eta) / N + eta * w / w.sum(); lo, hi = 0.0, 1e7
    for _ in range(60):
        a = (lo + hi) / 2
        if np.minimum(1, a * s).sum() < mt: lo = a
        else: hi = a
    return np.minimum(1, a * s)
def imat_exact(U, y, mask, NIT=NIT, DEC=DEC):
    f = y.copy(); T0 = np.abs(U.T @ y).max() / p
    for k in range(NIT):
        c = U.T @ f; c[np.abs(c) <= T0 * np.exp(-DEC * k)] = 0; f = (1 - mask) * (U @ c) + y
    return f
t0 = time.time()
for i in range(T):
    while True:
        G = nx.random_geometric_graph(N, r, seed=int(rng.integers(1 << 30)))
        if nx.is_connected(G): break
    A = sp.csr_matrix(nx.to_scipy_sparse_array(G)); d = np.asarray(A.sum(1)).ravel(); Dm = sp.diags(d ** -0.5); Lt = (-(Dm @ A @ Dm)).tocsr()
    mu_, U = np.linalg.eigh(np.eye(N) + Lt.toarray()); order = np.argsort(mu_)
    Z = prng.choice([-1.0, 1.0], size=(N, 20)); T0_, T1_ = Z, Lt @ Z; md = np.empty(M + 1); md[0], md[1] = (Z * T0_).sum(0).mean(), (Z * T1_).sum(0).mean()
    for k in range(2, M + 1): T0_, T1_ = T1_, 2 * (Lt @ T1_) - T0_; md[k] = (Z * T1_).sum(0).mean()
    cnt = Bn.energies(md); pt = probs_from(bf.design_w(Lt, prng.choice([-1.0, 1.0], size=(N, 50)), Bn), 0.5, p * N); mask = (rng.random(N) < pt).astype(float)
    for mo in ("interval", "lowpass"):
        S_ = order[int(rng.integers(0, N - K)):][:K] if mo == "interval" else order[:K]
        c0 = np.zeros(N); c0[S_] = rng.uniform(0.5, 1.5, K) * rng.choice([-1, 1], K); x = U @ c0; y = mask * x
        if os.environ.get('FAIR'):                                 # same instances (same RNG stream), exact IMAT with the phase.py schedule (300 its, DEC 0.05); band IMAT not re-run
            rec = dict(N=N, model=mo, seed=seed, graph=i, exact300_snr=float(snr(x, imat_exact(U, y, mask, 300, 0.05))))
            open(f"bandq_{N}_fair.jsonl", "a").write(json.dumps(rec) + "\n"); continue
        fe = imat_exact(U, y, mask); fb = bf.band_imat(Lt, y, mask, p, cnt, Bn, NIT, DEC)
        rec = dict(N=N, model=mo, seed=seed, graph=i, exact_snr=float(snr(x, fe)), band_snr=float(snr(x, fb)), samples=int(mask.sum()))
        open(f"bandq_{N}.jsonl", "a").write(json.dumps(rec) + "\n")
    print(i, f"{time.time()-t0:.0f}s", flush=True)
