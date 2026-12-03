"""Peak extra memory (RSS delta, MB) of the memory-lean stages (bandfast.py) at size N, M = 0.6 N, S=50 probes. One fresh process per (stage, N).
stages: design (moments for all vertices, vblock=None), design_blk (vblock=N/4, recursion recomputed per block), recovery (band IMAT, 3 iterations + eigenvalue-count estimate)
Run: python3 memcheck2.py STAGE N"""
import sys, time, resource, numpy as np, networkx as nx, scipy.sparse as sp
import bandfast as bf
stage, N = sys.argv[1], int(sys.argv[2]); M = int(0.6 * N); r = 0.09 * np.sqrt(500 / N); G = nx.random_geometric_graph(N, r, seed=3)
A = sp.csr_matrix(nx.to_scipy_sparse_array(G)); d = np.maximum(np.asarray(A.sum(1)).ravel(), 1); Lt = (-(sp.diags(d ** -0.5) @ A @ sp.diags(d ** -0.5))).tocsr()
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024; base = rss(); t0 = time.time(); Bn = bf.Bands(N, M); rng = np.random.default_rng(1)
if stage.startswith("design"): bf.design_w(Lt, rng.choice([-1.0, 1.0], size=(N, 50)), Bn, vblock=N // 4 if stage == "design_blk" else None)
else:
    Z = rng.choice([-1.0, 1.0], size=(N, 20)); T0, T1 = Z, Lt @ Z; md = np.empty(M + 1); md[0], md[1] = (Z * T0).sum(0).mean(), (Z * T1).sum(0).mean()
    for k in range(2, M + 1): T0, T1 = T1, 2 * (Lt @ T1) - T0; md[k] = (Z * T1).sum(0).mean()
    cnt = Bn.energies(md); mask = (rng.random(N) < 0.4).astype(float); bf.band_imat(Lt, mask * rng.standard_normal(N), mask, 0.4, cnt, Bn, NIT=3)
print(f"{stage:11s} N={N:5d} M={M:5d}: peak extra {rss() - base:8.0f} MB  (baseline {base:.0f} MB, {time.time()-t0:.0f}s)")
