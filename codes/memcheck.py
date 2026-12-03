"""Peak extra memory (RSS delta, MB) of each stage at size N, M = 0.6 N, K = 0.06 N, S=50 probes. One fresh process per (stage, N).
stages: design (Hutchinson-KPM coherence), recovery (band IMAT, 3 iterations: memory does not depend on the iteration count), dense (eigh + U matvec, the baseline)
Run: python3 memcheck.py STAGE N"""
import sys, time, resource, numpy as np, networkx as nx, scipy.sparse as sp
stage, N = sys.argv[1], int(sys.argv[2]); M = int(0.6 * N); K = int(0.06 * N)
r = 0.09 * np.sqrt(500 / N); G = nx.random_geometric_graph(N, r, seed=3)
A = sp.csr_matrix(nx.to_scipy_sparse_array(G)); d = np.maximum(np.asarray(A.sum(1)).ravel(), 1); Lt = (-(sp.diags(d ** -0.5) @ A @ sp.diags(d ** -0.5))).tocsr()
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024; base = rss(); t0 = time.time(); sys.argv = ["x", str(N), str(K), "1", str(M), "50", "1"]
if stage == "dense":
    mu, U = np.linalg.eigh(np.eye(N) + Lt.toarray()); f = U @ (U.T @ np.ones(N))
elif stage == "design":
    exec(open("bandrec.py").read().split("def pick(")[0]); w = coh_w(Lt, 50)
else:
    exec(open("bandimat.py").read().split("models = ")[0]); NIT2 = 3; m_ = (np.random.default_rng(1).random(N) < 0.4).astype(float)
    cnt = C @ cheb_vec(Lt, np.random.default_rng(2).choice([-1.0, 1.0], size=(N, 20))).mean(1); band_imat(Lt, m_ * np.random.default_rng(3).standard_normal(N), 0.4, cnt)
print(f"{stage:8s} N={N:5d} M={M:5d}: peak extra {rss() - base:8.0f} MB  (baseline {base:.0f} MB, {time.time()-t0:.0f}s)")
