"""Peak extra memory (RSS delta, MB) of the l2 score and of the twin audit, same method as memcheck.py (one fresh process per (stage, N);
RGG with constant mean degree, graph and sparse operator built before the baseline is read).  python3 ell2_memcheck.py STAGE N
stages: l2    = l2 score, S=100 probes in two sets of 50, M=0.6N, accumulated during the recursion (no moment table)
        twin  = twin audit: twin_classes + audit on the sparse adjacency matrix"""
import sys, time, resource, numpy as np, networkx as nx, scipy.sparse as sp
stage, N = sys.argv[1], int(sys.argv[2]); M = int(0.6 * N); r = 0.09 * np.sqrt(500 / N); G = nx.random_geometric_graph(N, r, seed=3)
A = sp.csr_matrix(nx.to_scipy_sparse_array(G)); d = np.maximum(np.asarray(A.sum(1)).ravel(), 1); Lt = (-(sp.diags(d ** -0.5) @ A @ sp.diags(d ** -0.5))).tocsr()
from ell2_twin_audit import audit
def jackson(M):
    n = np.arange(M + 1); return ((M - n + 1) * np.cos(np.pi * n / (M + 1)) + np.sin(np.pi * n / (M + 1)) / np.tan(np.pi / (M + 1))) / (M + 1)
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024; base = rss(); t0 = time.time(); rng = np.random.default_rng(1)
if stage == "l2":
    g2 = jackson(M) ** 2; acc = np.zeros(N); st = []
    for _ in range(2):
        Z = rng.choice([-1.0, 1.0], size=(N, 50)); st.append([Z, Lt @ Z, Z])           # [T_{n-1} z, T_n z, z]
    for n in range(1, M + 1):
        m1 = (st[0][2] * st[0][1]).mean(1); m2 = (st[1][2] * st[1][1]).mean(1); acc += g2[n] * m1 * m2
        for s_ in st: s_[0], s_[1] = s_[1], 2 * (Lt @ s_[1]) - s_[0]
    w = np.maximum(acc, 0)
elif stage == "twin":
    a = audit(A, 30, 0.4)
print(f"{stage:6s} N={N:5d} M={M:5d}: peak extra {rss() - base:8.0f} MB  (baseline {base:.0f} MB, {time.time()-t0:.0f}s)")
