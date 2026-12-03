import sys, numpy as np, networkx as nx, scipy.sparse as sp
N = 500; M = 300; sys.argv = ["x", str(N), "30", "1", str(M), "50", "1"]
exec(open("bandimat.py").read().split("models = ")[0])       # table-based band_imat (uses global m_), P, mu_of, C ...
import bandfast as bf
for sd, model in ((11, "lowpass"), (12, "interval")):
    G = nx.random_geometric_graph(N, r, seed=sd)
    while not nx.is_connected(G): r *= 1.05; G = nx.random_geometric_graph(N, r, seed=sd)
    A = sp.csr_matrix(nx.to_scipy_sparse_array(G)); d = np.asarray(A.sum(1)).ravel(); Dm = sp.diags(d ** -0.5); Lt = (-(Dm @ A @ Dm)).tocsr()
    mu_, U = np.linalg.eigh(np.eye(N) + Lt.toarray()); order = np.argsort(mu_); S_ = order[:K] if model == "lowpass" else order[100:100 + K]
    c0 = np.zeros(N); c0[S_] = np.random.default_rng(sd).uniform(.5, 1.5, K); x = U @ c0; m_ = (np.random.default_rng(sd + 1).random(N) < p).astype(float); y = m_ * x
    cnt = C @ cheb_vec(Lt, np.random.default_rng(2).choice([-1.0, 1.0], size=(N, 20))).mean(1); Bn = bf.Bands(N, M)
    f_old, _ = band_imat(Lt, y, p, cnt); f_new = bf.band_imat(Lt, y, m_, p, cnt, Bn)
    print(f"{model}: max |f_new - f_old| / |f_old| = {np.abs(f_new - f_old).max() / np.abs(f_old).max():.2e};  SNR old {P.snr(x, f_old):.1f} dB, new {P.snr(x, f_new):.1f} dB")
