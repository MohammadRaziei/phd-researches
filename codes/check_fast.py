import sys, numpy as np, networkx as nx, scipy.sparse as sp
N = 500; M = 300; sys.argv = ["x", str(N), "30", "1", str(M), "50", "1"]
exec(open("bandcgiht.py").read().split("keys = ")[0])        # table-based reference (C, COS, coh_w, mu_of, proj)
import bandfast as bf
G = nx.random_geometric_graph(N, r, seed=9)
while not nx.is_connected(G): r *= 1.05; G = nx.random_geometric_graph(N, r, seed=9)
A = sp.csr_matrix(nx.to_scipy_sparse_array(G)); d = np.asarray(A.sum(1)).ravel(); Dm = sp.diags(d ** -0.5); Lt = (-(Dm @ A @ Dm)).tocsr(); Bn = bf.Bands(N, M)
x = np.random.default_rng(1).standard_normal(N); mu = mu_of(Lt, x); keep = np.array([3, 4, 5, 20, 70, 71, 149])
print("energies  max rel diff", np.abs(Bn.energies(mu) - C @ mu).max() / np.abs(C @ mu).max())
print("coef      max abs diff", np.abs(Bn.coef(keep) - C[keep].sum(0)).max())
prng = np.random.default_rng(7); w_old = coh_w(Lt, 50)      # coh_w draws its Z from prng
Z7 = np.random.default_rng(7).choice([-1.0, 1.0], size=(N, 50)); w_new = bf.design_w(Lt, Z7, Bn); w_blk = bf.design_w(Lt, Z7, Bn, vblock=125)
print("design    max rel diff full vs table:", np.abs(w_new - w_old).max() / w_old.max(), " blocked vs full:", np.abs(w_blk - w_new).max() / w_new.max())
