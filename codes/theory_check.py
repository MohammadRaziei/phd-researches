"""Numerical checks of the identifiability bounds.
Upper bound (matrix Chernoff on the reweighted Gram G_w = sum_t (w_t/p_t) u_t u_t^T, E G_w = I_K):
    P(M U_S rank-deficient) <= K * exp(-min_t p_t / ||u_t||^2),   u_t = row t of U_S.
Lower bound (exactly localized eigenvector on B in S): P >= prod_{t in B} (1 - p_t)."""
import numpy as np, networkx as nx
from scipy.stats import mannwhitneyu
import phase as P
N = P.N
rng = np.random.default_rng(11)

# ---- Part A: lower bound on a toy graph with a twin-leaf eigenvector --------------------------------
n0 = 60
while True:
    G = nx.erdos_renyi_graph(n0 - 2, 0.15, seed=int(rng.integers(1 << 30)))
    if nx.is_connected(G): break
G.add_edge(n0 - 2, 0); G.add_edge(n0 - 1, 0)              # two degree-one vertices on the same neighbour
A = nx.to_numpy_array(G); d = A.sum(1); Dm = np.diag(d ** -0.5)
lam, U = np.linalg.eigh(np.eye(n0) - Dm @ A @ Dm)
j = int(np.argmax(np.abs(U[n0 - 2]))); mass = U[n0 - 2, j] ** 2 + U[n0 - 1, j] ** 2
print(f"Part A: eigenvalue {lam[j]:.4f}, mass of u_j on the two leaves = {mass:.6f}")
K = 5; T = 20000
for p in (0.3, 0.5, 0.7):
    fail = 0; rest = [int(i) for i in rng.choice([i for i in range(n0) if i != j], K - 1, replace=False)]
    S = [j] + rest; US = U[:, S]
    for _ in range(T):
        m = rng.random(n0) < p
        if np.linalg.svd(US[m], compute_uv=False).min() < 1e-9: fail += 1
    L = (US ** 2).sum(1).max()
    print(f"  p={p}: P(non-identifiable) ~ {fail / T:.4f}   lower bound (1-p)^2 = {(1 - p) ** 2:.4f}   Chernoff upper bound K*exp(-p/L) = {K * np.exp(-p / L):.2f} (L={L:.2f})")

# ---- Part B: realized quantity b = min_t p_t/||u_t||^2 on RGG --------------------------------------
p, K, TR = 0.4, 30, 60
rows = []
for _ in range(TR):
    while True:
        Gr = nx.random_geometric_graph(N, 0.09, seed=int(rng.integers(1 << 30)))
        if nx.is_connected(Gr): break
    U, d = P.basis(Gr)
    S = rng.choice(N, K, replace=False); c = np.zeros(N); c[S] = rng.uniform(0.5, 1.5, K) * rng.choice([-1, 1], K); x = U @ c
    r2 = (U[:, S] ** 2).sum(1); u = rng.random(N)
    for sc in ("uniform", "coh0.5"):
        pt = P.probs(U, d, sc, p * N); m = (u < pt).astype(float)
        b = (pt / r2).min()
        smin = np.linalg.svd(U[:, S][m > 0], compute_uv=False).min()
        ok = P.snr(x, P.imat(U, x, m, p)) > 30
        rows.append((sc, b, smin, ok, r2.max()))
R = lambda sc: [r for r in rows if r[0] == sc]
print("\nPart B: RGG r=0.09, K=30, p=0.4,", TR, "graphs")
for sc in ("uniform", "coh0.5"):
    b = np.array([r[1] for r in R(sc)]); ident = np.array([r[2] > 0.05 for r in R(sc)]); ok = np.array([r[3] for r in R(sc)])
    print(f"  {sc:7s}: median b = {np.median(b):.2f}, max_t ||u_t||^2 median = {np.median([r[4] for r in R(sc)]):.2f}, share with Chernoff bound K*exp(-b) < 1: {np.mean(30 * np.exp(-b) < 1):.2f}, identifiable {ident.mean():.2f}, success {ok.mean():.2f}")
bb = np.array([r[1] for r in rows]); idn = np.array([r[2] > 0.05 for r in rows])
auc = mannwhitneyu(bb[idn], bb[~idn]).statistic / (idn.sum() * (~idn).sum())
print(f"  AUC of b for predicting identifiability (pooled over both schemes): {auc:.2f}  (n identifiable={idn.sum()}, not={(~idn).sum()})")
bu = np.array([r[1] for r in R('uniform')]); bc = np.array([r[1] for r in R('coh0.5')])
print(f"  paired: b increases under weighting in {np.mean(bc > bu):.2f} of graphs; median ratio b_coh/b_unif = {np.median(bc / bu):.2f}")
# what the worst-case sample-size formulas give at our size
for nm, val in (("uniform  N*max mu^2", 325.4), ("weighted sum mu^2", 51.3)):
    print(f"  worst-case m >= K * {nm}({val}) * ln(K/eps) with K=30, eps=0.05: m >= {30 * val * np.log(30 / 0.05):,.0f}  (N=500)")
