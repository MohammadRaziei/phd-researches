"""What makes local coherence large on random geometric graphs? + cheap degree-based alternative + radius sweep."""
import numpy as np, networkx as nx, sys
from scipy.stats import spearmanr
import phase as P
N = P.N

def rgg(r, rng):
    while True:
        G = nx.random_geometric_graph(N, r, seed=int(rng.integers(1 << 30)))
        if nx.is_connected(G): return G

def basis_pos(G):
    A = nx.to_numpy_array(G); d = A.sum(1); Dm = np.diag(d ** -0.5)
    lam, U = np.linalg.eigh(np.eye(N) - Dm @ A @ Dm)
    return lam, U, d

def probs(U, deg, scheme, m):
    if scheme.startswith("invdeg"):
        eta = float(scheme[6:]); w = 1 / deg
        s = (1 - eta) / N + eta * w / w.sum()
        lo, hi = 0.0, 1e7
        for _ in range(60):
            a = (lo + hi) / 2
            if np.minimum(1, a * s).sum() < m: lo = a
            else: hi = a
        return np.minimum(1, a * s)
    return P.probs(U, deg, scheme, m)

def success(U, deg, x, scheme, p, rng_u):
    m = (rng_u < probs(U, deg, scheme, p * N)).astype(float)
    return P.snr(x, P.imat(U, x, m, p)) > 30

part = sys.argv[1]
rng = np.random.default_rng(5)
if part == "structure":
    rho_deg, rho_clu, rho_bnd, top_deg, all_deg, ipr_lam, ctr_deg, ctr_bnd, all_bnd = [], [], [], [], [], [], [], [], []
    for _ in range(30):
        G = rgg(0.09, rng); lam, U, d = basis_pos(G)
        pos = np.array([G.nodes[i]["pos"] for i in range(N)])
        bnd = np.minimum(pos, 1 - pos).min(1); clu = np.array([nx.clustering(G, i) for i in range(N)])
        mu2 = (U ** 2).max(1)
        rho_deg.append(spearmanr(mu2, d)[0]); rho_clu.append(spearmanr(mu2, clu)[0]); rho_bnd.append(spearmanr(mu2, bnd)[0])
        top = np.argsort(mu2)[-N // 20:]; top_deg.append(d[top].mean()); all_deg.append(d.mean())
        ipr = (U ** 4).sum(0); jt = np.argsort(ipr)[-10:]     # 10 most localized eigenvectors
        ipr_lam.append(lam[jt].mean()); c = np.abs(U[:, jt]).argmax(0); ctr_deg.append(d[c].mean()); ctr_bnd.append(bnd[c].mean()); all_bnd.append(bnd.mean())
    f = lambda v: f"{np.mean(v):.2f}"
    print("Spearman(local coherence mu_t^2, .) averaged over 30 RGG (r=0.09):  degree", f(rho_deg), " clustering", f(rho_clu), " distance-to-border", f(rho_bnd))
    print("Top-5% coherence vertices: mean degree", f(top_deg), "vs graph mean degree", f(all_deg))
    print("10 most localized eigenvectors: mean eigenvalue", f(ipr_lam), "(spectrum is in [0,2]);  degree at their peak vertex", f(ctr_deg), ";  peak vertex distance to border", f(ctr_bnd), "vs mean vertex", f(all_bnd))
elif part == "alt":
    schemes = ["uniform", "coh0.5", "invdeg0.5", "invdeg1.0"]; T = 60
    res = {(p, s): [] for p in (0.3, 0.4, 0.5) for s in schemes}
    for t in range(T):
        G = rgg(0.09, rng); lam, U, d = basis_pos(G)
        S = rng.choice(N, 30, replace=False); c = np.zeros(N); c[S] = rng.uniform(0.5, 1.5, 30) * rng.choice([-1, 1], 30); x = U @ c; u = rng.random(N)
        for p in (0.3, 0.4, 0.5):
            for s in schemes: res[(p, s)].append(success(U, d, x, s, p, u))
    print(f"RGG r=0.09, K=30, {T} graphs: success (IMATGI)")
    print(f"  {'p':>4s} " + " ".join(f"{s:>10s}" for s in schemes))
    for p in (0.3, 0.4, 0.5): print(f"  {p:4.1f} " + " ".join(f"{np.mean(res[(p, s)]):10.2f}" for s in schemes))
elif part == "radius":
    T = 40; print(f"N={N}, K=30, p=0.4, {T} connected graphs per radius: success (uniform / coh0.5), mean degree, localization (IPR*N), coherence ratio")
    for r in (0.07, 0.09, 0.12, 0.15, 0.20):
        a, b, dg, ip, ra = [], [], [], [], []
        for _ in range(T):
            G = rgg(r, rng); lam, U, d = basis_pos(G); dg.append(d.mean()); ip.append((U ** 4).sum(0).mean() * N)
            mu2 = (U ** 2).max(1); ra.append(N * mu2.max() / mu2.sum())
            S = rng.choice(N, 30, replace=False); c = np.zeros(N); c[S] = rng.uniform(0.5, 1.5, 30) * rng.choice([-1, 1], 30); x = U @ c; u = rng.random(N)
            a.append(success(U, d, x, "uniform", 0.4, u)); b.append(success(U, d, x, "coh0.5", 0.4, u))
        print(f"  r={r:.2f}: {np.mean(a):.2f} / {np.mean(b):.2f}   deg {np.mean(dg):5.1f}   IPR*N {np.mean(ip):5.1f}   ratio {np.mean(ra):5.1f}")
