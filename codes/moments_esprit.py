"""Idea B: spectral-moment route. mu_n = x^T T_n(Lt) x = sum_j c_j^2 cos(n theta_j) (sum of K cosines, theta_j = arccos(lambda_j)).
Unbiased estimate from Bernoulli(p) samples y = m*x (uniform p):  mu_hat_n = [ y^T T_n y - (1-p) sum_t (T_n)_tt y_t^2 ] / p^2 ,  (T_n)_tt by Hutchinson probes.
Stages (N=500 RGG, K=30, p=0.4): (1) accuracy of mu_hat;  (2) ESPRIT on exact mu (noise-free best case) and on mu_hat;  (3) inverse-iteration eigenvectors at the estimated lambdas + LS on samples (SNR>30 dB = success).
Run: python3 moments_esprit.py TRIALS M S"""
import sys, numpy as np, networkx as nx, scipy.sparse as sp, scipy.sparse.linalg as spl, time
import phase as P
N, K, p = 500, 30, 0.4; T, M, S = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); r = 0.09; rng = np.random.default_rng(44); prng = np.random.default_rng(7)
def mu_hat(Lt, y, Z):
    T0, T1 = y, Lt @ y; Z0, Z1 = Z, Lt @ Z; y2 = y ** 2; out = []
    for n in range(M + 1):
        if n >= 2: T0, T1 = T1, 2 * (Lt @ T1) - T0; Z0, Z1 = Z1, 2 * (Lt @ Z1) - Z0
        Tn, Zn = (T0, Z0) if n == 0 else (T1, Z1) if n == 1 else (T1, Z1)
        if n == 0: Tn, Zn = y, Z
        diag = (y2 * (Z * Zn).mean(1)).sum()                      # sum_t (T_n)_tt y_t^2 via Rademacher probes
        out.append((y @ Tn - (1 - p) * diag) / p ** 2)
    return np.array(out)
def esprit(mu, order, L):
    n = len(mu); H = np.array([mu[i:i + n - L + 1] for i in range(L)]); Us = np.linalg.svd(H, full_matrices=False)[0][:, :order]
    z = np.linalg.eigvals(np.linalg.lstsq(Us[:-1], Us[1:], rcond=None)[0]); th = np.angle(z); return np.sort(th[th > -1e-9].clip(0, np.pi))
def recover(Lt, ths, y, m, x):
    V = []
    for t in ths:
        lam = np.cos(t); lu = spl.splu((Lt - (lam + 1e-7) * sp.identity(N)).tocsc()); v = prng.standard_normal(N)
        for _ in range(3): v = lu.solve(v); v /= np.linalg.norm(v)
        V.append(v)
    V = np.array(V).T; Q = np.linalg.qr(V)[0]; a = np.linalg.lstsq(Q[m > 0], y[m > 0], rcond=1e-10)[0]; return P.snr(x, Q @ a)
res = {k: [] for k in ["rel err mu_hat (n<=M)", "exact-mu ESPRIT: median |dtheta|", "exact-mu ESPRIT: frac within 1e-3", "mu_hat ESPRIT: median |dtheta|", "mu_hat ESPRIT: frac within 1e-3", "exact-mu ESPRIT + recovery SNR dB", "mu_hat ESPRIT + recovery SNR dB"]}; t0 = time.time()
for i in range(T):
    while True:
        G = nx.random_geometric_graph(N, r, seed=int(rng.integers(1 << 30)))
        if nx.is_connected(G): break
    A = sp.csr_matrix(nx.to_scipy_sparse_array(G)); d = np.asarray(A.sum(1)).ravel(); Dm = sp.diags(d ** -0.5); Lt = (-(Dm @ A @ Dm)).tocsr()
    mu_, U = np.linalg.eigh(np.eye(N) + Lt.toarray()); thj = np.arccos(np.clip(mu_ - 1, -1, 1))
    S_ = rng.choice(N, K, replace=False); c = np.zeros(N); c[S_] = rng.uniform(0.5, 1.5, K) * rng.choice([-1, 1], K); x = U @ c
    m = (rng.random(N) < p).astype(float); y = m * x; nn = np.arange(M + 1)
    mu_ex = (c[S_] ** 2) @ np.cos(np.outer(thj[S_], nn)); mh = mu_hat(Lt, y, prng.choice([-1.0, 1.0], size=(N, S)))
    res["rel err mu_hat (n<=M)"].append(np.linalg.norm(mh - mu_ex) / np.linalg.norm(mu_ex))
    for nm, mu_use in (("exact-mu ESPRIT", mu_ex), ("mu_hat ESPRIT", mh)):
        th_est = esprit(mu_use, 2 * K, (M + 1) // 2); tr = np.sort(thj[S_]); dt = np.abs(tr[:, None] - th_est[None, :]).min(1)
        res[f"{nm}: median |dtheta|"].append(np.median(dt)); res[f"{nm}: frac within 1e-3"].append(np.mean(dt < 1e-3))
        try: res[f"{nm} + recovery SNR dB"].append(recover(Lt, th_est[:3 * K], y, m, x))
        except Exception as e: res[f"{nm} + recovery SNR dB"].append(np.nan)
    if i % 2 == 0: print(i, f"{time.time()-t0:.0f}s", flush=True)
print(f"\n{T} RGG graphs N={N} K={K} p={p} M={M} S={S} probes")
for k, v in res.items(): v = np.array(v, float); print(f"{k:40s} median {np.nanmedian(v):10.3g}   mean {np.nanmean(v):10.3g}" + ("   success(>30dB) %.2f" % np.mean(v > 30) if "SNR" in k else ""))
