"""How fine must the polynomial bands be? (N=500 RGG, K=30, p=0.4)  1) eigenvalue spacing in theta = arccos(lambda); 2) oracle band-subspace LS (bands holding the active eigenvalues +-1 band) for growing M."""
import sys; M0 = int(sys.argv[1]); sys.argv = ["x", "500", "30", "0", str(M0), "50", "3,6"]
exec(open("bandcgiht.py").read().split("keys = ")[0])
G = nx.random_geometric_graph(N, r, seed=21)
while not nx.is_connected(G): r *= 1.05; G = nx.random_geometric_graph(N, r, seed=21)
A = sp.csr_matrix(nx.to_scipy_sparse_array(G)); d = np.asarray(A.sum(1)).ravel(); Dm = sp.diags(d ** -0.5); Lt = (-(Dm @ A @ Dm)).tocsr()
mu_, U = np.linalg.eigh(np.eye(N) + Lt.toarray()); thj = np.sort(np.arccos(np.clip(mu_ - 1, -1, 1))); gap = np.diff(thj)
print(f"N={N}: median gap {np.median(gap):.2e} rad, 10th pct {np.percentile(gap,10):.2e}; fraction of gaps < pi/M for M=300: {np.mean(gap<np.pi/300):.2f}, M=1000: {np.mean(gap<np.pi/1000):.2f}, M=3000: {np.mean(gap<np.pi/3000):.2f}")
thj = np.arccos(np.clip(mu_ - 1, -1, 1)); S_ = rng.choice(N, K, replace=False); c0 = np.zeros(N); c0[S_] = rng.uniform(.5, 1.5, K) * rng.choice([-1, 1], K); x = U @ c0
m = (rng.random(N) < p).astype(float); y = m * x; cnt_true = np.bincount(np.clip(np.searchsorted(edges, thj) - 1, 0, B - 1), minlength=B)
bidx = np.clip(np.searchsorted(edges, thj[S_]) - 1, 0, B - 1); S = np.unique(np.concatenate([bidx + k for k in (-1, 0, 1)]).clip(0, B - 1)); coef = C[S].sum(0)
Pf = lambda v: proj(Lt, v, coef); b = Pf(y); f = np.zeros(N); rr = b.copy(); pp = rr.copy()
for _ in range(150):
    Ap = Pf(m * Pf(pp)); al = (rr @ rr) / max(pp @ Ap, 1e-300); f = f + al * pp; rn = rr - al * Ap
    if np.linalg.norm(rn) < 1e-10 * np.linalg.norm(b): break
    pp = rn + (rn @ rn) / (rr @ rr) * pp; rr = rn
print(f"M={M} B={B}: oracle bands (+-1) {len(S)}, eigenvalues inside {cnt_true[S].sum()} (samples m={int(m.sum())}), leakage {20*np.log10(np.linalg.norm(Pf(x)-x)/np.linalg.norm(x)):.0f} dB, oracle-LS snr {P.snr(x, Pf(f)):.1f} dB")
