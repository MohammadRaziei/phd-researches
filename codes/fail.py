"""Why does IMATGI fail on identifiable instances? RGG r=0.09, N=500, K=30, p=0.4, uniform sampling.
Hypothesis: the exponential threshold clock outruns the convergence on the support (rate 1 - sigma_min^2)."""
import numpy as np, networkx as nx, sys
import phase as P
N = P.N; p, K, T = 0.4, 30, int(sys.argv[1]) if len(sys.argv) > 1 else 60
rng = np.random.default_rng(21)
DECAYS = [0.05, 0.02, 0.01, 0.005]            # nit = 15/decay  (threshold ends at e^-15 of T0)

def run(U, x, m, dec):
    y = m * x; f = y.copy(); T0 = np.abs(U.T @ y).max() / p
    for k in range(int(15 / dec)):
        c = U.T @ f; c[np.abs(c) <= T0 * np.exp(-dec * k)] = 0
        f = (1 - m) * (U @ c) + y
    return P.snr(x, f)

rows = []
for i in range(T):
    while True:
        G = nx.random_geometric_graph(N, 0.09, seed=int(rng.integers(1 << 30)))
        if nx.is_connected(G): break
    U, d = P.basis(G)
    S = rng.choice(N, K, replace=False); c = np.zeros(N); c[S] = rng.uniform(0.5, 1.5, K) * rng.choice([-1, 1], K); x = U @ c
    m = (rng.random(N) < p).astype(float)
    sv = np.linalg.svd(U[:, S][m > 0], compute_uv=False); smin = sv.min()
    rows.append((smin, [run(U, x, m, dec) for dec in DECAYS]))
    if i % 10 == 0: print(i, flush=True)
sm = np.array([r[0] for r in rows]); S_ = np.array([r[1] for r in rows])      # SNR matrix [T, len(DECAYS)]
ok = S_ > 30; ident = sm > 0.05
print(f"\n{T} instances. identifiable (sigma_min>0.05): {ident.mean():.2f}")
for j, dec in enumerate(DECAYS): print(f"  decay {dec:5.3f} ({int(15/dec):4d} it): success {ok[:, j].mean():.2f}   (among identifiable: {ok[ident, j].mean():.2f})")
anyok = ok.any(1)
print(f"  any schedule succeeds: {anyok.mean():.2f}   -> failures of the default schedule that a slower one fixes: {int(((~ok[:,0]) & anyok).sum())} of {int((~ok[:,0]).sum())} default failures")
print("  default-schedule failures among identifiable:", int(((~ok[:, 0]) & ident).sum()), "| rescued by some slower schedule:", int(((~ok[:, 0]) & ident & anyok).sum()), "| still failing:", int(((~ok[:, 0]) & ident & ~anyok).sum()))
need = np.log(0.03) / np.log(1 - np.minimum(sm, 0.999) ** 2)          # iterations of the linear iteration on the support for 3% error
print("\nsigma_min bins: [predicted iterations on support | success at 300 it | success at 3000 it | n]")
for lo, hi in [(0, 0.05), (0.05, 0.15), (0.15, 0.3), (0.3, 0.45), (0.45, 1)]:
    s = (sm >= lo) & (sm < hi)
    if s.sum(): print(f"  [{lo:.2f},{hi:.2f}): {np.median(need[s]):8.0f} | {ok[s, 0].mean():.2f} | {ok[s, -1].mean():.2f} | {s.sum()}")
