"""Are the 'algorithmic' failures really a stronger identifiability problem?  Exact Recovery Condition (Tropp):
   ERC = max_{j not in S} || (A_S)^+ a_j ||_1 < 1  guarantees exact recovery by OMP and basis pursuit, A = observed rows of U."""
import numpy as np, networkx as nx, sys
from scipy.optimize import linprog
import phase as P
N = P.N; p, K = 0.4, 30; T = int(sys.argv[1]); SCH = sys.argv[2]
rng = np.random.default_rng(33)

def bp(A, y):
    n = A.shape[1]; c = np.ones(2 * n)
    r = linprog(c, A_eq=np.hstack([A, -A]), b_eq=y, bounds=(0, None), method="highs")
    return r.x[:n] - r.x[n:] if r.status == 0 else np.zeros(n)

rows = []
for i in range(T):
    while True:
        G = nx.random_geometric_graph(N, 0.09, seed=int(rng.integers(1 << 30)))
        if nx.is_connected(G): break
    U, d = P.basis(G)
    S = rng.choice(N, K, replace=False); c = np.zeros(N); c[S] = rng.uniform(0.5, 1.5, K) * rng.choice([-1, 1], K); x = U @ c
    pt = P.probs(U, d, SCH, p * N); m = (rng.random(N) < pt).astype(float)
    A = U[m > 0]; AS = A[:, S]; smin = np.linalg.svd(AS, compute_uv=False).min()
    off = np.setdiff1d(np.arange(N), S)
    erc = np.abs(np.linalg.pinv(AS) @ A[:, off]).sum(0).max()
    Q, _ = np.linalg.qr(AS); Ao = A[:, off]; corr = (np.linalg.norm(Q.T @ Ao, axis=0) / (np.linalg.norm(Ao, axis=0) + 1e-12)).max()
    ok = lambda xh: P.snr(x, xh) > 30
    rows.append(dict(smin=smin, erc=erc, corr=corr, imat=ok(P.imat(U, x, m, p)), omp=ok(P.omp(U, x, m, K)), iht=ok(P.iht(U, x, m, K)), bp=ok(U @ bp(A, A @ c))))
    if i % 10 == 0: print(i, flush=True)
R = lambda k: np.array([r[k] for r in rows])
sm, erc = R("smin"), R("erc"); good = erc < 1
print(f"\nscheme={SCH}, {T} instances. identifiable (sigma_min>0.05): {np.mean(sm > 0.05):.2f};  ERC<1: {good.mean():.2f}")
print(f"{'':28s}{'n':>4s}" + "".join(f"{a:>7s}" for a in ("imat", "omp", "iht", "bp")))
for name, sel in (("ERC < 1", good), ("ERC >= 1, identifiable", (~good) & (sm > 0.05)), ("not identifiable", sm <= 0.05)):
    print(f"{name:28s}{sel.sum():4d}" + "".join(f"{(R(a)[sel].mean() if sel.sum() else float('nan')):7.2f}" for a in ("imat", "omp", "iht", "bp")))
cr = R("corr"); ident = sm > 0.05
print("\nmax correlation of an off-support atom with the span of the observed support columns (identifiable instances only)")
qs = np.quantile(cr[ident], [0, 1/3, 2/3, 1]); print("  tertile edges:", np.round(qs, 3))
for lo, hi in zip(qs[:-1], qs[1:]):
    sel = ident & (cr >= lo) & (cr <= hi)
    print(f"  corr in [{lo:.3f},{hi:.3f}]  n={sel.sum():2d}  success imat {R('imat')[sel].mean():.2f}  omp {R('omp')[sel].mean():.2f}  iht {R('iht')[sel].mean():.2f}  bp {R('bp')[sel].mean():.2f}")
b, im = R("bp"), R("imat")
print(f"identifiable: BP ok & IMATGI fails: {int((ident & b & ~im).sum())};  IMATGI ok & BP fails: {int((ident & ~b & im).sum())};  both fail: {int((ident & ~b & ~im).sum())};  both ok: {int((ident & b & im).sum())}")
print("overall success:", {a: round(float(R(a).mean()), 2) for a in ("imat", "omp", "iht", "bp")})
