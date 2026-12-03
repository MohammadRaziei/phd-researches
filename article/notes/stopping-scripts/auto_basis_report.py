"""python auto_basis_report.py DIR   (DIR holds b_<basis>_<N>.pkl from auto_basis.py and g<N>.pkl from auto_F_grid.py used as the dct reference, restricted to sparse+burst).
Per basis and (N,K): no-prune success, best F, plateau (within 2 points), and the best coefficient a of F = a ln(N/K) over the points."""
import sys, pickle, glob, os, numpy as np
FS = np.array([3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 34, 40, 50], float); DIR = sys.argv[1]
PTS = [(512, 8), (512, 16), (512, 32), (1024, 8), (1024, 16), (1024, 32), (1024, 64), (2048, 8), (2048, 16), (2048, 32), (2048, 64), (2048, 128)]
def load(b):
    out = {}
    for f in glob.glob(f"{DIR}/b_{b}_*.pkl") if b != "dct" else [f for f in glob.glob(f"{DIR}/g*.pkl")]:
        N = int(os.path.basename(f).split("_")[-1].split(".")[0]) if b != "dct" else int(os.path.basename(f)[1:].split(".")[0].rstrip("abc"))
        for (K, sc, L), v in pickle.load(open(f, "rb")).items():
            if sc in ("sparse", "burst"): out.setdefault((N, K), []).append(v)
    return out
res = {}
for b in ("dct", "dht", "hadamard", "rand"):
    D = load(b); pts = [p for p in PTS if p in D]
    C = {p: np.mean([v["ok"].mean(0) for v in D[p]], axis=0) for p in pts}; n0 = {p: np.mean([v["ok0"].mean() for v in D[p]]) for p in pts}
    print(f"\n=== {b}: success at best F (no prune) | best F (plateau within 2 pts)")
    for N in sorted({p[0] for p in pts}):
        print(f"  N={N}: " + "  ".join(f"K{K}: {C[(N,K)].max():.2f} ({n0[(N,K)]:.2f}) {int(FS[int(np.argmax(C[(N,K)]))])} [{int(min(FS[C[(N,K)] >= C[(N,K)].max()-0.02]))}-{int(max(FS[C[(N,K)] >= C[(N,K)].max()-0.02]))}]" for K in sorted({p[1] for p in pts if p[0] == N})))
    best = np.array([C[p].max() for p in pts]); sc = lambda f: np.array([np.interp(np.clip(f(*p), 3, 50), FS, C[p]) for p in pts])
    rows = [(a, sc(lambda N, K, a=a: a * np.log(N / K))) for a in np.arange(1.0, 8.01, 0.5)]
    a, s = max(rows, key=lambda r: (round(r[1].mean(), 4), -abs(r[0] - 5)))
    flat = [r[0] for r in rows if r[1].mean() >= s.mean() - 0.005]
    print(f"  best-per-point mean {best.mean():.3f} | F = a ln(N/K): best a = {a:.1f} (a in [{min(flat):.1f}, {max(flat):.1f}] within 0.005) mean {s.mean():.3f} worst loss {(best - s).max():.3f} | a=5: {rows[8][1].mean():.3f} | F=14: {sc(lambda N, K: 14.0).mean():.3f} F=20: {sc(lambda N, K: 20.0).mean():.3f} | no prune {np.mean(list(n0.values())):.3f}")
