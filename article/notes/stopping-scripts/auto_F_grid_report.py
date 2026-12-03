"""python auto_F_grid_report.py out.csv g256.pkl g512.pkl ...   Best F per (N,K) (criterion: success rate), pooled and per scenario / noise level; writes every curve to out.csv.
'best' = argmax of the success curve (ties -> smallest F); 'plateau' = all F within 2 points of the maximum (descriptive; read off the same seeds as the curve)."""
import sys, pickle, csv, numpy as np
FS = [3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 34, 40, 50]
D = {}
for f in sys.argv[2:]:
    d = pickle.load(open(f, "rb")); D.update({(int(f.split("/")[-1][1:].split(".")[0].rstrip("abc")),) + k: v for k, v in d.items()})
Ns = sorted({k[0] for k in D}); SCn = ["sparse", "lowpass", "filtered", "burst"]; Ls = (40, 20, 10)
def curve(keys): return np.mean([D[k]["ok"].mean(0) for k in keys], axis=0)
def best(c): j = int(np.argmax(c)); pl = [FS[i] for i in range(len(FS)) if c[i] >= c[j] - 0.02]; return FS[j], c[j], min(pl), max(pl)
with open(sys.argv[1], "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["N", "K", "scenario", "dB", "seeds", "success_no_prune", "never_stopped"] + [f"F{t}" for t in FS])
    for (N, K, sc, L), v in sorted(D.items()): w.writerow([N, K, sc, L, len(v["ok0"]), v["ok0"].mean(), int((~v["stopped"]).sum())] + list(v["ok"].mean(0).round(3)))
print("POOLED over 4 scenarios x 3 noise levels (1200 runs per N,K): best F | max success (no prune) | plateau within 2 pts | success at F=14")
print(f"{'N':>5s} {'K':>4s} {'K/N':>6s} {'bestF':>5s} {'succ':>12s} {'plateau':>9s} {'F=14':>5s}")
rows = []
for N in Ns:
    for K in sorted({k[1] for k in D if k[0] == N}):
        keys = [k for k in D if k[0] == N and k[1] == K]; c = curve(keys); b, m, lo, hi = best(c); n0 = np.mean([D[k]["ok0"].mean() for k in keys])
        rows.append((N, K, b, m, lo, hi)); print(f"{N:5d} {K:4d} {K/N:6.4f} {b:5d} {m:6.3f} ({n0:.3f}) {lo:3d}-{hi:<3d} {c[FS.index(14)]:5.3f}")
print("\nbest F per (N,K) by noise level (pooled over scenarios) [plateau lo-hi]")
for L in Ls:
    print(f" {L} dB:")
    for N in Ns:
        line = []
        for K in sorted({k[1] for k in D if k[0] == N}):
            c = curve([k for k in D if k[0] == N and k[1] == K and k[3] == L]); b, m, lo, hi = best(c); line.append(f"K{K}:{b}({m:.2f})")
        print(f"   N={N:5d} " + "  ".join(line))
print("\nbest F per (N,K) by scenario (pooled over noise levels)")
for sc in SCn:
    print(f" {sc}:")
    for N in Ns:
        line = []
        for K in sorted({k[1] for k in D if k[0] == N}):
            c = curve([k for k in D if k[0] == N and k[1] == K and k[2] == sc]); b, m, lo, hi = best(c); line.append(f"K{K}:{b}({m:.2f})")
        print(f"   N={N:5d} " + "  ".join(line))
# does a single fixed F lose much?  success at the best F per (N,K) vs success at fixed F
print("\nfixed F (same for all N,K) vs best F per (N,K): mean over the (N,K) points of pooled success, and worst loss")
bestc = [curve([k for k in D if k[0] == N and k[1] == K]).max() for N, K, *_ in rows]
for t in (10, 12, 14, 16, 18, 20, 24):
    cs = [curve([k for k in D if k[0] == N and k[1] == K])[FS.index(t)] for N, K, *_ in rows]
    print(f"  F={t:2d}: mean {np.mean(cs):.3f} (best-per-point {np.mean(bestc):.3f}), worst loss {max(np.array(bestc)-np.array(cs)):.3f}")
