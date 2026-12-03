"""python auto_N_report.py N pickle [N pickle ...]   F chosen on TUNE (pooled), TEST success with/without pruning, and at F = 2 ln N (nearest grid value)."""
import sys, pickle, numpy as np
from math import comb, log
THR = [4, 6, 9, 11, 14, 17, 20, 30, 45]
def p2(g, l):
    g, l = int(g), int(l); n = g + l; return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(0, min(g, l) + 1)) / 2 ** n)
a = sys.argv[1:]
for N, f in zip(a[0::2], a[1::2]):
    D = pickle.load(open(f, "rb")); cells = list(D); N = int(N); g2 = min(THR, key=lambda t: abs(t - 2 * log(N)))
    print(f"\n===== N={N}  (2 ln N = {2*log(N):.1f}, nearest grid value {g2}) =====")
    for cn in D[cells[0]]:
        sc = {t: np.mean([r["thr"][t]["ok"] for c in cells for r in D[c][cn]["tune"]]) for t in THR}; t = max(THR, key=lambda x: (round(sc[x], 6), -x))
        print(f"{cn}: TUNE no prune {np.mean([r['ok'] for c in cells for r in D[c][cn]['tune']]):.3f} | " + " ".join(f"F{x}:{sc[x]:.3f}" for x in THR) + f" -> F={t}")
        R = [r for c in cells for r in D[c][cn]["test"]]
        for lab, tt in (("F chosen", t), ("F=2lnN ", g2), ("F=14   ", 14)):
            gn = sum(r["thr"][tt]["ok"] and not r["ok"] for r in R); ls = sum(r["ok"] and not r["thr"][tt]["ok"] for r in R)
            p1 = np.array([r["thr"][tt]["pairs"] for r in R]); p0 = np.array([r["pairs"] for r in R])
            print(f"   TEST {lab} (F={tt:2d}): success {np.mean([r['ok'] for r in R]):.3f} -> {np.mean([r['thr'][tt]['ok'] for r in R]):.3f} (+{gn}/-{ls}, p={p2(gn, ls):.3g})  pairs median {np.median(p0):.1f} -> {np.median(p1):.1f}, 90% {np.percentile(p1,90):.0f}, max {p1.max():.0f}  never stopped {sum(not r['stopped'] for r in R)}")
        if cn == "C1 nu=1":
            for L in (40, 30, 20, 10):
                cs = [c for c in cells if c[1] == L]; Rl = [r for c in cs for r in D[c][cn]["test"]]
                print(f"      {L} dB: {np.mean([r['ok'] for r in Rl]):.2f} -> {np.mean([r['thr'][t]['ok'] for r in Rl]):.2f}")
            for sn in sorted({c[0] for c in cells}):
                Rs = [r for c in cells if c[0] == sn for r in D[c][cn]["test"]]
                print(f"      {sn[:26]:26s} {np.mean([r['ok'] for r in Rs]):.2f} -> {np.mean([r['thr'][t]['ok'] for r in Rs]):.2f}  lost true coefs/run {np.mean([r['thr'][t]['lost'] for r in Rs]):.2f}")
