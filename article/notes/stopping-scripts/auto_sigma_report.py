"""python auto_sigma_report.py sigma.pkl stoprel.pkl   (stoprel.pkl = AP_OUT of auto_prune.py).  Success per configuration, with / without pruning, and paired against stop_rel + prune."""
import sys, pickle, numpy as np
from math import comb
A = pickle.load(open(sys.argv[1], "rb")); B = pickle.load(open(sys.argv[2], "rb")); cells = list(A); THR = [3, 4, 6, 9, 14, 20, 30, 45]
def p2(g, l):
    g, l = int(g), int(l); n = g + l; return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(0, min(g, l) + 1)) / 2 ** n)
def get(D, cn, split="test", t=None): return [(r["ok"] if t is None else r["thr"][t]["ok"]) for c in cells for r in D[c][cn][split]]
def pr(D, cn, t=None): return np.array([(r["pairs"] if t is None else r["thr"][t]["pairs"]) for c in cells for r in D[c][cn]["test"]])
ref = np.array(get(B, "C1 nu=1", t=14)); ref0 = np.array(get(B, "C0 nu tuned (sigma known)"))
print(f"reference stop_rel (no sigma) + prune  C1 nu=1 : success {ref.mean():.3f}  pairs median {np.median(pr(B,'C1 nu=1',14)):.1f}")
print(f"reference stop_rel, nu tuned (sigma known), no prune: success {ref0.mean():.3f}  pairs median {np.median(pr(B,'C0 nu tuned (sigma known)')):.1f}\n")
for cn in A[cells[0]]:
    sc = {t: np.mean(get(A, cn, "tune", t)) for t in THR}; t = max(THR, key=lambda x: (round(sc[x], 6), -x))
    a = np.array(get(A, cn)); b = np.array(get(A, cn, t=t)); g = (b & ~a).sum(); l = (a & ~b).sum()
    nev = sum(not r["stopped"] for c in cells for r in A[c][cn]["test"])
    print(f"{cn:20s} TUNE no-prune {np.mean(get(A,cn,'tune')):.3f} prune F={t} {sc[t]:.3f} | TEST {a.mean():.3f} -> {b.mean():.3f} (+{g}/-{l}, p={p2(g,l):.3g}) pairs median {np.median(pr(A,cn)):.1f} -> {np.median(pr(A,cn,t)):.1f}  never stopped {nev}")
    for nm, x in (("no prune", a), (f"prune F={t}", b)):
        g = (x & ~ref).sum(); l = (ref & ~x).sum(); print(f"      {nm:12s} vs stop_rel+prune(C1): +{g}/-{l}  p={p2(g,l):.3g}")
print("\nper noise level (TEST success): S0 discrepancy nu tuned | S1 discrepancy nu=1 | S1 + prune | stop_rel C1 + prune")
for L in (40, 30, 20, 10):
    cs = [c for c in cells if c[1] == L]
    f = lambda D, cn, t=None: np.mean([(r["ok"] if t is None else r["thr"][t]["ok"]) for c in cs for r in D[c][cn]["test"]])
    print(f"  {L} dB  {f(A,'S0 nu tuned'):.2f} | {f(A,'S1 nu=1'):.2f} | {f(A,'S1 nu=1',14):.2f} | {f(B,'C1 nu=1',14):.2f}")
