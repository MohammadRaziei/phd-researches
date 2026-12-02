"""Aggregates the raw records of auto_prune.py (AP_OUT pickle):  AP_OUT=/path/ap.pkl python auto_prune.py   then   python auto_prune_report.py /path/ap.pkl
The pruning threshold F is chosen once per configuration on the TUNE seeds (pooled over all cells, no sigma, no K); everything else is TEST."""
import sys, pickle, numpy as np
from math import comb
out = pickle.load(open(sys.argv[1], "rb")); cells = list(out); cfgs = list(next(iter(out.values()))); THR = [3, 4, 6, 9, 14, 20, 30, 45]
def mcnemar(g, l):                                    # exact two-sided sign test on the discordant pairs
    g, l = int(g), int(l); n = g + l; return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(0, min(g, l) + 1)) / 2 ** n)
chosen = {}
print("TUNE pooled success (24 cells x 8 seeds)")
for cn in cfgs:
    sc = {t: np.mean([np.mean([r["thr"][t]["ok"] for r in out[c][cn]["tune"]]) for c in cells]) for t in THR}
    b = np.mean([np.mean([r["ok"] for r in out[c][cn]["tune"]]) for c in cells]); chosen[cn] = max(THR, key=lambda t: (round(sc[t], 6), -t))
    print(f"  {cn:26s} no prune {b:.3f} | " + " ".join(f"F{t}:{sc[t]:.3f}" for t in THR) + f" -> F={chosen[cn]}")
print("\nTEST pooled (24 cells x 20 seeds = 480 runs per configuration)")
for cn in cfgs:
    t = chosen[cn]; R = [r for c in cells for r in out[c][cn]["test"]]
    a = np.mean([r["ok"] for r in R]); b = np.mean([r["thr"][t]["ok"] for r in R])
    g = sum(r["thr"][t]["ok"] and not r["ok"] for r in R); l = sum(r["ok"] and not r["thr"][t]["ok"] for r in R)
    p0 = np.array([r["pairs"] for r in R]); p1 = np.array([r["thr"][t]["pairs"] for r in R])
    nev = sum(not r["stopped"] for r in R)
    print(f"  {cn:26s} success {a:.3f} -> {b:.3f}  (gained {g}, lost {l}, sign-test p={mcnemar(g, l):.3g})  pairs median/90%/max {np.median(p0):.1f}/{np.percentile(p0, 90):.0f}/{p0.max():.0f} -> {np.median(p1):.1f}/{np.percentile(p1, 90):.0f}/{p1.max():.0f}  never stopped {nev}")
T = 14
print("\nFailure types on TEST before -> after pruning (F=14): never stopped | stopped with extra coefficients | stopped with true ones missing")
for cn in cfgs:
    def kind(ok, st, miss, fals): return "ok" if ok else ("never" if not st else ("missing" if miss > 0 else "extra"))
    k0, k1 = {}, {}
    for c in cells:
        for r in out[c][cn]["test"]:
            x = r["thr"][T]; a = kind(r["ok"], r["stopped"], r["miss"], r["fals"]); b = kind(x["ok"], r["stopped"], r["miss"] + x["lost"], x["fals"])
            k0[a] = k0.get(a, 0) + 1; k1[b] = k1.get(b, 0) + 1
    print(f"  {cn:26s} " + " ".join(f"{k}:{k0.get(k, 0)}->{k1.get(k, 0)}" for k in ("never", "extra", "missing")))
print("\nPer cell TEST success: C0 no prune | C1 (nu=1, no sigma) + prune | C0 + prune ; median pairs C0 / C1+prune ; true coefficients removed by the prune (mean per run, C1)")
for c in cells:
    a = out[c][cfgs[0]]["test"]; b = out[c]["C1 nu=1"]["test"]
    print(f"  {c[0][:22]:22s} {c[1]:2d} dB  {np.mean([r['ok'] for r in a]):.2f} | {np.mean([r['thr'][T]['ok'] for r in b]):.2f} | {np.mean([r['thr'][T]['ok'] for r in a]):.2f}   pairs {np.median([r['pairs'] for r in a]):5.1f} / {np.median([r['thr'][T]['pairs'] for r in b]):6.1f}   lost {np.mean([r['thr'][T]['lost'] for r in b]):.2f}")
