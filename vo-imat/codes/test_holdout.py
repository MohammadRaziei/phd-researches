"""kappa and alpha_max chosen ONLY on tune seeds (aggregate over the synthetic scenarios), then reported on fresh seeds."""
import numpy as np
import beta_mech as B
import test_pat as T

SYN = ["S1b sparse K=60", "S3a K=75", "S4 K=70", "X1 dense K=90 p=0.4", "X2 dense K=80 p=0.3", "H2 p=0.9 K=500", "N10 K=30 p=0.3", "N30 K=30 p=0.3"]
KAPS, AMAXS = (0.05, 0.07, 0.1, 0.14, 0.18), (0.4, 0.8, 1.6)
FRESH, FRESH_IMG = list(range(55000, 55040)), tuple(range(80000, 80005))


def cost(scn, m, alpha):
    c = []
    for sd in B.TUNE:
        y, A, AH, p, c_true, tgt = B.get(scn, sd)
        with np.errstate(all="ignore"): h = T.run(y, A, AH, p, alpha, B.MAXIT, c_true, tgt, m[1], m[2], m[3])[0]
        c.append((h or B.MAXIT) / B.MAXIT)
    return float(np.mean(c))

print("tune cost (mean pairs/MAXIT over 8 synthetic scenarios; lower is better)")
G = {}
for am in AMAXS:
    T.AMAX = am
    for k in KAPS:
        G[(k, am)] = np.mean([cost(s, ("k", "o2", "f1", f"old kap{k}"), 0.1) for s in SYN])
    print(f"alpha_max={am}: " + "  ".join(f"k={k}: {G[(k, am)]:.3f}" for k in KAPS), flush=True)
kb, ab = min(G, key=G.get); print(f"\nchosen on tune seeds: kappa={kb}, alpha_max={ab}\n")
T.AMAX = ab
M = [("o2f1+sg[a*]", "o2", "f1", "old"), (f"kappa={kb}+sg", "o2", "f1", f"old kap{kb}")]
print("fresh seeds | scenario | " + " | ".join(m[0] for m in M)); print("|---|---|---|")
for scn in T.SCN:
    img = scn.startswith("IMG"); tune = B.TUNE_IMG if img else B.TUNE; test = FRESH_IMG if img else FRESH
    L = []
    for a in B.ALPHAS:
        c = []
        for sd in tune:
            y, A, AH, p, c_true, tgt = B.get(scn, sd)
            with np.errstate(all="ignore"): h, _, _, snr, nc2 = T.run(y, A, AH, p, a, B.NIMG if img else B.MAXIT, c_true, tgt, "o2", "f1", "old")
            c.append(-(-10 * np.log10(nc2) + snr[-1]) if img else (h or B.MAXIT))
        L.append(np.mean(c))
    al = B.ALPHAS[int(np.argmin(L))]
    print(f"| {scn} | " + T.cell(scn, M[0], al, test) + f" [a*={al}] | " + T.cell(scn, M[1], al, test) + " |", flush=True)
