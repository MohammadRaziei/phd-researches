"""Threshold schedule alpha_i = min(0.8, kappa ln(1/rho_i)) for several kappa, against the per-scenario tuned alpha (needs test_pat)."""
import sys, numpy as np
import beta_mech as B
import test_pat as T
KAPS = (0.05, 0.07, 0.1, 0.14, 0.18)
M = [("o2f1+sg[a*]", "o2", "f1", "old")] + [(f"k{k}+sg", "o2", "f1", f"old kap{k}") for k in KAPS] + [("k0.1", "o2", "f1", "kap0.1")]
sel = [int(a) for a in sys.argv[1:]] or range(len(T.SCN))
print("| scenario | " + " | ".join(m[0] for m in M) + " |"); print("|---|" + "---|" * len(M))
for scn in [T.SCN[k] for k in sel]:
    img = scn.startswith("IMG"); tune = B.TUNE_IMG if img else B.TUNE; test = B.TEST_IMG if img else list(range(99000, 99040)); L = []
    for a in B.ALPHAS:
        c = []
        for sd in tune:
            y, A, AH, p, c_true, tgt = B.get(scn, sd)
            with np.errstate(all="ignore"): h, _, _, snr, nc2 = T.run(y, A, AH, p, a, B.NIMG if img else B.MAXIT, c_true, tgt, "o2", "f1", "old")
            c.append(-(-10 * np.log10(nc2) + snr[-1]) if img else (h or B.MAXIT))
        L.append(np.mean(c))
    al = B.ALPHAS[int(np.argmin(L))]
    print(f"| {scn} | " + " | ".join(T.cell(scn, m, al, test) + (f" [{al}]" if i == 0 else "") for i, m in enumerate(M)) + " |", flush=True)
