"""Final 4-method comparison on FRESH seeds.  imat/o1/o2 = paper versions (Wachter edge, raw beta, no safeguard), alpha tuned per scenario on tune seeds.
vo-new = o2 + corrected edge b + beta/(1+beta) + eta=0.85 + alpha_i = min(0.8, 0.14 ln(1/rho_i)); nothing tuned per scenario."""
import numpy as np
import beta_mech as B
import test_pat as T
FRESH, FRESH_IMG = list(range(55000, 55040)), tuple(range(80000, 80005))
M = [("imat", "imat", "raw", "", "old"), ("o1", "o1", "raw", "", "old"), ("o2", "o2", "raw", "", "old"), ("vo-new", "o2", "f1", "fix0.85 kap0.14", "new")]
print("| scenario | " + " | ".join(m[0] for m in M) + " |"); print("|---|" + "---|" * len(M))
for scn in T.SCN:
    img = scn.startswith("IMG"); tune = B.TUNE_IMG if img else B.TUNE; test = FRESH_IMG if img else FRESH; row = []
    for m in M:
        T.EDGE = m[4]; al = 0.1
        if m[0] != "vo-new":
            L = []
            for a in B.ALPHAS:
                c = []
                for sd in tune:
                    y, A, AH, p, c_true, tgt = B.get(scn, sd)
                    with np.errstate(all="ignore"): h, _, _, snr, nc2 = T.run(y, A, AH, p, a, B.NIMG if img else B.MAXIT, c_true, tgt, m[1], m[2], m[3])
                    c.append(-(-10 * np.log10(nc2) + snr[-1]) if img else (h or B.MAXIT))
                L.append(np.mean(c))
            al = B.ALPHAS[int(np.argmin(L))]
        row.append(T.cell(scn, m[:4], al, test) + (f" [a={al}]" if m[0] != "vo-new" else ""))
    print(f"| {scn} | " + " | ".join(row) + " |", flush=True)
