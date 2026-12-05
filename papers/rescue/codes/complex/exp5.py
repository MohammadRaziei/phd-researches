# Idea 4 test. Fresh seeds 50000+. Pruning OFF. Variants: core only | core+forward F-test (a=5, unchanged constant) | core+forward (a=2.5, diagnostic) | OMP+F-test from empty | OMP-K
import sys, numpy as np, cx, run_main as R
def cell(kind, K, sp, snr, p, nseed=40):
    rows = {k: [] for k in ["core", "core+fwd a=5", "core+fwd a=2.5", "OMP-Ftest", "OMP-K"]}
    for sd in range(nseed):
        pr = R.make(kind, K, sp, snr, 50_000 + sd, p=p); orc = cx.oracle_snr(pr)
        def rec(name, f):
            r = f(); c, info = (r if isinstance(r, tuple) else (r, {})); s = pr.snr(c)
            rows[name].append((bool(np.isfinite(s) and s >= orc - 3 and info.get("stopped", True)), orc - s, np.count_nonzero(c), info.get("pairs")))
        rec("core", lambda: cx.rescue(pr, do_prune=False)); rec("core+fwd a=5", lambda: cx.rescue_fwd(pr, a=5.0)); rec("core+fwd a=2.5", lambda: cx.rescue_fwd(pr, a=2.5))
        rec("OMP-Ftest", lambda: cx.omp_ftest(pr, a=5.0)); rec("OMP-K", lambda: cx.omp(pr, K=K))
    return rows
if __name__ == "__main__":
    kind = sys.argv[1]
    cells = [(51, 0, snr, p) for p in (0.3, 0.2, 0.15) for snr in (20, 10)]
    if kind == "phase": cells += [(51, 20, snr, p) for p in (0.3, 0.2) for snr in (20, 10)]
    cells += [(30, 0, snr, 0.3) for snr in (20, 10)]
    print(f"model={kind} N=1024, 40 fresh seeds, prune OFF.  entries: succ% (median |S|)")
    names = ["core", "core+fwd a=5", "core+fwd a=2.5", "OMP-Ftest", "OMP-K"]
    print(f"{'K':>3s} {'p':>5s} {'spr':>3s} {'snr':>3s} | " + " ".join(f"{k:>15s}" for k in names))
    for K, sp, snr, p in cells:
        rows = cell(kind, K, sp, snr, p)
        print(f"{K:3d} {p:5.2f} {sp:3d} {snr:3d} | " + " ".join(f"{100*np.mean([x[0] for x in rows[k]]):6.1f} ({np.median([x[2] for x in rows[k]]):4.0f})" for k in names), flush=True)
