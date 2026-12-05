# Fresh seeds (30000+; the ideas were derived from seeds 20000+). Pruning OFF. K/N=5% (K=51) plus K=30 harm-check.
import sys, time, numpy as np, cx, run_main as R
V = {"base": {}, "kick": dict(kick=True), "rho5%": dict(rho=0.05), "kick+rho": dict(kick=True, rho=0.05)}
def cell(kind, K, sp, snr, p, nseed=40):
    rows = {k: [] for k in list(V) + ["OMP-K"]}
    for sd in range(nseed):
        pr = R.make(kind, K, sp, snr, 30_000 + sd, p=p); orc = cx.oracle_snr(pr)
        def rec(name, f):
            r = f(); c, info = (r if isinstance(r, tuple) else (r, {})); s = pr.snr(c)
            rows[name].append((bool(np.isfinite(s) and s >= orc - 3 and info.get("stopped", True)), orc - s, np.count_nonzero(c), info.get("pairs")))
        for k, kw in V.items(): rec(k, lambda kw=kw: cx.rescue(pr, do_prune=False, **kw))
        rec("OMP-K", lambda: cx.omp(pr, K=K))
    return rows
if __name__ == "__main__":
    kind = sys.argv[1]
    cells = [(51, 0, snr, p) for p in (0.3, 0.2, 0.15) for snr in (20, 10)]
    if kind == "phase": cells += [(51, 20, snr, p) for p in (0.3, 0.2) for snr in (20, 10)]
    cells += [(30, 0, snr, 0.3) for snr in (20, 10)]
    print(f"model={kind} N=1024, 40 fresh seeds, prune OFF.  entries: succ% (median |S|)")
    print(f"{'K':>3s} {'p':>5s} {'spr':>3s} {'snr':>3s} | " + " ".join(f"{k:>13s}" for k in rows_keys) if False else f"{'K':>3s} {'p':>5s} {'spr':>3s} {'snr':>3s} | " + " ".join(f"{k:>12s}" for k in list(V) + ['OMP-K']))
    for K, sp, snr, p in cells:
        rows = cell(kind, K, sp, snr, p)
        print(f"{K:3d} {p:5.2f} {sp:3d} {snr:3d} | " + " ".join(f"{100*np.mean([x[0] for x in v]):6.1f} ({np.median([x[2] for x in v]):3.0f})" for v in rows.values()), flush=True)
