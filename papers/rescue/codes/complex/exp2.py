# K/N = 5% (K=51, N=1024), pruning OFF, pilot-limited regime (p = m/N in {0.15, 0.2, 0.3}); references: OMP with K known, OMP with sigma known.
import sys, json, time, numpy as np, cx, run_main as R

def cell(kind, K, sp, snr, p, nseed):
    rows = {"RESCUE-noprune": [], "OMP-K": [], "OMP-sigma": []}
    for sd in range(nseed):
        pr = R.make(kind, K, sp, snr, 20_000 + sd, p=p); orc = cx.oracle_snr(pr)
        def rec(name, f):
            t = time.perf_counter(); r = f(); dt = (time.perf_counter() - t) * 1e3
            c, info = (r if isinstance(r, tuple) else (r, {})); s = pr.snr(c)
            rows[name].append(dict(ok=bool(np.isfinite(s) and s >= orc - 3 and info.get("stopped", True)), gap=orc - s, stopped=info.get("stopped", True),
                                   div=info.get("diverged", False), pairs=info.get("pairs"), ms=dt, ns=int(np.count_nonzero(c)), m=pr.m))
        rec("RESCUE-noprune", lambda: cx.rescue(pr, do_prune=False))
        rec("OMP-K", lambda: cx.omp(pr, K=K))
        rec("OMP-sigma", lambda: cx.omp(pr, sigma=pr.sigma))
    return rows

if __name__ == "__main__":
    kind = sys.argv[1]; nseed = 40
    spreads = [0, 20] if kind == "phase" else [0]
    print(f"model={kind}  N=1024 K=51 (5%)  seeds={nseed}  success = stopped and within 3 dB of LS on true support")
    print(f"{'p':>5s} {'m/K':>4s} {'spread':>6s} {'snr':>4s} | {'RESCUE(noprune)':>26s} | {'OMP-K':>12s} | {'OMP-sigma':>12s}")
    print(f"{'':>5s} {'':>4s} {'':>6s} {'':>4s} | {'succ% gap_dB pairs |S| stop%':>26s} | {'succ% gap':>12s} | {'succ% gap':>12s}")
    for sp in spreads:
        for p in (0.15, 0.2, 0.3):
            for snr in (20, 10):
                if sp == 20 and p == 0.15: continue
                rows = cell(kind, 51, sp, snr, p, nseed); out = {}
                for k, v in rows.items():
                    g = np.array([x["gap"] for x in v]); fin = g[np.isfinite(g)]
                    pr_ = [x["pairs"] for x in v if x["ok"] and x["pairs"] is not None]
                    out[k] = (100 * np.mean([x["ok"] for x in v]), np.median(fin) if len(fin) else np.nan, np.median(pr_) if pr_ else np.nan,
                              np.median([x["ns"] for x in v]), 100 * np.mean([x["stopped"] for x in v]), sum(x["div"] for x in v))
                a, b, c = out["RESCUE-noprune"], out["OMP-K"], out["OMP-sigma"]; mK = np.median([x["m"] for x in rows["OMP-K"]]) / 51
                print(f"{p:5.2f} {mK:4.1f} {sp:6d} {snr:4d} | {a[0]:5.1f} {a[1]:6.2f} {a[2]:5.0f} {a[3]:3.0f} {a[4]:4.0f}{'  DIV%d'%a[5] if a[5] else ''} | {b[0]:5.1f} {b[1]:5.2f} | {c[0]:5.1f} {c[1]:5.2f}", flush=True)
