# Adaptive nu from the observed density p and a sparsity ceiling rho=5%: nu(p)=min(1, sqrt(p/((1-p)rho))/sqrt(2 ln N)).  Rule fixed before the run.
# Fresh seeds 70000+. Variants: nu=1 | nu=1+prune | adaptive | adaptive+prune | OMP-K
import sys, os, json, numpy as np, cx, run_main as R
N_ = ["nu1", "nu1+prune", "adapt", "adapt+prune", "OMP-K"]
def nu_adapt(p, N, rho=0.05): return float(min(1.0, np.sqrt(p / ((1 - p) * rho)) / np.sqrt(2 * np.log(N))))
def cell(kind, K, sp, snr, p, nseed=40):
    rows = {k: [] for k in N_}
    for sd in range(nseed):
        pr = R.make(kind, K, sp, snr, 70_000 + sd, p=p); orc = cx.oracle_snr(pr)
        def rec(name, f):
            r = f(); c, info = (r if isinstance(r, tuple) else (r, {})); s = pr.snr(c)
            rows[name].append((bool(np.isfinite(s) and s >= orc - 3 and info.get("stopped", True)), orc - s, np.count_nonzero(c), info.get("pairs")))
        rec("nu1", lambda: cx.rescue(pr, do_prune=False)); rec("nu1+prune", lambda: cx.rescue(pr, do_prune=True))
        nu = nu_adapt(pr.p, pr.N); rec("adapt", lambda: cx.rescue(pr, do_prune=False, nu=nu)); rec("adapt+prune", lambda: cx.rescue(pr, do_prune=True, nu=nu))
        rec("OMP-K", lambda: cx.omp(pr, K=K))
    return rows
if __name__ == "__main__":
    kind = sys.argv[1]
    cells = [(51, 0, snr, p) for p in (0.3, 0.2, 0.15) for snr in (20, 10)]
    if kind == "phase": cells += [(51, 20, snr, p) for p in (0.3, 0.2) for snr in (20, 10)]
    cells += [(30, 0, snr, 0.3) for snr in (20, 10)]
    lo, hi = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, len(cells)); cells = cells[lo:hi]
    print(f"model={kind} N=1024, 40 fresh seeds.  entries: succ% (median |S|)")
    print(f"{'K':>3s} {'p':>5s} {'spr':>3s} {'snr':>3s} | " + " ".join(f"{k:>13s}" for k in N_))
    for K, sp, snr, p in cells:
        rows = cell(kind, K, sp, snr, p)
        print(f"{K:3d} {p:5.2f} {sp:3d} {snr:3d} | " + " ".join(f"{100*np.mean([x[0] for x in rows[k]]):6.1f} ({np.median([x[2] for x in rows[k]]):3.0f})" for k in N_), flush=True)
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", f"exp7_{kind}.json"); os.makedirs(os.path.dirname(path), exist_ok=True)
        db = json.load(open(path)) if os.path.exists(path) else {}
        db[f"K{K}|p{p}|spread{sp}|snr{snr}"] = {k: dict(succ=100 * float(np.mean([x[0] for x in rows[k]])), med_support=float(np.median([x[2] for x in rows[k]])),
                                                       med_gap_db=float(np.median([x[1] for x in rows[k]])), n=len(rows[k])) for k in N_}
        json.dump(db, open(path, "w"), indent=1, sort_keys=True)
