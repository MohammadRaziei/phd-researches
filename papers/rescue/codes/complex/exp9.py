"""Sweep of the pruning constant a for complex coefficients, on top of nu(p) + prune.  Protocol fixed before the run:
  select:   20 seeds (90000..90019) per cell, 12 cells; a in {1.5, 2, 2.5, 3, 4, 5}; a* = value with the highest mean success over the 12 cells (ties -> larger a).
  validate: 40 NEW seeds (91000..91039) on the same 12 cells, a = 5 against a*.
The iteration (core) runs once per seed and every a is applied to the same iterate.
python3 exp9.py select i j | validate astar i j      (cells i..j-1)  ->  results/exp9_{select,validate}.json"""
import sys, os, json, numpy as np, cx, run_main as R
A = [1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
CELLS = [("pdft", 51, 0, 10, .3), ("pdft", 51, 0, 20, .2), ("pdft", 51, 0, 10, .2),
         ("phase", 51, 0, 10, .3), ("phase", 51, 0, 20, .2), ("phase", 51, 0, 10, .2),
         ("phase", 51, 20, 10, .3), ("phase", 51, 20, 20, .2), ("phase", 51, 20, 10, .2),
         ("pdft", 30, 0, 10, .3), ("phase", 30, 0, 20, .3), ("phase", 30, 0, 10, .3)]
def nu_adapt(p, N, rho=0.05): return float(min(1.0, np.sqrt(p / ((1 - p) * rho)) / np.sqrt(2 * np.log(N))))
def cell(kind, K, sp, snr, p, seeds, avals):
    ok = {a: [] for a in avals}
    for sd in seeds:
        pr = R.make(kind, K, sp, snr, sd, p=p); orc = cx.oracle_snr(pr); c0, info = cx.rescue_core(pr, nu=nu_adapt(pr.p, pr.N))
        for a in avals:
            c = c0 if (info["diverged"] or np.count_nonzero(c0) < 2) else cx.prune(pr, c0.copy(), a=a)
            s = pr.snr(c); ok[a].append(bool(info["stopped"] and np.isfinite(s) and s >= orc - 3))
    return {str(a): 100 * float(np.mean(v)) for a, v in ok.items()}
if __name__ == "__main__":
    mode = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); path = os.path.join(here, "results", f"exp9_{mode}.json")
    if mode == "select": lo, hi = int(sys.argv[2]), int(sys.argv[3]); seeds = range(90_000, 90_020); avals = A
    else: astar = float(sys.argv[2]); lo, hi = int(sys.argv[3]), int(sys.argv[4]); seeds = range(91_000, 91_040); avals = sorted({5.0, astar})
    db = json.load(open(path)) if os.path.exists(path) else {}
    for i in range(lo, hi):
        kind, K, sp, snr, p = CELLS[i]; r = cell(kind, K, sp, snr, p, seeds, avals); db[str(i)] = dict(cell=[kind, K, sp, snr, p], succ=r)
        print(i, CELLS[i], {a: round(v, 1) for a, v in r.items()}, flush=True); json.dump(db, open(path, "w"), indent=1)
