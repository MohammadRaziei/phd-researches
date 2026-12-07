"""Complex correction hypothesis: for complex coefficients both constants should be divided by sqrt(2) / 2, i.e. nu = 1/sqrt(2) and a = 2.5, without p or rho.
Fixed before the run.  Same 12 cells as exp9, NEW seeds 92000..92039.   Variants (all with pruning):
  A  nu=1, a=5 (unchanged constants)   B  nu=1, a=2.5   C  nu=1/sqrt2, a=5   D  nu=1/sqrt2, a=2.5 (the hypothesis)   E  nu(p), a=2.5 (best of the earlier runs, needs rho)
python3 exp10.py i j   (cells i..j-1)  ->  results/exp10.json"""
import sys, os, json, numpy as np, cx, run_main as R
from exp9 import CELLS, nu_adapt
V = {"A nu1,a5": (None, 5.0), "B nu1,a2.5": (None, 2.5), "C nu.71,a5": (2 ** -0.5, 5.0), "D nu.71,a2.5": (2 ** -0.5, 2.5), "E nu(p),a2.5": ("p", 2.5)}
def cell(kind, K, sp, snr, p, seeds):
    ok = {k: [] for k in V}; sup = {k: [] for k in V}
    for sd in seeds:
        pr = R.make(kind, K, sp, snr, sd, p=p); orc = cx.oracle_snr(pr); cores = {}
        for k, (nu, a) in V.items():
            nu_ = 1.0 if nu is None else (nu_adapt(pr.p, pr.N) if nu == "p" else nu)
            if nu_ not in cores: cores[nu_] = cx.rescue_core(pr, nu=nu_)
            c0, info = cores[nu_]
            c = c0 if (info["diverged"] or np.count_nonzero(c0) < 2) else cx.prune(pr, c0.copy(), a=a)
            s = pr.snr(c); ok[k].append(bool(info["stopped"] and np.isfinite(s) and s >= orc - 3)); sup[k].append(int(np.count_nonzero(c)))
    return {k: dict(succ=100 * float(np.mean(v)), med_support=float(np.median(sup[k]))) for k, v in ok.items()}
if __name__ == "__main__":
    lo, hi = int(sys.argv[1]), int(sys.argv[2]); path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "exp10.json")
    db = json.load(open(path)) if os.path.exists(path) else {}
    for i in range(lo, hi):
        kind, K, sp, snr, p = CELLS[i]; r = cell(kind, K, sp, snr, p, range(92_000, 92_040)); db[str(i)] = dict(cell=[kind, K, sp, snr, p], res=r)
        print(i, CELLS[i], {k: round(v["succ"], 1) for k, v in r.items()}, flush=True); json.dump(db, open(path, "w"), indent=1)
