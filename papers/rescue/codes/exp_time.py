"""Wall-clock timing (serial, single process; problem generation excluded).  For every problem we time
  core   : standard core only (beta=1)           A : core + pipeline
  b05    : aggressive pass (beta*=0.5, cap m/2) + pipeline
  sqrt/lin/sq : second pass at beta* = 0.5**g(rho_A) + pipeline (only when 1-beta* >= 1e-3, as in exp_cont)
  htp    : HTP with oracle K and oracle sigma (reference; skipped for noise-free)
and derive policy times offline: A, hard-if, sqrt, lin, sq, always-B.   Usage: python3 exp_time.py <first scen> <last scen> <first seed> <n seeds> <tag>"""
import sys, json, os, time, numpy as np
import exp_inloop as E
from exp_cont import core, G, BMIN
from exp_ideas import chain, kappa_of, SCN, NAMES
from core import make_problem
from baselines import run_htp
E.TOL = 1e-3

def one(kw, L, seed):
    pr = make_problem(noise_snr_db=L, seed=seed, **kw); yy = float(pr.y @ pr.y); out = {}; K = int(np.count_nonzero(pr.c_true))
    with np.errstate(all="ignore"):
        def run(bstar):
            t0 = time.perf_counter(); c0, st, p0 = core(pr, bstar); t1 = time.perf_counter()
            if np.count_nonzero(c0) >= 2: pr.pairs = p0; c = chain(pr, c0, 1, "gate", True, kappa_of(pr) * bstar)
            else: c = c0
            t2 = time.perf_counter(); pairs = pr.pairs; g, r = pr.grad(c); return dict(t=t2 - t0, t_core=t1 - t0, pairs=float(pairs), rss=float(r @ r))
        A = run(1.0); rho = A["rss"] / yy; out["A"] = A; out["rho"] = float(rho); out["b05"] = run(BMIN)
        for nm, g in G.items():
            bs = BMIN ** g(min(rho, 1.0)); out[nm] = dict(reran=False) if 1 - bs < 1e-3 else dict(run(bs), reran=True)
        if L is not None:
            t0 = time.perf_counter(); R = run_htp(pr, K, maxit=150, stop_sigma=pr.sigma); out["htp"] = dict(t=time.perf_counter() - t0, pairs=float(R.info["stop_pairs"]) if "stop_pairs" in R.info else float(pr.pairs))
    return out

if __name__ == "__main__":
    a, b, s0, ns, tag = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    one(SCN[0], 20, 999999)                                     # warm-up (imports, FFT plans, caches)
    for si in range(a, b + 1):
        res = {str(L): [one(SCN[si], L, s) for s in range(s0, s0 + ns)] for L in [40, 20, 10, None]}
        os.makedirs("results", exist_ok=True); json.dump(dict(scenario=NAMES[si], res=res), open(f"results/time_{tag}_{si}.json", "w")); print(tag, NAMES[si], "done", flush=True)
