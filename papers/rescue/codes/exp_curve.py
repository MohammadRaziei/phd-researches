"""Empirical optimal-aggressiveness curve.  Every problem is solved with beta* in {1, .9, .8, .7, .6, .5} (core with beta_k = max(beta*, exp(-.1(k-1))), cap m/2, same pipeline,
grow threshold kappa*beta*), and rho_A = RSS(beta*=1)/||y||^2 (estimated unexplained fraction, no sigma given) is recorded.  Success per rho-bin and beta* shows which smooth
beta*(rho) is worth building.   Usage: python3 exp_curve.py <first scen> <last scen> <first seed> <n seeds> <tag>"""
import sys, json, os, numpy as np
import exp_inloop as E
from exp_cont import core
from exp_ideas import chain, kappa_of, SCN, NAMES
from scenarios import GAP_OK
from core import make_problem, oracle_snr
E.TOL = 1e-3
GRID = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]

def one(kw, L, seed):
    pr = make_problem(noise_snr_db=L, seed=seed, **kw); tsup = set(np.flatnonzero(pr.c_true).tolist()); orc = oracle_snr(pr) if L is not None else None; yy = float(pr.y @ pr.y); out = {}
    with np.errstate(all="ignore"):
        for b in GRID:
            c0, st, p0 = core(pr, b)
            if np.count_nonzero(c0) >= 2: pr.pairs = p0; c = chain(pr, c0, 1, "gate", True, kappa_of(pr) * b)
            else: c = c0
            pairs = pr.pairs; g, r = pr.grad(c); rss = float(r @ r); S = set(np.flatnonzero(c).tolist()); f = pr.snr(c); f = f if np.isfinite(f) else -50.0
            d = dict(pairs=float(pairs), exact=bool(S == tsup), rss=rss); d["ok"] = bool(st and (orc - f <= GAP_OK if L is not None else S == tsup)); out[str(b)] = d
    return dict(rho=out["1.0"]["rss"] / yy, runs=out)

if __name__ == "__main__":
    a, b, s0, ns, tag = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    for si in range(a, b + 1):
        res = {str(L): [one(SCN[si], L, s) for s in range(s0, s0 + ns)] for L in [40, 20, 10, None]}
        os.makedirs("results", exist_ok=True); json.dump(dict(scenario=NAMES[si], res=res), open(f"results/curve_{tag}_{si}.json", "w")); print(tag, NAMES[si], "done", flush=True)
