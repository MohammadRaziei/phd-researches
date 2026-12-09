"""Confirmation (not part of the paper) of the rule found in exp_nu.py:  nu_rule(p) = sqrt(0.7/(1-p))  against the paper's nu = 1.
Nothing is tuned here: the rule is exactly the one specified before exp_nu.py was run; the grid below was fixed before running.
Grid (fresh seeds 102000..102039; rescue_core then prune(a=5, tol=1e-3, ncg=80), noise 40/20/10 dB; DCT):
  bern  : Bernoulli mask, p in {0.2, 0.4, 0.5, 0.6, 0.8}, N in {1024, 2048}, K in {20, 40}
  burst : burst mask (length 8), p in {0.5, 0.7}, N = 1024, K = 30
HTP with the exact K and the true sigma is run on the same problems as a reference for the difficulty of each cell.
Usage: python3 exp_nu_val.py -> results/nu_val.json"""
import json, os, numpy as np
from core import make_problem, oracle_snr
from rescue import rescue_core, prune
from exp_rescue import gap, GAP_OK, LEVELS, run_method

S0, NS = 102000, 40
CELLS = [(f"bern N={N} K={K} p={p}", dict(N=N, K=K, p=p)) for N in (1024, 2048) for K in (20, 40) for p in (0.2, 0.4, 0.5, 0.6, 0.8)]
CELLS += [(f"burst8 N=1024 K=30 p={p}", dict(N=1024, K=30, p=p, mask_kind="burst", burst=8)) for p in (0.5, 0.7)]


def one(kw, L, seed):
    out = {}
    for name in ("nu1", "rule"):
        pr = make_problem(noise_snr_db=L, seed=seed, **kw); orc = oracle_snr(pr); T = set(np.flatnonzero(pr.c_true).tolist())
        nu = 1.0 if name == "nu1" else float(np.sqrt(0.7 / (1 - pr.p)))
        with np.errstate(all="ignore"):
            R = rescue_core(pr, nu=nu, tol=0.01, maxit=150, track=False); st = bool(R.info["stopped"]); p0 = R.info["stop_pairs"]; c0 = R.c.copy(); S0_ = set(np.flatnonzero(c0).tolist())
            pr.pairs = p0; c1 = prune(pr, c0, a=5.0, tol=1e-3, ncg=80)[0] if len(S0_) >= 2 else c0
        out[name] = dict(ok=bool(st and gap(pr, c1, orc) <= GAP_OK), pairs=float(pr.pairs), s_core=len(S0_), false_core=len(S0_ - T), nu=nu)
    pr = make_problem(noise_snr_db=L, seed=seed, **kw); out["HTP"] = run_method("HTP", pr, oracle_snr(pr), K=kw["K"])
    return out


if __name__ == "__main__":
    res = {cell: {str(L): [one(kw, L, S0 + i) for i in range(NS)] for L in LEVELS} for cell, kw in CELLS}
    os.makedirs("results", exist_ok=True); json.dump(res, open("results/nu_val.json", "w")); print("done")
