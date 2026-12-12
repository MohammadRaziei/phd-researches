"""Generalisation of rescue2: other bases and N.  Compares A-only (beta_min=1, i.e. no second pass), rescue2 and HTP (oracle K and sigma, reference only).
Noisy: paper criterion (stopped and within 3 dB of LS on the true support); noise-free: exact support.   Usage: python3 exp_gen.py <basis> <N> <K> <n seeds> <tag>"""
import sys, json, numpy as np
from core import make_problem, oracle_snr
from scenarios import GAP_OK
from rescue2 import rescue2
from baselines import run_htp

def one(basis, N, kw, L, seed):
    pr = make_problem(N=N, noise_snr_db=L, seed=seed, basis=basis, **kw); tsup = set(np.flatnonzero(pr.c_true).tolist()); K = len(tsup)
    orc = oracle_snr(pr) if L is not None else None; out = {}
    def rec(c, st, pairs):
        S = set(np.flatnonzero(c).tolist()); f = pr.snr(c); f = f if np.isfinite(f) else -50.0
        return dict(ok=bool(st and (orc - f <= GAP_OK if L is not None else S == tsup)), exact=bool(S == tsup), pairs=float(pairs), snr=float(f), missed=len(tsup - S), false=len(S - tsup))
    with np.errstate(all="ignore"):
        c, info = rescue2(pr, beta_min=1.0); out["A"] = rec(c, info["stopped"], info["pairs"])
        c, info = rescue2(pr); out["R2"] = rec(c, info["stopped"], info["pairs"]); out["R2"]["second"] = bool(info["second_pass"]); out["rho"] = float(info["rho"])
        if L is not None: R = run_htp(pr, K, maxit=150, stop_sigma=pr.sigma); out["HTP"] = rec(R.c, R.info["stopped"], R.info.get("stop_pairs", pr.pairs))
    return out

if __name__ == "__main__":
    basis, N, K, ns, tag = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]; res = {}
    for name, p in (("easy", 0.3), ("hard", 0.15)):
        for L in [40, 20, 10, None]:
            res[f"{name}|{L}"] = [one(basis, N, dict(K=K, p=p, amp="flat"), L, 140000 + s) for s in range(ns)]
    json.dump(res, open(f"results/gen_{tag}.json", "w")); print(basis, N, "done", flush=True)
