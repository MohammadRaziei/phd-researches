"""Edge cases of the density rule (not part of the paper).  kappa is rescaled by sqrt(c/(1-p)), i.e. nu = sqrt(c/(1-p)); c = 0.7 is the constant shipped in rescue(); c = 1 would be the universal threshold
sqrt(2 ln N) * (noise sd of a gradient coordinate).  rescue_core(nu=...) then prune(a=5, tol=1e-3).  Real DCT model, Bernoulli mask, noise 40/20/10 dB, fresh seeds 107000+, 30 seeds per cell.
  hi : p in {0.55, 0.6, 0.7, 0.8, 0.9}, (N,K) in {(1024,30),(4096,100)},  c in {0.5, 0.7, 1.0, 1.4}  (+ nu = 1 as reference)
  lo : p in {0.1, 0.15, 0.2, 0.25}, (N,K) in {(1024,10),(1024,20),(2048,20)},  c in {0.5, 0.6, 0.7, 0.85, 1.0}  (+ nu = 1)
Usage: python3 exp_edge.py -> results/edge.json"""
import json, os, numpy as np
from core import make_problem, oracle_snr
from rescue import rescue_core, prune
from exp_rescue import gap, GAP_OK, LEVELS

NS = 30


def one(kw, L, seed, nu_of):
    pr = make_problem(noise_snr_db=L, seed=seed, **kw); orc = oracle_snr(pr); T = set(np.flatnonzero(pr.c_true).tolist()); nu = nu_of(pr.p)
    with np.errstate(all="ignore"):
        R = rescue_core(pr, nu=nu, tol=0.01, maxit=150, track=False); st = bool(R.info["stopped"]); p0 = R.info["stop_pairs"]; c0 = R.c.copy(); S = set(np.flatnonzero(c0).tolist())
        pr.pairs = p0; c1 = prune(pr, c0, a=5.0, tol=1e-3, ncg=80)[0] if len(S) >= 2 else c0
    return dict(ok=bool(st and gap(pr, c1, orc) <= GAP_OK), pairs=float(pr.pairs), s_core=len(S), false_core=len(S - T), nu=float(nu))


def run(cells, cs, seed0):
    res = {}
    for cname, kw in cells:
        res[cname] = {}
        for tag, f in [("nu1", lambda p: 1.0)] + [(f"c{c}", (lambda c: lambda p: float(np.sqrt(c / (1 - p))))(c)) for c in cs]:
            res[cname][tag] = {str(L): [one(kw, L, seed0 + i, f) for i in range(NS)] for L in LEVELS}
    return res


if __name__ == "__main__":
    hi = [(f"N={N} K={K} p={p}", dict(N=N, K=K, p=p)) for N, K in ((1024, 30), (4096, 100)) for p in (0.55, 0.6, 0.7, 0.8, 0.9)]
    lo = [(f"N={N} K={K} p={p}", dict(N=N, K=K, p=p)) for N, K in ((1024, 10), (1024, 20), (2048, 20)) for p in (0.1, 0.15, 0.2, 0.25)]
    out = dict(hi=run(hi, [0.5, 0.7, 1.0, 1.4], 107000), lo=run(lo, [0.5, 0.6, 0.7, 0.85, 1.0], 107500))
    os.makedirs("results", exist_ok=True); json.dump(out, open("results/edge.json", "w")); print("done")
