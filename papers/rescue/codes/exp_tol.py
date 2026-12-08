"""Experiment (not part of the paper): does a looser CG tolerance / iteration cap inside the pruning cut its cost?
Same starting point for all variants (stopped iterate of rescue_core); fresh seeds 96000+.
Variants: (tol, ncg) in CONFIGS, for base = prune() of the paper and itb = batch step repeated (exp_inloop.iter_batch).
Usage: python3 exp_tol.py <scenario index 0..5> <first seed> <n seeds>   -> results/tol_<idx>.json"""
import sys, json, os, numpy as np
import exp_inloop as E
from scenarios import SCEN, GAP_OK
from core import make_problem, oracle_snr
from rescue import rescue_core, prune

SC6 = E.SC6; LEVELS = E.LEVELS
CONFIGS = [(1e-9, 80), (1e-6, 80), (1e-4, 80), (1e-3, 80), (1e-9, 10)]


def one(kw, L, seed):
    pr = make_problem(noise_snr_db=L, seed=seed, **kw); orc = oracle_snr(pr); out = {}
    with np.errstate(all="ignore"):
        R = rescue_core(pr, nu=1.0, tol=0.01, maxit=150, track=False); stopped = bool(R.info["stopped"]); p0 = R.info["stop_pairs"]; c0 = R.c.copy()
        out["core"] = dict(ok=bool(stopped and orc - (pr.snr(c0) if np.isfinite(pr.snr(c0)) else -50) <= GAP_OK), pairs=float(p0))
        if np.count_nonzero(c0) < 2:
            for t, n in CONFIGS:
                for v in ("base", "itb"): out[f"{v}|{t:g}|{n}"] = dict(out["core"])
            return out
        for t, n in CONFIGS:
            pr.pairs = p0; cb, nb, ne = prune(pr, c0, a=5.0, tol=t, ncg=n)
            f = pr.snr(cb); f = f if np.isfinite(f) else -50.0
            out[f"base|{t:g}|{n}"] = dict(ok=bool(stopped and orc - f <= GAP_OK), pairs=float(pr.pairs), s=int(np.count_nonzero(cb)))
            E.TOL, E.NCG = t, n; pr.pairs = p0
            idx, x, rss, nb, rounds, fit = E.iter_batch(pr, c0); c1 = np.zeros(pr.N); c1[idx] = x
            f = pr.snr(c1); f = f if np.isfinite(f) else -50.0
            out[f"itb|{t:g}|{n}"] = dict(ok=bool(stopped and orc - f <= GAP_OK), pairs=float(pr.pairs), s=len(idx))
    return out


if __name__ == "__main__":
    si, s0, ns = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); sn = SC6[si]; kw = SCEN[sn][0]
    res = {str(L): [one(kw, L, s) for s in range(s0, s0 + ns)] for L in LEVELS}
    os.makedirs("results", exist_ok=True); json.dump(dict(scenario=sn, seeds=[s0, s0 + ns - 1], res=res), open(f"results/tol_{si}.json", "w")); print(sn, "done")
