"""Experiment (not part of the paper): replace the batch level a ln(N/s) by a Benjamini-Hochberg step-up rule on F~_j.
Starts from the stopped iterate of rescue_core (unchanged).  Round: fit (CG tol 1e-3, <=80 steps) -> sigma_hat^2 = RSS/(m-s) -> F~_j = (m/N) x_j^2/sigma_hat^2
 -> two-sided p_j = 2*SF(sqrt(F~_j)) (normal) -> sort ascending, keep the top k with k the largest index such that p_(k) <= q k / N -> refit; repeat until nothing is dropped (max 10 rounds).
If no p passes (k=0) nothing is dropped (guard against an empty support).  Reference: exp_inloop.iter_batch (a=5), same tol.
Usage: python3 exp_bh.py <scenario 0..5> <first seed> <n seeds> -> results/bh_<idx>.json   (fresh seeds: 98000+)"""
import sys, json, os, numpy as np
from scipy.stats import norm
import exp_inloop as E
from scenarios import SCEN, GAP_OK
from core import make_problem, oracle_snr
from rescue import rescue_core

QS = [0.001, 0.002, 0.005, 0.01, 0.05, 0.1]


def iter_bh(pr, c, q, maxround=10):
    N, m = pr.N, pr.m; fit = E.make_fit(pr)
    idx = np.flatnonzero(c); x, rss = fit(idx, c[idx].copy()); rounds = 0; none = False
    for _ in range(maxround):
        s = len(idx); sig2 = rss / max(m - s, 1)
        if sig2 <= 0: break
        pv = 2 * norm.sf(np.sqrt(m / N * x ** 2 / sig2)); order = np.argsort(pv)
        ok = np.flatnonzero(pv[order] <= q * np.arange(1, s + 1) / N)
        if len(ok) == 0: none = True; break
        keep = np.zeros(s, bool); keep[order[:ok.max() + 1]] = True
        if keep.all(): break
        idx, x = idx[keep], x[keep]; rounds += 1; x, rss = fit(idx, x)
    return idx, x, rounds, none


def stats(pr, idx, x, orc, stopped, pairs, tsup, **kw):
    c = np.zeros(pr.N); c[idx] = x; f = pr.snr(c); f = f if np.isfinite(f) else -50.0; S = set(idx.tolist())
    return dict(ok=bool(stopped and orc - f <= GAP_OK), pairs=float(pairs), s=len(S), false=len(S - tsup), missed=len(tsup - S), **kw)


def one(kw, L, seed):
    pr = make_problem(noise_snr_db=L, seed=seed, **kw); orc = oracle_snr(pr); tsup = set(np.flatnonzero(pr.c_true).tolist()); out = {}
    E.TOL, E.NCG = 1e-3, 80
    with np.errstate(all="ignore"):
        R = rescue_core(pr, nu=1.0, tol=0.01, maxit=150, track=False); st = bool(R.info["stopped"]); p0 = R.info["stop_pairs"]; c0 = R.c.copy(); idx0 = np.flatnonzero(c0)
        out["core"] = stats(pr, idx0, c0[idx0], orc, st, p0, tsup, iters=len(R.hist))
        if len(idx0) < 2:
            for k in ["itb_a5"] + [f"bh_{q:g}" for q in QS]: out[k] = dict(out["core"], rounds=0)
            return out
        pr.pairs = p0; idx, x, rss, nb, rd, fit = E.iter_batch(pr, c0); out["itb_a5"] = stats(pr, idx, x, orc, st, pr.pairs, tsup, rounds=rd)
        for q in QS:
            pr.pairs = p0; idx, x, rd, none = iter_bh(pr, c0, q); out[f"bh_{q:g}"] = stats(pr, idx, x, orc, st, pr.pairs, tsup, rounds=rd, none=none)
    return out


if __name__ == "__main__":
    si, s0, ns = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); sn = E.SC6[si]; kw = SCEN[sn][0]
    res = {str(L): [one(kw, L, s) for s in range(s0, s0 + ns)] for L in E.LEVELS}
    os.makedirs("results", exist_ok=True); json.dump(dict(scenario=sn, seeds=[s0, s0 + ns - 1], res=res), open(f"results/bh_{si}.json", "w")); print(sn, "done")
