"""Floor test.  Hypothesis: with (almost) no noise sigma_hat^2 = RSS/(m-s) is at the CG numerical floor, so the batch step's F~_j is 0/0 for tiny false coefficients;
fix = floor the RSS at the accuracy the CG fit can actually deliver:  RSS <- max(RSS, (fl*tol*||y||)^2),  tol = CG tol (1e-3), fl = 1 (main), 0.1 / 10 (sensitivity).
Uses only y, m, N, tol -- no sigma, no K.  Variants: core | itb (repeat batch, no exact) | full (itb + exact step = t3) | floor{fl} (repeat batch with floored RSS, no exact step).
Usage: python3 exp_floor.py <scenario 0..6> <first seed> <n seeds> <tag>"""
import sys, json, os, numpy as np
import exp_inloop as E
from scenarios import SCEN, GAP_OK
from core import make_problem, oracle_snr
from rescue import rescue_core
E.TOL = 1e-3
SC = [s for s in SCEN if "compressible" not in s]
SCN = [SCEN[s][0] for s in SC] + [dict(K=30, p=0.7, amp="flat")]; NAMES = SC + ["p=0.7 K=30"]
FL = [0.1, 1.0, 10.0]

def batch_floor(pr, c, fl, maxround=10):
    N, m = pr.N, pr.m; fit = E.make_fit(pr); fl_rss = (fl * E.TOL * np.linalg.norm(pr.y)) ** 2
    idx = np.flatnonzero(c); x, rss = fit(idx, c[idx].copy())
    for _ in range(maxround):
        s = len(idx); sig2 = max(rss, fl_rss) / max(m - s, 1)
        if sig2 <= 0: break
        drop = m / N * x ** 2 / sig2 <= E.A * np.log(N / s)
        if not drop.any() or drop.all(): break
        idx, x = idx[~drop], x[~drop]; x, rss = fit(idx, x)
    return idx, x

def one(kw, L, seed):
    pr = make_problem(noise_snr_db=L, seed=seed, **kw); tsup = set(np.flatnonzero(pr.c_true).tolist())
    orc = oracle_snr(pr) if L is not None else None; N = pr.N
    with np.errstate(all="ignore"):
        R = rescue_core(pr, nu=1.0, tol=0.01, maxit=150, track=False, nu_rule="auto")
        st = bool(R.info["stopped"]); p0 = R.info["stop_pairs"]; c0 = R.c.copy()
        def rec(c, pairs):
            S = set(np.flatnonzero(c).tolist()); f = pr.snr(c); f = f if np.isfinite(f) else -50.0
            d = dict(pairs=float(pairs), s=len(S), false=len(S - tsup), missed=len(tsup - S), snr=float(f), exact=bool(S == tsup))
            d["ok"] = bool(st and (orc - f <= GAP_OK if L is not None else S == tsup)); return d
        out = dict(core=rec(c0, p0))
        if np.count_nonzero(c0) < 2:
            for v in ["itb", "full"] + [f"floor{f}" for f in FL]: out[v] = dict(out["core"])
            return out
        pr.pairs = p0; idx, x, rss, nb, rounds, fit = E.iter_batch(pr, c0); c1 = np.zeros(N); c1[idx] = x; out["itb"] = rec(c1, pr.pairs)
        idx, x, ne = E.exact_step(pr, idx, x, rss, fit); c2 = np.zeros(N); c2[idx] = x; out["full"] = rec(c2, pr.pairs)
        for f in FL:
            pr.pairs = p0; idx, x = batch_floor(pr, c0, f); c3 = np.zeros(N); c3[idx] = x; out[f"floor{f}"] = rec(c3, pr.pairs)
    return out

if __name__ == "__main__":
    si, s0, ns, tag = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; kw = SCN[si]; res = {}
    for L in [40, 20, 10, None]:
        res[str(L)] = [one(kw, L, s) for s in range(s0, s0 + ns)]
    os.makedirs("results", exist_ok=True); json.dump(dict(scenario=NAMES[si], res=res), open(f"results/floor_{tag}_{si}.json", "w")); print(tag, NAMES[si], "done")
