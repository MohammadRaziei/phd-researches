"""Hybrid only in the GROW stage: core and pruning unchanged (beta=1); in grow round j the candidate threshold is kappa*beta_j*||r||,  beta_j = max(bmin, exp(-alpha j)).
Every round is followed by the (floored, gated) prune, so the support never explodes.  All variants start from the SAME pruned state.  No sigma, no K.
  base : beta=1, 3 rounds, stop when support unchanged          (= fl1g5grow of exp_ideas)
  gA   : alpha=.15 bmin=.5 up to 8 rounds ; gB: alpha=.15 bmin=.7 ; gC: constant .5 ; gD: alpha=.3 bmin=.3
  A variant stops when the support is unchanged AND beta has reached bmin.
Usage: python3 exp_growbeta.py <first scen> <last scen> <first seed> <n seeds> <tag>"""
import sys, json, os, numpy as np
import exp_inloop as E
from exp_ideas import batch, exact, kappa_of, SCN, NAMES
from scenarios import GAP_OK
from core import make_problem, oracle_snr
from rescue import rescue_core
E.TOL = 1e-3
VARS = {"base": (0.0, 1.0, 3), "gA": (0.15, 0.5, 8), "gB": (0.15, 0.7, 8), "gC": (0.0, 0.5, 8), "gD": (0.3, 0.3, 8)}   # alpha, bmin, max rounds

if os.environ.get("GB_VARS"): VARS = {k: v for k, v in VARS.items() if k in os.environ["GB_VARS"].split(",")}

def grow(pr, fit, idx, x, rss, flr, kap, spec):
    al, bmin, R = spec; N = pr.N
    for j in range(1, R + 1):
        b = bmin if al == 0 else max(bmin, np.exp(-al * j))
        c = np.zeros(N); c[idx] = x; g, r = pr.grad(c)
        cand = np.flatnonzero((np.abs(g) > kap * b * np.linalg.norm(r)) & (c == 0))
        if len(cand):
            idx2 = np.concatenate([idx, cand]); x2 = np.concatenate([x, g[cand]]); x2, rss2 = fit(idx2, x2)
            idx2, x2, rss2 = batch(pr, fit, idx2, x2, rss2, flr); idx2, x2, rss2 = exact(pr, fit, idx2, x2, rss2, flr, "gate")
            same = np.array_equal(np.sort(idx2), np.sort(idx)); idx, x, rss = idx2, x2, rss2
        else: same = True
        if same and b <= bmin + 1e-12: break
    return idx, x

def one(kw, L, seed):
    pr = make_problem(noise_snr_db=L, seed=seed, **kw); tsup = set(np.flatnonzero(pr.c_true).tolist()); orc = oracle_snr(pr) if L is not None else None; N = pr.N; out = {}
    with np.errstate(all="ignore"):
        R = rescue_core(pr, nu=1.0, tol=0.01, maxit=150, track=False, nu_rule="auto"); st = bool(R.info["stopped"]); p0 = R.info["stop_pairs"]; c0 = R.c.copy(); kap = kappa_of(pr)
        def rec(c, pairs):
            S = set(np.flatnonzero(c).tolist()); f = pr.snr(c); f = f if np.isfinite(f) else -50.0
            d = dict(pairs=float(pairs), s=len(S), false=len(S - tsup), missed=len(tsup - S), snr=float(f), exact=bool(S == tsup))
            d["ok"] = bool(st and (orc - f <= GAP_OK if L is not None else S == tsup)); return d
        out["core"] = rec(c0, p0)
        if np.count_nonzero(c0) < 2:
            for v in VARS: out[v] = dict(out["core"])
            return out
        pr.pairs = p0; fit = E.make_fit(pr); flr = (E.TOL * np.linalg.norm(pr.y)) ** 2
        idx = np.flatnonzero(c0); x, rss = fit(idx, c0[idx].copy()); idx, x, rss = batch(pr, fit, idx, x, rss, flr); idx, x, rss = exact(pr, fit, idx, x, rss, flr, "gate")
        pre = pr.pairs; i0, x0, r0 = idx.copy(), x.copy(), rss
        for v, spec in VARS.items():
            pr.pairs = pre; ii, xx = grow(pr, fit, i0.copy(), x0.copy(), r0, flr, kap, spec); c = np.zeros(N); c[ii] = xx; out[v] = rec(c, pr.pairs)
    return out

if __name__ == "__main__":
    a, b, s0, ns, tag = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    for si in range(a, b + 1):
        res = {str(L): [one(SCN[si], L, s) for s in range(s0, s0 + ns)] for L in [40, 20, 10, None]}
        os.makedirs("results", exist_ok=True); json.dump(dict(scenario=NAMES[si], res=res), open(f"results/growbeta_{tag}_{si}.json", "w")); print(tag, NAMES[si], "done", flush=True)
