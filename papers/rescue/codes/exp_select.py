"""Two candidate solutions per problem, both followed by the SAME pipeline (floor + batch + gated exact + grow):
  A = standard core (beta=1)                          B = aggressive core (beta_k = max(.5, exp(-.1(k-1))), support capped at s <= m/2)
We store RSS, s, pairs and the outcome of A and B, so any selection rule / trigger can be evaluated offline.  No sigma, no K.
Usage: python3 exp_select.py <first scen> <last scen> <first seed> <n seeds> <tag>"""
import sys, json, os, numpy as np
import exp_inloop as E
from exp_ideas import chain, kappa_of, SCN, NAMES
from scenarios import GAP_OK
from core import make_problem, oracle_snr, cg_support
E.TOL = 1e-3
SPEC_B = (0.1, 0.5)      # alpha, bmin

def core(prob, aggressive, lam=1.0, tol=0.01, ncg=30, xi=1e-3, maxit=150):
    N, m = prob.N, prob.m; prob.pairs = 0.0; c = np.zeros(N); S = np.zeros(N, bool); stable, solved, bfull = 0, False, None; stopped = False
    kap = kappa_of(prob); cap = int(m // 2); al, bmin = SPEC_B
    for k in range(1, maxit + 1):
        g, r = prob.grad(c); u = c + lam * g; bk = max(bmin, np.exp(-al * (k - 1))) if aggressive else 1.0
        keep = np.abs(u) > kap * bk * np.linalg.norm(r)
        if aggressive and keep.sum() > cap:
            top = np.argpartition(-np.abs(u), cap)[:cap]; keep = np.zeros(N, bool); keep[top] = True
        c_new = np.where(keep, u, 0.0)
        if not np.isfinite(u).all(): break
        S_new = c_new != 0
        if (S_new != S).any(): stable, solved = 0, False
        else: stable += 1
        c_prev, c, S = c, c_new, S_new; idx = np.flatnonzero(S)
        if stable >= 1 and len(idx) and not solved:
            g, _ = prob.grad(c); bS = g[idx]
            if bfull is None: bfull = prob.At(prob.y)
            x, _, _ = cg_support(prob, idx, c[idx], bS, xi, ncg, np.linalg.norm(bfull[idx])); c[idx] = x; solved = True
        ready = (not aggressive) or bk <= bmin + 1e-12
        if ready and np.linalg.norm(c - c_prev) / (np.linalg.norm(prob.y) / np.sqrt(prob.p)) < tol: stopped = True; break
        if np.linalg.norm(r) <= 1e-12 * np.linalg.norm(prob.y): break
    return c, stopped, prob.pairs

def one(kw, L, seed):
    pr = make_problem(noise_snr_db=L, seed=seed, **kw); tsup = set(np.flatnonzero(pr.c_true).tolist()); orc = oracle_snr(pr) if L is not None else None; out = {}
    yy = float(pr.y @ pr.y)
    with np.errstate(all="ignore"):
        for name, agg in (("A", False), ("B", True)):
            c0, st, p0 = core(pr, agg)
            if np.count_nonzero(c0) >= 2:
                pr.pairs = p0; c = chain(pr, c0, 1, "gate", True, kappa_of(pr) * (SPEC_B[1] if agg else 1.0))
            else: c = c0
            pairs = pr.pairs; g, r = pr.grad(c); rss = float(r @ r)
            S = set(np.flatnonzero(c).tolist()); f = pr.snr(c); f = f if np.isfinite(f) else -50.0
            d = dict(pairs=float(pairs), s=len(S), false=len(S - tsup), missed=len(tsup - S), snr=float(f), exact=bool(S == tsup), rss=rss, yy=yy, m=pr.m, N=pr.N, stopped=bool(st))
            d["ok"] = bool(st and (orc - f <= GAP_OK if L is not None else S == tsup)); out[name] = d
    return out

if __name__ == "__main__":
    a, b, s0, ns, tag = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    for si in range(a, b + 1):
        res = {str(L): [one(SCN[si], L, s) for s in range(s0, s0 + ns)] for L in [40, 20, 10, None]}
        os.makedirs("results", exist_ok=True); json.dump(dict(scenario=NAMES[si], res=res), open(f"results/select_{tag}_{si}.json", "w")); print(tag, NAMES[si], "done", flush=True)
