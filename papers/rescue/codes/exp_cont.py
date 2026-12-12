"""Continuous aggressiveness.  Run A (standard core + pipeline), measure rho_A = RSS_A/||y||^2 (estimated sigma^2 (m-s)/||y||^2, no sigma given), then run the
core with  beta_k = max(beta*, exp(-0.1 (k-1)))  (support capped at m/2) and the same pipeline (grow threshold kappa*beta*),  beta* = BMIN ** g(rho_A):
   sqrt : g = sqrt(rho)     lin : g = rho     sq : g = rho^2        hard : the old rule (beta*=0.5 if rho_A > 0.5 else A)
beta* -> 1 reproduces A, so when 1-beta* < 1e-3 the A solution is reused (identical up to that tolerance).  The final answer is the second-pass solution; no selection step.
Usage: python3 exp_cont.py <first scen> <last scen> <first seed> <n seeds> <tag>"""
import sys, json, os, numpy as np
import exp_inloop as E
from exp_ideas import chain, kappa_of, SCN, NAMES
from scenarios import GAP_OK
from core import make_problem, oracle_snr, cg_support
E.TOL = 1e-3
BMIN = 0.5
G = {"sqrt": lambda r: np.sqrt(r), "lin": lambda r: r, "sq": lambda r: r * r}

def core(prob, bstar, lam=1.0, tol=0.01, ncg=30, xi=1e-3, maxit=150):
    N, m = prob.N, prob.m; prob.pairs = 0.0; c = np.zeros(N); S = np.zeros(N, bool); stable, solved, bfull = 0, False, None; stopped = False
    kap = kappa_of(prob); cap = int(m // 2); agg = bstar < 1.0
    for k in range(1, maxit + 1):
        g, r = prob.grad(c); u = c + lam * g; bk = max(bstar, np.exp(-0.1 * (k - 1))) if agg else 1.0
        keep = np.abs(u) > kap * bk * np.linalg.norm(r)
        if agg and keep.sum() > cap: top = np.argpartition(-np.abs(u), cap)[:cap]; keep = np.zeros(N, bool); keep[top] = True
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
        ready = (not agg) or bk <= bstar + 1e-12
        if ready and np.linalg.norm(c - c_prev) / (np.linalg.norm(prob.y) / np.sqrt(prob.p)) < tol: stopped = True; break
        if np.linalg.norm(r) <= 1e-12 * np.linalg.norm(prob.y): break
    return c, stopped, prob.pairs

def one(kw, L, seed):
    pr = make_problem(noise_snr_db=L, seed=seed, **kw); tsup = set(np.flatnonzero(pr.c_true).tolist()); orc = oracle_snr(pr) if L is not None else None; yy = float(pr.y @ pr.y); out = {}
    with np.errstate(all="ignore"):
        def run(bstar):
            c0, st, p0 = core(pr, bstar)
            if np.count_nonzero(c0) >= 2: pr.pairs = p0; c = chain(pr, c0, 1, "gate", True, kappa_of(pr) * bstar)
            else: c = c0
            pairs = pr.pairs; g, r = pr.grad(c); rss = float(r @ r); S = set(np.flatnonzero(c).tolist()); f = pr.snr(c); f = f if np.isfinite(f) else -50.0
            d = dict(pairs=float(pairs), s=len(S), false=len(S - tsup), missed=len(tsup - S), snr=float(f), exact=bool(S == tsup), rss=rss, bstar=float(bstar))
            d["ok"] = bool(st and (orc - f <= GAP_OK if L is not None else S == tsup)); return d
        A = run(1.0); rho = A["rss"] / yy; out["A"] = A; out["rho"] = float(rho)
        out["b05"] = run(BMIN)                                   # always-aggressive; 'hard' is derived offline from rho and this
        for nm, g in G.items():
            bs = BMIN ** g(min(rho, 1.0)); out[nm] = dict(A, reran=False) if 1 - bs < 1e-3 else dict(run(bs), reran=True)
    return out

if __name__ == "__main__":
    a, b, s0, ns, tag = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    for si in range(a, b + 1):
        res = {str(L): [one(SCN[si], L, s) for s in range(s0, s0 + ns)] for L in [40, 20, 10, None]}
        os.makedirs("results", exist_ok=True); json.dump(dict(scenario=NAMES[si], res=res), open(f"results/cont_{tag}_{si}.json", "w")); print(tag, NAMES[si], "done", flush=True)
