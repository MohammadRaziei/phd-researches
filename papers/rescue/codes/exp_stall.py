"""Single-pass version: the core runs as usual (beta=1).  When it has CONVERGED (relative change < tol) but the estimated unexplained fraction
rho = ||r||^2/||y||^2 (an estimate of sigma^2 (m-s)/||y||^2, no sigma given) is still > RHO_T, instead of stopping it lowers beta <- max(BMIN, GAMMA*beta) and continues
(support capped at m/2).  If rho is small at convergence nothing changes: the output is identical to the standard core.
Then the usual pipeline (floor + batch + gated exact + grow, grow threshold kappa*beta_final*||r||).
Usage: python3 exp_stall.py <first scen> <last scen> <first seed> <n seeds> <tag>"""
import sys, json, os, numpy as np
import exp_inloop as E
from exp_ideas import chain, kappa_of, SCN, NAMES
from scenarios import GAP_OK
from core import make_problem, oracle_snr, cg_support
E.TOL = 1e-3
RHO_T, GAMMA, BMIN = 0.5, 0.8, 0.5

def core_stall(prob, rho_t, lam=1.0, tol=0.01, ncg=30, xi=1e-3, maxit=300):
    N, m = prob.N, prob.m; prob.pairs = 0.0; c = np.zeros(N); S = np.zeros(N, bool); stable, solved, bfull = 0, False, None; stopped = False
    kap = kappa_of(prob); cap = int(m // 2); beta = 1.0; nred = 0; yy = float(prob.y @ prob.y)
    for k in range(1, maxit + 1):
        g, r = prob.grad(c); u = c + lam * g
        keep = np.abs(u) > kap * beta * np.linalg.norm(r)
        if beta < 1.0 and keep.sum() > cap:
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
        if np.linalg.norm(c - c_prev) / (np.linalg.norm(prob.y) / np.sqrt(prob.p)) < tol:
            rho = float(r @ r) / yy
            if rho > rho_t and beta > BMIN + 1e-12 and nred < 8: beta = max(BMIN, GAMMA * beta); nred += 1; stable, solved = 0, False; continue
            stopped = True; break
        if np.linalg.norm(r) <= 1e-12 * np.linalg.norm(prob.y): break
    return c, stopped, prob.pairs, beta

def one(kw, L, seed):
    pr = make_problem(noise_snr_db=L, seed=seed, **kw); tsup = set(np.flatnonzero(pr.c_true).tolist()); orc = oracle_snr(pr) if L is not None else None; yy = float(pr.y @ pr.y); out = {}
    with np.errstate(all="ignore"):
        def finish(c0, st, p0, beta):
            if np.count_nonzero(c0) >= 2: pr.pairs = p0; c = chain(pr, c0, 1, "gate", True, kappa_of(pr) * beta)
            else: c = c0
            pairs = pr.pairs; g, r = pr.grad(c); rss = float(r @ r); S = set(np.flatnonzero(c).tolist()); f = pr.snr(c); f = f if np.isfinite(f) else -50.0
            d = dict(pairs=float(pairs), s=len(S), false=len(S - tsup), missed=len(tsup - S), snr=float(f), exact=bool(S == tsup), rss=rss, yy=yy, m=pr.m, N=pr.N, stopped=bool(st), beta=float(beta))
            d["ok"] = bool(st and (orc - f <= GAP_OK if L is not None else S == tsup)); return d
        cA, stA, pA, bA = core_stall(pr, float("inf")); out["A"] = finish(cA, stA, pA, bA)
        cC, stC, pC, bC = core_stall(pr, RHO_T)
        out["C"] = dict(out["A"]) if bC == 1.0 else finish(cC, stC, pC, bC); out["C"]["triggered"] = bool(bC < 1.0)
    return out

if __name__ == "__main__":
    a, b, s0, ns, tag = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    for si in range(a, b + 1):
        res = {str(L): [one(SCN[si], L, s) for s in range(s0, s0 + ns)] for L in [40, 20, 10, None]}
        os.makedirs("results", exist_ok=True); json.dump(dict(scenario=NAMES[si], res=res), open(f"results/stall_{tag}_{si}.json", "w")); print(tag, NAMES[si], "done", flush=True)
