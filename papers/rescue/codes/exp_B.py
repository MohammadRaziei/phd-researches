"""Experiment (not part of the paper): variant B = the batch F~ exit test applied INSIDE the rescue_core loop.
Exit rule: when CG has solved the support and the threshold rule changes nothing (support stable), drop every j with
  F~_j = (m/N) c_j^2 / sigma_hat^2 <= a ln(N/s),  sigma_hat^2 = ||r||^2/(m-s)   (||r||^2 = RSS is free: r is the loop's own residual).
After an exit the stop test is skipped for that iteration.  Two re-entry policies:
  tabu : a dropped index can never re-enter (no cycling, a wrong drop is permanent)
  cap  : re-entry allowed, at most CAP_EXIT exit events in total
Variants (all on the same problem): core | base (prune, tol=1e-3) | itb (tol=1e-3) | B_tabu | B_cap | B_tabu+itb (tol=1e-3 after B).
Usage: python3 exp_B.py <scenario 0..5> <first seed> <n seeds>  -> results/B_<idx>.json     (fresh seeds: 97000+)"""
import sys, json, os, numpy as np
import exp_inloop as E
from scenarios import SCEN, GAP_OK
from core import make_problem, oracle_snr, cg_support, Result
from rescue import rescue_core, prune

CAP_EXIT = 6; CAP_TABU = 50


def rescue_B(prob, a=5.0, mode="tabu", nu=1.0, lam=1.0, tol=0.01, ncg=30, xi=1e-3, maxit=150):
    N, m = prob.N, prob.m; prob.pairs = 0.0
    c = np.zeros(N); S = np.zeros(N, bool); stable, solved, bfull = 0, False, None
    banned = np.zeros(N, bool); res = Result(c); info = dict(stopped=False, cg_calls=0, n_exit=0, dropped=[]); res.info = info
    kappa = nu * np.sqrt(2 * np.log(N)) * lam * np.sqrt((1 - prob.p) / N); cap = CAP_TABU if mode == "tabu" else CAP_EXIT
    for k in range(1, maxit + 1):
        g, r = prob.grad(c); u = c + lam * g
        c_new = np.where(np.abs(u) > kappa * np.linalg.norm(r), u, 0.0)
        if mode == "tabu": c_new[banned] = 0.0
        if not np.isfinite(u).all(): break
        S_new = c_new != 0; exited = False
        if solved and (S_new == S).all() and info["n_exit"] < cap and S_new.sum() >= 2:
            idx = np.flatnonzero(S_new); s = len(idx); sig2 = float(r @ r) / max(m - s, 1)
            if sig2 > 0:
                drop = m / N * c[idx] ** 2 / sig2 <= a * np.log(N / s)
                if drop.any() and not drop.all():
                    c_new[idx[drop]] = 0.0; banned[idx[drop]] = True; S_new = c_new != 0
                    info["n_exit"] += 1; info["dropped"] += idx[drop].tolist(); exited = True
        if (S_new != S).any(): stable, solved = 0, False
        else: stable += 1
        c_prev, c, S = c, c_new, S_new
        idx = np.flatnonzero(S)
        if stable >= 1 and len(idx) and not solved:
            g, _ = prob.grad(c); bS = g[idx]
            if bfull is None: bfull = prob.At(prob.y)
            x, _, _ = cg_support(prob, idx, c[idx], bS, xi, ncg, np.linalg.norm(bfull[idx]))
            c[idx] = x; solved = True; info["cg_calls"] += 1
        if not exited and np.linalg.norm(c - c_prev) / (np.linalg.norm(prob.y) / np.sqrt(prob.p)) < tol: info["stopped"] = True; break
        if np.linalg.norm(r) <= 1e-12 * np.linalg.norm(prob.y): break
    info["stop_pairs"] = prob.pairs; res.c = c; return res


def stats(pr, c, orc, stopped, pairs, tsup, **kw):
    f = pr.snr(c); f = f if np.isfinite(f) else -50.0; S = set(np.flatnonzero(c).tolist())
    return dict(ok=bool(stopped and orc - f <= GAP_OK), pairs=float(pairs), s=len(S), false=len(S - tsup), missed=len(tsup - S), **kw)


def one(kw, L, seed):
    pr = make_problem(noise_snr_db=L, seed=seed, **kw); orc = oracle_snr(pr); tsup = set(np.flatnonzero(pr.c_true).tolist()); out = {}
    with np.errstate(all="ignore"):
        R = rescue_core(pr, nu=1.0, tol=0.01, maxit=150, track=False); st = bool(R.info["stopped"]); p0 = R.info["stop_pairs"]; c0 = R.c.copy()
        out["core"] = stats(pr, c0, orc, st, p0, tsup)
        if np.count_nonzero(c0) >= 2:
            pr.pairs = p0; cb, nb, ne = prune(pr, c0, a=5.0, tol=1e-3, ncg=80); out["base"] = stats(pr, cb, orc, st, pr.pairs, tsup)
            E.TOL, E.NCG = 1e-3, 80; pr.pairs = p0; idx, x, rss, nb, rd, fit = E.iter_batch(pr, c0); c1 = np.zeros(pr.N); c1[idx] = x
            out["itb"] = stats(pr, c1, orc, st, pr.pairs, tsup)
        else:
            out["base"] = dict(out["core"]); out["itb"] = dict(out["core"])
        for mode in ("tabu", "cap"):
            RB = rescue_B(pr, mode=mode); cB = RB.c.copy(); stB = bool(RB.info["stopped"]); d = RB.info["dropped"]
            out[f"B_{mode}"] = stats(pr, cB, orc, stB, RB.info["stop_pairs"], tsup, n_exit=RB.info["n_exit"], killed_true=len([j for j in d if j in tsup]), n_dropped=len(d))
            if mode == "tabu":
                pB = pr.pairs
                if np.count_nonzero(cB) >= 2:
                    idx, x, rss, nb, rd, fit = E.iter_batch(pr, cB); c2 = np.zeros(pr.N); c2[idx] = x
                    out["B_tabu+itb"] = stats(pr, c2, orc, stB, pr.pairs, tsup)
                else: out["B_tabu+itb"] = dict(out["B_tabu"])
    return out


if __name__ == "__main__":
    si, s0, ns = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); sn = E.SC6[si]; kw = SCEN[sn][0]
    res = {str(L): [one(kw, L, s) for s in range(s0, s0 + ns)] for L in E.LEVELS}
    os.makedirs("results", exist_ok=True); json.dump(dict(scenario=sn, seeds=[s0, s0 + ns - 1], res=res), open(f"results/B_{si}.json", "w")); print(sn, "done")
