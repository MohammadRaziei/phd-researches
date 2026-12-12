"""RESCUE x IMAT hybrid: threshold  tau_k = kappa * beta_k * ||r_{k-1}||  with a manual shrink beta_k (beta=1 is the current rescue_core).
  const : beta_k = b
  decay : beta_k = max(b_min, exp(-alpha (k-1)))        (starts like RESCUE, ends at b_min * RESCUE; IMAT-style decay)
  hold  : stop rule is only checked once beta_k has reached b_min (run the schedule to its end)
After the core the best pipeline so far is applied unchanged: floor(fl=1) + batch + gated exact + grow, grow threshold = kappa * (final beta) * ||r||.
Nothing uses sigma or K.   Usage: python3 exp_beta.py <scenario 0..8> <first seed> <n seeds> <tag>"""
import sys, json, os, numpy as np
import exp_inloop as E
from exp_ideas import chain, kappa_of, SCN, NAMES
from scenarios import GAP_OK
from core import make_problem, oracle_snr, cg_support
from rescue import rescue_core
E.TOL = 1e-3
VARS = {"b1": ("const", 1.0, 1.0, 0.0, False), "c70": ("const", 0.7, 0.7, 0.0, False), "c50": ("const", 0.5, 0.5, 0.0, False), "c35": ("const", 0.35, 0.35, 0.0, False),
        "d50": ("decay", 1.0, 0.5, 0.1, False), "d50h": ("decay", 1.0, 0.5, 0.1, True), "d30h": ("decay", 1.0, 0.3, 0.1, True)}   # kind, b0, b_final, alpha, hold

def beta_k(spec, k):
    kind, b0, bf, al, hold = spec
    return bf if kind == "const" else max(bf, np.exp(-al * (k - 1)))

def core_beta(prob, spec, lam=1.0, tol=0.01, ncg=30, xi=1e-3, maxit=150):
    """copy of rescue_core (nu=1, nu_rule='auto', no tracking) with the threshold multiplied by beta_k"""
    N = prob.N; prob.pairs = 0.0; c = np.zeros(N); S = np.zeros(N, bool); stable, solved, bfull = 0, False, None; stopped = False
    kap = kappa_of(prob); bf = spec[2]
    for k in range(1, maxit + 1):
        g, r = prob.grad(c); u = c + lam * g; bk = beta_k(spec, k)
        c_new = np.where(np.abs(u) > kap * bk * np.linalg.norm(r), u, 0.0)
        if not np.isfinite(u).all(): break
        S_new = c_new != 0
        if (S_new != S).any(): stable, solved = 0, False
        else: stable += 1
        c_prev, c, S = c, c_new, S_new; idx = np.flatnonzero(S)
        if stable >= 1 and len(idx) and not solved:
            g, _ = prob.grad(c); bS = g[idx]
            if bfull is None: bfull = prob.At(prob.y)
            x, _, _ = cg_support(prob, idx, c[idx], bS, xi, ncg, np.linalg.norm(bfull[idx])); c[idx] = x; solved = True
        ready = (not spec[4]) or bk <= bf + 1e-12
        if ready and np.linalg.norm(c - c_prev) / (np.linalg.norm(prob.y) / np.sqrt(prob.p)) < tol: stopped = True; break
        if np.linalg.norm(r) <= 1e-12 * np.linalg.norm(prob.y): break
    return c, stopped, prob.pairs

def one(kw, L, seed):
    pr = make_problem(noise_snr_db=L, seed=seed, **kw); tsup = set(np.flatnonzero(pr.c_true).tolist()); orc = oracle_snr(pr) if L is not None else None; out = {}
    with np.errstate(all="ignore"):
        for v, spec in VARS.items():
            c0, st, p0 = core_beta(pr, spec)
            def rec(c, pairs):
                S = set(np.flatnonzero(c).tolist()); f = pr.snr(c); f = f if np.isfinite(f) else -50.0
                d = dict(pairs=float(pairs), s=len(S), false=len(S - tsup), missed=len(tsup - S), snr=float(f), exact=bool(S == tsup))
                d["ok"] = bool(st and (orc - f <= GAP_OK if L is not None else S == tsup)); return d
            o = dict(core=rec(c0, p0), stopped=bool(st))
            if np.count_nonzero(c0) < 2: o["pipe"] = dict(o["core"])
            else:
                pr.pairs = p0; c = chain(pr, c0, 1, "gate", True, kappa_of(pr) * spec[2]); o["pipe"] = rec(c, pr.pairs)
            out[v] = o
    return out

if __name__ == "__main__":
    if sys.argv[1] == "check":      # beta=1 must reproduce rescue_core exactly
        bad = 0
        for kw in SCN[:3]:
            for s in range(5):
                pr = make_problem(noise_snr_db=20, seed=116900 + s, **kw); R = rescue_core(pr, nu=1.0, tol=0.01, maxit=150, track=False, nu_rule="auto")
                c, st, p0 = core_beta(pr, VARS["b1"]); bad += int((np.abs(c - R.c).max() > 1e-12) or (p0 != R.info["stop_pairs"]) or (st != R.info["stopped"]))
        print("mismatches vs rescue_core:", bad); sys.exit()
    si, s0, ns, tag = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; kw = SCN[si]; res = {}
    for L in [40, 20, 10, None]:
        res[str(L)] = [one(kw, L, s) for s in range(s0, s0 + ns)]
    os.makedirs("results", exist_ok=True); json.dump(dict(scenario=NAMES[si], res=res), open(f"results/beta_{tag}_{si}.json", "w")); print(tag, NAMES[si], "done")
