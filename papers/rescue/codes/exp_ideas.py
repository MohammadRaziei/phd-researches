"""All pruning ideas from one stopped iterate of rescue_core (nu_rule='auto').  Nothing below uses sigma or K: only y, m, N, p, the CG tol and the fitted RSS.
variant = (floor multiplier fl, exact-step mode, grow)
  fl   : RSS <- max(RSS, (fl*tol*||y||)^2) inside sigma_hat^2 (0 = no floor)
  exact: None | 'gate' (skip when min F~_j / (a ln(N/s)) > 5) | 'always'
  grow : after pruning add every j not in S with |A^T r_j| > kappa ||r|| (same kappa as the core), refit, prune again; up to 3 rounds
t3 = (0,'always',False) is the baseline (batch repeated + exact step, tol 1e-3).
Usage: python3 exp_ideas.py <scenario 0..8> <first seed> <n seeds> <tag>"""
import sys, json, os, numpy as np
import exp_inloop as E
from scenarios import SCEN, GAP_OK
from core import make_problem, oracle_snr
from rescue import rescue_core
E.TOL = 1e-3
SC = [s for s in SCEN if "compressible" not in s]
SCN = [SCEN[s][0] for s in SC] + [dict(K=30, p=0.7, amp="flat"), dict(K=30, p=0.15, amp="flat"), dict(K=70, p=0.3, amp="flat")]
NAMES = SC + ["p=0.7 K=30", "p=0.15 K=30", "K=70 p=0.3"]
VAR = {"t3": (0, "always", False), "itb": (0, None, False), "fl1": (1, None, False), "fl1g5": (1, "gate", False), "fl1ex": (1, "always", False),
       "fl10g5": (10, "gate", False), "fl1grow": (1, None, True), "fl1g5grow": (1, "gate", True), "t3grow": (0, "always", True)}
A, FMAX, GATE = 5.0, 60.0, 5.0

def kappa_of(pr):
    k = np.sqrt(2 * np.log(pr.N)) * np.sqrt((1 - pr.p) / pr.N)
    if pr.p > 0.5 and pr.p < 1: k *= np.sqrt(0.7 / (1 - pr.p))
    return k

def batch(pr, fit, idx, x, rss, flr, maxround=10):
    N, m = pr.N, pr.m
    for _ in range(maxround):
        s = len(idx); sig2 = max(rss, flr) / max(m - s, 1)
        if sig2 <= 0: break
        drop = m / N * x ** 2 / sig2 <= A * np.log(N / s)
        if not drop.any() or drop.all(): break
        idx, x = idx[~drop], x[~drop]; x, rss = fit(idx, x)
    return idx, x, rss

def exact(pr, fit, idx, x, rss, flr, mode):
    N, m = pr.N, pr.m
    if mode == "gate":
        s = len(idx); sig2 = max(rss, flr) / max(m - s, 1)
        if s < 2 or sig2 <= 0 or (m / N * x ** 2 / sig2).min() / (A * np.log(N / s)) > GATE: return idx, x, rss
    while len(idx) > 1:
        thr = A * np.log(N / len(idx)); j = int(np.argmin(np.abs(x))); keep = np.arange(len(idx)) != j
        idx2, x2 = idx[keep], x[keep]; sig2 = max(rss, flr) / max(m - len(idx), 1)
        x2, rss2 = fit(idx2, x2); F = (rss2 - rss) / sig2 if sig2 > 0 else np.inf
        if F > min(thr, FMAX): break
        idx, x, rss = idx2, x2, rss2
    return idx, x, rss

def chain(pr, c0, fl, mode, grow, kappa):
    N = pr.N; fit = E.make_fit(pr); flr = (fl * E.TOL * np.linalg.norm(pr.y)) ** 2
    idx = np.flatnonzero(c0); x, rss = fit(idx, c0[idx].copy())
    idx, x, rss = batch(pr, fit, idx, x, rss, flr)
    if mode: idx, x, rss = exact(pr, fit, idx, x, rss, flr, mode)
    if grow:
        for _ in range(3):
            c = np.zeros(N); c[idx] = x; g, r = pr.grad(c)
            cand = np.flatnonzero((np.abs(g) > kappa * np.linalg.norm(r)) & (c == 0))
            if len(cand) == 0: break
            idx2 = np.concatenate([idx, cand]); x2 = np.concatenate([x, g[cand]]); x2, rss2 = fit(idx2, x2)
            idx2, x2, rss2 = batch(pr, fit, idx2, x2, rss2, flr)
            if mode: idx2, x2, rss2 = exact(pr, fit, idx2, x2, rss2, flr, mode)
            same = np.array_equal(np.sort(idx2), np.sort(idx)); idx, x, rss = idx2, x2, rss2
            if same: break
    c = np.zeros(N); c[idx] = x; return c

def one(kw, L, seed):
    pr = make_problem(noise_snr_db=L, seed=seed, **kw); tsup = set(np.flatnonzero(pr.c_true).tolist())
    orc = oracle_snr(pr) if L is not None else None
    with np.errstate(all="ignore"):
        R = rescue_core(pr, nu=1.0, tol=0.01, maxit=150, track=False, nu_rule="auto")
        st = bool(R.info["stopped"]); p0 = R.info["stop_pairs"]; c0 = R.c.copy(); kap = kappa_of(pr)
        def rec(c, pairs):
            S = set(np.flatnonzero(c).tolist()); f = pr.snr(c); f = f if np.isfinite(f) else -50.0
            d = dict(pairs=float(pairs), s=len(S), false=len(S - tsup), missed=len(tsup - S), snr=float(f), exact=bool(S == tsup))
            d["ok"] = bool(st and (orc - f <= GAP_OK if L is not None else S == tsup)); return d
        out = dict(core=rec(c0, p0))
        for v, (fl, mode, grow) in VAR.items():
            if np.count_nonzero(c0) < 2: out[v] = dict(out["core"]); continue
            pr.pairs = p0; c = chain(pr, c0, fl, mode, grow, kap); out[v] = rec(c, pr.pairs)
    return out

if __name__ == "__main__":
    si, s0, ns, tag = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; kw = SCN[si]; res = {}
    for L in [40, 20, 10, None]:
        res[str(L)] = [one(kw, L, s) for s in range(s0, s0 + ns)]
    os.makedirs("results", exist_ok=True); json.dump(dict(scenario=NAMES[si], res=res), open(f"results/ideas_{tag}_{si}.json", "w")); print(tag, NAMES[si], "done")
