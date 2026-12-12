"""Second round.  For each run: core, t3-like (itb3 then exact step, tol=1e-3), itb3 (no exact step), and the diagnostics needed to GATE the exact step:
ratio = min_j Ftilde_j / (a ln(N/s)) after the repeated batch step (Ftilde = (m/N) x_j^2 / sigma_hat^2, free: already computed), ne = coefficients the exact step removed, cost_ex = its pairs.
Gated variant for any c is computed offline: skip exact step if ratio > c.   Usage: python3 exp_itb3b.py <scenario 0..6> <first seed> <n seeds> <tag>"""
import sys, json, os, numpy as np
import exp_inloop as E
from scenarios import SCEN, GAP_OK
from core import make_problem, oracle_snr
from rescue import rescue_core
E.TOL = 1e-3
SC = [s for s in SCEN if "compressible" not in s]
SCN = [SCEN[s][0] for s in SC] + [dict(K=30, p=0.7, amp="flat")]; NAMES = SC + ["p=0.7 K=30"]

def one(kw, L, seed):
    pr = make_problem(noise_snr_db=L, seed=seed, **kw); tsup = set(np.flatnonzero(pr.c_true).tolist())
    orc = oracle_snr(pr) if L is not None else None; N, m = pr.N, pr.m
    with np.errstate(all="ignore"):
        R = rescue_core(pr, nu=1.0, tol=0.01, maxit=150, track=False, nu_rule="auto")
        st = bool(R.info["stopped"]); p0 = R.info["stop_pairs"]; c0 = R.c.copy()
        def rec(c, pairs, **kw2):
            S = set(np.flatnonzero(c).tolist()); f = pr.snr(c); f = f if np.isfinite(f) else -50.0
            d = dict(pairs=float(pairs), s=len(S), false=len(S - tsup), missed=len(tsup - S), snr=float(f), **kw2)
            d["ok"] = bool(st and (orc - f <= GAP_OK if L is not None else S == tsup)); return d
        core = rec(c0, p0)
        if np.count_nonzero(c0) < 2: return dict(core=core, itb=dict(core), full=dict(core), ratio=float("inf"), ne=0)
        pr.pairs = p0; idx, x, rss, nb, rounds, fit = E.iter_batch(pr, c0); c1 = np.zeros(N); c1[idx] = x; itb = rec(c1, pr.pairs)
        s = len(idx); sig2 = rss / max(m - s, 1)
        ratio = float((m / N * x ** 2 / sig2).min() / (5.0 * np.log(N / s))) if (s > 1 and sig2 > 0) else float("inf")
        idx, x, ne = E.exact_step(pr, idx, x, rss, fit); c2 = np.zeros(N); c2[idx] = x; full = rec(c2, pr.pairs)
    return dict(core=core, itb=itb, full=full, ratio=ratio, ne=ne)

if __name__ == "__main__":
    si, s0, ns, tag = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; kw = SCN[si]; res = {}
    for L in [40, 20, 10, None]:
        res[str(L)] = [one(kw, L, s) for s in range(s0, s0 + ns)]
    os.makedirs("results", exist_ok=True); json.dump(dict(scenario=NAMES[si], res=res), open(f"results/itb3b_{tag}_{si}.json", "w")); print(tag, NAMES[si], "done")
