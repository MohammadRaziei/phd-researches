"""Test: t3 (prune, tol=1e-3: batch once + exact step) vs itb3 (batch repeated, tol=1e-3, no exact step) vs itb3+exact.
core uses nu_rule='auto' (shipped default).  Noisy: 40/20/10 dB, success = stopped & within 3 dB of LS on true support.
Noise-free: sup = support equals true support.  Usage: python3 exp_itb3.py <scenario idx 0..6> <first seed> <n seeds>"""
import sys, json, os, numpy as np
import exp_inloop as E
from scenarios import SCEN, GAP_OK
from core import make_problem, oracle_snr
from rescue import rescue_core, prune
E.TOL = 1e-3
SC = [s for s in SCEN if "compressible" not in s]
SCN = [SCEN[s][0] for s in SC] + [dict(K=30, p=0.7, amp="flat")]; NAMES = SC + ["p=0.7 K=30"]

def one(kw, L, seed):
    pr = make_problem(noise_snr_db=L, seed=seed, **kw); tsup = set(np.flatnonzero(pr.c_true).tolist())
    orc = oracle_snr(pr) if L is not None else None; out = {}
    with np.errstate(all="ignore"):
        R = rescue_core(pr, nu=1.0, tol=0.01, maxit=150, track=False, nu_rule="auto")
        st = bool(R.info["stopped"]); p0 = R.info["stop_pairs"]; c0 = R.c.copy()
        def rec(c, pairs):
            S = set(np.flatnonzero(c).tolist()); f = pr.snr(c); f = f if np.isfinite(f) else -50.0
            d = dict(pairs=float(pairs), s=len(S), false=len(S - tsup), missed=len(tsup - S))
            if L is not None: d["ok"] = bool(st and orc - f <= GAP_OK)
            else: d["ok"] = bool(st and S == tsup); d["snr"] = float(f)
            return d
        out["core"] = rec(c0, p0)
        if np.count_nonzero(c0) < 2:
            for v in ("t3", "itb3", "itb3+ex"): out[v] = dict(out["core"])
            return out
        pr.pairs = p0; cb, nb, ne = prune(pr, c0, a=5.0, tol=1e-3); out["t3"] = rec(cb, pr.pairs)
        pr.pairs = p0; idx, x, rss, nb, rounds, fit = E.iter_batch(pr, c0); c1 = np.zeros(pr.N); c1[idx] = x; out["itb3"] = rec(c1, pr.pairs)
        idx, x, ne = E.exact_step(pr, idx, x, rss, fit); c2 = np.zeros(pr.N); c2[idx] = x; out["itb3+ex"] = rec(c2, pr.pairs)
    return out

if __name__ == "__main__":
    si, s0, ns = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); kw = SCN[si]; res = {}
    for L in [40, 20, 10, None]:
        res[str(L)] = [one(kw, L, s) for s in range(s0, s0 + ns)]
    os.makedirs("results", exist_ok=True); json.dump(dict(scenario=NAMES[si], res=res), open(f"results/itb3_{si}.json", "w")); print(NAMES[si], "done")
