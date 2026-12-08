"""Validation (not part of the paper): do the pruning variants of exp_inloop/exp_tol/exp_bh hold on the second family and without noise?
Parts:
  grid_noisy : the eleven (N,K) pairs x four conditions (exp_rescue.GRID_SC) x 40/20/10 dB x 10 seeds   -> 1320 runs, seeds 99000+
  grid_free  : same pairs and conditions, noise-free                                                       ->  440 runs, seeds 99000+
  sc6_free   : the six scenarios of the main table, noise-free, 40 seeds (99000+)                           ->  240 runs
Variants (all start from the same stopped iterate of rescue_core):
  core | base (prune a=5, tol 1e-9) | base_t3 (prune a=5, tol 1e-3) | itb_t3 | itb_t6 | bh005_t3 (BH q=0.005, tol 1e-3)
Noisy success = stopped and within 3 dB of LS on the true support (as in the paper).
Noise-free there is no such reference, so two measures of ours are reported: 'sup' = the support equals the true support, 'snr40' = SNR >= 40 dB.
Usage: python3 exp_val.py <part> <index> -> results/val_<part>_<index>.json"""
import sys, json, os, numpy as np
import exp_inloop as E
import exp_bh as B
from scenarios import SCEN, GAP_OK
from core import make_problem, oracle_snr
from rescue import rescue_core, prune
from exp_rescue import PTS, GRID_SC, LEVELS

S0, NS = 99000, 10


def row(pr, c, st, orc, tsup, pairs, noisy):
    f = pr.snr(c); f = f if np.isfinite(f) else 400.0; S = set(np.flatnonzero(c).tolist())
    d = dict(pairs=float(pairs), s=len(S), false=len(S - tsup), missed=len(tsup - S), sup=bool(S == tsup), snr40=bool(f >= 40.0))
    if noisy: d["ok"] = bool(st and orc - min(f, 400.0) <= GAP_OK)
    return d


def one(pr, noisy):
    orc = oracle_snr(pr) if noisy else None; tsup = set(np.flatnonzero(pr.c_true).tolist()); out = {}
    with np.errstate(all="ignore"):
        R = rescue_core(pr, nu=1.0, tol=0.01, maxit=150, track=False); st = bool(R.info["stopped"]); p0 = R.info["stop_pairs"]; c0 = R.c.copy()
        out["core"] = dict(row(pr, c0, st, orc, tsup, p0, noisy), iters=len(R.hist))
        if np.count_nonzero(c0) < 2:
            for k in ("base", "base_t3", "itb_t3", "itb_t6", "bh005_t3"): out[k] = dict(out["core"])
            return out
        pr.pairs = p0; cb, _, _ = prune(pr, c0, a=5.0); out["base"] = row(pr, cb, st, orc, tsup, pr.pairs, noisy)
        pr.pairs = p0; cb, _, _ = prune(pr, c0, a=5.0, tol=1e-3, ncg=80); out["base_t3"] = row(pr, cb, st, orc, tsup, pr.pairs, noisy)
        for name, tol in (("itb_t3", 1e-3), ("itb_t6", 1e-6)):
            E.TOL, E.NCG = tol, 80; pr.pairs = p0; idx, x, rss, nb, rd, fit = E.iter_batch(pr, c0); c1 = np.zeros(pr.N); c1[idx] = x
            out[name] = dict(row(pr, c1, st, orc, tsup, pr.pairs, noisy), rounds=rd)
        E.TOL, E.NCG = 1e-3, 80; pr.pairs = p0; idx, x, rd, none = B.iter_bh(pr, c0, 0.005); c2 = np.zeros(pr.N); c2[idx] = x
        out["bh005_t3"] = dict(row(pr, c2, st, orc, tsup, pr.pairs, noisy), rounds=rd)
    return out


if __name__ == "__main__":
    part, idx = sys.argv[1], int(sys.argv[2]); res = []
    if part.startswith("grid"):
        N, K = PTS[idx]; noisy = part == "grid_noisy"
        for sc, kw in GRID_SC.items():
            for L in (LEVELS if noisy else [None]):
                for i in range(NS):
                    pr = make_problem(N=N, K=K, amp="flat", noise_snr_db=L, seed=S0 + i, **kw); r = one(pr, noisy); r["cond"] = sc; r["L"] = L; res.append(r)
    else:
        sn = E.SC6[idx]; kw = SCEN[sn][0]
        for i in range(40):
            pr = make_problem(noise_snr_db=None, seed=S0 + i, **kw); r = one(pr, False); r["cond"] = sn; r["L"] = None; res.append(r)
    os.makedirs("results", exist_ok=True); json.dump(res, open(f"results/val_{part}_{idx}.json", "w")); print(part, idx, "done", len(res))
