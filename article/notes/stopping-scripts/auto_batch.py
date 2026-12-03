"""Cheaper pruning (stopping notes, 9): batch removal first, exact backward elimination afterwards.  Threshold rule: adaptive F = 5 ln(N/s) (s = current support size), no K.
Reference 'sequential' = the path of post_prune.prune_path with the same adaptive rule (that is what auto_Khat.py calls 'adaptive').
Batch step: after one CG fit on the stop support, F~_j = p_hat x_j^2 / sigma_hat^2 with p_hat = m/N and sigma_hat^2 = RSS/(m-s), for every coefficient at once.
  p_hat x_j^2 approximates G_jj x_j^2 (G = A_S^T A_S, G_jj ~ p, but it varies per coefficient), and G_jj x_j^2 >= x_j^2/(G^-1)_jj = the true RSS increase of removing j alone.  So F~_j should be >= F_j (the batch is
  conservative), but this is an argument, NOT checked numerically (p_hat vs the actual G_jj, joint removal of many coefficients).
  All j with F~_j <= 5 ln(N/s) are dropped together, ONE refit, then the exact sequential path continues from there (adaptive threshold again) until its first rejection.
Seeds 9000+ as in auto_Khat.py (same problems, so numbers are paired).   python auto_batch.py [point indices]    SEEDS=30 by default.
"""
import os, sys, pickle, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "imat_accel"))
from imat_accel import *
from imat_accel import cg_support
from post_prune import prune_path
from noise_study import oracle_snr, GAP_OK
from auto_prune import BASE
from auto_F_grid import SC, LEVELS
from auto_Khat import pick_adaptive, PTS, A

SEEDS = int(os.environ.get("SEEDS", 30))


def batch_then_exact(prob, c, tol=1e-9, ncg=80, fmax=60.0, batch=True):
    """Returns (c_pruned, n_batch_dropped, n_exact_dropped).  Pairs are counted in prob.pairs (cumulative, like prune_path)."""
    N = prob.N; idx = np.flatnonzero(c)
    if len(idx) < 2: return c, 0, 0
    b = prob.At(prob.y); yy = float(prob.y @ prob.y)

    def fit(idx, x):
        bS = b[idx]; r = bS - prob.Fmv(idx, x)
        x, r, _ = cg_support(prob, idx, x, r, None, tol, ncg, max(np.linalg.norm(bS), 1e-300))
        return x, float(yy - x @ bS - x @ r)

    x, rss = fit(idx, c[idx].copy()); nb = 0
    if batch:
        s = len(idx); sig2 = rss / max(prob.m - s, 1); phat = prob.m / N
        drop = (phat * x ** 2 / sig2 <= 5.0 * np.log(N / s)) if sig2 > 0 else np.zeros(s, bool)
        if drop.any() and (~drop).sum() >= 1:
            idx, x = idx[~drop], x[~drop]; nb = int(drop.sum()); x, rss = fit(idx, x)
    ne = 0
    while len(idx) > 1:
        thr = 5.0 * np.log(N / len(idx)); j = int(np.argmin(np.abs(x))); keep = np.arange(len(idx)) != j
        idx2, x2 = idx[keep], x[keep]; sig2 = rss / max(prob.m - len(idx), 1)
        x2, rss2 = fit(idx2, x2); F = (rss2 - rss) / sig2 if sig2 > 0 else np.inf
        if F > min(thr, fmax): break                   # rejected removal: it was fitted (counted), but not kept
        idx, x, rss = idx2, x2, rss2; ne += 1
    out = np.zeros(N); out[idx] = x
    return out, nb, ne


def one_point(N, K):
    rec = {r: dict(ok=[], pairs=[], size=[], nb=[], ne=[]) for r in ("sequential", "batch+exact", "no prune")}
    for sc in SC:
        for L in LEVELS:
            for i in range(SEEDS):
                kw = dict(N=N, K=K, amp="flat", noise_snr_db=L, seed=9000 + i, **SC[sc])
                pr = make_problem(**kw); orc = oracle_snr(pr)
                with np.errstate(all="ignore"): R = run(pr, maxit=150, stop_rel=0.01, nu=1.0, **BASE)
                st = bool(R.info["stopped"]); p_stop = R.info["stop_pairs"]
                def put(rule, c2, pp, nb=0, ne=0):
                    f2 = pr.snr(c2); f2 = f2 if np.isfinite(f2) else -50.0
                    d = rec[rule]; d["ok"].append(st and orc - f2 <= GAP_OK); d["pairs"].append(pp); d["size"].append(int(np.count_nonzero(c2))); d["nb"].append(nb); d["ne"].append(ne)
                put("no prune", R.c, p_stop)
                with np.errstate(all="ignore"): steps = prune_path(pr, R.c, fmax=60)
                if not steps: c2, pp, k = R.c, p_stop, 0
                else: c2, pp, k = pick_adaptive(steps, N)
                put("sequential", c2, pp, 0, k)
                pr2 = make_problem(**kw)                                              # fresh problem: its own pair counter
                with np.errstate(all="ignore"): R2 = run(pr2, maxit=150, stop_rel=0.01, nu=1.0, **BASE)
                with np.errstate(all="ignore"): c3, nb, ne = batch_then_exact(pr2, R2.c)
                put("batch+exact", c3, pr2.pairs if np.count_nonzero(R2.c) >= 2 else p_stop, nb, ne)
    return rec


if __name__ == "__main__":
    sel = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else range(len(PTS)); out = {}
    print(f"{'N':>5s} {'K':>4s} | {'succ seq':>8s} {'succ b+e':>8s} | {'pairs seq':>9s} {'pairs b+e':>9s} | {'batch drop':>10s} {'exact drop':>10s}", flush=True)
    for ip in sel:
        N, K = PTS[ip]; rec = one_point(N, K); out[(N, K)] = rec
        s, b = rec["sequential"], rec["batch+exact"]
        print(f"{N:5d} {K:4d} | {np.mean(s['ok']):8.3f} {np.mean(b['ok']):8.3f} | {np.median(s['pairs']):9.1f} {np.median(b['pairs']):9.1f} | {np.mean(b['nb']):10.2f} {np.mean(b['ne']):10.2f}", flush=True)
    if os.environ.get("AP_OUT"): pickle.dump(out, open(os.environ["AP_OUT"], "wb"))
