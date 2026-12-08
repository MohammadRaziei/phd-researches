"""Experiment (not part of the paper): where does the pruning cost go, and does iterating the batch step replace the exact step?
Uses rescue_core / prune constants unchanged.  Variants, all started from the SAME stopped iterate of rescue_core:
  base      : prune() as in the paper (batch once + exact backward steps)
  itb       : batch step repeated until nothing is dropped (max 10 rounds), no exact step
  itb+exact : itb, then the unchanged exact backward step
Usage: python3 exp_inloop.py <scenario index 0..5> <first seed> <n seeds>   -> results/inloop_<idx>.json
Seeds for the first run: 95000+ (not used by any other experiment listed in the README)."""
import sys, json, time, os, numpy as np
from scenarios import SCEN, GAP_OK
from core import make_problem, oracle_snr, cg_support
from rescue import rescue_core, prune

SC6 = [s for s in SCEN if "compressible" not in s]
LEVELS = [40, 20, 10]
A = 5.0; TOL = 1e-9; NCG = 80; FMAX = 60.0


def make_fit(pr):
    b = pr.At(pr.y); yy = float(pr.y @ pr.y)
    def fit(idx, x):
        bS = b[idx]; r = bS - pr.Fmv(idx, x)
        x, r, _ = cg_support(pr, idx, x, r, TOL, NCG, max(np.linalg.norm(bS), 1e-300))
        return x, float(yy - x @ bS - x @ r)
    return fit


def iter_batch(pr, c, maxround=10):
    N, m = pr.N, pr.m; fit = make_fit(pr)
    idx = np.flatnonzero(c); x, rss = fit(idx, c[idx].copy()); nb = 0; rounds = 0
    for _ in range(maxround):
        s = len(idx); sig2 = rss / max(m - s, 1)
        if sig2 <= 0: break
        drop = m / N * x ** 2 / sig2 <= A * np.log(N / s)
        if not drop.any() or drop.all(): break
        idx, x = idx[~drop], x[~drop]; nb += int(drop.sum()); rounds += 1; x, rss = fit(idx, x)
    return idx, x, rss, nb, rounds, fit


def exact_step(pr, idx, x, rss, fit):
    N, m = pr.N, pr.m; ne = 0
    while len(idx) > 1:
        thr = A * np.log(N / len(idx)); j = int(np.argmin(np.abs(x))); keep = np.arange(len(idx)) != j
        idx2, x2 = idx[keep], x[keep]; sig2 = rss / max(m - len(idx), 1)
        x2, rss2 = fit(idx2, x2); F = (rss2 - rss) / sig2 if sig2 > 0 else np.inf
        if F > min(thr, FMAX): break
        idx, x, rss = idx2, x2, rss2; ne += 1
    return idx, x, ne


def row(pr, c, orc, stopped, pairs, t, true_supp, **kw):
    f = pr.snr(c); f = f if np.isfinite(f) else -50.0; g = orc - f
    S = set(np.flatnonzero(c).tolist())
    return dict(ok=bool(stopped and g <= GAP_OK), gap=float(g), pairs=float(pairs), time=float(t), s=len(S),
                false=len(S - true_supp), missed=len(true_supp - S), **kw)


def one(kw, L, seed):
    pr = make_problem(noise_snr_db=L, seed=seed, **kw); orc = oracle_snr(pr); true_supp = set(np.flatnonzero(pr.c_true).tolist())
    with np.errstate(all="ignore"):
        t0 = time.perf_counter(); R = rescue_core(pr, nu=1.0, tol=0.01, maxit=150, track=False); tcore = time.perf_counter() - t0
        stopped = bool(R.info["stopped"]); p0 = R.info["stop_pairs"]; c0 = R.c.copy(); out = {}
        sig_c = pr.sigma / np.sqrt(pr.p) if pr.sigma > 0 else np.nan
        S0 = np.flatnonzero(c0); fals = [abs(c0[j]) / sig_c for j in S0 if j not in true_supp]
        out["core"] = row(pr, c0, orc, stopped, p0, tcore, true_supp, false_mag_over_sigc=(float(np.median(fals)) if fals else None))
        if np.count_nonzero(c0) < 2:
            for v in ("base", "itb", "itb+exact"): out[v] = dict(out["core"]); 
            return out
        pr.pairs = p0; t0 = time.perf_counter(); cb, nb, ne = prune(pr, c0, a=A); out["base"] = row(pr, cb, orc, stopped, pr.pairs, time.perf_counter() - t0, true_supp, nb=nb, ne=ne)
        pr.pairs = p0; t0 = time.perf_counter(); idx, x, rss, nb, rounds, fit = iter_batch(pr, c0); c1 = np.zeros(pr.N); c1[idx] = x
        out["itb"] = row(pr, c1, orc, stopped, pr.pairs, time.perf_counter() - t0, true_supp, nb=nb, rounds=rounds)
        t0 = time.perf_counter(); idx, x, ne = exact_step(pr, idx, x, rss, fit); c2 = np.zeros(pr.N); c2[idx] = x
        out["itb+exact"] = row(pr, c2, orc, stopped, pr.pairs, out["itb"]["time"] + time.perf_counter() - t0, true_supp, nb=nb, ne=ne, rounds=rounds)
    return out


if __name__ == "__main__":
    si, s0, ns = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); sn = SC6[si]; kw = SCEN[sn][0]; res = {}
    for L in LEVELS:
        res[str(L)] = [one(kw, L, s) for s in range(s0, s0 + ns)]
    os.makedirs("results", exist_ok=True); json.dump(dict(scenario=sn, seeds=[s0, s0 + ns - 1], res=res), open(f"results/inloop_{si}.json", "w"))
    print(sn, "done")
