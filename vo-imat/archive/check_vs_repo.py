"""Check the article's vo_imat (vo_imat.py) on the scenarios and pair-counting protocol of papers/imat-r/codes.

    cd papers/imat-r/codes && PYTHONPATH=.:../../../vo-imat/codes python3 ../../../vo-imat/codes/check_vs_repo.py all   # 9 scenarios, 60 seeds
    cd papers/imat-r/codes && PYTHONPATH=.:../../../vo-imat/codes python3 ../../../vo-imat/codes/check_vs_repo.py x2    # hardest scenario, 200 seeds

Success = SNR reaches the scenario target within MAXIT transform pairs (oracle stop).  One iteration of every method here costs one pair.
alpha is tuned per method and scenario on the TUNE seeds of the repo; the reported seeds are fresh.  Noise-free, DCT, 1-D only.
Methods: imat (constant step 1), vo-hard, vo (the article's continuous method) from vo_imat.py;
         1/p+safe and HB+safe from exp_accel.solve (a residual safeguard on a closed-form step, no theta / kappa ramps).
"""
import sys, numpy as np
from scipy.stats import binomtest
import exp_accel as X, exp_fade as F
from core import make_problem
from scenarios import TUNE
from vo_imat import vo_imat

MAXIT = 200


def run_article(kw, tgt, method, alpha, seed):
    pr = make_problem(seed=seed, **kw); seen = []
    def A(c):
        seen.append(pr.snr(c)); return pr.mask * pr._syn(pr.d * c)      # uncounted; the pair count is the iteration index
    def AH(r):
        return pr.d * pr._ana(pr.mask * r)
    with np.errstate(all="ignore"):
        c = vo_imat(pr.y, A, AH, pr.p, alpha, MAXIT, method=method)
    seen.append(pr.snr(c))                                               # seen[k] = SNR after k iterations
    hit = [k for k in range(1, len(seen)) if seen[k] >= tgt]
    return (hit[0] if hit else None)


def run_safe(kw, tgt, rule, alpha, seed):
    h, pairs = X.solve(make_problem(seed=seed, **kw), rule, alpha, True, maxit=MAXIT, target=tgt)
    return (int(pairs) if h and h[-1] >= tgt else None)


def runner(m):
    if m in ("imat", "vo-hard", "vo"): return lambda kw, t, al, sd: run_article(kw, t, m, al, sd)
    rule = m.split("+")[0]; return lambda kw, t, al, sd: run_safe(kw, t, rule, al, sd)


def tuned_alpha(m, kw, tgt):
    f = runner(m); best = None
    for al in F.A:
        v = [f(kw, tgt, al, sd) for sd in TUNE]
        key = (-np.mean([x is not None for x in v]), np.mean([x if x is not None else MAXIT for x in v]))
        if best is None or key < best[0]: best = (key, al)
    return best[1]


def evaluate(m, kw, tgt, seeds):
    al = tuned_alpha(m, kw, tgt); f = runner(m)
    r = [f(kw, tgt, al, sd) for sd in seeds]
    return al, r


def cell(r):
    ok = [x for x in r if x is not None]
    return f"{100 * len(ok) / len(r):3.0f}%/{(np.median(ok) if ok else float('nan')):5.1f}"


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    M = ["imat", "vo-hard", "vo", "1/p+safe", "HB+safe"]
    if mode == "x2":
        sc = "X2 dense K=80 p=0.3"; kw, tgt = F.ALL[sc]; seeds = list(range(96000, 96200)); R = {}
        for m in M:
            al, R[m] = evaluate(m, kw, tgt, seeds); ok = [x for x in R[m] if x is not None]
            p = len(ok) / len(seeds); se = np.sqrt(p * (1 - p) / len(seeds))
            print(f"{m:9s} alpha={al:<5} success {100*p:5.1f}% (+-{196*se:.1f}, 95% CI)  median pairs of successes {np.median(ok) if ok else float('nan'):.1f}")
        a = np.array([x is not None for x in R["vo"]]); b = np.array([x is not None for x in R["vo-hard"]])
        w, l = int((a & ~b).sum()), int((~a & b).sum())
        print(f"paired vo vs vo-hard: vo only {w}, vo-hard only {l}; exact sign test p = {binomtest(w, w + l, 0.5).pvalue:.3f}" if w + l else "no discordant seeds")
    else:
        seeds = list(range(95000, 95060)); tot = {m: [0, []] for m in M}
        print(f"{'scenario':26s}" + "".join(f"{m:>13s}" for m in M) + "   (success% / median pairs of successes)")
        for sc, (kw, tgt) in F.ALL.items():
            row = []
            for m in M:
                al, r = evaluate(m, kw, tgt, seeds); ok = [x for x in r if x is not None]
                tot[m][0] += len(ok); tot[m][1] += ok; row.append(cell(r).rjust(13))
            print(f"{sc:26s}" + "".join(row), flush=True)
        n = len(seeds) * len(F.ALL)
        print(f"{'ALL':26s}" + "".join(f"{100 * tot[m][0] / n:3.0f}%/{np.median(tot[m][1]):5.1f}".rjust(13) for m in M))
