"""Data-driven momentum: beta = <r, A m> / ||A m||^2 with m = c_{i-1}-c_{i-2}, A m = r_{i-2}-r_{i-1} (no extra transform).
python exp_dd.py <select|final variant|image variant>.  Variants are selected on TUNE seeds; same protocol as bench_all.py."""
import sys, json, time, numpy as np
from scenarios import TUNE
from core import make_problem
from imat_r import richardson_step
import exp_fade as F
import bench_all as B

# name -> (gain: gamma = g1*(1+beta) instead of g1, safeguard: halve the step when ||r|| grows, upper bound of beta)
VARIANTS = {"dd": (False, False, 0.99), "dd+safe": (False, True, 0.99), "dd gain": (True, False, 0.99),
            "dd gain+safe": (True, True, 0.99), "dd+safe b<.7": (False, True, 0.7)}
_base = B.run


def run(pr, m, alpha, maxit, target=None, snr=True):
    if m not in VARIANTS: return _base(pr, m, alpha, maxit, target, snr)
    gain, safe, bmax = VARIANTS[m]
    c = prev = np.zeros(pr.N); r_prev = None; T0 = None; eta = 1.0; rold = np.inf; hist = []; p = pr.p
    for i in range(1, maxit + 1):
        r = pr.y - pr.A(c); beta = 0.0
        if r_prev is not None:
            Am = r_prev - r; d = Am @ Am
            if d > 0: beta = min(bmax, max(0.0, (r @ Am) / d))
        if safe:
            rn = np.linalg.norm(r); eta = 0.5 * eta if rn > rold else min(1.0, 1.2 * eta); rold = rn
        mom = c - prev
        if beta: cx, rx = c + beta * mom, r - beta * Am
        else: cx, rx = c, r
        gamma = richardson_step(p, np.count_nonzero(c) / pr.N) * (1 + beta if gain else 1)
        u = cx + eta * gamma * pr.At(rx)
        r_prev = r
        if not np.abs(u).max() < 1e100: break
        if T0 is None: T0 = 0.9 * np.abs(u).max()
        prev, c = c, np.where(np.abs(u) > T0 * np.exp(-alpha * (i - 1)), u, 0.0)
        if snr:
            hist.append(pr.snr(c))
            if target is not None and hist[-1] >= target: break
    return hist, i


B.run = run


def select():
    for m in ["VO", *VARIANTS]:
        per, one = {}, {}
        for al in F.A:
            one[al] = {}
            for sn, (kw, t) in F.ALL.items():
                v = []
                for sd in TUNE:
                    pr = make_problem(seed=sd, **kw)
                    with np.errstate(all="ignore"): h, _ = run(pr, m, al, 300, t)
                    v.append((bool(h and h[-1] >= t), pr.pairs))
                one[al][sn] = (float(np.mean([a for a, _ in v])), float(np.mean([pp if a else 300 for a, pp in v])))
        per = {sn: min((one[al][sn] for al in F.A), key=lambda x: (-x[0], x[1])) for sn in F.ALL}
        a1 = min(F.A, key=lambda al: (lambda s: (-s[0], s[1]))(F.score(one[al])))
        sp, so = F.score(per), F.score(one[a1])
        print(f"{m:14s} per-scen {sp[0]:.3f} {sp[1]:.1f} | one-alpha({a1}) {so[0]:.3f} {so[1]:.1f}", flush=True)


def final(name):
    B.METHODS = [name]; B.SEEDS = list(range(91000, 91020))
    import builtins
    real = builtins.open
    B.open = lambda path, mode="r": real(path.replace("bench_", "dd_"), mode)
    B.sparse(); B.image()


if __name__ == "__main__":
    {"select": select, "final": final}[sys.argv[1]](*sys.argv[2:])
