"""Continuous order: beta = theta*beta2, gamma = (1+beta)/(p+s-2ps).  python exp_theta.py <select [names]|final name>
theta = f(n), n = iterations since ||r|| last grew (n = 0 gives first order).  Compared with VO (the if-based rule, 'auto' in exp_fade)."""
import sys, json, numpy as np
import exp_fade as F
from scenarios import TUNE
from core import make_problem

_base = F.solve
# theta as a function of n = number of consecutive iterations without residual growth
KAPPA = {"theta 1/8": lambda n: 1 - 0.875 ** n, "theta 1/4": lambda n: 1 - 0.75 ** n, "theta 1/2": lambda n: 1 - 0.5 ** n,
         "hill c4": lambda n: n ** 4 / (n ** 4 + 4.0 ** 4), "hill c6": lambda n: n ** 4 / (n ** 4 + 6.0 ** 4),
         "hill8 c4": lambda n: n ** 8 / (n ** 8 + 4.0 ** 8)}
FRESH = list(range(80000, 80020))


def solve(pr, kind, alpha, maxit=300, target=None):
    if kind not in KAPPA: return _base(pr, kind, alpha, maxit, target)
    f = KAPPA[kind]; n = 0; c = np.zeros(pr.N); prev = c; T0 = None; eta = 1.0; rold = np.inf; hist = []; p = pr.p
    for i in range(1, maxit + 1):
        g, r = pr.grad(c); s = np.count_nonzero(c) / pr.N; rn = np.linalg.norm(r)
        bad = rn > rold; rold = rn
        eta = 0.5 * eta if bad else min(1.0, 1.2 * eta)
        n = 0 if bad else n + 1; th = f(n)
        s2 = min(s, 0.8 * p); beta = th * s2 * (1 - p) / (p * (1 - s2))
        s1 = min(s, 0.95); gamma = (1 + beta) / (p + s1 - 2 * p * s1)
        u = c + eta * gamma * g + beta * (c - prev)
        if not np.isfinite(u).all() or np.abs(u).max() > 1e100: break
        if T0 is None: T0 = 0.9 * np.abs(u).max()
        prev, c = c, np.where(np.abs(u) > T0 * np.exp(-alpha * (i - 1)), u, 0.0)
        hist.append(pr.snr(c))
        if target is not None and hist[-1] >= target: break
    return hist, pr.pairs


F.solve = solve


def per_scenario(kind, seeds):
    """alpha tuned per scenario on TUNE; returns (success, mean pairs with failures = 300)."""
    tab = {al: F.sparse(kind, al, TUNE) for al in F.A}
    best = {sn: min(F.A, key=lambda al: (-tab[al][sn][0], tab[al][sn][1])) for sn in F.ALL}
    ev = {al: F.sparse(kind, al, seeds) for al in set(best.values())}
    return {sn: ev[best[sn]][sn] for sn in F.ALL}


def select(*_):
    for kind in (sys.argv[2:] or ["auto", *KAPPA]):
        al = F.universal(kind)
        a, b = F.score(F.sparse(kind, al, TUNE)), F.score(per_scenario(kind, TUNE))
        print(f"{kind:10s} one-alpha({al}): {a[0]:.3f} {a[1]:.1f} | per-scenario: {b[0]:.3f} {b[1]:.1f}", flush=True)


def final(kappa_name):
    out = {}
    for kind in ["auto", kappa_name]:
        al = F.universal(kind); one = F.sparse(kind, al, FRESH); per = per_scenario(kind, FRESH)
        im = {p: F.psnr(kind, F.image_alpha(kind, p), p, range(90000, 90005)) for p in (0.5, 0.3)}
        out[kind] = dict(alpha=al, one=one, per=per, image=im)
        for name, d in (("one-alpha", one), ("per-scen", per)):
            s = F.score(d)
            print(f"{kind:10s} {name:9s} success {s[0]:.3f} gmean {s[1]:.1f} | " + " ".join(f"{k.split()[0]} {v[1]:.1f}({v[0]:.0%})" for k, v in d.items()))
        print(kind, "image", {p: round(v, 2) for p, v in im.items()}, flush=True)
    json.dump(out, open("results/theta_final.json", "w"))


if __name__ == "__main__":
    {"select": select, "final": final}[sys.argv[1]](*sys.argv[2:])
