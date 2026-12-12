"""VO with its three hard switches softened by sigmoids; all widths = 0 gives exactly VO.  python exp_soft.py <select|final name>
w_n: width of the switch n>3 | w_s: width of s<0.8p (in units of p) | tau: width of the residual test ||r_i||/||r_{i-1}|| <= 1"""
import sys, json, numpy as np
from scenarios import TUNE
from core import make_problem
from imat_r import richardson_step
import exp_fade as F
import bench_all as B

# name -> (w_n, w_s, tau)
V = {"VO": (0, 0, 0), "soft n .5": (0.5, 0, 0), "soft n 1.5": (1.5, 0, 0), "soft s": (0, 0.05, 0),
     "soft r .005": (0, 0, 0.005), "soft r .02": (0, 0, 0.02), "soft all small": (0.5, 0.05, 0.005), "soft all": (1.5, 0.1, 0.02)}


def sig(x): return 1 / (1 + np.exp(-np.clip(x, -50, 50)))


def run(pr, name, alpha, maxit, target=None):
    wn, ws, tau = V[name]
    c = prev = np.zeros(pr.N); T0 = None; eta = 1.0; n = 0.0; rold = None; hist = []; p = pr.p
    for i in range(1, maxit + 1):
        g, r = pr.grad(c); s = np.count_nonzero(c) / pr.N; rn = np.linalg.norm(r)
        if rold is None or rold == 0: w = 1.0
        elif tau: w = sig((1 - rn / rold) / tau + 2)       # +2: an unchanged residual still counts as mostly good
        else: w = float(rn <= rold)
        rold = rn
        eta = w * min(1.0, 1.2 * eta) + (1 - w) * 0.5 * eta
        n = w * (n + 1)
        th = sig((n - 3.5) / wn) if wn else float(n > 3.5 if tau else n > 3)
        th *= sig((0.8 * p - s) / (ws * p)) if ws else float(s < 0.8 * p)
        s2 = min(s, 0.8 * p); beta = th * s2 * (1 - p) / (p * (1 - s2))
        u = c + eta * (1 + beta) * richardson_step(p, s) * g + beta * (c - prev)
        if not np.abs(u).max() < 1e100: break
        if T0 is None: T0 = 0.9 * np.abs(u).max()
        prev, c = c, np.where(np.abs(u) > T0 * np.exp(-alpha * (i - 1)), u, 0.0)
        hist.append(pr.snr(c))
        if target is not None and hist[-1] >= target: break
    return hist


def table(name, al, seeds):
    out = {}
    for sn, (kw, t) in F.ALL.items():
        v = []
        for sd in seeds:
            pr = make_problem(seed=sd, **kw)
            with np.errstate(all="ignore"): h = run(pr, name, al, 300, t)
            v.append((bool(h and h[-1] >= t), pr.pairs))
        out[sn] = (float(np.mean([a for a, _ in v])), float(np.mean([q if a else 300 for a, q in v])))
    return out


def evaluate(name, seeds):
    tune = {al: table(name, al, TUNE) for al in F.A}
    best = {sn: min(F.A, key=lambda al: (-tune[al][sn][0], tune[al][sn][1])) for sn in F.ALL}
    one = min(F.A, key=lambda al: (lambda s: (-s[0], s[1]))(F.score(tune[al])))
    ev = {al: (tune[al] if seeds is TUNE else table(name, al, seeds)) for al in {*best.values(), one}}
    return {sn: ev[best[sn]][sn] for sn in F.ALL}, ev[one], one, best


def image(name, p):
    def psnr(al, seeds):
        v = []
        for sd in seeds:
            pr = F.Img(p, sd); h = run(pr, name, al, 60)
            v.append(-10 * np.log10(np.sum(pr.c_true ** 2) / pr.N) + h[-1])
        return float(np.mean(v))
    return psnr(max(F.A, key=lambda a: psnr(a, (100, 101, 102))), range(94000, 94005))


def select():
    for name in V:
        per, one, a, _ = evaluate(name, TUNE); x, y = F.score(per), F.score(one)
        print(f"{name:15s} per-scen {x[0]:.3f} {x[1]:.2f} | one-alpha({a}) {y[0]:.3f} {y[1]:.1f}", flush=True)


def final(*names):
    out = {}
    for name in names:
        per, one, a, best = evaluate(name, list(range(93000, 93040)))
        im = [image(name, p) for p in (0.5, 0.3)]
        x, y = F.score(per), F.score(one); out[name] = dict(per=per, one=one, alpha=a, image=im)
        print(f"{name:15s} per-scen {x[0]:.3f} {x[1]:.2f} | one-alpha({a}) {y[0]:.3f} {y[1]:.1f} | image {im[0]:.2f} {im[1]:.2f}")
        print("     " + " ".join(f"{k.split()[0]} {v[1]:.1f}({v[0]:.0%})" for k, v in per.items()), flush=True)
    json.dump(out, open("results/soft_final.json", "w"))


if __name__ == "__main__":
    {"select": select, "final": final}[sys.argv[1]](*sys.argv[2:])
