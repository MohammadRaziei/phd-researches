"""Fully continuous order control, no counter and no sigmoid.  python exp_ramp.py <select|final names...>
q = clip((1 + w - rho)/w, 0, 1) with rho = ||r_i|| / ||r_{i-1}||  (1 when the residual shrinks, 0 when it grows by w or more)
theta <- theta + kappa (q - theta);  eta <- min(1, eta (0.5 + 0.7 q));  beta = theta beta2(s) * gate(s),  gamma = (1 + beta) gamma1(s)."""
import sys, json, numpy as np
from core import make_problem
from imat_r import richardson_step
import exp_fade as F
import exp_soft as S

# name -> (w, kappa, width of the s gate in units of p, 0 = hard)
V = {"ramp w.02 k.25": (0.02, 0.25, 0), "ramp w.1 k.25": (0.1, 0.25, 0), "ramp w.3 k.25": (0.3, 0.25, 0), "ramp w.1 k.5": (0.1, 0.5, 0),
     "ramp w.1 k.1": (0.1, 0.1, 0), "ramp w.1 k.25 gate": (0.1, 0.25, 0.1)}


def run(pr, name, alpha, maxit, target=None):
    if name not in V: return _base(pr, name, alpha, maxit, target)
    w, kap, ws = V[name]
    c = prev = np.zeros(pr.N); T0 = None; eta = 1.0; th = 0.0; rold = None; hist = []; p = pr.p
    for i in range(1, maxit + 1):
        g, r = pr.grad(c); s = np.count_nonzero(c) / pr.N; rn = np.linalg.norm(r)
        q = 1.0 if not rold else float(np.clip((1 + w - rn / rold) / w, 0, 1)); rold = rn
        eta = min(1.0, eta * (0.5 + 0.7 * q)); th += kap * (q - th)
        gate = float(np.clip((0.8 * p - s) / (ws * p), 0, 1)) if ws else float(s < 0.8 * p)
        s2 = min(s, 0.8 * p); beta = th * gate * s2 * (1 - p) / (p * (1 - s2))
        u = c + eta * (1 + beta) * richardson_step(p, s) * g + beta * (c - prev)
        if not np.abs(u).max() < 1e100: break
        if T0 is None: T0 = 0.9 * np.abs(u).max()
        prev, c = c, np.where(np.abs(u) > T0 * np.exp(-alpha * (i - 1)), u, 0.0)
        hist.append(pr.snr(c))
        if target is not None and hist[-1] >= target: break
    return hist


_base = S.run
S.run = run
S.V = {**S.V, **V}


def select():
    for name in ["VO", *V]:
        per, one, a, _ = S.evaluate(name, S.TUNE); x, y = F.score(per), F.score(one)
        print(f"{name:20s} per-scen {x[0]:.3f} {x[1]:.2f} | one-alpha({a}) {y[0]:.3f} {y[1]:.1f}", flush=True)


def final(*names):
    out = {}
    for name in names:
        per, one, a, _ = S.evaluate(name, list(range(93000, 93040)))
        im = [S.image(name, p) for p in (0.5, 0.3)]; x, y = F.score(per), F.score(one); out[name] = dict(per=per, one=one, alpha=a, image=im)
        print(f"{name:20s} per-scen {x[0]:.3f} {x[1]:.2f} | one-alpha({a}) {y[0]:.3f} {y[1]:.1f} | image {im[0]:.2f} {im[1]:.2f}")
        print("     " + " ".join(f"{k.split()[0]} {v[1]:.1f}({v[0]:.0%})" for k, v in per.items()), flush=True)
    json.dump(out, open("results/ramp_final.json", "w"))


if __name__ == "__main__":
    {"select": select, "final": final}[sys.argv[1]](*sys.argv[2:])
