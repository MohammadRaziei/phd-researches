"""Improvements of the ramp control.  python exp_ramp2.py <check|select|final names...>
base   : ramp, w=0.1, kappa=0.5 (exp_ramp.py)
nl     : nonlinear q = exp(-max(0, rho-1)/w)
ema    : rho smoothed, rho_s = 0.5 rho + 0.5 rho_prev
nl+ema : both
and2   : data-driven Anderson depth 2: (b1, b2) minimise ||r - b1 A m1 - b2 A m2||, A m1 = r_{i-2}-r_{i-1}, A m2 = r_{i-3}-r_{i-2}; scaled by theta
blend  : beta = theta (beta_theory + beta_data) / 2  (data beta = depth-1 Anderson)
Explicit dispatch: names not in V2 go to the previous solver."""
import sys, json, numpy as np
from imat_r import richardson_step
import exp_fade as F
import exp_soft as S
import exp_ramp as R

V2 = {"base": (0, 0, "none"), "nl": (1, 0, "none"), "ema": (0, 1, "none"), "nl+ema": (1, 1, "none"), "and2": (0, 0, "and2"), "blend": (0, 0, "blend"), "nl+and2": (1, 0, "and2")}
_base = R.run if hasattr(R, "run") else S.run


def run(pr, name, alpha, maxit, target=None):
    if name not in V2: return _base(pr, name, alpha, maxit, target)
    nl, ema, mode = V2[name]; w, kap = (0.05 if nl else 0.1), 0.5
    c = prev = prev2 = np.zeros(pr.N); T0 = None; eta = 1.0; th = 0.0; rold = None; rbar = None; r_prev = r_prev2 = None; hist = []; p = pr.p
    for i in range(1, maxit + 1):
        g, r = pr.grad(c); s = np.count_nonzero(c) / pr.N; rn = np.linalg.norm(r)
        rho = None if not rold else rn / rold; rold = rn
        if rho is not None and ema: rbar = rho if rbar is None else 0.5 * rho + 0.5 * rbar; rho = rbar
        if rho is None: q = 1.0
        elif nl: q = float(np.exp(-max(0.0, rho - 1) / w))
        else: q = float(np.clip((1 + w - rho) / w, 0, 1))
        eta = min(1.0, eta * (0.5 + 0.7 * q)); th += kap * (q - th)
        gate = float(s < 0.8 * p); s2 = min(s, 0.8 * p); b_th = s2 * (1 - p) / (p * (1 - s2))
        cx, rx, beta = c, r, 0.0
        m1 = c - prev
        if mode in ("none", "blend") and r_prev is not None:
            beta = th * gate * b_th
            if mode == "blend":
                Am = r_prev - r; d = Am @ Am; bd = min(0.99, max(0.0, (r @ Am) / d)) if d > 0 else 0.0
                beta = th * gate * (b_th + bd) / 2
            cx, rx = c + beta * m1, (r - beta * (r_prev - r)) if mode == "blend" else r
            if mode == "none": rx = None
        elif mode == "and2" and r_prev2 is not None:
            Am1, Am2 = r_prev - r, r_prev2 - r_prev; M = np.stack([Am1, Am2], 1)
            b = np.linalg.lstsq(M, r, rcond=None)[0]; b = np.array([np.clip(b[0], 0, 0.99), np.clip(b[1], -0.5, 0.5)]) * th * gate
            cx, rx = c + b[0] * m1 + b[1] * (prev - prev2), r - M @ b
        if mode == "none" or rx is None:
            u = c + eta * (1 + beta) * richardson_step(p, s) * g + beta * m1
        else:
            u = cx + eta * richardson_step(p, s) * pr.At(rx)
        r_prev2, r_prev = r_prev, r
        if not np.abs(u).max() < 1e100: break
        if T0 is None: T0 = 0.9 * np.abs(u).max()
        prev2, prev, c = prev, c, np.where(np.abs(u) > T0 * np.exp(-alpha * (i - 1)), u, 0.0)
        hist.append(pr.snr(c))
        if target is not None and hist[-1] >= target: break
    return hist


S.run = run


def check():
    pr = F.Img(0.5, 1); a = run(pr, "base", 0.2, 30); pr = F.Img(0.5, 1); b = R.run(pr, "ramp w.1 k.5", 0.2, 30)
    print("base == ramp w.1 k.5:", max(abs(x - y) for x, y in zip(a, b)) < 1e-9)


def select(*names):
    for name in (names or ["base", *[k for k in V2 if k != "base"]]):
        per, one, a, _ = S.evaluate(name, S.TUNE); x = F.score(per)
        print(f"{name:10s} per-scen {x[0]:.3f} {x[1]:.2f}", flush=True)


def final(*names):
    out = {}
    for name in names:
        per, one, a, _ = S.evaluate(name, list(range(93000, 93040)))
        im = [S.image(name, p) for p in (0.5, 0.3)]; x = F.score(per); out[name] = dict(per=per, image=im)
        print(f"{name:10s} per-scen {x[0]:.3f} {x[1]:.2f} | image {im[0]:.2f} {im[1]:.2f}")
        print("     " + " ".join(f"{k.split()[0]} {v[1]:.1f}({v[0]:.0%})" for k, v in per.items()), flush=True)
    json.dump(out, open("results/ramp2_final.json", "w"))


if __name__ == "__main__":
    {"check": check, "select": select, "final": final}[sys.argv[1]](*sys.argv[2:])
