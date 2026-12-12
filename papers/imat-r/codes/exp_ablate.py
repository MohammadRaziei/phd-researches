"""Which soft piece of the ramp control hurts the image?  Swap the two parts of VO one at a time.
eta: 'hard' (halve when ||r|| grows) | 'ramp' (eta <- min(1, eta (0.5 + 0.7 q))).   theta: 'count' (1 after more than 3 good iterations) | 'ramp' (theta <- theta + 0.25 (q - theta)).
python exp_ablate.py"""
import sys, numpy as np
from imat_r import richardson_step
import exp_fade as F
import exp_soft as S
import exp_ramp as R

V = {"eta hard, theta count (=VO)": ("hard", "count"), "eta ramp, theta count": ("ramp", "count"),
     "eta hard, theta ramp": ("hard", "ramp"), "eta ramp, theta ramp": ("ramp", "ramp")}


def run(pr, name, alpha, maxit, target=None):
    if name not in V: return _base(pr, name, alpha, maxit, target)
    em, tm = V[name]; w = 0.1
    c = prev = np.zeros(pr.N); T0 = None; eta = 1.0; th = 0.0; n = 0; rold = None; hist = []; p = pr.p
    for i in range(1, maxit + 1):
        g, r = pr.grad(c); s = np.count_nonzero(c) / pr.N; rn = np.linalg.norm(r)
        q = 1.0 if not rold else float(np.clip((1 + w - rn / rold) / w, 0, 1)); bad = bool(rold) and rn > rold; rold = rn
        eta = (0.5 * eta if bad else min(1.0, 1.2 * eta)) if em == "hard" else min(1.0, eta * (0.5 + 0.7 * q))
        n = 0 if bad else n + 1
        th = float(n > 3) if tm == "count" else th + 0.25 * (q - th)
        s2 = min(s, 0.8 * p); beta = th * float(s < 0.8 * p) * s2 * (1 - p) / (p * (1 - s2))
        u = c + eta * (1 + beta) * richardson_step(p, s) * g + beta * (c - prev)
        if not np.abs(u).max() < 1e100: break
        if T0 is None: T0 = 0.9 * np.abs(u).max()
        prev, c = c, np.where(np.abs(u) > T0 * np.exp(-alpha * (i - 1)), u, 0.0)
        hist.append(pr.snr(c))
        if target is not None and hist[-1] >= target: break
    return hist


_base = S.run
S.run = run
S.V = {**S.V, **{k: None for k in V}}

if __name__ == "__main__":
    for name in V:
        per, one, a, _ = S.evaluate(name, S.TUNE); x = F.score(per)
        print(f"{name:30s} sparse per-scen {x[0]:.3f} {x[1]:.2f} | image {S.image(name, 0.5):.2f} {S.image(name, 0.3):.2f}", flush=True)
