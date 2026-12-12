"""Two additions to the adaptive-order method.  python exp_fade.py <select|final>
(1) fade: pull the step towards 1 and the momentum towards 0 as the support density s approaches the sampling density p.
(2) one alpha for all sparse scenarios (instead of one alpha per scenario).
Variants and alpha are selected on TUNE seeds (image seeds 100-102); 'final' uses fresh seeds."""
import sys, json, numpy as np
from scipy.fft import dctn, idctn
from PIL import Image
from scenarios import SCEN, TUNE
from core import make_problem, Problem
from imat_r import richardson_step
import exp_accel as E

ALL = {**SCEN, **E.EXTRA}
A = E.ALPHAS
FRESH = list(range(60000, 60020))
# fade (lo, hi): weight 1 for s/p <= lo, 0 for s/p >= hi, linear in between; None = no fade
VARIANTS = {"auto": None, "fade 0-1": (0.0, 1.0), "fade .1-.5": (0.1, 0.5), "fade .25-.6": (0.25, 0.6), "fade .05-.3": (0.05, 0.3)}


def solve(pr, kind, alpha, maxit=300, target=None):
    """kind: float | 'R+safe' | 'R2+safe' | a key of VARIANTS."""
    if not (kind in VARIANTS):
        rule, safe = {"R+safe": ("R", True), "R2+safe": ("HB", True)}.get(kind, (kind, False))
        return E.solve(pr, rule, alpha, safe, maxit, target)
    fade = VARIANTS[kind]
    c = np.zeros(pr.N); prev = c; T0 = None; scale = 1.0; rold = np.inf; good = 0; hist = []; p = pr.p
    for k in range(1, maxit + 1):
        g, r = pr.grad(c); s = np.count_nonzero(c) / pr.N; rn = np.linalg.norm(r)
        bad = rn > rold; scale = 0.5 * scale if bad else min(1.0, 1.2 * scale); rold = rn
        good = 0 if bad else good + 1
        if good > 3 and s < 0.8 * p: step = 1 / (p * (1 - s)); beta = s * (1 - p) / (p * (1 - s))
        else: step = richardson_step(p, s); beta = 0.0
        if fade:
            w = min(1.0, max(0.0, (fade[1] - s / p) / (fade[1] - fade[0])))
            step = 1 + w * (step - 1); beta *= w
        u = c + scale * step * g + beta * (c - prev)
        if not np.isfinite(u).all() or np.abs(u).max() > 1e100: break
        if T0 is None: T0 = 0.9 * np.abs(u).max()
        prev, c = c, np.where(np.abs(u) > T0 * np.exp(-alpha * (k - 1)), u, 0.0)
        hist.append(pr.snr(c))
        if target is not None and hist[-1] >= target: break
    return hist, pr.pairs


def sparse(kind, al, seeds):
    out = {}
    for sn, (kw, t) in ALL.items():
        ok, P = [], []
        for sd in seeds:
            with np.errstate(all="ignore"): h, pairs = solve(make_problem(seed=sd, **kw), kind, al, target=t)
            ok.append(bool(h and h[-1] >= t)); P.append(pairs if ok[-1] else 300.0)
        out[sn] = (float(np.mean(ok)), float(np.mean(P)))     # failures cost the full budget of 300 pairs
    return out


def score(d):
    return float(np.mean([v[0] for v in d.values()])), float(np.exp(np.mean([np.log(v[1]) for v in d.values()])))


def universal(kind):
    """one alpha for all sparse scenarios: highest mean success, then lowest geometric-mean cost (TUNE seeds)."""
    return min(A, key=lambda al: (lambda s: (-s[0], s[1]))(score(sparse(kind, al, TUNE))))


SIDE = 256
_img = np.asarray(Image.open("data/lena.bmp").convert("L"), float) / 255.0
_img = _img.reshape(SIDE, 2, SIDE, 2).mean((1, 3))


class Img(Problem):
    def __init__(self, p, seed):
        N = SIDE * SIDE; self.N = N; self.mask = np.random.default_rng(seed).random(N) < p; self.p = self.mask.mean(); self.d = np.ones(N); self.pairs = 0.0
        self._syn = lambda c: idctn(c.reshape(SIDE, SIDE), norm="ortho").ravel()
        self._ana = lambda x: dctn(x.reshape(SIDE, SIDE), norm="ortho").ravel()
        self.c_true = self._ana(_img.ravel()); self.y = self.mask * _img.ravel()


def psnr(kind, al, p, seeds):
    v = []
    for sd in seeds:
        pr = Img(p, sd)
        with np.errstate(all="ignore"): h, _ = solve(pr, kind, al, maxit=60)
        v.append(-10 * np.log10(np.sum(pr.c_true ** 2) / pr.N) + h[-1] if len(h) == 60 else 0.0)
    return float(np.mean(v))


def image_alpha(kind, p):
    return max(A, key=lambda al: psnr(kind, al, p, (100, 101, 102)))


def select():
    for kind in VARIANTS:
        al = universal(kind); s = score(sparse(kind, al, TUNE))
        im = [psnr(kind, image_alpha(kind, p), p, (100, 101, 102)) for p in (0.5, 0.3)]
        print(f"{kind:12s} alpha {al}  success {s[0]:.3f}  gmean pairs {s[1]:.1f}  image {im[0]:.2f} {im[1]:.2f}", flush=True)


def final(*variants):
    out = {}
    for kind in [1.8, "R+safe", "R2+safe", *variants]:
        al = universal(kind); d = sparse(kind, al, FRESH); s = score(d)
        im = {p: psnr(kind, image_alpha(kind, p), p, range(70000, 70005)) for p in (0.5, 0.3)}
        out[str(kind)] = dict(alpha=al, sparse=d, success=s[0], gmean=s[1], image=im)
        print(f"{str(kind):12s} alpha {al}  success {s[0]:.3f}  gmean {s[1]:.1f}  image {im[0.5]:.2f} {im[0.3]:.2f}")
        print("     " + " | ".join(f"{k.split()[0]} {v[1]:.1f} ({v[0]:.0%})" for k, v in d.items()), flush=True)
    json.dump(out, open("results/fade_final.json", "w"))


if __name__ == "__main__":
    {"select": select, "final": final}[sys.argv[1]](*sys.argv[2:])
