"""Momentum (heavy ball from the Jacobi-law edges) and a residual safeguard for IMAT-R.  python exp_accel.py <cost|image>
Same protocol as exp_imatr.py: alpha tuned on TUNE seeds, numbers on TEST seeds, oracle stop."""
import sys, json, numpy as np
from scenarios import SCEN, TUNE
from core import make_problem, Problem
from imat_r import richardson_step

TEST = list(range(40000, 40020))
ALPHAS = [0.05, 0.07, 0.1, 0.14, 0.2, 0.28, 0.4, 0.57, 0.8]
CONSTS = [1.8, 2.0, 2.5, 3.0, 3.5, 4.0]
EXTRA = {"X1 dense K=90 p=0.4": (dict(K=90, p=0.4, amp="flat"), 40),
         "X2 dense K=80 p=0.3": (dict(K=80, p=0.3, amp="flat"), 40)}


def solve(pr, rule, alpha, safe=False, maxit=300, target=None):
    """rule: float (constant step) | '1/p' | 'R' (IMAT-R) | 'HB' (heavy ball).  safe: halve the step and drop momentum when ||r|| grows."""
    c = np.zeros(pr.N); prev = c; T0 = None; scale = 1.0; rold = np.inf; hist = []
    p = pr.p
    for k in range(1, maxit + 1):
        g, r = pr.grad(c); s = np.count_nonzero(c) / pr.N; beta = 0.0
        if rule == "R": step = richardson_step(p, s)
        elif rule == "1/p": step = 1 / p
        elif rule == "HB":
            s = min(s, 0.8 * p)                      # the formula needs s < p
            step = 1 / (p * (1 - s)); beta = s * (1 - p) / (p * (1 - s))
        else: step = rule
        if safe:
            rn = np.linalg.norm(r)
            if rn > rold: scale *= 0.5; beta = 0.0
            else: scale = min(1.0, 1.2 * scale)
            rold = rn
        u = c + scale * step * g + beta * (c - prev)
        if not np.isfinite(u).all() or np.abs(u).max() > 1e100: break
        if T0 is None: T0 = 0.9 * np.abs(u).max()
        prev, c = c, np.where(np.abs(u) > T0 * np.exp(-alpha * (k - 1)), u, 0.0)
        hist.append(pr.snr(c))
        if target is not None and hist[-1] >= target: break
    return hist, pr.pairs


def evaluate(kw, target, rule, al, safe, seeds):
    ok, P = [], []
    for sd in seeds:
        with np.errstate(all="ignore"):
            h, pairs = solve(make_problem(seed=sd, **kw), rule, al, safe, target=target)
        ok.append(bool(h and h[-1] >= target)); P.append(pairs)
    ok, P = np.array(ok), np.array(P)
    return float(ok.mean()), float(np.median(P[ok])) if ok.any() else None


def tune(kw, target, rules, safe):
    best = None
    for rule in rules:
        for al in ALPHAS:
            sr, med = evaluate(kw, target, rule, al, safe, TUNE)
            key = (-sr, med if med is not None else 1e9)
            if best is None or key < best[0]: best = (key, rule, al)
    return best[1], best[2]


METHODS = {"1.8": ([1.8], False), "best const": (CONSTS, False), "1/p": (["1/p"], False), "R": (["R"], False),
           "R+safe": (["R"], True), "HB": (["HB"], False), "HB+safe": (["HB"], True)}


def part_cost():
    out = {}
    for sn, (kw, target) in {**SCEN, **EXTRA}.items():
        out[sn] = {}
        for name, (rules, safe) in METHODS.items():
            rule, al = tune(kw, target, rules, safe)
            sr, med = evaluate(kw, target, rule, al, safe, TEST)
            out[sn][name] = dict(success=sr, med=med, alpha=al, rule=rule)
        print(sn, "|", "  ".join(f"{n}: {v['med']} ({v['success']:.0%}, a={v['alpha']}{', l=%s' % v['rule'] if n == 'best const' else ''})" for n, v in out[sn].items()), flush=True)
    json.dump(out, open("results/accel_cost.json", "w"))


def part_image(side=256):
    from PIL import Image
    from scipy.fft import dctn, idctn
    img = np.asarray(Image.open("data/lena.bmp").convert("L"), float) / 255.0
    f = 512 // side; img = img.reshape(side, f, side, f).mean((1, 3)); N = side * side

    class ImgProblem(Problem):
        def __init__(self, mask):
            self.N, self.mask = N, mask; self.p = mask.sum() / N; self.d = np.ones(N); self.pairs = 0.0
            self._syn = lambda c: idctn(c.reshape(side, side), norm="ortho").ravel()
            self._ana = lambda x: dctn(x.reshape(side, side), norm="ortho").ravel()
            self.c_true = self._ana(img.ravel()); self.y = mask * img.ravel()

    def psnr(pr, h, k):
        if len(h) < k: return -np.inf
        return float(-10 * np.log10(np.sum(pr.c_true ** 2) / N * 10 ** (-h[k - 1] / 10)))

    out = {}
    for p in (0.5, 0.3):
        mk = lambda sd: ImgProblem(np.random.default_rng(sd).random(N) < p)
        out[str(p)] = {}
        for name, (rules, safe) in METHODS.items():
            if name == "best const": rules = [1.0, 1.8, 2.0, 2.5, 3.0]
            best = None
            for rule in rules:
                for al in ALPHAS:
                    v = []
                    for sd in (100, 101, 102):
                        pr = mk(sd)
                        with np.errstate(all="ignore"): h, _ = solve(pr, rule, al, safe, maxit=60)
                        v.append(psnr(pr, h, 60))
                    m = np.nan_to_num(np.mean(v), nan=-np.inf)
                    if best is None or m > best[0]: best = (m, rule, al)
            _, rule, al = best; rows = []
            for sd in range(50000, 50005):
                pr = mk(sd); h, _ = solve(pr, rule, al, safe, maxit=60); rows.append([psnr(pr, h, k) for k in (20, 40, 60)])
            out[str(p)][name] = dict(rule=rule, alpha=al, mean=np.mean(rows, 0).tolist())
            print(p, name, rule, al, np.round(np.mean(rows, 0), 2).tolist(), flush=True)
    json.dump(out, open("results/accel_image.json", "w"))


if __name__ == "__main__":
    {"cost": part_cost, "image": part_image}[sys.argv[1]]()
