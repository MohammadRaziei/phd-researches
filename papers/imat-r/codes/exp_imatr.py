"""Experiments of the IMAT-R paper.  python exp_imatr.py <part>   with part in {rate, cost, alpha, image}   (results/<part>.json).
Noise-free data.  A run reaches the target when its SNR is at least the target (the stop is an oracle stop, used only to isolate the effect of the step; it is not a practical rule)."""
import sys, json, os, numpy as np
from scenarios import SCEN, TUNE
from core import make_problem, Problem
from imat_r import imat_r, richardson_step, restricted_operator, spectral_edges
from baselines import run_baseline

OUT = "results"; os.makedirs(OUT, exist_ok=True)
TEST = list(range(40000, 40020))
ALPHAS = [0.05, 0.07, 0.1, 0.14, 0.2, 0.28, 0.4, 0.57, 0.8]
STEPS = {"fixed 1": 1.0, "fixed 1.8": 1.8, "IMAT-R": "richardson"}


def run_step(pr, step, alpha, target):
    with np.errstate(all="ignore"):
        R = imat_r(pr, step, alpha=alpha, maxit=300, target_db=target, track=True)
    ok = bool(R.hist and R.hist[-1][1] >= target)
    return ok, float(R.info["stop_pairs"])


def summ(rows):
    ok = np.array([r[0] for r in rows]); P = np.array([r[1] for r in rows])
    return dict(success=float(ok.mean()), med=float(np.median(P[ok])) if ok.any() else None, n=len(rows))


def tune(kw, target, step):
    best = None
    for al in ALPHAS:
        sm = summ([run_step(make_problem(seed=s, **kw), step, al, target) for s in TUNE])
        key = (-sm["success"], sm["med"] if sm["med"] is not None else 1e9)
        if best is None or key < best[0]: best = (key, al)
    return best[1]


def part_cost():
    out = {}
    for sn, (kw, target) in SCEN.items():
        cell = {}; al_r = None
        for name, st in STEPS.items():
            al = tune(kw, target, st); al_r = al if st == "richardson" else al_r
            cell[name] = dict(summ([run_step(make_problem(seed=s, **kw), st, al, target) for s in TEST]), alpha=al)
        if "compressible" not in sn:    # exact step: dense eigenvalues of F_S every iteration, alpha of IMAT-R
            cell["exact 2/(a+b)"] = dict(summ([run_step(make_problem(seed=s, **kw), "exact", al_r, target) for s in TEST]), alpha=al_r)
            K = kw["K"]
            for nm, key in (("NIHT", "niht"), ("HTP", "htp"), ("CGIHT-R", "cgiht_r")):
                rows = []
                for s in TEST:
                    pr = make_problem(seed=s, **kw); R = run_baseline(key, pr, target_db=target, maxit=300, K=K)
                    rows.append((bool(R.hist[-1][1] >= target), float(R.info["stop_pairs"])))
                cell[nm] = summ(rows)
        out[sn] = cell; print(sn, {k: (round(v["success"], 2), v["med"]) for k, v in cell.items()}, flush=True)
    json.dump(out, open(f"{OUT}/cost.json", "w"))


def part_alpha():
    out = {}
    for sn in ("S1a sparse K=30", "S1b sparse K=60"):
        kw, target = SCEN[sn]; out[sn] = {}
        for name, st in STEPS.items():
            out[sn][name] = {str(al): summ([run_step(make_problem(seed=s, **kw), st, al, target) for s in TEST[:10]]) for al in ALPHAS}
        print(sn, {n: [(a, round(v["success"], 1), v["med"]) for a, v in d.items()] for n, d in out[sn].items()}, flush=True)
    json.dump(out, open(f"{OUT}/alpha.json", "w"))


def part_rate(N=1024):
    """Fixed support: error after 50 plain Richardson steps e <- (I - lam F_S) e started at e_0 = c*_S."""
    out = []
    for p in (0.3, 0.5):
        for kind in ("random", "low-pass"):
            for s in (0.02, 0.05, 0.1, 0.2):
                acc = []
                for seed in range(5):
                    rng = np.random.default_rng(seed); K = int(s * N)
                    idx = np.sort(rng.choice(N, K, replace=False)) if kind == "random" else np.arange(K)
                    c = np.zeros(N); c[idx] = rng.choice([-1, 1], K) * rng.uniform(1, 2, K)
                    pr = Problem(c, rng.random(N) < p); AS = restricted_operator(pr, idx); F = AS.T @ AS
                    ev = np.linalg.eigvalsh(F); a, b = ev[0], ev[-1]; pe = pr.p
                    g_ex, g_cf = 2 / (a + b), richardson_step(pe, K / N); e0 = c[idx]
                    errs = []
                    for lam in (1.0, 1.8, g_cf, g_ex):
                        e = e0.copy()
                        for _ in range(50): e = e - lam * (F @ e)
                        errs.append(np.linalg.norm(e) / np.linalg.norm(e0))
                    acc.append([b / a, g_ex, g_cf, (b - a) / (b + a)] + errs + [float(g_cf * b >= 2)])
                A = np.array(acc); med = np.median(A, 0).tolist(); med[-1] = float(A[:, -1].sum())     # medians over 5 masks; last entry = number of masks where the closed-form step is >= 2/b (unstable)
                out.append(dict(p=p, support=kind, s=s, med=med))
                print(p, kind, s, np.round(med, 4).tolist(), flush=True)
    json.dump(out, open(f"{OUT}/rate.json", "w"))


def part_image(side=256):
    from PIL import Image
    from scipy.fft import dctn, idctn
    img = np.asarray(Image.open("data/lena.bmp").convert("L"), float) / 255.0
    f = 512 // side; img = img.reshape(side, f, side, f).mean((1, 3)); N = side * side
    class ImgProblem(Problem):
        def __init__(self, mask):
            self.N, self.mask = N, mask; self.m = int(mask.sum()); self.p = self.m / N; self.d = np.ones(N); self.pairs = 0.0; self.sigma = 0.0
            self._syn = lambda c: idctn(c.reshape(side, side), norm="ortho").ravel()
            self._ana = lambda x: dctn(x.reshape(side, side), norm="ortho").ravel()
            self.c_true = self._ana(img.ravel()); self.y = mask * img.ravel()
    psnr = lambda pr, snr: float(-10 * np.log10(np.sum(pr.c_true ** 2) / N * 10 ** (-snr / 10)))
    A2 = [0.05, 0.07, 0.1, 0.14, 0.2, 0.28, 0.4, 0.57, 0.8]; CP = (20, 40, 60); out = {}
    for p in (0.5, 0.3):
        mk = lambda seed: ImgProblem(np.random.default_rng(seed).random(N) < p)
        out[str(p)] = {}
        for name, st in STEPS.items():
            best = None
            for al in A2:
                v = []
                for sd in (100, 101, 102):
                    pr = mk(sd); R = imat_r(pr, st, alpha=al, maxit=60, track=True); v.append(psnr(pr, R.hist[-1][1]))
                if best is None or np.mean(v) > best[0]: best = (np.mean(v), al)
            al = best[1]; rows = []
            for sd in range(50000, 50005):
                pr = mk(sd); R = imat_r(pr, st, alpha=al, maxit=60, track=True); rows.append([psnr(pr, R.hist[k - 1][1]) for k in CP])
            out[str(p)][name] = dict(alpha=al, mean=np.mean(rows, 0).tolist(), sd=np.std(rows, 0).tolist())
            print(p, name, al, np.round(np.mean(rows, 0), 2).tolist(), flush=True)
    json.dump(out, open(f"{OUT}/image.json", "w"))


if __name__ == "__main__":
    {"cost": part_cost, "alpha": part_alpha, "rate": part_rate, "image": part_image}[sys.argv[1]]()
