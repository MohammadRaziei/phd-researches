"""One protocol for all methods: success, transform pairs, SNR after 30 iterations, wall time.  python bench_all.py <sparse|image>
alpha is tuned per method and scenario on TUNE seeds (image: seeds 100-102); numbers use fresh seeds."""
import sys, json, time, numpy as np
from scenarios import TUNE
from core import make_problem
from imat_r import richardson_step
import exp_fade as F

METHODS = ["IMAT 1", "IMAT 1.8", "order1", "order2", "VO", "VO-cont"]
SEEDS = list(range(91000, 91020))


def run(pr, m, alpha, maxit, target=None, snr=True):
    c = prev = np.zeros(pr.N); T0 = None; eta = 1.0; n = 0; rold = np.inf; hist = []; p = pr.p
    for i in range(1, maxit + 1):
        g, r = pr.grad(c); beta = 0.0
        if m.startswith("IMAT"):
            gamma = float(m.split()[1])
        else:
            s = np.count_nonzero(c) / pr.N
            if m in ("VO", "VO-cont"):
                rn = np.linalg.norm(r); bad = rn > rold; rold = rn
                eta = 0.5 * eta if bad else min(1.0, 1.2 * eta); n = 0 if bad else n + 1
            if m == "order1": gamma = richardson_step(p, s)
            elif m == "order2" or (m == "VO" and n > 3 and s < 0.8 * p):
                s2 = min(s, 0.8 * p); gamma = 1 / (p * (1 - s2)); beta = s2 * (1 - p) / (p * (1 - s2))
            elif m == "VO": gamma = richardson_step(p, s)
            else:
                s2 = min(s, 0.8 * p); beta = (1 - 0.75 ** n) * s2 * (1 - p) / (p * (1 - s2)); gamma = (1 + beta) * richardson_step(p, s)
        u = c + eta * gamma * g + beta * (c - prev)
        if not np.abs(u).max() < 1e100: break
        if T0 is None: T0 = 0.9 * np.abs(u).max()
        prev, c = c, np.where(np.abs(u) > T0 * np.exp(-alpha * (i - 1)), u, 0.0)
        if snr:
            hist.append(pr.snr(c))
            if target is not None and hist[-1] >= target: break
    return hist, i


def sparse():
    out = {}
    for sn, (kw, t) in F.ALL.items():
        out[sn] = {}
        for m in METHODS:
            def trial(al, sd):
                pr = make_problem(seed=sd, **kw); h, i = run(pr, m, al, 300, t)
                return bool(h and h[-1] >= t), i, pr.pairs
            def key(al):
                v = [trial(al, sd) for sd in TUNE]
                return (-np.mean([a for a, _, _ in v]), np.mean([pp if a else 300 for a, _, pp in v]))
            al = min(F.A, key=key)
            ok, pairs, ms, snr30 = [], [], [], []
            for sd in SEEDS:
                a, i, pp = trial(al, sd); ok.append(a)
                h30, _ = run(make_problem(seed=sd, **kw), m, al, 30)
                snr30.append(h30[-1] if len(h30) == 30 else -999.0)
                if a:
                    pairs.append(pp); tt = []
                    for _ in range(3):
                        pr = make_problem(seed=sd, **kw); t0 = time.perf_counter(); run(pr, m, al, i, snr=False); tt.append(time.perf_counter() - t0)
                    ms.append(1000 * min(tt))
            med = lambda v: float(np.median(v)) if v else None
            out[sn][m] = dict(alpha=al, success=float(np.mean(ok)), pairs=med(pairs), snr30=med(snr30), ms=med(ms))
            d = out[sn][m]
            print(f"{sn.split()[0]:4s} {m:8s} a={al:<5} succ {d['success']:.0%} pairs {d['pairs']} snr30 {d['snr30']:.1f} ms {d['ms'] and round(d['ms'], 2)}", flush=True)
    json.dump(dict(targets={k: v[1] for k, v in F.ALL.items()}, res=out), open("results/bench_sparse.json", "w"))


def image():
    out = {}
    for p in (0.5, 0.3):
        for m in METHODS:
            psnr = lambda pr, h: float(-10 * np.log10(np.sum(pr.c_true ** 2) / pr.N) + h[-1])
            al = max(F.A, key=lambda a: np.mean([psnr(pr, run(pr, m, a, 60)[0]) for pr in (F.Img(p, sd) for sd in (100, 101, 102))]))
            v, ms = [], []
            for sd in range(92000, 92005):
                pr = F.Img(p, sd); v.append(psnr(pr, run(pr, m, al, 60)[0]))
                pr = F.Img(p, sd); t0 = time.perf_counter(); run(pr, m, al, 60, snr=False); ms.append(1000 * (time.perf_counter() - t0))
            out[f"{p} {m}"] = dict(alpha=al, psnr=float(np.mean(v)), ms=float(np.median(ms)))
            print(p, m, al, round(float(np.mean(v)), 2), "dB", round(float(np.median(ms))), "ms", flush=True)
    json.dump(out, open("results/bench_image.json", "w"))


if __name__ == "__main__":
    {"sparse": sparse, "image": image}[sys.argv[1]]()
