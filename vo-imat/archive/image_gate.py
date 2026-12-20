"""Gate constants (0.8, 0.4) on the 256x256 Lena problem of exp_fade.py, where the support density s becomes large.

    cd papers/imat-r/codes && PYTHONPATH=.:../../../vo-imat/codes python3 ../../../vo-imat/codes/image_gate.py

PSNR after 60 iterations (= 60 transform pairs), mean over seeds; alpha tuned per configuration and per p on seeds 100-102
(as exp_fade.image_alpha), reported on seeds 70000-70004.  'gate active' = fraction of iterations with kappa < 1.
"""
import json, sys
import numpy as np
import exp_fade as F
from vo_imat_ext import solve_ext
from sensitivity import NOMINAL, OUT

BASE = {k: v for k, v in NOMINAL.items() if k != "alpha"}
TUNE_S, TEST_S, NIT = (100, 101, 102), tuple(range(70000, 70005)), 60


def one(p, seed, alpha, **cfg):
    pr = F.Img(p, seed)
    A = lambda c: pr.mask * pr._syn(c)
    AH = lambda r: pr._ana(pr.mask * r)
    tr = []
    with np.errstate(all="ignore"):
        c, _ = solve_ext(pr.y, A, AH, pr.p, alpha, NIT, trace=tr, **cfg)
    e = np.linalg.norm(c - pr.c_true)
    snr = 20 * np.log10(np.linalg.norm(pr.c_true) / e) if e > 0 and np.isfinite(e) else -np.inf
    psnr = -10 * np.log10(np.sum(pr.c_true ** 2) / pr.N) + snr
    ge = cfg.get("gate_end", BASE["gate_end"]); gs = cfg.get("gate_start_frac", BASE["gate_start_frac"]) * ge
    act = np.mean([t[1] / pr.p > gs for t in tr]) if tr else 0.0
    return psnr, act, (max(t[1] for t in tr) / pr.p if tr else 0.0)


def evaluate(p, **kw):
    cfg = {**BASE, **kw}
    best = max(F.A, key=lambda al: np.nan_to_num(np.mean([one(p, sd, al, **cfg)[0] for sd in TUNE_S]), nan=-1e9, neginf=-1e9))
    r = np.array([one(p, sd, best, **cfg) for sd in TEST_S])
    return best, float(r[:, 0].mean()), float(r[:, 1].mean()), float(r[:, 2].max())


ROWS = [("article", {}),
        ("gate_end 0.5", dict(gate_end=0.5)), ("gate_end 0.65", dict(gate_end=0.65)), ("gate_end 0.95", dict(gate_end=0.95)),
        ("gate_start_frac 0", dict(gate_start_frac=0.0)), ("gate_start_frac 0.25", dict(gate_start_frac=0.25)),
        ("gate_start_frac 0.75", dict(gate_start_frac=0.75)), ("gate_start_frac 0.95 (~hard)", dict(gate_start_frac=0.95)),
        ("no momentum (eta ramp)", dict(momentum="none")), ("momentum, eta=1", dict(eta_rule="none")),
        ("restart, no gate, eta ramp", dict(momentum="restart_nogate")), ("rate 1.0", dict(rate=1.0))]

if __name__ == "__main__":
    res = {}
    print(f"{'config':30s}   p=0.5: alpha  PSNR  gate-active  max s/p  |   p=0.3: alpha  PSNR  gate-active  max s/p", flush=True)
    for name, kw in ROWS:
        out = [evaluate(p, **kw) for p in (0.5, 0.3)]; res[name] = out
        print(f"{name:30s}   " + "   |   ".join(f"{a:5.2f} {ps:6.2f}   {ac:6.0%}   {mx:6.2f}" for a, ps, ac, mx in out), flush=True)
    json.dump(res, open(f"{OUT}/image_gate.json", "w"))
