"""Benchmark protocol of Sec. 10 of the proposal: parameters tuned on TUNE seeds, evaluated on 20 held-out TEST seeds.
Metric: transform pairs to reach the target SNR (Lanczos/CG mat-vecs included), median over successes, success rate.
Writes results/bench.json.      python bench.py"""
import json, os, sys, numpy as np
from imat_accel import *

TUNE, TEST = list(range(100, 108)), list(range(20))
MAXIT = 300
ALPHAS = [0.05, 0.07, 0.1, 0.14, 0.2, 0.28, 0.4, 0.57, 0.8]   # sqrt(2) spacing (was factor 2)
NU_GRID = (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6)               # safety factor of T2 (was 0.5, 1, 2, 4)
DELTA_GRID = (1, 2, 3, 4, 6)                                      # growth of T3 in coefficients per iteration (was 1, 2, 4)

# name: (make_problem kwargs, target dB)
SCEN = {
    "S1a sparse K=30":          (dict(K=30, p=0.3, amp="flat"), 40),
    "S1b sparse K=60":          (dict(K=60, p=0.3, amp="flat"), 40),
    "S1c separated mags K=40":  (dict(K=40, p=0.3, amp="geom"), 40),
    "S1d compressible q=1.2":   (dict(p=0.4, amp="powerlaw", q=1.2), 20),
    "S3a low-pass support K=40": (dict(K=40, p=0.3, amp="flat", support="lowpass"), 40),
    "S3b burst loss K=30":      (dict(K=30, p=0.4, amp="flat", mask_kind="burst"), 40),
    "S4 filtered (fc=0.35N)":   (dict(K=30, p=0.4, amp="flat", cutoff=0.35), 40),
}
METHODS = {   # name -> [(runner, kwargs), ...] = tuning grid
    "M0s (lam=1.8)":    [("run", dict(method="plain", lam=1.8, alpha=a)) for a in ALPHAS],
    "M0 size rule":         [("run", dict(method="plain", lam="size", alpha=a)) for a in ALPHAS],
    "M0":   [("run", dict(method="plain", lam="richardson", alpha=a)) for a in ALPHAS],
    "M1 Chebyshev":         [("run", dict(method="cheb", lam=1.8, alpha=a)) for a in ALPHAS],
    "M1 keep params":       [("run", dict(method="cheb", lam=1.8, alpha=a, keep_on_change=True)) for a in ALPHAS],
    "M2 CG":                [("run", dict(method="cg", lam=1.8, alpha=a)) for a in ALPHAS],
    "M2+M4 precond.":       [("run", dict(method="cg", lam=1.8, alpha=a, use_pre=True)) for a in ALPHAS],
    "T2 residual+M2":       [("run", dict(method="cg", schedule="residual", lam=1.8, nu=v)) for v in NU_GRID],
    "T2 Rich. (M0 step)":   [("run", dict(method="plain", schedule="residual", lam="richardson", nu=v)) for v in NU_GRID],
    "T2+M2 Rich.":          [("run", dict(method="cg", schedule="residual", lam="richardson", nu=v)) for v in NU_GRID],
    "T3 growth+M2":         [("run", dict(method="cg", schedule="growth", lam=1.8, delta=d)) for d in DELTA_GRID],
    "M5 event-driven":      [("m5", dict(theta=t)) for t in (0.5, 0.7, 0.85, 0.95)],
}

def run_cfg(kind, kw, pr, target=None, maxit=MAXIT):
    kw = dict(kw)
    if kw.pop("use_pre", False): kw["pre"] = diag_precond(pr)
    with np.errstate(all="ignore"):
        return run(pr, maxit=maxit, target_db=target, **kw) if kind == "run" else run_m5(pr, target_db=target, **kw)

def evaluate(kind, kw, scen, seeds, target, maxit=MAXIT):
    v = np.array([run_cfg(kind, kw, make_problem(seed=s, **scen), target, maxit).pairs_to(target) for s in seeds])
    return v

def score(v):  # tuning criterion: success rate first, then median pairs
    ok = np.isfinite(v); return (-ok.mean(), np.median(v[ok]) if ok.any() else np.inf)

def tune(grid, scen, target):
    return min(grid, key=lambda e: score(evaluate(e[0], e[1], scen, TUNE, target)))

def main(path="results/bench.json"):
    os.makedirs("results", exist_ok=True); out = {}
    old = json.load(open(path))["res"] if os.path.exists(path) else {}      # incremental: methods already in the file are kept (runs are deterministic)
    for sn, (scen, target) in SCEN.items():
        out[sn] = {}
        for mn, grid in METHODS.items():
            if mn in old.get(sn, {}): out[sn][mn] = old[sn][mn]; continue
            kind, kw = tune(grid, scen, target)
            v = evaluate(kind, kw, scen, TEST, target)
            out[sn][mn] = dict(kind=kind, kw=kw, pairs=[None if not np.isfinite(x) else float(x) for x in v])
            ok = np.isfinite(v)
            print(f"{sn:26s} {mn:20s} median {np.median(v[ok]) if ok.any() else float('nan'):6.1f}  success {ok.mean():4.0%}  {kw}", flush=True)
    json.dump(dict(target={k: v[1] for k, v in SCEN.items()}, res=out), open(path, "w"), indent=1)

if __name__ == "__main__":
    main()
