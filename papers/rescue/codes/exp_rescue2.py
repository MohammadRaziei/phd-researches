"""Experiments of the final RESCUE (rescue2.py) on the protocol of the paper.   python exp_rescue2.py main | hard | rho
  main : the 18 cells of results/main.json (same scenarios, noise levels and the same 40 seeds 20000..20039, so every comparison is paired with IMAT / HTP / CGIHT-R / RESCUE-1 of main.json).
         Writes results/main2.json with: core (beta=1, CG, stop), core+clean (floor + batch + gated exact), pass1 (+ grow = one pass), final (RESCUE with the second pass).
  hard : scenarios with few measurements per nonzero (p=.15, K=30), (p=.3, K=70) and dense sampling (p=.7), seeds 20000..20039.  Writes results/hard.json.
  rho  : rho_A = RSS/||y||^2 after pass 1 on 60 seeds (127000..) of all scenarios and levels.  Writes results/rho_hist.json.
Success = stopped by the own rule and within 3 dB of least squares on the true support; cost = transform pairs at the stop (all passes, all clean-up work)."""
import sys, json, os, numpy as np
from scenarios import SCEN, GAP_OK
from core import make_problem, oracle_snr
from rescue import rescue
from rescue2 import rescue2, _core, _cleanup
from baselines import run_baseline

TEST = list(range(20000, 20040)); SC6 = [s for s in SCEN if "compressible" not in s]
HARD = {"p=0.15, K=30": dict(K=30, p=0.15, amp="flat"), "p=0.30, K=70": dict(K=70, p=0.3, amp="flat"), "p=0.70, K=30": dict(K=30, p=0.7, amp="flat")}

def gap(pr, c, orc):
    f = pr.snr(c); f = f if np.isfinite(f) else -50.0; return orc - f

def row(pr, c, orc, st, pairs, **extra):
    g = gap(pr, c, orc); return dict(ok=bool(bool(st) and g <= GAP_OK), pairs=float(pairs), gap=float(g), stopped=bool(st), **extra)

def summarize(rows):
    ok = np.array([r["ok"] for r in rows]); P = np.array([r["pairs"] for r in rows], float)
    return dict(success=float(ok.mean()), med_pairs=float(np.median(P[ok])) if ok.any() else None, mean_pairs=float(P.mean()), n=len(rows), rows=rows)

def run(method, pr, orc, K=None):
    with np.errstate(all="ignore"):
        if method in ("core", "core+clean"):
            pr.pairs = 0.0; c0, st = _core(pr, 1.0)
            if method == "core+clean" and np.count_nonzero(c0) >= 2: c0, _ = _cleanup(pr, c0, 1.0, 1e-3, 80, 5.0, rounds=0)
            return row(pr, c0, orc, st, pr.pairs)
        if method in ("pass1", "final"):
            c, info = rescue2(pr, beta_min=1.0 if method == "pass1" else 0.5); return row(pr, c, orc, info["stopped"], info["pairs"], rho=float(info["rho"]), second=bool(info["second_pass"]))
        if method == "RESCUE-1":            # the first version of the paper (one pass, F-test pruning with tol 1e-9, no kappa rule)
            R = rescue(pr, prune_tol=1e-9, nu_rule=False); return row(pr, R.c, orc, R.info["stopped"], R.info["pairs"])
        R = run_baseline({"CGIHT-R": "cgiht_r", "HTP": "htp"}[method], pr, maxit=150, K=K, stop_sigma=pr.sigma)
        return row(pr, R.c, orc, R.info["stopped"], R.info["stop_pairs"])

def main():
    M = json.load(open("results/main.json")); out = {}
    for k in M:
        sn, lv = k.split("|"); kw = SCEN[sn][0]; probs = [make_problem(noise_snr_db=int(lv), seed=s, **kw) for s in TEST]; orcs = [oracle_snr(p) for p in probs]
        out[k] = {m: summarize([run(m, p, o) for p, o in zip(probs, orcs)]) for m in ("core", "core+clean", "pass1", "final")}; print(k, {m: round(out[k][m]["success"], 2) for m in out[k]}, flush=True)
    json.dump(out, open("results/main2.json", "w"))

def hard():
    out = {}
    for name, kw in HARD.items():
        for L in (40, 20, 10):
            probs = [make_problem(noise_snr_db=L, seed=s, **kw) for s in TEST]; orcs = [oracle_snr(p) for p in probs]; K = kw["K"]
            out[f"{name}|{L}"] = {m: summarize([run(m, p, o, K=K) for p, o in zip(probs, orcs)]) for m in ("RESCUE-1", "pass1", "final", "CGIHT-R", "HTP")}
            print(name, L, {m: round(v["success"], 2) for m, v in out[f"{name}|{L}"].items()}, flush=True)
    json.dump(out, open("results/hard.json", "w"))

def rho():
    sc = [SCEN[s][0] for s in SC6] + list(HARD.values()); rs = []
    for kw in sc:
        for L in (40, 20, 10, None):
            for s in range(127000, 127060):
                pr = make_problem(noise_snr_db=L, seed=s, **kw)
                with np.errstate(all="ignore"): _, info = rescue2(pr, beta_min=1.0)
                rs.append(round(float(info["rho"]), 6))
    json.dump(dict(rho=rs, n=len(rs)), open("results/rho_hist.json", "w")); print(len(rs), "problems")

if __name__ == "__main__": {"main": main, "hard": hard, "rho": rho}[sys.argv[1]]()
