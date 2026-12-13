"""Paired comparison RESCUE2 (clock, second pass) vs RESCUE3 (event-driven beta, one pass).  python exp_rescue3.py [cells|lowsnr|rho]
Seeds 160000..160039 (fresh).  Success = stopped and within GAP_OK dB of LS on the true support."""
import sys, json, numpy as np
from scenarios import SCEN, GAP_OK
from core import make_problem, oracle_snr
from rescue2 import rescue2
from rescue3 import rescue3
SEEDS = list(range(160000, 160040)); SC6 = [s for s in SCEN if "compressible" not in s]
HARD = {"p=0.15,K=30": dict(K=30, p=0.15, amp="flat"), "p=0.30,K=70": dict(K=70, p=0.3, amp="flat"), "p=0.70,K=30": dict(K=30, p=0.7, amp="flat")}

def ok_of(pr, c, orc, st):
    f = pr.snr(c); f = f if np.isfinite(f) else -50.0; return bool(bool(st) and (orc - f) <= GAP_OK)

def METHODS():
    return {"R2": lambda pr: rescue2(pr), "R3": lambda pr: rescue3(pr),
            "R3 g.9": lambda pr: rescue3(pr, gamma=0.9), "R3 thr.2": lambda pr: rescue3(pr, rho_thr=0.2), "pass1": lambda pr: rescue3(pr, beta_min=1.0)}

def cell(kw, L, seeds=SEEDS):
    M = METHODS(); out = {m: dict(ok=[], pairs=[]) for m in M}
    for s in seeds:
        proto = make_problem(noise_snr_db=L, seed=s, **kw); orc = oracle_snr(proto)
        for m, f in M.items():
            pr = make_problem(noise_snr_db=L, seed=s, **kw)
            with np.errstate(all="ignore"): c, info = f(pr)
            out[m]["ok"].append(ok_of(pr, c, orc, info["stopped"])); out[m]["pairs"].append(float(info["pairs"]))
    return out

def show(name, out):
    o2, o3 = np.array(out["R2"]["ok"]), np.array(out["R3"]["ok"])
    print(f"{name:34s}", "  ".join(f"{m}:{np.mean(v['ok'])*100:5.1f}%/{np.mean(v['pairs']):6.1f}" for m, v in out.items()), f"| R3 vs R2 +{int((o3&~o2).sum())}/-{int((o2&~o3).sum())}", flush=True)

def cells():
    res = {}
    for sn in SC6:
        for L in (40, 20, 10): res[f"{sn}|{L}"] = cell(SCEN[sn][0], L); show(f"{sn[:24]} {L}dB", res[f"{sn}|{L}"])
    for hn, kw in HARD.items():
        for L in (40, 20, 10): res[f"{hn}|{L}"] = cell(kw, L); show(f"{hn} {L}dB", res[f"{hn}|{L}"])
    json.dump(res, open("results/rescue3_cells.json", "w"))

def lowsnr():
    res = {}
    for name, kw in {"S1a K=30,p=.3": SCEN["S1a sparse K=30"][0], "S1b K=60,p=.3": SCEN["S1b sparse K=60"][0], "p=.3,K=70": HARD["p=0.30,K=70"]}.items():
        for L in (8, 5, 3): res[f"{name}|{L}"] = cell(kw, L); show(f"{name} {L}dB", res[f"{name}|{L}"])
    json.dump(res, open("results/rescue3_lowsnr.json", "w"))

def rho():
    """rho after the plain first pass with the CORRECT support (oracle LS fit) vs SNR: how much of [0.3,0.6] is filled by noise alone?"""
    kw = SCEN["S1a sparse K=30"][0]
    for L in (40, 20, 10, 8, 6, 5, 4, 3):
        r = []
        for s in range(161000, 161040):
            pr = make_problem(noise_snr_db=L, seed=s, **kw); idx = np.flatnonzero(pr.c_true)
            F = np.column_stack([pr.Fmv(idx, e) for e in np.eye(len(idx))]); x = np.linalg.solve(F, pr.At(pr.y)[idx]); res = pr.y - pr.A(np.where(np.isin(np.arange(pr.N), idx), np.bincount(idx, weights=x, minlength=pr.N), 0))
            r.append(float(res @ res / (pr.y @ pr.y)))
        print(f"{L:3d} dB  rho(true support) median {np.median(r):.3f}  max {np.max(r):.3f}  frac>0.3: {np.mean(np.array(r) > 0.3):.2f}")

if __name__ == "__main__": {"cells": cells, "lowsnr": lowsnr, "rho": rho}[sys.argv[1]]()
