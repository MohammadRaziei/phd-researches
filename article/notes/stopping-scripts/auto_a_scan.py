"""Constant a in the K-free adaptive rule (remove from support size s unless F_removal > a ln(N/s)).  Same 11 (N,K) points and scenarios as auto_Khat.py, NEW seeds 11000+, SEEDS per cell.
Prints success per a (4..8) per point, and the total with paired counts a=6 vs a=5.   python auto_a_scan.py"""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "imat_accel"))
from imat_accel import *
from post_prune import prune_path
from noise_study import oracle_snr, GAP_OK
from auto_prune import BASE
from auto_F_grid import SC, LEVELS
from auto_Khat import PTS
SEEDS = int(os.environ.get("SEEDS", 30)); AS = (4, 5, 6, 7, 8)

def pick(steps, N, a):
    k = 0
    while k < len(steps) - 1 and steps[k]["F"] is not None and steps[k]["F"] <= a * np.log(N / len(steps[k]["idx"])): k += 1
    c = np.zeros(N); c[steps[k]["idx"]] = steps[k]["x"]; return c

tot = {a: [] for a in AS}; lv_all = []
print(f"{'N':>5s} {'K':>4s} " + " ".join(f"a={a:<4d}" for a in AS), flush=True)
for N, K in PTS:
    ok = {a: [] for a in AS}
    for sc in SC:
        for L in LEVELS:
            for i in range(SEEDS):
                pr = make_problem(N=N, K=K, amp="flat", noise_snr_db=L, seed=11000 + i, **SC[sc]); orc = oracle_snr(pr)
                with np.errstate(all="ignore"): R = run(pr, maxit=150, stop_rel=0.01, nu=1.0, **BASE)
                st = bool(R.info["stopped"])
                with np.errstate(all="ignore"): steps = prune_path(pr, R.c, fmax=80)
                for a in AS:
                    c2 = R.c if not steps else pick(steps, N, a); f2 = pr.snr(c2)
                    ok[a].append(st and orc - (f2 if np.isfinite(f2) else -50.0) <= GAP_OK)
                lv_all.append(L)
    for a in AS: tot[a] += ok[a]
    print(f"{N:5d} {K:4d} " + " ".join(f"{np.mean(ok[a]):6.3f}" for a in AS), flush=True)
t = {a: np.array(tot[a]) for a in AS}; lv = np.array(lv_all)
print("\nall   " + " ".join(f"{t[a].mean():6.3f}" for a in AS))
for L in (40, 20, 10): print(f"{L} dB " + " ".join(f"{t[a][lv==L].mean():6.3f}" for a in AS))
for a in (4, 7, 8): print(f"paired a={a} vs a=6: +{int((t[a]&~t[6]).sum())} -{int((~t[a]&t[6]).sum())}")
print(f"paired a=6 vs a=5: +{int((t[6]&~t[5]).sum())} -{int((~t[6]&t[5]).sum())}   (n={len(t[5])})")
