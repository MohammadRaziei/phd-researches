"""Does the constant a in F = a ln(N/K) depend on the sampling rate p?  Sparse scenario (random mask), N=1024, K in (16, 32), 40 and 20 dB, p in P_LIST, fresh seeds 7000+, SEEDS per cell.
Prints, per p, success of the rule F = a ln(N/K) for a in A_LIST (K known: this isolates the constant, not the K-estimate), plus no pruning.   python auto_p_dep.py"""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "imat_accel"))
from imat_accel import *
from post_prune import prune_path, select
from noise_study import oracle_snr, GAP_OK
from auto_prune import BASE
SEEDS = int(os.environ.get("SEEDS", 40)); N = 1024; KS = (16, 32); LV = (40, 20); P_LIST = (0.25, 0.3, 0.4, 0.5, 0.7); A_LIST = (2, 3, 4, 5, 6, 8, 10)
print(f"{'p':>5s} {'no prune':>8s} " + " ".join(f"a={a:<4d}" for a in A_LIST) + "  best a", flush=True)
for p in P_LIST:
    ok = {a: [] for a in A_LIST}; ok0 = []
    for K in KS:
        for L in LV:
            for i in range(SEEDS):
                pr = make_problem(N=N, K=K, amp="flat", noise_snr_db=L, seed=7000 + i, p=p); orc = oracle_snr(pr)
                with np.errstate(all="ignore"): R = run(pr, maxit=150, stop_rel=0.01, nu=1.0, **BASE)
                st = bool(R.info["stopped"]); f = pr.snr(R.c); ok0.append(st and orc - (f if np.isfinite(f) else -50.0) <= GAP_OK)
                with np.errstate(all="ignore"): steps = prune_path(pr, R.c, fmax=60)
                for a in A_LIST:
                    c2 = R.c if not steps else select(steps, a * np.log(N / K), N)[0]; f2 = pr.snr(c2)
                    ok[a].append(st and orc - (f2 if np.isfinite(f2) else -50.0) <= GAP_OK)
    m = {a: np.mean(ok[a]) for a in A_LIST}; best = [a for a in A_LIST if m[a] >= max(m.values()) - 0.005]
    print(f"{p:5.2f} {np.mean(ok0):8.3f} " + " ".join(f"{m[a]:6.3f}" for a in A_LIST) + f"  {best}", flush=True)
