"""Fresh-seed check of the F(N,K) rules found on the grid (seeds 5000+, 100 per point, 4 scenarios x 3 noise levels): success of F = 5 ln(N/K), F = 4.5 ln(N/K) + 2, and constants 14 / 20, plus no pruning.
Includes K values that were NOT on the doubling grid.   python auto_F_validate.py"""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "imat_accel"))
from imat_accel import *
from post_prune import prune_path, select
from noise_study import oracle_snr, GAP_OK
from auto_prune import BASE
from auto_F_grid import SC, LEVELS
SEEDS = int(os.environ.get("SEEDS", 100)); PTS = [(256, 8), (512, 24), (1024, 16), (1024, 24), (1024, 48), (1024, 64), (2048, 32), (2048, 96), (4096, 8), (4096, 48), (4096, 200)]
RULES = {"5 ln(N/K)": lambda N, K: 5 * np.log(N / K), "4.5 ln(N/K)+2": lambda N, K: 4.5 * np.log(N / K) + 2, "F=14": lambda N, K: 14.0, "F=20": lambda N, K: 20.0}
if __name__ == "__main__":
    sel = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else range(len(PTS))
    print(f"{'N':>5s} {'K':>4s} {'F(5ln)':>6s} {'no prune':>8s} " + " ".join(f"{r:>14s}" for r in RULES)); 
    for ip in sel:
        N, K = PTS[ip]; tot = {r: [] for r in RULES}; t0 = []
        for sc in SC:
            for L in LEVELS:
                for i in range(SEEDS):
                    pr = make_problem(N=N, K=K, amp="flat", noise_snr_db=L, seed=5000 + i, **SC[sc]); orc = oracle_snr(pr)
                    with np.errstate(all="ignore"): R = run(pr, maxit=150, stop_rel=0.01, nu=1.0, **BASE)
                    st = bool(R.info["stopped"]); f = pr.snr(R.c); t0.append(st and orc - (f if np.isfinite(f) else -50.0) <= GAP_OK)
                    with np.errstate(all="ignore"): steps = prune_path(pr, R.c, fmax=60)
                    for r, fn in RULES.items():
                        c2 = R.c if not steps else select(steps, float(fn(N, K)), N)[0]; f2 = pr.snr(c2)
                        tot[r].append(st and orc - (f2 if np.isfinite(f2) else -50.0) <= GAP_OK)
        print(f"{N:5d} {K:4d} {5*np.log(N/K):6.1f} {np.mean(t0):8.3f} " + " ".join(f"{np.mean(tot[r]):14.3f}" for r in RULES), flush=True)
