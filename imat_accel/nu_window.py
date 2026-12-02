import sys, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from imat_accel import make_problem, run
NUS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6, 1.8, 2.0)
SEEDS = list(range(10))
def design(N):
    return {"S1a K/N":  dict(N=N, K=round(30/1024*N), p=0.3, amp="flat"),
            "S1b K/N":  dict(N=N, K=round(60/1024*N), p=0.3, amp="flat"),
            "K=30 fixed": dict(N=N, K=30, p=0.3, amp="flat")}
for N in map(int, sys.argv[1:]):
    for dn, sc in design(N).items():
        succ = []
        for nu in NUS:
            P = []
            for s in SEEDS:
                pr = make_problem(seed=s, **sc)
                with np.errstate(all="ignore"):
                    P.append(run(pr, method="cg", schedule="residual", lam=1.8, nu=nu, maxit=300, target_db=40).pairs_to(40))
            succ.append(np.isfinite(np.array(P)).mean())
        good = [nu for nu, s in zip(NUS, succ) if s >= 0.9]
        win = f"[{min(good)}, {max(good)}]" if good else "none"
        print(f"N={N:5d} {dn:11s} K={sc['K']:3d} window(>=90%)={win:11s} succ: " + " ".join(f"{int(s*100):3d}" for s in succ), flush=True)
print("nu grid:", NUS)
