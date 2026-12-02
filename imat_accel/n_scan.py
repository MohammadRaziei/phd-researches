import sys, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from config import TEST
from imat_accel import make_problem, run
B = 0.7
CFG = {"nu=1":   dict(nu=1.0),
       "clip":   dict(nu0clip=(B, 1.0, 1.4), esc=True),
       "nu_up":  dict(nu=1.0, esc=True, nu_up=1.1)}
def scen(N):
    f = lambda x: int(round(x * N))
    return {"S1a": dict(N=N, K=f(30/1024), p=0.3, amp="flat"),
            "S1b": dict(N=N, K=f(60/1024), p=0.3, amp="flat"),
            "S3a": dict(N=N, K=f(40/1024), p=0.3, amp="flat", support="lowpass"),
            "S3b": dict(N=N, K=f(30/1024), p=0.4, amp="flat", mask_kind="burst"),
            "S4":  dict(N=N, K=f(30/1024), p=0.4, amp="flat", cutoff=0.35)}
for N in map(int, sys.argv[1:]):
    for sn, sc in scen(N).items():
        row = {}; nu0 = []
        for cn, kw in CFG.items():
            P = []
            for s in TEST:
                pr = make_problem(seed=s, **sc)
                with np.errstate(all="ignore"):
                    R = run(pr, method="cg", schedule="residual", lam=1.8, maxit=300, target_db=40, **kw)
                P.append(R.pairs_to(40))
                if cn == "clip" and "nu0" in R.info: nu0.append(R.info["nu0"])
            P = np.array(P); ok = np.isfinite(P)
            row[cn] = f"{np.median(P[ok]):.1f}" + f" ({ok.mean():.0%})" if ok.any() else "- (0%)"
        print(f"N={N:5d} {sn} K={sc['K']:3d} | " + " | ".join(f"{k}: {v}" for k, v in row.items()) + f" | median nu0={np.median(nu0):.2f}", flush=True)
