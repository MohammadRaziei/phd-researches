import os
IMAT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "imat_accel")
import sys, numpy as np, time
sys.path.insert(0, IMAT_DIR)
from imat_accel import *
from config import SCEN, TEST
CFG = {"auto(nu_up=1.1)": dict(nu=1.0, esc=True, nu_up=1.1), "nu0clip(0.7,1,1.4)": dict(nu0clip=(0.7, 1.0, 1.4), esc=True)}
FAC = [0.8, 0.9, 1.0, 1.1, 1.25]
t0 = time.time()
for cn, kw in CFG.items():
    print(cn)
    for n, (sc, tgt) in SCEN.items():
        row = []
        for f in FAC:
            v = []
            for s in TEST:
                pr = make_problem(seed=s, **sc); pr.p = min(pr.p * f, 0.99)
                with np.errstate(all="ignore"):
                    r = run(pr, method="cg", schedule="residual", lam=1.8, maxit=300, target_db=tgt, **kw)
                v.append(r.pairs_to(tgt))
            v = np.array(v, float); ok = np.isfinite(v)
            row.append(f"{ok.mean():.2f}/{np.median(v[ok]):.1f}" if ok.any() else f"{0:.2f}/--")
        print(f"  {n:28s}", "  ".join(row), flush=True)
print("p factors:", FAC, "cells = success/median pairs", f"{time.time()-t0:.0f}s")
