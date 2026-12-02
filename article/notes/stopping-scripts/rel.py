import os
IMAT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "imat_accel")
import sys, numpy as np
sys.path.insert(0, IMAT_DIR)
from imat_accel import *
import noise_mad as nm
from noise_study import SC4, NU, score, oracle_snr, GAP_OK
from config import SCEN, TUNE, TEST
base = nm.THR["T2+CG"]; LV = [40, 30, 20]
def ev(sc, seeds, nu, tol):
    G, P, OK = [], [], []
    for s in seeds:
        pr = make_problem(seed=s, **sc); orc = oracle_snr(pr)
        with np.errstate(all="ignore"): R = run(pr, maxit=150, stop_rel=tol, **dict(base, nu=nu))
        f = pr.snr(R.c); f = f if np.isfinite(f) else -50.0
        G.append(orc - f); P.append(R.info["stop_pairs"]); OK.append(bool(R.info["stopped"]) and orc - f <= GAP_OK)
    return np.array(G), np.array(P), np.array(OK)
TOLS = [1e-2, 2e-2, 5e-2, 1e-1, 2e-1]; ts = {}; nus = {}
for tol in TOLS:
    a = []
    for sn in SC4:
        for L in LV:
            sc = dict(SCEN[sn][0], noise_snr_db=L); r = {nu: ev(sc, TUNE, nu, tol) for nu in NU}
            nu = min(NU, key=lambda v: score(r[v])); nus[(tol, sn, L)] = nu; a.append(r[nu][2].mean())
    ts[tol] = float(np.mean(a)); print("stop_rel", tol, "TUNE pooled success", round(ts[tol], 3), flush=True)
b = max(TOLS, key=lambda t: ts[t]); print("chosen", b)
for sn in SC4:
    row = []
    for L in LV:
        sc = dict(SCEN[sn][0], noise_snr_db=L); G, P, OK = ev(sc, TEST, nus[(b, sn, L)], b)
        row.append(f"{OK.mean():.2f}/{np.median(G):.1f}/{np.median(P):.1f}")
    print(f"  {sn[:26]:26s}", "  ".join(row), flush=True)
