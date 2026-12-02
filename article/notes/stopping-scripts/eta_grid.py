import os
IMAT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "imat_accel")
import sys, numpy as np
sys.path.insert(0, IMAT_DIR)
import noise_mad as nm
from noise_study import SC4, NU, score
from config import SCEN, TUNE, TEST
base = nm.THR["T2+CG"]; LV = [40, 30, 20]; ETAS = [1.025, 1.05, 1.075, 1.1, 1.125, 1.15, 1.175]
tune_succ = {}; best_nu = {}
for e in ETAS:
    nm.ETA = e; ts = []
    for sn in SC4:
        for L in LV:
            sc = dict(SCEN[sn][0], noise_snr_db=L)
            res = {nu: nm.evaluate(dict(base, nu=nu), sc, TUNE, "MAD") for nu in NU}
            nu = min(NU, key=lambda v: score(res[v][:3])); best_nu[(e, sn, L)] = nu
            ts.append(res[nu][2].mean())
    tune_succ[e] = float(np.mean(ts)); print("ETA", e, "TUNE pooled success", round(tune_succ[e], 3), flush=True)
eb = max(ETAS, key=lambda e: tune_succ[e]); print("chosen ETA (TUNE):", eb)
print("TEST: cells = success / median gap dB / median pairs")
for e in sorted({1.1, eb, 1.05, 1.15}):
    nm.ETA = e; print("ETA", e)
    for sn in SC4:
        row = []
        for L in LV:
            sc = dict(SCEN[sn][0], noise_snr_db=L)
            G, P, OK, T = nm.evaluate(dict(base, nu=best_nu[(e, sn, L)]), sc, TEST, "MAD")
            row.append(f"{OK.mean():.2f}/{np.median(G):.1f}/{np.median(P):.1f}")
        print(f"  {sn[:26]:26s}", "  ".join(row), flush=True)
