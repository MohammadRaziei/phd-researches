import os
IMAT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "imat_accel")
import sys, itertools, numpy as np
sys.path.insert(0, IMAT_DIR)
from imat_accel import *
import noise_mad as nm
from noise_study import SC4, NU, score, oracle_snr, GAP_OK
from config import SCEN, TUNE, TEST
base = nm.THR["T2+CG"]; LV = [40, 30, 20]
class Stop(Exception): pass
def one(pr, nu, q, d):
    orig = pr.grad; st = dict(S=[], rn=[], last=None)
    def g(c):
        out = orig(c)
        if st["last"] is not None and np.array_equal(st["last"], c): return out
        st["last"] = c.copy(); S = c != 0; rn = float(np.linalg.norm(out[1]))
        st["S"].append(S.tobytes()); st["rn"].append(rn)
        if S.any() and len(st["S"]) > q:
            if all(s == st["S"][-1] for s in st["S"][-q:]) and st["rn"][-1] > (1 - d) * st["rn"][-2]:
                raise Stop(c.copy())
        return out
    pr.grad = g
    try:
        with np.errstate(all="ignore"): R = run(pr, maxit=150, **dict(base, nu=nu)); c = R.c; stopped = False
    except Stop as e: c = e.args[0]; stopped = True
    pr.grad = orig; f = pr.snr(c); f = f if np.isfinite(f) else -50.0
    return stopped, pr.pairs, f
def ev(sc, seeds, nu, q, d):
    G, P, OK = [], [], []
    for s in seeds:
        pr = make_problem(seed=s, **sc); orc = oracle_snr(pr); stp, p, f = one(pr, nu, q, d)
        G.append(orc - f); P.append(p); OK.append(stp and (orc - f) <= GAP_OK)
    return np.array(G), np.array(P), np.array(OK)
grid = [(q, d) for q in (2, 3, 4) for d in (0.01, 0.03, 0.1)]
tune_s = {}; nus = {}
for q, d in grid:
    ts = []
    for sn in SC4:
        for L in LV:
            sc = dict(SCEN[sn][0], noise_snr_db=L); r = {nu: ev(sc, TUNE, nu, q, d) for nu in NU}
            nu = min(NU, key=lambda v: score(r[v])); nus[(q, d, sn, L)] = nu; ts.append(r[nu][2].mean())
    tune_s[(q, d)] = float(np.mean(ts)); print("q,delta", q, d, "TUNE pooled success", round(tune_s[(q, d)], 3), flush=True)
best = max(grid, key=lambda k: tune_s[k]); print("chosen (TUNE):", best)
print("TEST cells: success / median gap dB / median pairs   | cols 40,30,20 dB")
for sn in SC4:
    row = []
    for L in LV:
        sc = dict(SCEN[sn][0], noise_snr_db=L); G, P, OK = ev(sc, TEST, nus[(*best, sn, L)], *best)
        row.append(f"{OK.mean():.2f}/{np.median(G):.1f}/{np.median(P):.1f}")
    print(f"  {sn[:26]:26s}", "  ".join(row), flush=True)
