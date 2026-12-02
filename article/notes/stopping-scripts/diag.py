import os
IMAT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "imat_accel")
import sys, numpy as np
sys.path.insert(0, IMAT_DIR)
from imat_accel import *
import noise_mad as nm
from noise_study import NU, score, oracle_snr, GAP_OK
from config import SCEN, TUNE, TEST
base = nm.THR["T2+CG"]; TOL = 0.01
def go(pr, nu):
    with np.errstate(all="ignore"): return run(pr, maxit=150, stop_rel=TOL, **dict(base, nu=nu))
def ev(sc, seeds, nu):
    G, P, OK = [], [], []
    for s in seeds:
        pr = make_problem(seed=s, **sc); orc = oracle_snr(pr); R = go(pr, nu); f = pr.snr(R.c); f = f if np.isfinite(f) else -50.0
        G.append(orc - f); P.append(R.info["stop_pairs"]); OK.append(bool(R.info["stopped"]) and orc - f <= GAP_OK)
    return np.array(G), np.array(P), np.array(OK)
for sn, L in [("S1b sparse K=60", 30), ("S1b sparse K=60", 20), ("S3a low-pass support K=40", 20), ("S1a sparse K=30", 20)]:
    sc = dict(SCEN[sn][0], noise_snr_db=L); r = {nu: ev(sc, TUNE, nu) for nu in NU}; nu = min(NU, key=lambda v: score(r[v]))
    print(f"\n{sn} @ {L} dB, nu={nu}")
    cnt = dict(ok=0, never_stopped=0, early_missing=0, stopped_false_incl=0, stopped_other=0)
    for s in TEST:
        pr = make_problem(seed=s, **sc); orc = oracle_snr(pr); R = go(pr, nu); f = pr.snr(R.c); f = f if np.isfinite(f) else -50.0
        gap = orc - f; St = np.flatnonzero(pr.c_true); S = np.flatnonzero(R.c)
        miss = len(set(St) - set(S)); fals = len(set(S) - set(St)); stp = bool(R.info["stopped"])
        if stp and gap <= GAP_OK: cnt["ok"] += 1; continue
        kind = "never_stopped" if not stp else ("early_missing" if miss > 0 else ("stopped_false_incl" if fals > 0 else "stopped_other"))
        cnt[kind] += 1
        print(f"  seed {s}: {kind:18s} stopped={stp} pairs={R.info['stop_pairs']:.1f} |S|={len(S)} (K={len(St)}) missing={miss} false={fals} gap={gap:.1f} dB")
    print("  counts:", cnt)
