"""Ideas 1+2 of the stopping notes: stop_rel + automatic nu (nu_up / nu0clip)  and  post-stop backward elimination (imat_accel/post_prune.py).
Protocol as in rel.py: nu / thresholds chosen on the 8 TUNE seeds, numbers on the 20 TEST seeds; success = stopped and gap to oracle-support LS <= 3 dB.
Only the C0 configuration knows the noise level (its nu is tuned per cell, as in the earlier study); C1-C3 use nothing about sigma.
Prints only; if AP_OUT is set, also dumps the raw per-seed records there (pickle).         python auto_prune.py
"""
import os, sys, pickle, time, numpy as np
IMAT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "imat_accel")
sys.path.insert(0, IMAT_DIR)
from imat_accel import *
from post_prune import prune_path, select
from noise_study import NU, score, oracle_snr, GAP_OK
from config import SCEN, TUNE, TEST

TOL = 0.01
BASE = dict(method="cg", schedule="residual", lam=1.8)
SCS = ["S1a sparse K=30", "S1b sparse K=60", "S3a low-pass support K=40", "S4 filtered (fc=0.35N)", "S3b burst loss K=30", "S1c separated mags K=40"]
LEVELS = [40, 30, 20, 10]
THR = [3, 4, 6, 9, 14, 20, 30, 45]
CFG = {"C1 nu=1": dict(nu=1.0),
       "C2 nu_up": dict(nu=1.0, esc=True, nu_up=1.1),
       "C3 nu0clip": dict(nu0clip=(0.7, 1.0, 1.4), esc=True),
       "C4 nu_up, no esc": dict(nu=1.0, nu_up=1.1),
       "C5 nu0clip, no esc": dict(nu0clip=(0.7, 1.0, 1.4))}      # C0 (nu tuned per cell, sigma known) is added per cell


def one(pr, orc, kw):
    with np.errstate(all="ignore"): R = run(pr, maxit=150, stop_rel=TOL, **dict(BASE, **kw))
    f = pr.snr(R.c); f = f if np.isfinite(f) else -50.0
    St = set(np.flatnonzero(pr.c_true)); S = set(np.flatnonzero(R.c))
    rec = dict(stopped=bool(R.info["stopped"]), gap=orc - f, pairs=R.info["stop_pairs"], miss=len(St - S), fals=len(S - St),
               ok=bool(R.info["stopped"]) and orc - f <= GAP_OK, thr={})
    p0 = pr.pairs
    with np.errstate(all="ignore"): steps = prune_path(pr, R.c, fmax=max(THR))
    for t in THR:
        if not steps: c2, pp, k = R.c, p0, 0
        else: c2, pp, k = select(steps, t, pr.N)
        f2 = pr.snr(c2); f2 = f2 if np.isfinite(f2) else -50.0
        S2 = set(np.flatnonzero(c2))
        rec["thr"][t] = dict(gap=orc - f2, pairs=pp, k=k, lost=len(St & S) - len(St & S2), fals=len(S2 - St),
                             ok=bool(R.info["stopped"]) and orc - f2 <= GAP_OK)
    return rec


def main():
    out = {}; t0 = time.time()
    for sn in SCS:
        for L in LEVELS:
            sc = dict(SCEN[sn][0], noise_snr_db=L); cell = (sn, L); out[cell] = {}
            prT = [(make_problem(seed=s, **sc)) for s in TUNE]; orT = [oracle_snr(p) for p in prT]
            def ev0(nu):
                r = [one(p, o, dict(nu=nu)) for p, o in zip(prT, orT)]
                ok = np.array([x["ok"] for x in r]); P = np.array([x["pairs"] for x in r])
                return np.array([x["gap"] for x in r]), P, ok
            nu0 = min(NU, key=lambda v: score(ev0(v)))
            cfgs = dict({"C0 nu tuned (sigma known)": dict(nu=nu0)}, **CFG)
            for split, seeds in (("tune", TUNE), ("test", TEST)):
                prs = [make_problem(seed=s, **sc) for s in seeds]; ors = [oracle_snr(p) for p in prs]
                for cn, kw in cfgs.items(): out[cell].setdefault(cn, {})[split] = [one(p, o, kw) for p, o in zip(prs, ors)]
            print(f"{sn[:24]:24s} {L:2d} dB  nu0={nu0}  [{time.time()-t0:.0f}s]", flush=True)
    if os.environ.get("AP_OUT"): pickle.dump(out, open(os.environ["AP_OUT"], "wb"))
    return out


if __name__ == "__main__": main()
