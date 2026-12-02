"""sigma KNOWN: discrepancy stop (eta=1.1, degrees-of-freedom corrected, as in noise_study.py) instead of stop_rel, same 24 cells / seeds / protocol as auto_prune.py.
Configurations: S0 nu tuned per cell | S1 nu=1 | S2 nu_up (no esc) | S3 nu0clip (no esc); each with and without backward elimination (F chosen on TUNE).
AP_OUT=file dumps raw records; compare with the stop_rel records of auto_prune.py via auto_sigma_report.py.        python auto_sigma.py"""
import os, sys, pickle, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "imat_accel"))
from imat_accel import *
from post_prune import prune_path, select
from noise_study import NU, score, oracle_snr, GAP_OK
from config import SCEN, TUNE, TEST
from auto_prune import BASE, SCS, LEVELS, THR

ETA = 1.1
CFG = {"S1 nu=1": dict(nu=1.0), "S2 nu_up, no esc": dict(nu=1.0, nu_up=1.1), "S3 nu0clip, no esc": dict(nu0clip=(0.7, 1.0, 1.4))}


def one(pr, orc, kw):
    with np.errstate(all="ignore"): R = run(pr, maxit=150, stop_sigma=pr.sigma, eta=ETA, stop_dof=True, **dict(BASE, **kw))
    f = pr.snr(R.c); f = f if np.isfinite(f) else -50.0
    St = set(np.flatnonzero(pr.c_true)); S = set(np.flatnonzero(R.c)); st = bool(R.info["stopped"])
    rec = dict(stopped=st, gap=orc - f, pairs=R.info["stop_pairs"], miss=len(St - S), fals=len(S - St), ok=st and orc - f <= GAP_OK, thr={})
    p0 = pr.pairs
    with np.errstate(all="ignore"): steps = prune_path(pr, R.c, fmax=max(THR))
    for t in THR:
        c2, pp, k = (R.c, p0, 0) if not steps else select(steps, t, pr.N)
        f2 = pr.snr(c2); f2 = f2 if np.isfinite(f2) else -50.0; S2 = set(np.flatnonzero(c2))
        rec["thr"][t] = dict(gap=orc - f2, pairs=pp, k=k, lost=len(St & S) - len(St & S2), fals=len(S2 - St), ok=st and orc - f2 <= GAP_OK)
    return rec


def main():
    out = {}; t0 = time.time()
    for sn in SCS:
        for L in LEVELS:
            sc = dict(SCEN[sn][0], noise_snr_db=L); cell = (sn, L); out[cell] = {}
            prT = [make_problem(seed=s, **sc) for s in TUNE]; orT = [oracle_snr(p) for p in prT]
            def ev0(nu):
                r = [one(p, o, dict(nu=nu)) for p, o in zip(prT, orT)]
                return np.array([x["gap"] for x in r]), np.array([x["pairs"] for x in r]), np.array([x["ok"] for x in r])
            nu0 = min(NU, key=lambda v: score(ev0(v)))
            cfgs = dict({"S0 nu tuned": dict(nu=nu0)}, **CFG)
            for split, seeds in (("tune", TUNE), ("test", TEST)):
                prs = [make_problem(seed=s, **sc) for s in seeds]; ors = [oracle_snr(p) for p in prs]
                for cn, kw in cfgs.items(): out[cell].setdefault(cn, {})[split] = [one(p, o, kw) for p, o in zip(prs, ors)]
            print(f"{sn[:24]:24s} {L:2d} dB nu0={nu0} [{time.time()-t0:.0f}s]", flush=True)
    if os.environ.get("AP_OUT"): pickle.dump(out, open(os.environ["AP_OUT"], "wb"))


if __name__ == "__main__": main()
