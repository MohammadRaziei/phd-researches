"""Main method (T2+CG, nu=1, stop_rel=0.01, backward elimination) at another N.  K is scaled with N (K/N as in the N=1024 scenarios), p, burst length 8 and
the filter cut-off fraction are unchanged; S1c (geometric amplitudes 0.85^i) is left out because its dynamic range depends on K.
Same protocol as auto_prune.py (8 TUNE / 20 TEST seeds, success = stopped and gap <= 3 dB).       python auto_N.py N      (AP_OUT=file dumps raw records)"""
import os, sys, pickle, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "imat_accel"))
from imat_accel import *
from post_prune import prune_path, select
from noise_study import oracle_snr, GAP_OK
from config import SCEN, TUNE, TEST
from auto_prune import BASE, LEVELS

N = int(sys.argv[1]); TOL = 0.01
THR = [4, 6, 9, 11, 14, 17, 20, 30, 45]
SCS = ["S1a sparse K=30", "S1b sparse K=60", "S3a low-pass support K=40", "S4 filtered (fc=0.35N)", "S3b burst loss K=30"]
CFG = {"C1 nu=1": dict(nu=1.0), "C4 nu_up, no esc": dict(nu=1.0, nu_up=1.1)}


def scen(sn, L):
    kw = dict(SCEN[sn][0]); kw["N"] = N
    if "K" in kw: kw["K"] = max(2, round(kw["K"] * N / 1024))
    return dict(kw, noise_snr_db=L)


def one(pr, orc, kw):
    with np.errstate(all="ignore"): R = run(pr, maxit=150, stop_rel=TOL, **dict(BASE, **kw))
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
            sc = scen(sn, L); out[(sn, L)] = {}
            for split, seeds in (("tune", TUNE), ("test", TEST)):
                prs = [make_problem(seed=s, **sc) for s in seeds]; ors = [oracle_snr(p) for p in prs]
                for cn, kw in CFG.items(): out[(sn, L)].setdefault(cn, {})[split] = [one(p, o, kw) for p, o in zip(prs, ors)]
            print(f"N={N} {sn[:24]:24s} K={sc.get('K')} {L:2d} dB [{time.time()-t0:.0f}s]", flush=True)
    if os.environ.get("AP_OUT"): pickle.dump(out, open(os.environ["AP_OUT"], "wb"))


if __name__ == "__main__": main()
