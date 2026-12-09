"""Test (not part of the paper): is the entry threshold the cause of the failures at p=0.15 and p=0.7 seen in exp_scen.py?
RESCUE's threshold is kappa*||r||, kappa = nu*sqrt(2 ln N)*sqrt((1-p)/N).  For noise-only coordinates the gradient has sd ~ sigma*sqrt(p) and ||r|| ~ sigma*sqrt(pN), so the
threshold is  nu*sqrt(2 ln N)*sqrt(1-p)  gradient-sd units, i.e. 3.1 sd at p=0.3 (nu=1) but ~2.0 sd at p=0.7 and ~3.4 sd at p=0.15.
Pre-specified rule (derived before running, not tuned on these seeds): keep that quantity at its p=0.3 value, nu_rule(p) = sqrt(0.7/(1-p)).
Grid: p in {0.15, 0.3, 0.7}, K=30, nu in {0.5, 0.75, 1, 1.5, 2, 3, nu_rule}, noise 40/20/10 dB, 40 fresh seeds (101000+); core then prune(a=5, tol=1e-3, ncg=80).
Usage: python3 exp_nu.py -> results/nu_pscan.json"""
import json, os, numpy as np
from core import make_problem, oracle_snr
from rescue import rescue_core, prune
from exp_rescue import gap, GAP_OK, LEVELS

S0, NS = 101000, 40
NUS = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, "rule"]


def one(p, L, seed, nu):
    pr = make_problem(K=30, p=p, noise_snr_db=L, seed=seed); orc = oracle_snr(pr); T = set(np.flatnonzero(pr.c_true).tolist())
    v = float(np.sqrt(0.7 / (1 - pr.p))) if nu == "rule" else nu
    with np.errstate(all="ignore"):
        R = rescue_core(pr, nu=v, tol=0.01, maxit=150, track=False); st = bool(R.info["stopped"]); p0 = R.info["stop_pairs"]; c0 = R.c.copy(); S0_ = set(np.flatnonzero(c0).tolist())
        pr.pairs = p0; c1 = prune(pr, c0, a=5.0, tol=1e-3, ncg=80)[0] if len(S0_) >= 2 else c0; S1 = set(np.flatnonzero(c1).tolist())
        return dict(ok=bool(st and gap(pr, c1, orc) <= GAP_OK), pairs=float(pr.pairs), stopped=st, s_core=len(S0_), false_core=len(S0_ - T), missed_core=len(T - S0_), false=len(S1 - T), missed=len(T - S1), nu=v)


if __name__ == "__main__":
    res = {}
    for p in (0.15, 0.3, 0.7):
        for nu in NUS:
            res[f"{p}|{nu}"] = {str(L): [one(p, L, S0 + i, nu) for i in range(NS)] for L in LEVELS}
    os.makedirs("results", exist_ok=True); json.dump(res, open("results/nu_pscan.json", "w")); print("done")
