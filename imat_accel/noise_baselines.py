"""Noise study with the literature baselines, on the protocol of noise_study.py: every method stops by the discrepancy principle
||y - A x|| <= eta sigma sqrt(m - |S|) (sigma known, eta = 1.1, dof correction), WITHOUT knowing the true signal; quality = SNR gap to least squares on the true
support (oracle LS); success = stopped within 150 iterations and gap <= 3 dB.  4 scenarios x noise levels 40/30/20/10 dB, 20 TEST seeds, parameters tuned on the TUNE seeds.
Baselines: CGIHT restarted / CGIHT / NIHT / HTP with the true K, CGIHT-R and HTP with K_hat = 1.25 K, AMP as published (soft-threshold output, theta tuned) and AMP + LS (least squares on the final support, CG counted in the pairs), and T2+CG with the known K used as a cap
(nu tuned).  The IMAT-family results (T2, T2+CG, M0) are read from results/noise.json (same seeds, same protocol).   Writes results/noise_baselines.json.   python noise_baselines.py"""
import json
import numpy as np
from config import SCEN, TUNE, TEST
from imat_accel import make_problem, run
from baselines import run_baseline
from noise_study import oracle_snr, LEVELS, SC4, GAP_OK, ETA, DOF

MAXIT = 150
THETAS = (0.8, 1.0, 1.2, 1.5, 1.8, 2.2, 2.8, 3.5, 4.5)            # wider than in bench_baselines.py: noise needs a larger threshold
NU_CAP = (0.3, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0)
FIXED = [("CGIHT-R (K)", "cgiht_r", 1.0), ("CGIHT-R (1.25K)", "cgiht_r", 1.25), ("CGIHT (K)", "cgiht", 1.0), ("NIHT (K)", "niht", 1.0), ("HTP (K)", "htp", 1.0), ("HTP (1.25K)", "htp", 1.25)]
_orc = {}


def orc(sn, L, sd, pr):
    key = (sn, L, sd)
    if key not in _orc: _orc[key] = oracle_snr(pr)
    return _orc[key]


def one(sn, L, sd, scen, fn):
    pr = make_problem(seed=sd, **scen); R = fn(pr)
    f = pr.snr(R.c); f = f if np.isfinite(f) else -50.0
    return orc(sn, L, sd, pr) - f, R.info["stop_pairs"], bool(R.info["stopped"])


def evaluate(sn, L, scen, seeds, fn):
    G, P, OK = [], [], []
    for sd in seeds:
        g, p, st = one(sn, L, sd, scen, fn); G.append(g); P.append(p); OK.append(st and g <= GAP_OK)
    return np.array(G), np.array(P), np.array(OK)


def score(r):
    G, P, OK = r; return (-OK.mean(), np.median(P[OK]) if OK.any() else np.inf)


def summary(r, par=None):
    G, P, OK = r
    return dict(par=par, succ=float(OK.mean()), gap_med=float(np.median(G)), gap_q=[float(x) for x in np.percentile(G, [25, 75])], pairs_med=float(np.median(P)),
                pairs_succ_med=float(np.median(P[OK])) if OK.any() else None)


def main(path="results/noise_baselines.json"):
    ref = json.load(open("results/noise.json"))["res"]; res = {}
    for sn in SC4:
        base = SCEN[sn][0]; K = base["K"]; res[sn] = {}
        for L in LEVELS:
            scen = dict(base, noise_snr_db=L); out = res[sn][str(L)] = {}
            for label, name, f in FIXED:
                Kh = max(1, int(round(f * K)))
                out[label] = summary(evaluate(sn, L, scen, TEST, lambda pr: run_baseline(name, pr, maxit=MAXIT, K=Kh, stop_sigma=pr.sigma, eta=ETA, stop_dof=DOF)), Kh)
            for label, deb in (("AMP", False), ("AMP + LS", True)):
                fa = lambda t: (lambda pr: run_baseline("amp", pr, maxit=MAXIT, theta=t, debias=deb, stop_sigma=pr.sigma, eta=ETA, stop_dof=DOF))
                th = min(THETAS, key=lambda t: score(evaluate(sn, L, scen, TUNE, fa(t))))
                out[label] = summary(evaluate(sn, L, scen, TEST, fa(th)), th)
            def cap(nu): return lambda pr: run(pr, maxit=MAXIT, method="cg", schedule="residual", lam=1.8, nu=nu, kcap=K, stop_sigma=pr.sigma, eta=ETA, stop_dof=DOF)
            nu = min(NU_CAP, key=lambda v: score(evaluate(sn, L, scen, TUNE, cap(v))))
            out["T2+CG + cap (K)"] = summary(evaluate(sn, L, scen, TEST, cap(nu)), nu)
            for m in ("T2", "T2+CG", "M0"):                                    # IMAT family without K: from noise_study.py (same protocol and seeds)
                r = ref[sn][str(L)][m]; out[m] = dict(par=r["par"], succ=r["succ"], gap_med=r["gap_med"], gap_q=r["gap_q"], pairs_med=r["pairs_med"], pairs_succ_med=r["pairs_succ_med"])
            print(sn[:20], L, {m: (f"{v['succ']:.0%}", round(v["gap_med"], 1), v["pairs_succ_med"]) for m, v in out.items()}, flush=True)
    json.dump(res, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
