"""RESCUE-MAD (schedule 'mad', T5) and the sigma-free MAD stop under noise.            python noise_mad.py
Same protocol as noise_study.py: nu is tuned on the TUNE seeds and evaluated on the TEST seeds; quality = SNR gap to least squares
on the true support; success = stopped within the iteration cap AND gap <= 3 dB.
Four cells per scenario and noise level:   threshold T2 (residual norm) | T5 (MAD scale)   x   stop: discrepancy with the TRUE sigma | MAD stop (no sigma).
Writes results/noise_mad.json and results/noise_mad_table_{30,10}.tex."""
import json, numpy as np
from imat_accel import *
from config import SCEN, TUNE, TEST
from noise_study import SC4, LEVELS, GAP_OK, NU, oracle_snr, score

ETA, MAXIT = 1.1, 150
THR = {"T2+CG": dict(method="cg", schedule="residual", lam=1.8), "T5+CG": dict(method="cg", schedule="mad", lam=1.8)}
STOPS = ("sigma", "MAD")                                    # "sigma": discrepancy with the true sigma (as in noise_study.py); "MAD": stop_mad=ETA


def one(pr, kw, stop):
    with np.errstate(all="ignore"):
        if stop == "sigma": R = run(pr, maxit=MAXIT, stop_sigma=pr.sigma, eta=ETA, stop_dof=True, rec_t=True, **kw)
        else: R = run(pr, maxit=MAXIT, stop_mad=ETA, rec_t=True, **kw)
    f = pr.snr(R.c); f = f if np.isfinite(f) else -50.0
    T = R.info.get("T", [np.nan])[-1]                       # detection statistic at the last iteration that evaluated it
    return f, R.info["stop_pairs"], R.info["stopped"], T


def evaluate(kw, scen, seeds, stop):
    G, P, OK, T = [], [], [], []
    for sd in seeds:
        pr = make_problem(seed=sd, **scen); orc = oracle_snr(pr); f, p, st, t = one(pr, kw, stop)
        G.append(orc - f); P.append(p); OK.append(bool(st) and (orc - f) <= GAP_OK); T.append(t)
    return np.array(G), np.array(P), np.array(OK), np.array(T)


def main():
    res = {}
    for sn in SC4:
        res[sn] = {}
        for L in LEVELS:
            scen = dict(SCEN[sn][0], noise_snr_db=L); res[sn][L] = {}
            for tn, base in THR.items():
                for stop in STOPS:
                    mk = lambda nu: dict(base, nu=nu)
                    best = min(NU, key=lambda nu: score(evaluate(mk(nu), scen, TUNE, stop)[:3]))
                    G, P, OK, T = evaluate(mk(best), scen, TEST, stop)
                    res[sn][L][f"{tn}|{stop}"] = dict(nu=best, succ=float(OK.mean()), gap_med=float(np.median(G)), gap_q=[float(x) for x in np.percentile(G, [25, 75])],
                                                      pairs_med=float(np.median(P)), T_last_med=float(np.nanmedian(T)) if np.isfinite(T).any() else None)
            print(sn, L, {k: (round(v["gap_med"], 1), round(v["pairs_med"], 1), f"{v['succ']:.0%}") for k, v in res[sn][L].items()}, flush=True)
    json.dump({sn: {str(L): v for L, v in d.items()} for sn, d in res.items()}, open("results/noise_mad.json", "w"), indent=1)
    table(res)


def table(res):
    cols = [f"{tn}|{st}" for tn in THR for st in STOPS]
    for L in (30, 10):
        out = ["\\begin{tabular}{l" + "r" * len(cols) + "}\\toprule", f"Noise {L}~dB & " + " & ".join(c.replace("|", "/").replace("sigma", "$\\sigma$") for c in cols) + "\\\\\\midrule"]
        for sn in SC4:
            cells = []
            for c in cols:
                v = res[sn][L][c]; t = f"{round(v['gap_med'], 1) + 0.0:.1f}/{v['pairs_med']:.0f}"
                if v["succ"] < 1: t += "\\,{\\scriptsize(" + f"{v['succ']:.0%}".replace("%", "\\%") + ")}"
                cells.append(t)
            out.append(sn.split(" ")[0] + " " + sn.split(" ")[1] + " & " + " & ".join(cells) + "\\\\")
        out.append("\\bottomrule\\end{tabular}"); open(f"results/noise_mad_table_{L}.tex", "w").write("\n".join(out))


if __name__ == "__main__":
    main()
