"""Noise robustness study. Every method stops by the discrepancy principle ||y-Gc|| <= eta*sigma*sqrt(m) (sigma known),
i.e. WITHOUT oracle knowledge of the true signal. Quality = SNR gap to least squares on the true support ("oracle-support LS").
success = stopped within the iteration cap AND gap <= 3 dB.      python noise_study.py"""
import json, sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from imat_accel import *
from config import SCEN, TUNE, TEST, ALPHAS

NAIVE = sys.argv[1:] == ["naive"]      # `python noise_study.py naive`: first-version stop rule (no degrees-of-freedom correction, eta = 1.2); writes only results/noise_naive.json and the *_naive figures
SUF = "_naive" if NAIVE else ""
LEVELS = [40, 30, 20, 10]; GAP_OK = 3.0; ETA = 1.2 if NAIVE else 1.1; DOF = not NAIVE
SC4 = ["S1a sparse K=30", "S1b sparse K=60", "S3a low-pass support K=40", "S4 filtered (fc=0.35N)"]
NU = [0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0]; TH = [0.5, 0.7, 0.85]
METH = {
 "M0s":  ("run", lambda a: dict(method="plain", lam=1.8, alpha=a), ALPHAS),
 "M0":  ("run", lambda a: dict(method="plain", lam="richardson", alpha=a), ALPHAS),
 "M2":        ("run", lambda a: dict(method="cg", lam=1.8, alpha=a), ALPHAS),
 "T2":        ("run", lambda a: dict(method="plain", schedule="residual", lam="richardson", nu=a), NU),
 "T2+CG":     ("run", lambda a: dict(method="cg", schedule="residual", lam=1.8, nu=a), NU),
 "M5":        ("m5",  lambda a: dict(theta=a), TH),
}
COL = {"M0s": "#7f7f7f", "M0": "#8c564b", "M2": "#d62728", "T2": "#2ca02c", "T2+CG": "#17becf", "M5": "#9467bd"}

def oracle_snr(pr):
    idx = np.flatnonzero(pr.c_true); F = np.column_stack([pr.Fmv(idx, e) for e in np.eye(len(idx))])
    c = np.zeros(pr.N); c[idx] = np.linalg.solve(F, pr.At(pr.w * pr.y)[idx]); return pr.snr(c)

def one(kind, kw, pr, eta=ETA, stop=True, maxit=150):
    with np.errstate(all="ignore"):
        if kind == "run": R = run(pr, maxit=maxit, stop_sigma=(pr.sigma if stop else None), eta=eta, stop_dof=DOF, **kw)
        else: R = run_m5(pr, eta_d=(eta if stop else 0.0), stop_dof=DOF, **kw)
    f = pr.snr(R.c); f = f if np.isfinite(f) else -50.0
    return f, R.info["stop_pairs"], (R.info["stopped"] if stop else True)

def evaluate(kind, kw, scen, seeds, eta=ETA, stop=True):
    G, P, OK = [], [], []
    for sd in seeds:
        pr = make_problem(seed=sd, **scen); orc = oracle_snr(pr); f, p, st = one(kind, kw, pr, eta, stop)
        G.append(orc - f); P.append(p); OK.append(bool(st) and (orc - f) <= GAP_OK)
    return np.array(G), np.array(P), np.array(OK)

def peaks(res):
    """Attainable quality: best SNR along the trajectory (oracle stop; no stop rule), 60 iterations / M5 until it ends."""
    for sn in SC4:
        for L in LEVELS:
            scen = dict(SCEN[sn][0], noise_snr_db=L)
            for mn, (kind, mk, grid) in METH.items():
                kw = res[sn][L][mn]["kw"]; G, PP = [], []
                for sd in TEST:
                    pr = make_problem(seed=sd, **scen); orc = oracle_snr(pr)
                    with np.errstate(all="ignore"):
                        R = run(pr, maxit=60, **kw) if kind == "run" else run_m5(pr, eta_d=0.0, **kw)
                    h = np.array([[a, b if np.isfinite(b) else -50] for a, b in R.hist]); i = int(np.argmax(h[:, 1])); G.append(orc - h[i, 1]); PP.append(h[i, 0])
                res[sn][L][mn]["peak_gap_med"] = float(np.median(G)); res[sn][L][mn]["peak_pairs_med"] = float(np.median(PP))
    return res

def score(r):
    G, P, OK = r; return (-OK.mean(), np.median(P[OK]) if OK.any() else np.inf)

def main():
    res = {}
    for sn in SC4:
        base = SCEN[sn][0]; res[sn] = {}
        for L in LEVELS:
            scen = dict(base, noise_snr_db=L); res[sn][L] = {}
            for mn, (kind, mk, grid) in METH.items():
                best = min(grid, key=lambda g: score(evaluate(kind, mk(g), scen, TUNE)))
                G, P, OK = evaluate(kind, mk(best), scen, TEST)
                res[sn][L][mn] = dict(par=best, kw=mk(best), succ=float(OK.mean()), gap_med=float(np.median(G)), gap_q=[float(x) for x in np.percentile(G, [25, 75])],
                                      pairs_med=float(np.median(P)), pairs_succ_med=float(np.median(P[OK])) if OK.any() else None)
            print(sn, L, {m: (round(v["gap_med"], 1), round(v["pairs_med"], 1), f"{v['succ']:.0%}") for m, v in res[sn][L].items()}, flush=True)
    res = peaks(res); extra = {}
    # no-stop: what each method delivers if run to a fixed budget (100 iterations / M5 without discrepancy rule)
    for sn in ("S1a sparse K=30", "S1b sparse K=60"):
        for L in (30, 10):
            scen = dict(SCEN[sn][0], noise_snr_db=L); extra[f"nostop|{sn}|{L}"] = {}
            for mn, (kind, mk, grid) in METH.items():
                kw = res[sn][L][mn]["kw"]; G, P, OK = evaluate(kind, kw, scen, TEST, stop=False)
                extra[f"nostop|{sn}|{L}"][mn] = dict(gap_med=float(np.median(G)), gap_q=[float(x) for x in np.percentile(G, [25, 75])])
    # nu window under noise (S1a)
    for L in (30, 10):
        scen = dict(SCEN["S1a sparse K=30"][0], noise_snr_db=L); nus = [0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0]
        for mn, mk in (("T2", METH["T2"][1]), ("T2+CG", METH["T2+CG"][1])):
            sc, gp = [], []
            for nu in nus:
                G, P, OK = evaluate("run", mk(nu), scen, TEST); sc.append(float(OK.mean())); gp.append(float(np.median(G)))
            extra[f"nu|{L}|{mn}"] = dict(nu=nus, succ=sc, gap=gp)
    # sensitivity to a misspecified sigma (eta = assumed/true)
    scen = dict(SCEN["S1a sparse K=30"][0], noise_snr_db=30); etas = [0.5, 0.8, 1.0, 1.1, 1.3, 1.6, 2.0, 3.0]
    for mn in ("M0", "T2+CG", "M5"):
        kind, mk, _ = METH[mn]; kw = res["S1a sparse K=30"][30][mn]["kw"]; gp, sc = [], []
        for e in etas:
            G, P, OK = evaluate(kind, kw, scen, TEST, eta=e); gp.append(float(np.median(G))); sc.append(float(OK.mean()))
        extra[f"eta|{mn}"] = dict(eta=etas, gap=gp, succ=sc)
    json.dump(dict(res={sn: {str(L): v for L, v in d.items()} for sn, d in res.items()}, extra=extra), open(f"results/noise{SUF}.json", "w"), indent=1)
    figures(res, extra)
    if not NAIVE: table(res)

def figures(res, extra):
    fig, axs = plt.subplots(4, 4, figsize=(15, 12.5), sharex=True)
    for j, sn in enumerate(SC4):
        for mn in METH:
            g = [res[sn][L][mn]["gap_med"] for L in LEVELS]; q1 = [res[sn][L][mn]["gap_q"][0] for L in LEVELS]; q3 = [res[sn][L][mn]["gap_q"][1] for L in LEVELS]
            axs[0, j].errorbar(LEVELS, g, [np.array(g) - q1, np.array(q3) - np.array(g)], color=COL[mn], marker="o", ms=4, capsize=2, label=mn, lw=1.4)
            axs[1, j].plot(LEVELS, [res[sn][L][mn]["succ"] for L in LEVELS], color=COL[mn], marker="o", ms=4, lw=1.4)
            axs[2, j].plot(LEVELS, [res[sn][L][mn]["pairs_med"] for L in LEVELS], color=COL[mn], marker="o", ms=4, lw=1.4)
            axs[3, j].plot(LEVELS, [res[sn][L][mn]["peak_gap_med"] for L in LEVELS], color=COL[mn], marker="o", ms=4, lw=1.4)
        axs[0, j].axhline(GAP_OK, color="k", ls=":", lw=1); axs[0, j].set_title(sn); axs[2, j].set_yscale("log"); axs[3, j].set_xlabel("sample noise level (SNR, dB)"); axs[3, j].axhline(GAP_OK, color="k", ls=":", lw=1)
    axs[0, 0].set_ylabel("SNR gap to oracle-support LS (dB)\nmedian, IQR  (lower = better)"); axs[1, 0].set_ylabel(f"success rate  (higher is better)\n(stopped and gap $\\leq${GAP_OK:.0f} dB)"); axs[2, 0].set_ylabel("transform pairs at stop (median)\n(lower is better)"); axs[3, 0].set_ylabel("attainable gap (dB): best SNR on the run,\noracle stop, not a real rule  (lower is better)")
    axs[0, 0].legend(fontsize=7, ncol=2); axs[0, 0].invert_xaxis()
    fig.tight_layout(); fig.savefig(f"figures/fig_noise_robust{SUF}.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.5))
    for L, ls in ((30, "-"), (10, "--")):
        for mn in ("T2", "T2+CG"):
            e = extra[f"nu|{L}|{mn}"]; axs[0, 0].plot(e["nu"], e["succ"], ls, color=COL[mn], marker="o", ms=4, label=f"{mn}, noise {L} dB")
    axs[0, 0].axvline(1, color="gray", ls=":"); axs[0, 0].set_xscale("log"); axs[0, 0].set_xlabel(r"safety factor $\nu$ of T2"); axs[0, 0].set_ylabel("success rate (S1a)  (higher is better)"); axs[0, 0].set_title(r"(a) $\nu$ window under noise"); axs[0, 0].legend(fontsize=7)
    for mn in ("M0", "T2+CG", "M5"):
        e = extra[f"eta|{mn}"]; axs[0, 1].plot(e["eta"], e["gap"], color=COL[mn], marker="o", ms=4, label=mn)
    axs[0, 1].axhline(GAP_OK, color="k", ls=":", lw=1); axs[0, 1].axvline(1, color="gray", ls=":"); axs[0, 1].set_xscale("log"); axs[0, 1].set_xlabel(r"assumed / true noise level $\eta$ in the stop rule")
    axs[0, 1].set_ylabel("SNR gap to oracle (dB), median\n(lower is better)"); axs[0, 1].set_title("(b) misspecified $\\sigma$ (S1a, 30 dB)"); axs[0, 1].legend(fontsize=7)
    for ax, key, t in ((axs[1, 0], "nostop|S1a sparse K=30|30", "(c) no stop rule, S1a, 30 dB"), (axs[1, 1], "nostop|S1b sparse K=60|10", "(d) no stop rule, S1b, 10 dB")):
        d = extra[key]; names = list(d); ax.bar(range(len(names)), [d[n]["gap_med"] for n in names], color=[COL[n] for n in names])
        ax.errorbar(range(len(names)), [d[n]["gap_med"] for n in names], [[d[n]["gap_med"] - d[n]["gap_q"][0] for n in names], [d[n]["gap_q"][1] - d[n]["gap_med"] for n in names]], fmt="none", ecolor="k", capsize=3, lw=1)
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=20, fontsize=8); ax.set_ylabel("SNR gap to oracle after fixed budget (dB)\n(lower is better)"); ax.set_title(t); ax.axhline(GAP_OK, color="k", ls=":", lw=1)
    fig.tight_layout(); fig.savefig(f"figures/fig_noise_extra{SUF}.png", dpi=200, bbox_inches="tight"); plt.close(fig)

def table(res):
    for L in (30, 10):
        out = ["\\begin{tabular}{l" + "r" * len(METH) + "}\\toprule", f"Noise {L}~dB & " + " & ".join(METH) + "\\\\\\midrule"]
        for sn in SC4:
            cells = []
            for mn in METH:
                v = res[sn][L][mn]; t = f"{round(v['gap_med'], 1) + 0.0:.1f}/{v['pairs_med']:.0f}"
                if v["succ"] < 1: t += "\\,{\\scriptsize(" + f"{v['succ']:.0%}".replace("%", "\\%") + ")}"
                t += f" [{round(v['peak_gap_med'], 1) + 0.0:.1f}]"; cells.append(t)
            out.append(sn.split(" ")[0] + " " + sn.split(" ")[1] + " & " + " & ".join(cells) + "\\\\")
        out.append("\\bottomrule\\end{tabular}"); open(f"results/noise_table_{L}.tex", "w").write("\n".join(out))
if __name__ == "__main__":
    if sys.argv[1:] == ["peaks"]:      # add attainable-gap data to an existing results/noise.json
        d = json.load(open("results/noise.json")); res = {sn: {int(L): v for L, v in dd.items()} for sn, dd in d["res"].items()}
        res = peaks(res); d["res"] = {sn: {str(L): v for L, v in dd.items()} for sn, dd in res.items()}; json.dump(d, open("results/noise.json", "w"), indent=1); figures(res, d["extra"]); table(res)
    else: main()
