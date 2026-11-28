"""Empirical check of the derivation behind T2 (proposal O2):
  (1) leakage RMS of u_j (j outside true and current support)  vs  lam*sqrt((1-p)/N)*||r||        (predicted ratio 1)
  (2) ||r|| vs sqrt(p)*||eps||                                                                       (predicted ratio 1)
  (3) max leakage / predicted RMS vs sqrt(2 ln N)                                                    (predicted <~ 1)
  (4) false inclusions of T1 vs T2, and a sweep of the safety factor nu.
Plain IMAT steps (lam=1.8), noise-free, runs stop at 40 dB.   python leakage_check.py"""
import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from imat_accel import *
from config import SCEN, TEST
B = json.load(open("results/bench.json"))["res"]; AB = json.load(open("results/ablation_t2.json"))
LAM, TARGET = 1.8, 40.0

def traj(pr, sched, par, maxit=120, nu_override=None, stop_at_hit=True):
    N = pr.N; c = np.zeros(N); St = pr.c_true != 0; leak_rec, fi = [], []; T0 = None; hit = None
    for k in range(1, maxit + 1):
        g, r = pr.grad(c); Sp = c != 0; u = c + LAM * g; leak = ~(St | Sp); rn = np.linalg.norm(r); eps = np.linalg.norm(pr.c_true - c)
        pred = LAM * np.sqrt((1 - pr.p) / N) * rn
        if leak.sum() > 10: leak_rec.append((np.sqrt(np.mean(u[leak] ** 2)), np.abs(u[leak]).max(), pred, rn, eps))
        if sched == "T1":
            if T0 is None: T0 = 0.9 * np.abs(u).max()
            tau = T0 * np.exp(-par * (k - 1))
        else: tau = par * np.sqrt(2 * np.log(N)) * pred
        c = np.where(np.abs(u) > tau, u, 0.0); fi.append(int(((c != 0) & ~St).sum()))
        if pr.snr(c) >= TARGET:
            hit = hit or k
            if stop_at_hit: break
    return np.array(leak_rec), fi, hit

def params(sn):
    return B[sn]["M0s (lam=1.8)"]["kw"]["alpha"], AB[sn]["T2+plain (site lam)"][2]["nu"]

def main():
    scs = ["S1a sparse K=30", "S1b sparse K=60", "S3a low-pass support K=40", "S3b burst loss K=30", "S4 filtered (fc=0.35N)"]
    out = {}; fig, axs = plt.subplots(2, 2, figsize=(11.5, 8)); colors = dict(zip(scs, ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]))
    box1, box2, box3, labs = [], [], [], []
    for sn in scs:
        scen, _ = SCEN[sn]; al, nu = params(sn); L = []
        for sd in TEST:
            rec, _, _ = traj(make_problem(seed=sd, **scen), "T2", nu); pr = make_problem(seed=sd, **scen)
            if len(rec): L.append(np.column_stack([rec, np.full(len(rec), pr.p)]))
        L = np.vstack(L); rms, mx, pred, rn, eps, p = L.T
        r1 = rms / pred; r2 = rn / (np.sqrt(p) * eps); r3 = mx / pred; r4 = rms / (LAM * rn / np.sqrt(1024))
        out[sn] = dict(n=int(len(L)), rms_over_pred_median=float(np.median(r1)), rms_iqr=[float(x) for x in np.percentile(r1, [25, 75])], r_over_sqrtp_eps_median=float(np.median(r2)),
                       rms_over_energy_ref_median=float(np.median(r4)), max_over_pred_median=float(np.median(r3)), max_over_pred_p95=float(np.percentile(r3, 95)), sqrt2lnN=float(np.sqrt(2 * np.log(1024))), nu=nu)
        axs[0, 0].scatter(pred, rms, s=5, alpha=.35, color=colors[sn], label=sn); box1.append(r1); box2.append(r3); labs.append(sn.split(" ")[0] + " " + sn.split(" ")[1])
    lim = [1e-5, 3]; axs[0, 0].plot(lim, lim, "k--", lw=1, label="prediction (ratio 1)"); axs[0, 0].set_xscale("log"); axs[0, 0].set_yscale("log"); axs[0, 0].set_xlim(lim); axs[0, 0].set_ylim(1e-6, 10)
    axs[0, 0].set_xlabel(r"predicted RMS $\lambda\sqrt{(1-p)/N}\,\|y-Gc\|$"); axs[0, 0].set_ylabel("measured RMS of $u_j$ off both supports\n(on the dashed line = prediction exact)"); axs[0, 0].set_title("(a) leakage level: prediction vs measurement"); axs[0, 0].legend(fontsize=6.5)
    bp = axs[0, 1].boxplot(box2, tick_labels=labs, showfliers=False); axs[0, 1].axhline(np.sqrt(2 * np.log(1024)), color="r", ls="--", label=r"$\sqrt{2\ln N}$ (threshold design)"); axs[0, 1].axhline(1, color="k", ls=":", lw=1)
    axs[0, 1].set_ylabel("max leakage / predicted RMS\n(near the red line = design matches)"); axs[0, 1].set_title(r"(b) is $\nu=1$ enough to clear the largest leakage?"); axs[0, 1].legend(fontsize=7); plt.setp(axs[0, 1].get_xticklabels(), rotation=25, ha="right", fontsize=7)
    # (c) nu sweep
    nus = [0.25, 0.5, 0.75, 0.9, 1, 1.1, 1.25, 1.5, 2, 4]; sw = {}
    for sn, c in (("S1a sparse K=30", "#1f77b4"), ("S1b sparse K=60", "#ff7f0e"), ("S3a low-pass support K=40", "#2ca02c")):
        scen, _ = SCEN[sn]; frac, med_it, succ = [], [], []
        for nu in nus:
            fm, hits = [], []
            for sd in TEST:
                _, fi, hit = traj(make_problem(seed=sd, **scen), "T2", nu); fm.append(max(fi)); hits.append(hit if hit else np.inf)
            fm, hits = np.array(fm), np.array(hits); frac.append(float((fm > 0).mean())); ok = np.isfinite(hits); med_it.append(float(np.median(hits[ok])) if ok.any() else np.nan); succ.append(float(ok.mean()))
        sw[sn] = dict(nu=nus, frac_runs_with_false_inclusion=frac, median_iters=med_it, success=succ)
        axs[1, 0].plot(nus, frac, "o-", color=c, label=sn); ax2 = axs[1, 0]
    axs[1, 0].axvline(1, color="gray", ls=":"); axs[1, 0].set_xscale("log"); axs[1, 0].set_xlabel(r"safety factor $\nu$ in T2"); axs[1, 0].set_ylabel("fraction of runs with any false inclusion\n(lower is better)"); axs[1, 0].set_title(r"(c) false inclusions versus $\nu$"); axs[1, 0].legend(fontsize=7)
    # (d) T1 vs T2 false inclusions over k (S1b)
    sn = "S1b sparse K=60"; scen, _ = SCEN[sn]; al, nu = params(sn)
    for sched, par, col, lab in (("T1", al, "#7f7f7f", f"T1 (alpha={al})"), ("T2", nu, "#2ca02c", f"T2 (nu={nu})")):
        M = np.full((len(TEST), 40), np.nan)
        for i, sd in enumerate(TEST):
            _, fi, hit = traj(make_problem(seed=sd, **scen), sched, par, maxit=40, stop_at_hit=False); M[i, :len(fi)] = fi
        axs[1, 1].plot(np.arange(1, 41), np.nanmean(M, 0), color=col, label=lab); axs[1, 1].fill_between(np.arange(1, 41), np.nanpercentile(M, 25, 0), np.nanpercentile(M, 75, 0), color=col, alpha=.15)
        out.setdefault("T1_vs_T2_S1b", {})[sched] = dict(par=par, mean_false_by_iter=[None if np.isnan(x) else float(x) for x in np.nanmean(M, 0)])
    axs[1, 1].set_xlabel("iteration $k$"); axs[1, 1].set_ylabel("number of false coefficients in $S_k$\n(lower is better)"); axs[1, 1].set_title("(d) false inclusions, fixed 40 iterations, S1b (mean, IQR)"); axs[1, 1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig("figures/fig_leakage.png", dpi=200, bbox_inches="tight"); out["nu_sweep"] = sw
    json.dump(out, open("results/leakage.json", "w"), indent=1)
    for sn in scs:
        o = out[sn]; print(f"{sn:28s} n={o['n']:4d} RMS/pred med {o['rms_over_pred_median']:.2f} IQR {o['rms_iqr'][0]:.2f}-{o['rms_iqr'][1]:.2f} | ||r||/(sqrt(p)||eps||) {o['r_over_sqrtp_eps_median']:.2f} | RMS/(lam*||r||/sqrt(N)) {o['rms_over_energy_ref_median']:.2f} | max/pred med {o['max_over_pred_median']:.2f} p95 {o['max_over_pred_p95']:.2f}  (sqrt2lnN={o['sqrt2lnN']:.2f}) nu={o['nu']}")
    for sched in ('T1','T2'):
        m=np.array(out['T1_vs_T2_S1b'][sched]['mean_false_by_iter'],float); print(sched,'S1b mean #false in S_k: peak %.1f at k=%d, k=10: %.1f, k=20: %.1f, k=30: %.1f'%(np.nanmax(m),np.nanargmax(m)+1,m[9],m[19],m[29]))
    for sn, v in sw.items(): print(sn); print("  nu   ", v["nu"]); print("  frac ", [round(x, 2) for x in v["frac_runs_with_false_inclusion"]]); print("  iters", v["median_iters"]); print("  succ ", [round(x, 2) for x in v["success"]])
if __name__ == "__main__": main()
