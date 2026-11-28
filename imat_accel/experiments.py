"""Produces every figure (PNG, figures/) and LaTeX table (results/) used in the report.
Run  python bench.py  first (tuned benchmark), then  python experiments.py [e1 e2 ...]"""
import json, os, sys, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from imat_accel import *
import bench
from bench import SCEN, TEST, TUNE, ALPHAS, NU_GRID, run_cfg, evaluate, tune

os.makedirs("figures", exist_ok=True); os.makedirs("results", exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": .3, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "legend.fontsize": 8})
B = json.load(open("results/bench.json"))["res"]
COL = {"M0s (lam=1.8)": "#7f7f7f", "M0 size rule": "#bcbd22", "M0": "#8c564b", "M1 Chebyshev": "#1f77b4",
       "M1 keep params": "#17becf", "M2 CG": "#d62728", "M2+M4 precond.": "#e377c2", "T2 residual+M2": "#2ca02c",
       "T3 growth+M2": "#ff7f0e", "M5 event-driven": "#9467bd"}
def ok_arr(v): return np.array([np.nan if x is None else x for x in v], float)
def save(fig, name): fig.savefig(f"figures/{name}.png"); plt.close(fig); print("saved", name, flush=True)

def snr_grid(hist, grid):
    P = np.array([h[0] for h in hist]); S = np.nan_to_num(np.array([h[1] for h in hist]), nan=0, neginf=0, posinf=120)
    i = np.searchsorted(P, grid, side="right") - 1
    return np.where(i >= 0, np.minimum(S[np.clip(i, 0, None)], 120), 0.0)

def curves(sn, meths, ax, budget=70, names=None):
    scen, target = SCEN[sn]; grid = np.arange(0, budget + 1)
    for mn in meths:
        e = B[sn][mn]; M = np.array([snr_grid(run_cfg(e["kind"], e["kw"], make_problem(seed=s, **scen), None, 300).hist, grid) for s in TEST])
        ax.plot(grid, np.median(M, 0), color=COL[mn], lw=1.8, label=(names or {}).get(mn, mn))
        ax.fill_between(grid, *np.percentile(M, [25, 75], 0), color=COL[mn], alpha=.12)
    ax.axhline(target, color="k", ls=":", lw=1); ax.set_ylim(0, 85); ax.set_xlim(0, budget)
    ax.set_xlabel("transform pairs (incl. Lanczos / CG cost)"); ax.set_title(sn)

# ---------------------------------------------------------------- E1 fixed support: validates Props. 1-3
def e1():
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4)); out = {}
    for ax, K in zip(axs, (60, 200)):
        pr = make_problem(N=1024, K=K, p=0.3, seed=2); idx = np.flatnonzero(pr.c_true)
        a, b = measure_kappa(pr, idx); gam = 2 / (a + b); rho = (b - a) / (b + a); sig = (np.sqrt(b) - np.sqrt(a)) / (np.sqrt(b) + np.sqrt(a))
        bS = pr.At(pr.w * pr.y)[idx]; xs = pr.c_true[idx]; err = lambda x: np.linalg.norm(x - xs) / np.linalg.norm(xs); nit = 160
        x = np.zeros(K); Ep = [1.0]
        for _ in range(nit): x = x + gam * (bS - pr.Fmv(idx, x)); Ep.append(err(x))
        h0 = np.zeros(K); h1 = h0 + gam * (bS - pr.Fmv(idx, h0)); cc = 2.0; Ec = [1.0, err(h1)]; holds = True
        for n in range(2, nit + 1):
            cc = 1 / (1 - rho ** 2 * cc / 4); h2 = h1 + (cc - 1) * (h1 - h0) + cc * gam * (bS - pr.Fmv(idx, h1)); h0, h1 = h1, h2; Ec.append(err(h1))
            holds &= Ec[-1] <= 2 * sig ** n / (1 + sig ** (2 * n)) * (1 + 1e-9) + 1e-13
        Eg = [1.0]; cg_support(pr, idx, np.zeros(K), bS, None, 1e-14, nit, np.linalg.norm(bS), lambda x: Eg.append(err(x)))
        n_ = np.arange(nit + 1); ax.semilogy(Ep, color=COL["M0"], label="plain Richardson (= IMAT, fixed S)")
        ax.semilogy(Ec, color=COL["M1 Chebyshev"], label="Chebyshev (Prop. 2)"); ax.semilogy(Eg, color=COL["M2 CG"], label="CG (Prop. 3)")
        ax.semilogy(n_, 2 * sig ** n_ / (1 + sig ** (2 * n_)), "k--", lw=1, label=r"Chebyshev bound (6)")
        ax.semilogy(n_, rho ** n_, ":", color="gray", lw=1, label=r"$\rho^n$")
        ax.set_ylim(1e-12, 3); ax.set_xlim(0, nit); ax.set_xlabel("iterations (= transform pairs)"); ax.set_ylabel("relative error on S  (lower is better)")
        ax.set_title(fr"$|S|={K}$, $s={K/1024:.2f}$, $p=0.3$:  $\kappa_S={b/a:.1f}$"); out[K] = dict(kappa=b / a, bound_holds=bool(holds))
    axs[0].legend(); save(fig, "fig_fixed_support"); json.dump(out, open("results/e1.json", "w"))

# ---------------------------------------------------------------- E2 spectrum: Conjecture 1 and H4
def e2():
    N, p0 = 1024, 0.3; ss = [0.01, 0.02, 0.04, 0.06, 0.09, 0.12, 0.16, 0.2, 0.25]; R = {k: [] for k in ("rand", "lowpass", "burst")}
    for s in ss:
        K = int(round(s * N))
        for key, kw in (("rand", dict()), ("lowpass", dict(support="lowpass")), ("burst", dict(support="lowpass", mask_kind="burst", burst=8))):
            ab = []
            for rep in range(5):
                pr = make_problem(N=N, K=K, p=p0, seed=1000 + rep, **kw); idx = np.flatnonzero(pr.c_true); ab.append((*measure_kappa(pr, idx), pr.p))
            R[key].append(np.array(ab))
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.5)); sd = np.linspace(0.005, 0.25, 100)
    u, v = np.sqrt(p0 * (1 - sd)), np.sqrt(sd * (1 - p0))
    lab = {"rand": "random support, Bernoulli mask", "lowpass": "low-pass support, Bernoulli mask", "burst": "low-pass support, burst-loss mask"}
    c3 = {"rand": "#1f77b4", "lowpass": "#2ca02c", "burst": "#d62728"}
    for j, nm in enumerate(("a_S", "b_S")):
        ax = axs[j]; ax.plot(sd, ((u - v) ** 2) if j == 0 else (u + v) ** 2, "k--", label="Conjecture 1: $(u\\mp v)^2$")
        for key in R:
            A = np.array(R[key]); ax.errorbar(ss, A[:, :, j].mean(1), [A[:, :, j].mean(1) - A[:, :, j].min(1), A[:, :, j].max(1) - A[:, :, j].mean(1)], fmt="o-", ms=3, color=c3[key], label=lab[key], capsize=2)
        ax.set_xlabel("support density $s=|S|/N$"); ax.set_title(f"extreme eigenvalue ${nm}$ of $F_S$" + ("  (higher = better conditioned)" if j == 0 else "  (no direction)")); ax.set_ylim(bottom=0)
    ax = axs[2]; ax.semilogy(sd, ((u + v) / (u - v)) ** 2, "k--")
    for key in R:
        A = np.array(R[key]); k = A[:, :, 1] / A[:, :, 0]; ax.errorbar(ss, np.median(k, 1), [np.median(k, 1) - k.min(1), k.max(1) - np.median(k, 1)], fmt="o-", ms=3, color=c3[key], capsize=2)
    ax.set_xlabel("support density $s$"); ax.set_ylim(1, 1e6); ax.set_title(r"condition number $\kappa_S$ (lower is better; clipped at $10^6$)"); axs[0].legend(fontsize=7)
    save(fig, "fig_spectrum_sim")
    json.dump({k: dict(s=ss, kappa_med=[float(np.median(a[:, 1] / a[:, 0])) for a in R[k]]) for k in R}, open("results/e2.json", "w"))

# ---------------------------------------------------------------- E3 convergence curves
def e3():
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, sn in zip(axs, ("S1a sparse K=30", "S1b sparse K=60", "S3a low-pass support K=40")):
        curves(sn, ["M0s (lam=1.8)", "M0", "M1 Chebyshev", "M2 CG", "M5 event-driven"], ax, 60)
    axs[0].set_ylabel("SNR (dB), median / IQR  (higher is better)"); axs[0].legend(loc="lower right"); save(fig, "fig_convergence")

# ---------------------------------------------------------------- E4 bars over all scenarios
def e4():
    meths = ["M0s (lam=1.8)", "M0", "M1 Chebyshev", "M2 CG", "T2 residual+M2", "M5 event-driven"]; scs = list(SCEN)
    fig, ax = plt.subplots(figsize=(12.5, 3.9)); w = 0.8 / len(meths)
    for i, mn in enumerate(meths):
        for j, sn in enumerate(scs):
            v = ok_arr(B[sn][mn]["pairs"]); okm = ~np.isnan(v)
            if not okm.any(): continue
            med = np.median(v[okm]); q1, q3 = np.percentile(v[okm], [25, 75]); x = j + (i - (len(meths) - 1) / 2) * w
            ax.bar(x, med, w * .9, color=COL[mn], label=mn if j == 0 else None, yerr=[[med - q1], [q3 - med]], error_kw=dict(lw=.8, capsize=1.5))
            if okm.mean() < 1: ax.text(x, q3 * 1.08, f"{okm.mean():.0%}", ha="center", fontsize=6.5, rotation=90)
    ax.set_xticks(range(len(scs))); ax.set_xticklabels([s.replace(" ", "\n", 1) for s in scs], fontsize=8); ax.set_yscale("log")
    ax.set_ylabel("transform pairs to target (median, IQR)\n(lower is better)"); ax.legend(ncol=3, loc="upper left"); ax.set_ylim(2, 300)
    save(fig, "fig_bars")

# ---------------------------------------------------------------- E5 phases
def e5():
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6)); sc = ["S1a sparse K=30", "S1b sparse K=60", "S1d compressible q=1.2", "S3a low-pass support K=40"]
    cs = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]; bins = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 10 ** 6)]; names = ["1", "2", "3-4", "5-8", "9-16", ">=17"]
    stats = {}
    for sn, c in zip(sc, cs):
        scen, target = SCEN[sn]; e = B[sn]["M0"]; share = np.zeros(len(bins)); tot = 0; Ls = []
        for k, sd in enumerate(TEST):
            pr = make_problem(seed=sd, **scen); R = run_cfg(e["kind"], e["kw"], pr, target, 300); ph = list(R.info["phases"]); ph.append(len(R.hist) - sum(ph))
            ph = [x for x in ph if x > 0]; Ls += ph
            for L in ph:
                for bi, (lo, hi) in enumerate(bins):
                    if lo <= L <= hi: share[bi] += L
            tot += sum(ph)
            if k < 2: axs[0].plot(range(1, len(R.info["supp"]) + 1), R.info["supp"], color=c, alpha=.8, label=sn if k == 0 else None)
        stats[sn] = dict(median_phase=float(np.median(Ls)), n_phases=len(Ls) / len(TEST), share_ge12=float(sum(L for L in Ls if L >= 12) / tot))
        axs[1].plot(range(len(bins)), share / tot, "o-", color=c, label=sn)
    axs[0].set_xlabel("iteration $k$"); axs[0].set_ylabel("support size $|S_k|$  (informational)"); axs[0].set_title("support-size trajectory of IMAT (2 seeds each)"); axs[0].set_yscale("log"); axs[0].legend(fontsize=7)
    axs[1].set_xticks(range(len(bins))); axs[1].set_xticklabels(names); axs[1].set_xlabel("phase length $L_j$ (iterations)"); axs[1].set_ylabel("share of all iterations\n(informational; longer phases favour acceleration)")
    axs[1].set_title("in which phase lengths are the iterations spent?"); axs[1].legend(fontsize=7)
    save(fig, "fig_phases"); json.dump(stats, open("results/e5.json", "w"), indent=1)

# ---------------------------------------------------------------- E6 sensitivity to alpha
def e6():
    al = [0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6]; seeds = TEST[:12]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True); out = {}
    for ax, sn in zip(axs, ("S1a sparse K=30", "S1b sparse K=60")):
        scen, target = SCEN[sn]
        for mn, kw0 in (("M0s (lam=1.8)", dict(method="plain", lam=1.8)), ("M0", dict(method="plain", lam="richardson")),
                        ("M1 Chebyshev", dict(method="cheb", lam=1.8)), ("M2 CG", dict(method="cg", lam=1.8))):
            med, sr = [], []
            for a in al:
                v = evaluate("run", dict(kw0, alpha=a), scen, seeds, target); okm = np.isfinite(v); sr.append(okm.mean()); med.append(np.median(v[okm]) if okm.any() else np.nan)
            med, sr = np.array(med), np.array(sr); ax.plot(al, med, "-", color=COL[mn], label=mn)
            ax.scatter(al, med, s=22, facecolors=[COL[mn] if r == 1 else "white" for r in sr], edgecolors=COL[mn], zorder=3); out[f"{sn}|{mn}"] = dict(alpha=al, med=med.tolist(), success=sr.tolist())
        m5 = [np.median(v[np.isfinite(v)]) for v in (evaluate("m5", dict(theta=t), scen, seeds, target) for t in (0.5, 0.7, 0.85, 0.95))]
        ax.axhspan(min(m5), max(m5), color=COL["M5 event-driven"], alpha=.25, label=r"M5 (no $\alpha$): $\theta\in[0.5,0.95]$"); out[f"{sn}|M5"] = m5
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(al); ax.set_xticklabels([str(a) for a in al], rotation=45); ax.minorticks_off()
        ax.set_xlabel(r"threshold decay rate $\alpha$ (T1)"); ax.set_title(sn)
    axs[0].set_ylabel("pairs to target (median)  (lower is better)"); axs[0].legend(fontsize=7); fig.text(0.5, -0.10, "hollow marker: success rate $<100\\%$ over 12 seeds;  no marker: all seeds failed (alpha too fast)", ha="center", fontsize=8)
    save(fig, "fig_alpha"); json.dump(out, open("results/e6.json", "w"))

# ---------------------------------------------------------------- E7 noise
def oracle_snr(pr):
    idx = np.flatnonzero(pr.c_true); F = np.column_stack([pr.Fmv(idx, e) for e in np.eye(len(idx))]); x = np.linalg.solve(F, pr.At(pr.w * pr.y)[idx])
    c = np.zeros(pr.N); c[idx] = x; return pr.snr(c)
def e7():
    base = dict(K=30, p=0.3, amp="flat"); levels = [40, 30, 20]; M = {"M0": ("run", dict(method="plain", lam="richardson")), "M2 CG": ("run", dict(method="cg", lam=1.8)),
        "T2 residual+M2": ("run", dict(method="cg", schedule="residual", lam=1.8)), "M5 event-driven": ("m5", dict())}
    grids = {"M0": ("alpha", ALPHAS), "M2 CG": ("alpha", ALPHAS), "T2 residual+M2": ("nu", list(NU_GRID)), "M5 event-driven": ("theta", [0.5, 0.7, 0.85, 0.95])}
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6)); out = {}; budget = 60; grid = np.arange(budget + 1)
    for L in levels:
        scen = dict(base, noise_snr_db=L); orc = np.median([oracle_snr(make_problem(seed=s, **scen)) for s in TEST]); out[L] = dict(oracle=float(orc))
        for mn, (kind, kw0) in M.items():
            pn, pv = grids[mn]; best = tune([(kind, dict(kw0, **{pn: x})) for x in pv], scen, L)
            v = evaluate(best[0], best[1], scen, TEST, L); okm = np.isfinite(v)
            runs = [run_cfg(best[0], best[1], make_problem(seed=s, **scen), None, 300) for s in TEST]
            fin = np.array([snr_grid(R.hist, grid)[-1] for R in runs]); out[L][mn] = dict(med=float(np.median(v[okm])) if okm.any() else None, success=float(okm.mean()), final_snr=float(np.median(fin)), kw=best[1])
            if L == 30:
                Mx = np.array([snr_grid(R.hist, grid) for R in runs]); axs[0].plot(grid, np.median(Mx, 0), color=COL[mn], lw=1.8, label=mn); axs[0].fill_between(grid, *np.percentile(Mx, [25, 75], 0), color=COL[mn], alpha=.12)
        if L == 30: axs[0].axhline(orc, color="k", ls="--", lw=1, label="oracle-support least squares"); axs[0].axhline(30, color="k", ls=":", lw=1)
    axs[0].set_title("noise 30 dB: SNR vs cost (curves held after stop)"); axs[0].set_xlabel("transform pairs"); axs[0].set_ylabel("SNR (dB)  (higher is better)"); axs[0].legend(fontsize=7, loc="lower right"); axs[0].set_ylim(0, 60)
    w = 0.2
    for i, mn in enumerate(M):
        axs[1].bar(np.arange(3) + (i - 1.5) * w, [out[L][mn]["med"] or 0 for L in levels], w * .95, color=COL[mn], label=mn)
        axs[2].bar(np.arange(3) + (i - 1.5) * w, [out[L][mn]["final_snr"] for L in levels], w * .95, color=COL[mn])
    axs[2].hlines([out[L]["oracle"] for L in levels], np.arange(3) - 0.42, np.arange(3) + 0.42, color="k", lw=2, label="oracle-support LS")
    for a, t in ((axs[1], "pairs to first reach SNR = noise level (oracle stop)\n(lower is better)"), (axs[2], f"SNR after {budget} pairs / at stop (median)\n(higher is better)")):
        a.set_xticks(range(3)); a.set_xticklabels([f"{L} dB" for L in levels]); a.set_xlabel("measurement noise level"); a.set_title(t)
    axs[2].legend(fontsize=7, loc="upper right"); axs[2].set_ylim(0, 62); save(fig, "fig_noise"); json.dump(out, open("results/e7.json", "w"), indent=1)

# ---------------------------------------------------------------- E8 threshold schedules
def e8():
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, sn in zip(axs, ("S1b sparse K=60", "S3a low-pass support K=40", "S4 filtered (fc=0.35N)")):
        curves(sn, ["M2 CG", "T2 residual+M2", "T3 growth+M2", "M5 event-driven"], ax, 60,
               names={"M2 CG": "T1 exponential + M2", "T2 residual+M2": "T2 residual-prop. + M2", "T3 growth+M2": "T3 support growth + M2", "M5 event-driven": "T4 event-driven (M5)"})
    axs[0].set_ylabel("SNR (dB), median / IQR  (higher is better)"); axs[0].legend(loc="lower right"); save(fig, "fig_schedules")

# ---------------------------------------------------------------- E9 M4: weights and preconditioning
def e9():
    SC = {"burst loss,\nrandom support": (dict(K=30, p=0.4, mask_kind="burst"), "W"),
          "burst loss,\nlow-pass support": (dict(K=20, p=0.4, mask_kind="burst", support="lowpass"), "W"),
          "low-pass filter,\nrandom support": (dict(K=30, p=0.4, cutoff=0.35), "P")}
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.4)); K = {}; rows = {}
    K["Bernoulli,\nrandom supp."] = [None]
    base = []
    for sd in TEST:
        pr = make_problem(seed=sd, K=30, p=0.4); idx = np.flatnonzero(pr.c_true); a, b = measure_kappa(pr, idx); base.append(b / a)
    K["Bernoulli,\nrandom supp."] = base
    for name, (kw, kind) in SC.items():
        for var in ("plain", "M4"):
            v = []
            for sd in TEST:
                pr = make_problem(seed=sd, weighted=(var == "M4" and kind == "W"), **kw); idx = np.flatnonzero(pr.c_true)
                a, b = measure_kappa(pr, idx, diag_precond(pr) if (var == "M4" and kind == "P") else None); v.append(b / a)
            K[f"{name}\n" + ("M" if var == "plain" else ("W" if kind == "W" else "P"))] = v
            for meth in ("plain", "cg"):
                sc = dict(kw, weighted=(var == "M4" and kind == "W"))
                g = [("run", dict(method=meth, lam=lm, alpha=a, use_pre=(var == "M4" and kind == "P"))) for lm in (0.3, 0.6, 1.0, 1.8) for a in ALPHAS]
                best = tune(g, sc, 40); vv = evaluate(best[0], best[1], sc, TEST, 40); okm = np.isfinite(vv)
                rows[f"{name.replace(chr(10), ' ')}|{var}|{meth}"] = (float(np.median(vv[okm])) if okm.any() else None, float(okm.mean()), best[1].get("lam"))
    axs[0].boxplot(list(K.values()), tick_labels=list(K.keys()), showfliers=False); axs[0].set_yscale("log"); plt.setp(axs[0].get_xticklabels(), rotation=40, ha="right", fontsize=7)
    axs[0].set_ylabel(r"$\kappa_S$ on the true support (20 seeds)" + "\n(lower is better)"); axs[0].set_title("condition number: M = plain, W = weights (14), P = preconditioner")
    labs = ["plain", "plain+M4", "M2", "M2+M4"]; cols = ["#7f7f7f", "#bbbbbb", "#d62728", "#e377c2"]; names = [n.replace("\n", " ") for n in SC]
    for i, (var, meth) in enumerate((("plain", "plain"), ("M4", "plain"), ("plain", "cg"), ("M4", "cg"))):
        vals = [rows[f"{n}|{var}|{meth}"][0] or 0 for n in names]; sr = [rows[f"{n}|{var}|{meth}"][1] for n in names]
        xs = np.arange(3) + (i - 1.5) * 0.2; axs[1].bar(xs, vals, 0.19, label=labs[i], color=cols[i])
        for x, v_, r_ in zip(xs, vals, sr):
            if r_ < 1: axs[1].text(x, v_ + 1, f"{r_:.0%}", ha="center", fontsize=6.5)
    axs[1].set_xticks(range(3)); axs[1].set_xticklabels([n.replace(", ", ",\n") for n in names], fontsize=8); axs[1].set_ylabel("pairs to 40 dB (median, 20 seeds)\n(lower is better)"); axs[1].legend(); axs[1].set_title("cost (lam and alpha tuned on 8 separate seeds)")
    save(fig, "fig_m4"); json.dump(dict(kappa={k.replace("\n", " "): [float(np.median(x)), float(np.mean(x))] for k, x in K.items()}, cost=rows), open("results/e9.json", "w"), indent=1)

# ---------------------------------------------------------------- tables for LaTeX
def tables():
    names = list(next(iter(B.values())).keys()); scs = list(B); short = {"M0s (lam=1.8)": "M0s", "M0 size rule": "M0 size", "M0": "M0", "M1 Chebyshev": "M1", "M1 keep params": "M1 keep",
          "M2 CG": "M2", "M2+M4 precond.": "M2+M4", "T2 residual+M2": "T2+M2", "T2 Rich. (M0 step)": "T2 Rich.", "T2+M2 Rich.": "T2+M2 Rich.", "T3 growth+M2": "T3+M2", "M5 event-driven": "M5"}
    P0 = json.load(open("results/bench_p0.json")); BP = {sn: dict(B[sn], P0=dict(pairs=P0[sn]["pairs"])) for sn in B}; short["P0"] = "P0"   # P0: own rules, nothing tuned
    names = ["P0"] + names
    L = ["\\begin{tabular}{l" + "r" * len(names) + "}\\toprule", "Scenario & " + " & ".join(short[n] for n in names) + "\\\\\\midrule"]; ratio = []
    for sn in scs:
        cells = []; info = {}
        for mn in names:
            v = ok_arr(BP[sn][mn]["pairs"]); okm = ~np.isnan(v); info[mn] = (np.median(v[okm]) if okm.any() else np.inf, okm.mean())
        best = min(m[0] for m in info.values() if m[1] >= 0.9) if any(m[1] >= 0.9 for m in info.values()) else np.inf
        for mn in names:
            med, sr = info[mn]; t = f"{med:.1f}" if np.isfinite(med) else "--"
            if sr < 0.9: t = f"\\textcolor{{gray}}{{{t}}}"
            if sr < 1: t += f"\\,{{\\scriptsize({sr:.0%})}}".replace("%", "\\%")
            if med == best and sr >= 0.9: t = f"\\textbf{{{t}}}"
            cells.append(t)
        L.append(sn.replace("=", "{=}") + " & " + " & ".join(cells) + "\\\\")
        m0 = [(info[m][0], info[m][1]) for m in ("M0s (lam=1.8)", "M0 size rule", "M0") if info[m][1] >= 0.9]; base = min(m0)[0] if m0 else np.inf   # baseline M0* = best of M0s, M0 size, M0 (excludes P0 and all T2 variants)
        ratio.append((sn, base, {mn: info[mn] for mn in names}))
    L += ["\\bottomrule\\end{tabular}"]; open("results/bench_table.tex", "w").write("\n".join(L))
    R = ["\\begin{tabular}{l" + "r" * 8 + "}\\toprule", "Scenario & baseline M0$^\\star$ & M1 & M2 & T2+M2 & T2 Rich. & T2+M2 Rich. & M5 & M2+M4\\\\\\midrule"]
    for sn, base, info in ratio:
        cs = []
        for mn in ("M1 Chebyshev", "M2 CG", "T2 residual+M2", "T2 Rich. (M0 step)", "T2+M2 Rich.", "M5 event-driven", "M2+M4 precond."):
            med, sr = info[mn]; r = base / med if np.isfinite(base) and np.isfinite(med) else np.nan; t = f"{r:.2f}" if np.isfinite(r) else "--"
            cs.append(f"\\textbf{{{t}}}" if (np.isfinite(r) and r >= 1.5 and sr >= 0.9) else t)
        R.append(f"{sn.replace('=', '{=}')} & {base:.1f} & " + " & ".join(cs) + "\\\\")
    R += ["\\bottomrule\\end{tabular}"]; open("results/speedup_table.tex", "w").write("\n".join(R)); print("tables written")

ALL = dict(e1=e1, e2=e2, e3=e3, e4=e4, e5=e5, e6=e6, e7=e7, e8=e8, e9=e9, tables=tables)
if __name__ == "__main__":
    for k in (sys.argv[1:] or list(ALL)): ALL[k]()
