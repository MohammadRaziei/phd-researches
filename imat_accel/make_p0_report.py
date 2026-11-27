"""Builds report/results/p0_table.tex, report/results/lena_table.tex and report/figures/fig_lena_p0.png from
results/bench.json, results/bench_p0.json, results/lena_p0.json.    python make_p0_report.py"""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from bench import SCEN
REP = "../report/"
old = json.load(open("results/bench.json"))["res"]; p0 = json.load(open("results/bench_p0.json")); ln = json.load(open("results/lena_p0.json"))

def stat(lst):
    v = np.array([np.inf if x is None else x for x in lst]); ok = np.isfinite(v)
    return (np.median(v[ok]) if ok.any() else np.nan), ok.mean()
def cell(m, s): return ("--" if np.isnan(m) else f"{m:.1f}") + f" ({100*s:.0f}\\%)"
rows = []
for sn in SCEN:
    m0, s0 = stat(p0[sn]["pairs"]); mm, sm = stat(old[sn]["M0s (lam=1.8)"]["pairs"]); mr, sr = stat(old[sn]["M0"]["pairs"]); mt, st = stat(old[sn]["T2 residual+M2"]["pairs"])
    sid = sn.split()[0]
    rows.append(f"{sid} & {np.median(p0[sn]['alpha']):.4f} & {np.median(p0[sn]['final_snr']):.1f} & {cell(m0,s0)} & {cell(mm,sm)} & {cell(mr,sr)} & {cell(mt,st)}\\\\")
open(REP + "results/p0_table.tex", "w").write("\\begin{tabular}{lrrrrrr}\\toprule\nScenario & median $\\alpha_{\\mathrm{P0}}$ & P0 final SNR (dB) & P0 (IMAT.m rules) & M0s ($\\lambda{=}1.8$, $\\alpha$ tuned) & M0 (Richardson) & T2+M2\\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}")

R = ln["rows"]; pp = np.array([r["hist"][-1][0] for r in R["P0"]]); fin = np.array([r["hist"][-1][1] for r in R["P0"]])
def best_at(h, b):
    v = [s for p, s in h if p <= b]; return max(v) if v else np.nan
def pto(h, t):
    for p, s in h:
        if s >= t: return p
    return np.inf
lines = []
for name, lab in (("P0", "P0 (IMAT.m rules)"), ("M0s", "M0s ($\\lambda{=}1.8$, $\\alpha$ tuned)"), ("M0", "M0 (Richardson, $\\alpha$ tuned)"), ("T2+CG", "T2+M2 (CG)")):
    at_p0 = np.mean([best_at(r["hist"], p) for r, p in zip(R[name], pp)])
    at30 = np.mean([best_at(r["hist"], 30) for r in R[name]])
    reach = np.mean([pto(r["hist"], f - 0.01) for r, f in zip(R[name], fin)])
    lines.append(f"{lab} & {at_p0:.2f} & {reach:.1f} & {at30:.2f}\\\\")
open(REP + "results/lena_table.tex", "w").write(f"\\begin{{tabular}}{{lrrr}}\\toprule\nMethod & PSNR at {pp.mean():.1f} pairs (dB) & pairs to reach {fin.mean():.1f} dB & best PSNR within 30 pairs (dB)\\\\\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\\end{tabular}")
print(open(REP + "results/lena_table.tex").read()); print(open(REP + "results/p0_table.tex").read())

fig, ax = plt.subplots(figsize=(6.2, 3.6))
for name, lab, st in (("P0", "P0 (IMAT.m rules, stops by $\\epsilon$-rule)", "k-o"), ("M0s", "M0s ($\\lambda{=}1.8$, $\\alpha$ tuned)", "b--s"), ("M0", "M0 (Richardson, $\\alpha$ tuned)", "g-.d"), ("T2+CG", "T2+M2 (CG)", "r-^")):
    h = np.array(R[name][0]["hist"]); ax.plot(h[:, 0], h[:, 1], st, ms=3.5, lw=1.2, label=lab)
ax.set_xlabel("transform pairs"); ax.set_ylabel("PSNR (dB)"); ax.set_xlim(0, 32); ax.set_ylim(8, 28); ax.grid(alpha=.3); ax.legend(fontsize=8, loc="lower right")
ax.set_title("Lena 512$\\times$512, DCT-2, 20\\% random samples (seed 0)", fontsize=9)
fig.tight_layout(); fig.savefig(REP + "figures/fig_lena_p0.png", dpi=170)
