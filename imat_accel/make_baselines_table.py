"""results/bench_baselines.json, bench_baselines_k.json, bench.json -> results/baselines_table.tex, results/baselines_k_table.tex.
Bold = smallest median among entries with success >= 90 %.   python make_baselines_table.py"""
import json
import numpy as np
from config import SCEN

BL = json.load(open("results/bench_baselines.json"))["res"]; BK = json.load(open("results/bench_baselines_k.json")); B = json.load(open("results/bench.json"))["res"]
REF = [("T2+M2", "T2 residual+M2"), ("T2 Rich.", "T2 Rich. (M0 step)"), ("M0", "M0")]
COLS = [("CGIHT-R", "CGIHT restarted"), ("CGIHT", "CGIHT"), ("NIHT", "NIHT"), ("HTP", "HTP"), ("AMP", "AMP")]


def med_succ(pairs):
    v = np.array([np.nan if x is None else x for x in pairs], float); ok = ~np.isnan(v)
    return (float(np.median(v[ok])) if ok.any() else None), float(ok.mean())


def cell(med, succ, bold=False):
    if med is None: return "--"
    t = f"{med:.1f}"
    if bold: t = f"\\textbf{{{t}}}"
    return t + ("" if succ >= 1 else f"\\,{{\\scriptsize({round(succ * 100):d}\\%)}}")


L = ["\\begin{tabular}{l" + "r" * (len(COLS) + len(REF)) + "}\\toprule", "Scenario & " + " & ".join(c for c, _ in COLS) + " & " + " & ".join(c for c, _ in REF) + "\\\\\\midrule"]
for sn in SCEN:
    vals = [med_succ(BL[sn][k]["pairs"]) for _, k in COLS] + [med_succ(B[sn][k]["pairs"]) for _, k in REF]
    best = min([m for m, s in vals if m is not None and s >= 0.9] or [np.inf])
    L.append(sn.split()[0] + " & " + " & ".join(cell(m, s, m is not None and s >= 0.9 and m == best) for m, s in vals) + "\\\\")
L.append("\\bottomrule\\end{tabular}"); open("results/baselines_table.tex", "w").write("\n".join(L))

FACT = ["0.75", "1.0", "1.25", "1.5", "2.0"]
L = ["\\begin{tabular}{l" + "r" * (2 * len(FACT) + len(REF) - 1) + "}\\toprule",
     " & \\multicolumn{5}{c}{CGIHT restarted, $\\hat K/K=$} & \\multicolumn{5}{c}{HTP, $\\hat K/K=$} & & \\\\\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}",
     "Scenario & " + " & ".join(f"${f}$" for f in FACT) * 1 + " & " + " & ".join(f"${f}$" for f in FACT) + " & T2+M2 & T2 Rich.\\\\\\midrule"]
for sn in BK:
    row = []
    for name in ("CGIHT restarted", "HTP"):
        for f in FACT:
            e = BK[sn][name][f]; row.append(cell(e["med"], e["succ"]))
    for _, k in REF[:2]:
        m, s = med_succ(B[sn][k]["pairs"]); row.append(cell(m, s))
    L.append(sn.split()[0] + " & " + " & ".join(row) + "\\\\")
L.append("\\bottomrule\\end{tabular}"); open("results/baselines_k_table.tex", "w").write("\n".join(L))
print(open("results/baselines_table.tex").read()); print(open("results/baselines_k_table.tex").read())


# ---- paired comparison of each IMAT variant with AMP (the only baseline that needs no K) on the 20 shared test seeds
from scipy.stats import wilcoxon
arr = lambda p: np.array([np.nan if x is None else x for x in p], float); ap = {}
for sn in SCEN:
    amp = arr(BL[sn]["AMP"]["pairs"]); ap[sn] = {}
    for short, key in REF:
        a = arr(B[sn][key]["pairs"]); both = ~np.isnan(a) & ~np.isnan(amp); d = a[both] - amp[both]; nz = d[d != 0]
        ap[sn][short] = dict(diff_med=float(np.median(d)), wins=int((d < 0).sum()), ties=int((d == 0).sum()), losses=int((d > 0).sum()), p=float(wilcoxon(nz).pvalue) if len(nz) > 5 else None, succ=float((~np.isnan(a)).mean()))
json.dump(ap, open("results/amp_paired.json", "w"), indent=1)
