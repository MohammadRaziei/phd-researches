"""results/bench_kcap.json (+ bench.json, bench_baselines.json) -> results/kcap_table.tex, results/kcap_k_table.tex.   python make_kcap_table.py
Bold = smallest median among entries with success >= 90 %."""
import json
import numpy as np

KC = json.load(open("results/bench_kcap.json")); B = json.load(open("results/bench.json"))["res"]; BL = json.load(open("results/bench_baselines.json"))["res"]


def med_succ(pairs):
    v = np.array([np.nan if x is None else x for x in pairs], float); ok = ~np.isnan(v)
    return (float(np.median(v[ok])) if ok.any() else None), float(ok.mean())


def cell(med, succ, bold=False):
    if med is None: return "--"
    t = f"{med:.1f}"
    if bold: t = f"\\textbf{{{t}}}"
    return t + ("" if succ >= 1 else f"\\,{{\\scriptsize({round(succ * 100):d}\\%)}}")


COLS = [("T2+M2", B, "T2 residual+M2"), ("T2 Rich.", B, "T2 Rich. (M0 step)"), ("T2+M2 + cap", KC, "T2+M2 + cap"), ("T2 Rich. + cap", KC, "T2 Rich. + cap"),
        ("T2+M2 Rich. + cap", KC, "T2+M2 Rich. + cap"), ("CGIHT-R", BL, "CGIHT restarted")]
L = ["\\begin{tabular}{lrrrrrr}\\toprule", " & \\multicolumn{2}{c}{$K$ not used} & \\multicolumn{3}{c}{$K$ used as a cap (exact $K$)} & $K$-aware\\\\\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}",
     "Scenario & " + " & ".join(c for c, _, _ in COLS) + "\\\\\\midrule"]
for sn in KC:
    vals = [med_succ(src[sn][k]["pairs"]) for _, src, k in COLS]; best = min([m for m, s in vals if m is not None and s >= 0.9] or [np.inf])
    L.append(sn.split()[0] + " & " + " & ".join(cell(m, s, m is not None and s >= 0.9 and m == best) for m, s in vals) + "\\\\")
L.append("\\bottomrule\\end{tabular}"); open("results/kcap_table.tex", "w").write("\n".join(L))

FACT = ["0.75", "1.0", "1.25", "1.5", "2.0"]; VAR = ["T2+M2 + cap", "T2 Rich. + cap"]
L = ["\\begin{tabular}{l" + "r" * (2 * len(FACT)) + "}\\toprule", " & \\multicolumn{5}{c}{T2+M2 + cap, $\\hat K/K=$} & \\multicolumn{5}{c}{T2 Rich.\\ + cap, $\\hat K/K=$}\\\\\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}",
     "Scenario & " + " & ".join(f"${f}$" for f in FACT) + " & " + " & ".join(f"${f}$" for f in FACT) + "\\\\\\midrule"]
for sn in KC:
    L.append(sn.split()[0] + " & " + " & ".join(cell(KC[sn][v]["robust"][f]["med"], KC[sn][v]["robust"][f]["succ"]) for v in VAR for f in FACT) + "\\\\")
L.append("\\bottomrule\\end{tabular}"); open("results/kcap_k_table.tex", "w").write("\n".join(L))
print(open("results/kcap_table.tex").read())
