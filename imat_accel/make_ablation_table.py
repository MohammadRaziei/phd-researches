"""results/ablation_t2.json -> ../report/results/ablation_table.tex  (bold = smallest median among entries with success >= 90 %).   python make_ablation_table.py"""
import json
import numpy as np
d = json.load(open("results/ablation_t2.json")); p0 = json.load(open("results/bench_p0.json"))
for sn in d:                                  # P0 (IMAT.m rules, nothing tuned) from bench_p0.py, same 20 test seeds
    v = np.array([np.inf if x is None else x for x in p0[sn]["pairs"]]); ok = np.isfinite(v)
    d[sn]["P0 (IMAT.m rules)"] = (float(np.median(v[ok])) if ok.any() else None, float(ok.mean()), None)
COLS = [("P0", "P0 (IMAT.m rules)"), ("M0s", "T1+plain (M0s)"), ("M0", "T1+plain (Richardson)"), ("M2", "T1+CG (M2)"), ("T2", "T2+plain (site lam)"),
        ("T2, Rich.", "T2+plain (Richardson)"), ("T2+CG", "T2+CG (T2+M2)"), ("T2+CG, Rich.", "T2+CG (Richardson)")]
def cell(m, s, bold):
    if m is None: return "--"
    t = f"{m:.1f}" + ("" if s >= 0.995 else f"\\,{{\\scriptsize({100*s:.0f}\\%)}}")
    return f"\\textbf{{{t}}}" if bold else t
L = ["\\begin{tabular}{lrrrrrrrr}\\toprule", "Scenario & " + " & ".join(c for c, _ in COLS) + "\\\\\\midrule"]
for sn, v in d.items():
    ok = [v[k][0] for _, k in COLS if v[k][0] is not None and v[k][1] >= 0.9]; best = min(ok) if ok else None
    name = sn.replace("=", "{=}")
    L.append(name + " & " + " & ".join(cell(v[k][0], v[k][1], best is not None and v[k][0] == best and v[k][1] >= 0.9) for _, k in COLS) + "\\\\")
L.append("\\bottomrule\\end{tabular}")
open("../report/results/ablation_table.tex", "w").write("\n".join(L))
