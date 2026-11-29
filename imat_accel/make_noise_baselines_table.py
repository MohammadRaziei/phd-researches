"""results/noise_baselines.json -> results/noise_baselines_table.tex.  Cell: success rate in % (median pairs at the stop among the successful runs in brackets).
Bold: highest success in the row, ties broken by fewer pairs.   python make_noise_baselines_table.py"""
import json
import numpy as np

d = json.load(open("results/noise_baselines.json"))
COLS = [("HTP ($K$)", "HTP (K)"), ("CGIHT-R ($K$)", "CGIHT-R (K)"), ("HTP ($1.25K$)", "HTP (1.25K)"), ("CGIHT-R ($1.25K$)", "CGIHT-R (1.25K)"), ("AMP", "AMP"), ("AMP + LS", "AMP + LS"),
        ("T2+CG", "T2+CG"), ("T2+CG + cap", "T2+CG + cap (K)")]
L = ["\\begin{tabular}{llr" + "r" * (len(COLS) - 1) + "}\\toprule", " & dB & " + " & ".join(c for c, _ in COLS) + "\\\\\\midrule"]
for sn in d:
    for i, lev in enumerate(d[sn]):
        vals = [(d[sn][lev][k]["succ"], d[sn][lev][k]["pairs_succ_med"]) for _, k in COLS]
        best = max(vals, key=lambda v: (v[0], -(v[1] if v[1] is not None else 1e9)))
        cells = []
        for v in vals:
            t = f"{round(v[0] * 100):d}" + (f" ({v[1]:.0f})" if v[1] is not None else "")
            cells.append(f"\\textbf{{{t}}}" if v == best and v[0] > 0 else t)
        L.append((sn.split()[0] if i == 0 else "") + f" & {lev} & " + " & ".join(cells) + "\\\\")
    L.append("\\midrule") if sn != list(d)[-1] else None
L.append("\\bottomrule\\end{tabular}"); open("results/noise_baselines_table.tex", "w").write("\n".join(L))
