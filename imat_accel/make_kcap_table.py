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


# ---- paired comparison with CGIHT restarted on the shared test seeds; the capped variant is chosen on the TUNE seeds (success first, then median), not on the test seeds
from scipy.stats import wilcoxon
rng = np.random.default_rng(0); arr = lambda p: np.array([np.nan if x is None else x for x in p], float); paired = {}
for sn in KC:
    m = min(KC[sn], key=lambda k: (-KC[sn][k]["tune"]["succ"], KC[sn][k]["tune"]["med"] if KC[sn][k]["tune"]["med"] is not None else np.inf))
    a = arr(KC[sn][m]["pairs"]); b = arr(BL[sn]["CGIHT restarted"]["pairs"]); both = ~np.isnan(a) & ~np.isnan(b); d = a[both] - b[both]     # negative: capped IMAT needs fewer pairs
    boots = [np.median(rng.choice(d, len(d))) for _ in range(5000)]; lo, hi = np.percentile(boots, [2.5, 97.5])
    nz = d[d != 0]; p = float(wilcoxon(nz).pvalue) if len(nz) else 1.0
    paired[sn] = dict(variant=m, med_ours=med_succ(a.tolist())[0] if False else (float(np.nanmedian(a)) if (~np.isnan(a)).any() else None), med_cgiht=float(np.nanmedian(b)),
                      diff_med=float(np.median(d)), ci=[float(lo), float(hi)], wins=int((d < 0).sum()), ties=int((d == 0).sum()), losses=int((d > 0).sum()), p=p,
                      fails_ours=int(np.isnan(a).sum()), fails_cgiht=int(np.isnan(b).sum()), succ_ours=float((~np.isnan(a)).mean()))
json.dump(paired, open("results/kcap_paired.json", "w"), indent=1)
for sn, r in paired.items(): print(f"{sn[:24]:24s} {r['variant']:18s} med {r['med_ours']:5.1f} vs {r['med_cgiht']:5.1f}  diff {r['diff_med']:+.2f} CI [{r['ci'][0]:+.2f},{r['ci'][1]:+.2f}]  wins/ties/losses {r['wins']}/{r['ties']}/{r['losses']}  p={r['p']:.3f}  succ {r['succ_ours']:.0%}")
