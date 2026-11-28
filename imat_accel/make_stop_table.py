"""stop_table.tex (noise-free, parameters re-tuned for the stop rule) and noise_stop_table.tex (noise, rel.-change vs discrepancy stop)."""
import json
d = json.load(open("results/bench_stop_tuned.json")); L = []
def f(o): return ("--" if o["med_pairs"] is None else f"{o['med_pairs']:.1f}") + ("" if o["succ"] >= 0.995 else f"\\,{{\\scriptsize({100*o['succ']:.0f}\\%)}}")
for sn in d:
    o = d[sn]; t = o["T2 residual+M2"]["med_pairs"]; r = lambda m: ("--" if t is None or o[m]["med_pairs"] is None else f"{o[m]['med_pairs']/t:.2f}")
    L.append(f"{sn.split()[0]} & {f(o['P0'])} & {f(o['M0s (lam=1.8)'])} & {f(o['M0'])} & {f(o['M2 CG'])} & {f(o['T2 residual+M2'])} & {f(o['T2 Rich. (M0 step)'])} & {f(o['T2+M2 Rich.'])} & {r('M0s (lam=1.8)')} & {r('M0')}\\\\")
open("../report/results/stop_table.tex", "w").write("\\begin{tabular}{lrrrrrrrrr}\\toprule\nScenario & P0 & M0s & M0 & M2 & T2+M2 & T2 Rich. & T2+M2 Rich. & M0s / T2+M2 & M0 / T2+M2\\\\\\midrule\n" + "\n".join(L) + "\n\\bottomrule\\end{tabular}")
n = json.load(open("results/noise_stop.json")); R = []
for sn in n:
    for lv in ("40", "30", "20"):
        c = n[sn][lv]; R.append(f"{sn.split()[0]} & {lv}\\,dB & " + " & ".join(f"{100*c[m]['succ']:.0f} ({100*c[m]['disc_succ']:.0f})" for m in ("M0s", "M0", "M2", "T2+CG")) + "\\\\")
open("../report/results/noise_stop_table.tex", "w").write("\\begin{tabular}{llrrrr}\\toprule\nScenario & noise & M0s & M0 & M2 & T2+CG\\\\\\midrule\n" + "\n".join(R) + "\n\\bottomrule\\end{tabular}")
print(open("../report/results/stop_table.tex").read()[:400])
