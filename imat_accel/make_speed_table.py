"""results/speed.json -> ../report/results/speed_table.tex  (noise-free rows and the 30 dB rows; the 10 dB rows are left out, see the report)."""
import json
d = json.load(open("results/speed.json")); L = []
def f(x, s): return f"{x:.1f}" + ("" if s >= 0.995 else f"\\,{{\\scriptsize({100*s:.0f}\\%)}}")
for r in d["rows"]:
    if r["noise"] == 10: continue
    a, b = r["imat"], r["ours"]; sid = r["scen"].split()[0]; nz = "free" if r["noise"] is None else f"{r['noise']}\\,dB"
    L.append(f"{sid} & {nz} & {f(a['pairs'],a['succ'])} & {f(b['pairs'],b['succ'])} & {a['pairs']/b['pairs']:.2f} & {a['ms']:.2f} & {b['ms']:.2f} & {a['ms']/b['ms']:.2f}\\\\")
open("../report/results/speed_table.tex", "w").write("\\begin{tabular}{llrrrrrr}\\toprule\nScenario & noise & \\multicolumn{3}{c}{transform pairs} & \\multicolumn{3}{c}{wall-clock (ms)}\\\\\n & & M0s & T2+M2 & ratio & M0s & T2+M2 & ratio\\\\\\midrule\n" + "\n".join(L) + "\n\\bottomrule\\end{tabular}")
print(open("../report/results/speed_table.tex").read()); print("t_pair_us", d["t_pair_us"])
