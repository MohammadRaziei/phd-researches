"""results/*.json -> ../tables/*.tex"""
import json, numpy as np
C = json.load(open("results/cost.json")); R = json.load(open("results/rate.json")); A = json.load(open("results/alpha.json")); I = json.load(open("results/image.json"))
OUT = "../tables/"


def fm(d):
    if d["med"] is None: return "--"
    m = f"{d['med']:g}"; return m if d["success"] >= 0.999 else f"{m} ({100*d['success']:.0f}\\%)"


cols = ["fixed 1", "fixed 1.8", "IMAT-R", "exact 2/(a+b)", "NIHT", "HTP", "CGIHT-R"]
L = [r"\begin{tabular}{lcccc|ccc}", r"\toprule", r"Scenario & $\lambda\!=\!1$ & $\lambda\!=\!1.8$ & IMAT-R & exact $\gamma_S$ & NIHT & HTP & CGIHT-R \\", r"\midrule"]
for sn, c in C.items():
    L.append(sn.split(" ")[0] + " & " + " & ".join(fm(c[k]) if k in c else "--" for k in cols) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]; open(OUT + "cost.tex", "w").write("\n".join(L))

sci = lambda x: "0" if x < 1e-12 else (f"{x:.3f}" if x >= 0.01 else f"{x:.0e}".replace("e-0", "e-").replace("e+0", "e"))
L = [r"\begin{tabular}{clrrrrrrrrr}", r"\toprule", r"$p$ & support & $s$ & $\kappa_S$ & $\gamma^\ast$ & $\gamma_{\mathrm{cf}}$ & $\varrho^\ast$ & $\lambda\!=\!1$ & $\lambda\!=\!1.8$ & $\gamma_{\mathrm{cf}}$ & unst. \\", r"\midrule"]
for r in R:
    m = r["med"]; k = f"{m[0]:.1f}" if m[0] < 1000 else f"{m[0]:.0e}".replace("e+0", "e").replace("e+", "e")
    L.append(f"{r['p']:g} & {r['support']} & {r['s']:g} & {k} & {m[1]:.2f} & {m[2]:.2f} & {m[3]:.3f} & {sci(m[4])} & {sci(m[5])} & {sci(m[6]) if m[6] < 1e3 else '$>10^{3}$'} & {int(m[8])}/5 \\\\")
    if r["support"] == "low-pass" and r["s"] == 0.2: L.append(r"\addlinespace")
L += [r"\bottomrule", r"\end{tabular}"]; open(OUT + "rate.tex", "w").write("\n".join(L))

L = [r"\begin{tabular}{lcccccc}", r"\toprule", r"& \multicolumn{3}{c}{S1a ($K\!=\!30$)} & \multicolumn{3}{c}{S1b ($K\!=\!60$)} \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}", r"$\alpha$ & $\lambda\!=\!1$ & $\lambda\!=\!1.8$ & IMAT-R & $\lambda\!=\!1$ & $\lambda\!=\!1.8$ & IMAT-R \\", r"\midrule"]
a1, a2 = A["S1a sparse K=30"], A["S1b sparse K=60"]
for al in a1["fixed 1"]:
    row = [fm(a1[k][al]) for k in ("fixed 1", "fixed 1.8", "IMAT-R")] + [fm(a2[k][al]) for k in ("fixed 1", "fixed 1.8", "IMAT-R")]
    L.append(f"{float(al):g} & " + " & ".join(row) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]; open(OUT + "alpha.tex", "w").write("\n".join(L))

L = [r"\begin{tabular}{llcccc}", r"\toprule", r"$p$ & step & $\alpha$ & 20 it. & 40 it. & 60 it. \\", r"\midrule"]
for p, d in I.items():
    for nm, v in d.items():
        L.append(f"{p} & {nm.replace('fixed 1.8', '$\\lambda=1.8$').replace('fixed 1', '$\\lambda=1$')} & {v['alpha']:g} & " + " & ".join(f"{m:.2f}" for m in v["mean"]) + r" \\")
    if p == "0.5": L.append(r"\addlinespace")
L += [r"\bottomrule", r"\end{tabular}"]; open(OUT + "image.tex", "w").write("\n".join(L))
print(open(OUT + "rate.tex").read()[:900])
