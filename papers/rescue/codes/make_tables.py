"""Turns results/*.json into the LaTeX tables of the paper (../tables/)."""
import json, numpy as np
M = json.load(open("results/main.json")); G = json.load(open("results/grid.json")); NU = json.load(open("results/nu.json"))
OUT = "../tables/"; allk = list(M)
SN = {"S1a": "S1a sparse", "S1b": "S1b dense sparse", "S1c": "S1c separated", "S3a": "S3a low-pass", "S3b": "S3b burst", "S4 ": "S4 filtered"}
name = lambda k: next(v for s, v in SN.items() if k.startswith(s))


def cell(c, m):
    d = c[m]; mp = "--" if d["med_pairs"] is None else f"{d['med_pairs']:.0f}"
    return f"{100*d['success']:.0f} / {mp}"


def pool(keys, m, gapmax=None):
    rows = [r for k in keys for r in M[k][m]["rows"]]
    ok = np.array([(r["stopped"] and r["gap"] <= gapmax) if gapmax else r["ok"] for r in rows]); P = np.array([r["pairs"] for r in rows])
    return ok.mean(), (np.median(P[ok]) if ok.any() else None)


# T1 main
L = [r"\begin{tabular}{llcccc}", r"\toprule", r"Scenario & SNR (dB) & IMAT (tuned) & \textbf{RESCUE} & CGIHT-R & HTP \\", r"\midrule"]
for k in allk:
    sn, lv = k.split("|"); c = M[k]
    L.append(f"{name(sn)} & {lv} & {cell(c,'IMAT')} & \\textbf{{{cell(c,'RESCUE')}}} & {cell(c,'CGIHT-R')} & {cell(c,'HTP')} \\\\")
    if lv == "10" and not sn.startswith("S4"): L.append(r"\addlinespace")
L += [r"\bottomrule", r"\end{tabular}"]; open(OUT + "main.tex", "w").write("\n".join(L))

# ablation pooled by level
L = [r"\begin{tabular}{lcccccc}", r"\toprule", r"& \multicolumn{2}{c}{40 dB} & \multicolumn{2}{c}{20 dB} & \multicolumn{2}{c}{10 dB} \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
     r"Variant & succ. (\%) & pairs & succ. (\%) & pairs & succ. (\%) & pairs \\", r"\midrule"]
for m, lab in [("IMAT", "IMAT (tuned $\\alpha$, tol)"), ("thr", "threshold + stop"), ("thr+CG", "threshold + CG + stop"), ("RESCUE", "threshold + CG + stop + pruning (RESCUE)")]:
    s = []
    for lv in (40, 20, 10):
        a, p = pool([k for k in allk if k.endswith(f"|{lv}")], m); s.append(f"{100*a:.0f} & {'--' if p is None else f'{p:.0f}'}")
    L.append(lab + " & " + " & ".join(s) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]; open(OUT + "ablation.tex", "w").write("\n".join(L))

# T3 wrong K
L = [r"\begin{tabular}{lccccc}", r"\toprule", r"Scenario & RESCUE & CGIHT-R $\hat K\!=\!0.75K$ & CGIHT-R $\hat K\!=\!K$ & $1.25K$ & $1.5K$ \\", r"\midrule"]
for s in SN:
    ks = [k for k in allk if k.startswith(s)]
    L.append(name(s) + " & " + " & ".join(f"{100*pool(ks, m)[0]:.0f}" for m in ["RESCUE", "CGIHT-R x0.75", "CGIHT-R", "CGIHT-R x1.25", "CGIHT-R x1.5"]) + r" \\")
L.append(r"\midrule"); L.append("All & " + " & ".join(f"{100*pool(allk, m)[0]:.0f}" for m in ["RESCUE", "CGIHT-R x0.75", "CGIHT-R", "CGIHT-R x1.25", "CGIHT-R x1.5"]) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]; open(OUT + "wrongk.tex", "w").write("\n".join(L))

# T4 nu
L = [r"\begin{tabular}{lcccc}", r"\toprule", r"$\nu$ & all & 40 dB & 20 dB & 10 dB \\", r"\midrule"]
for k, v in NU.items(): L.append(f"{float(k):g} & {100*v['success']:.0f} & " + " & ".join(f"{100*v['by_level'][l]:.0f}" for l in ('40', '20', '10')) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]; open(OUT + "nu.tex", "w").write("\n".join(L))

# T5 grid
cols = ["none", "a=3", "a=4", "a=5", "a=6", "a=8"]
L = [r"\begin{tabular}{rr" + "c" * len(cols) + "}", r"\toprule", r"$N$ & $K$ & no pruning & $a\!=\!3$ & $a\!=\!4$ & $a\!=\!5$ & $a\!=\!6$ & $a\!=\!8$ \\", r"\midrule"]
for k, rec in G.items():
    n, K = k.split(","); L.append(f"{n} & {K} & " + " & ".join(f"{100*np.mean([r['ok'] for r in rec[c]]):.0f}" for c in cols) + r" \\")
L.append(r"\midrule"); L.append(r"\multicolumn{2}{c}{pooled} & " + " & ".join(f"{100*np.mean([r['ok'] for p in G.values() for r in p[c]]):.1f}" for c in cols) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]; open(OUT + "grid.tex", "w").write("\n".join(L))

for g in (3, 6): print("gap<=", g, {m: round(pool(allk, m, g)[0], 3) for m in ("IMAT", "RESCUE", "CGIHT-R", "HTP")})
print("n runs grid", sum(len(v["none"]) for v in G.values()))
