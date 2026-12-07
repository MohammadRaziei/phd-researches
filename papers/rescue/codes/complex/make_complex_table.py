"""Builds tables/complex.tex, tables/rho.tex, tables/adapt.tex and tables/adapt_real.tex from results/exp6_*.json, results/exp7_*.json, ../results/rho_real.json and ../results/adapt_real.json (numbers are copied, nothing is typed by hand)."""
import json, os
here = os.path.dirname(os.path.abspath(__file__)); tabs = os.path.join(here, "..", "..", "tables")
def f(x): return ("%.1f" % x).rstrip("0").rstrip(".") if abs(x - round(x)) > 1e-9 else "%d" % round(x)

# ---- complex.tex
V = ["nu1", "nu1+prune", "rho5", "rho5+prune", "OMP-K"]
blocks = [("pdft", 0, "partial DFT", [0.3, 0.2, 0.15]), ("phase", 0, "random phase $\\times$ DFT", [0.3, 0.2, 0.15]),
          ("phase", 20, "same, 20\\,dB magnitude spread", [0.3, 0.2])]
L = ["\\begin{tabular}{lrrrrrrr}", "\\toprule",
     "model & $p$ & SNR & $\\nu\\!=\\!1$ & $\\nu\\!=\\!1$, pruned & $\\nu\\!=\\!0.66$ & $\\nu\\!=\\!0.66$, pruned & OMP, exact $K$ \\\\", "\\midrule"]
for bi, (kind, sp, name, ps) in enumerate(blocks):
    db = json.load(open(os.path.join(here, "results", f"exp6_{kind}.json"))); first = True
    for p in ps:
        for snr in (20, 10):
            r = db[f"K51|p{p}|spread{sp}|snr{snr}"]
            L.append(("%s & %.2f & %d & " % (name if first else "", p, snr)) + " & ".join(f(r[v]["succ"]) for v in V) + " \\\\"); first = False
    if bi < len(blocks) - 1: L.append("\\midrule")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(tabs, "complex.tex"), "w").write("\n".join(L) + "\n")

# ---- rho.tex
d = json.load(open(os.path.join(here, "..", "results", "rho_real.json")))
names = {"S1a": "S1a, $K=30$", "S1b": "S1b, $K=60$", "S1c": "S1c, $K=40$ (55\\,dB)", "S3a": "S3a, $K=40$", "S3b": "S3b, $K=30$", "S4": "S4, $K=30$"}
L = ["\\begin{tabular}{lcc}", "\\toprule", "scenario & $\\nu=1$ & $\\nu=%.2f$ \\\\" % d["nu_rho"], "\\midrule"]
for k, v in d["by_scenario"].items(): L.append("%s & %s & %s \\\\" % (names[k.split()[0]], f(v["nu1"]), f(v["rho"])))
L += ["\\midrule", "pooled (360 runs) & %s & %s \\\\" % (f(d["pooled"]["nu1"]), f(d["pooled"]["rho"])), "\\bottomrule", "\\end{tabular}"]
open(os.path.join(tabs, "rho.tex"), "w").write("\n".join(L) + "\n")
print("ok", d["pooled"], d["by_level"])

# ---- adapt.tex (density-dependent nu, exp7; fresh seeds 70000+)
V7 = ["nu1", "nu1+prune", "adapt", "adapt+prune", "OMP-K"]
L = ["\\begin{tabular}{lrrrrrrr}", "\\toprule",
     "model & $p$ & SNR & $\\nu\\!=\\!1$ & $\\nu\\!=\\!1$, pruned & $\\nu(p)$ & $\\nu(p)$, pruned & OMP, exact $K$ \\\\", "\\midrule"]
for bi, (kind, sp, name, ps) in enumerate(blocks):
    db = json.load(open(os.path.join(here, "results", f"exp7_{kind}.json"))); first = True
    for p in ps:
        for snr in (20, 10):
            r = db[f"K51|p{p}|spread{sp}|snr{snr}"]
            L.append(("%s & %.2f & %d & " % (name if first else "", p, snr)) + " & ".join(f(r[v]["succ"]) for v in V7) + " \\\\"); first = False
    if bi < len(blocks) - 1: L.append("\\midrule")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(tabs, "adapt.tex"), "w").write("\n".join(L) + "\n")

# ---- adapt_real.tex
d = json.load(open(os.path.join(here, "..", "results", "adapt_real.json")))
L = ["\\begin{tabular}{lccc}", "\\toprule", "scenario & $\\nu(p)$ & $\\nu=1$ & $\\nu(p)$ \\\\", "\\midrule"]
for k, v in d["by_scenario"].items(): L.append("%s & %.2f & %s & %s \\\\" % (names[k.split()[0]], d["nu_by_scenario"][k], f(v["nu1"]), f(v["adapt"])))
L += ["\\midrule", "pooled (360 runs) &  & %s & %s \\\\" % (f(d["pooled"]["nu1"]), f(d["pooled"]["adapt"])), "\\bottomrule", "\\end{tabular}"]
open(os.path.join(tabs, "adapt_real.tex"), "w").write("\n".join(L) + "\n")
print("ok", d["pooled"], d["by_level"])

# ---- aval.tex (pruning constant for complex coefficients, exp9 validation on new seeds 91000..91039)
val = json.load(open(os.path.join(here, "results", "exp9_validate.json"))); sel = json.load(open(os.path.join(here, "results", "exp9_select.json")))
mn = {"pdft": "partial DFT", "phase": "random phase"}
L = ["\\begin{tabular}{lrrrrrr}", "\\toprule", "model & $K$ & $p$ & SNR & spread & $a=5$ & $a=2.5$ \\\\", "\\midrule"]
for i in range(12):
    kind, K, sp, snr, p = val[str(i)]["cell"]; s = val[str(i)]["succ"]
    L.append("%s & %d & %.1f & %d & %s & %s & %s \\\\" % (mn[kind], K, p, snr, "20\\,dB" if sp else "flat", f(s["5.0"]), f(s["2.5"])))
mean = lambda a: sum(val[str(i)]["succ"][a] for i in range(12)) / 12
L += ["\\midrule", "mean over the 12 cells & & & & & %s & %s \\\\" % (f(round(mean("5.0"), 1)), f(round(mean("2.5"), 1))), "\\bottomrule", "\\end{tabular}"]
open(os.path.join(tabs, "aval.tex"), "w").write("\n".join(L) + "\n")
selm = {a: sum(sel[str(i)]["succ"][a] for i in range(12)) / 12 for a in ["1.5", "2.0", "2.5", "3.0", "4.0", "5.0"]}
print("selection means", {a: round(v, 2) for a, v in selm.items()}); print("validation means a=5: %.2f  a=2.5: %.2f" % (mean("5.0"), mean("2.5")))

# ---- half.tex / half2.tex (complex correction nu = 1/sqrt2, a = 2.5; exp10 and exp11, new seeds 92000.. and 93000..)
e10 = json.load(open(os.path.join(here, "results", "exp10.json"))); e11 = json.load(open(os.path.join(here, "results", "exp11.json")))
keys = ["A nu1,a5", "C nu.71,a5", "D nu.71,a2.5", "E nu(p),a2.5"]
L = ["\\begin{tabular}{lrrrrrrrr}", "\\toprule", "model & $K$ & $p$ & SNR & spread & $\\nu\\!=\\!1,a\\!=\\!5$ & $\\nu\\!=\\!0.71,a\\!=\\!5$ & $\\nu\\!=\\!0.71,a\\!=\\!2.5$ & $\\nu(p),a\\!=\\!2.5$ \\\\", "\\midrule"]
for i in range(12):
    kind, K, sp, snr, p = e10[str(i)]["cell"]; r = e10[str(i)]["res"]
    L.append("%s & %d & %.1f & %d & %s & " % (mn[kind], K, p, snr, "20\\,dB" if sp else "flat") + " & ".join(f(r[k]["succ"]) for k in keys) + " \\\\")
m10 = {k: sum(e10[str(i)]["res"][k]["succ"] for i in range(12)) / 12 for k in keys}
L += ["\\midrule", "mean over the 12 cells & & & & & " + " & ".join(f(round(m10[k], 1)) for k in keys) + " \\\\", "\\bottomrule", "\\end{tabular}"]
open(os.path.join(tabs, "half.tex"), "w").write("\n".join(L) + "\n")
L = ["\\begin{tabular}{lrrrrrrr}", "\\toprule", "model & $N$ & $K$ & $p$ & SNR & $\\nu\\!=\\!1,a\\!=\\!5$ & $\\nu\\!=\\!0.71,a\\!=\\!2.5$ & OMP, exact $K$ \\\\", "\\midrule"]
for i in range(8):
    kind, N_, K, snr, p = e11[str(i)]["cell"]; r = e11[str(i)]["res"]
    L.append("%s & %d & %d & %.2f & %d & %s & %s & %s \\\\" % (mn[kind], N_, K, p, snr, f(r["A nu1,a5"]["succ"]), f(r["D nu.71,a2.5"]["succ"]), f(r["OMP-K"]["succ"])))
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(tabs, "half2.tex"), "w").write("\n".join(L) + "\n")
print("means over 12 cells:", {k: round(v, 1) for k, v in m10.items()})

# ---- real_half.tex (complex constants applied to the six REAL scenarios; ../exp_real_half.py, seeds 94000..94019)
rh = json.load(open(os.path.join(here, "..", "results", "real_half.json"))); kk = ["nu1_a5", "nu1_a2.5", "nu0.71_a5", "nu0.71_a2.5"]
L = ["\\begin{tabular}{lcccc}", "\\toprule", "scenario & $\\nu\\!=\\!1,a\\!=\\!5$ & $\\nu\\!=\\!1,a\\!=\\!2.5$ & $\\nu\\!=\\!0.71,a\\!=\\!5$ & $\\nu\\!=\\!0.71,a\\!=\\!2.5$ \\\\", "\\midrule"]
for k, v in rh["by_scenario"].items(): L.append("%s & " % names[k.split()[0]] + " & ".join(f(round(v[x], 1)) for x in kk) + " \\\\")
L += ["\\midrule", "pooled (360 runs) & " + " & ".join(f(round(rh["pooled"][x], 1)) for x in kk) + " \\\\", "\\bottomrule", "\\end{tabular}"]
open(os.path.join(tabs, "real_half.tex"), "w").write("\n".join(L) + "\n")
print("real scenarios, pooled:", {k: round(v, 1) for k, v in rh["pooled"].items()})
