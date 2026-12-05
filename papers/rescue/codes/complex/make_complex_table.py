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
