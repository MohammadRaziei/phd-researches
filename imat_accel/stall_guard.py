"""Stall guard for T2 (Sec. 11.11): after the support has been unchanged for stall_k iterations, nu <- decay*nu each further iteration.
Test seeds 0-19, noise-free, T2 + CG (lam = 1.8), target 40 dB.  Writes results/stall_guard.json, results/stall_guard_table.tex.
    python stall_guard.py"""
import json, os, numpy as np
from imat_accel import *
CASES = {"K{=}30": dict(N=1024, K=30, p=0.3), "K{=}60": dict(N=1024, K=60, p=0.3), "N{=}4096, K{=}120": dict(N=4096, K=120, p=0.3),
         "p{=}0.2, K{=}20": dict(N=1024, K=20, p=0.2), "low-pass K{=}40": dict(N=1024, K=40, p=0.3, support="lowpass")}
CONF = [("$\\nu{=}1.0$, no guard", dict(nu=1.0)), ("$\\nu{=}1.5$, no guard", dict(nu=1.5)), ("$\\nu{=}2.0$, no guard", dict(nu=2.0)),
        ("$\\nu{=}1.0$, guard $0.95$", dict(nu=1.0, stall_decay=0.95)),
        ("$\\nu{=}1.2$, guard $0.8$", dict(nu=1.2, stall_decay=0.8)),
        ("$\\nu{=}1.5$, guard $0.8$", dict(nu=1.5, stall_decay=0.8)),
        ("$\\nu{=}1.5$, guard $0.9$", dict(nu=1.5, stall_decay=0.9)),
        ("$\\nu{=}3.0$, guard $0.9$", dict(nu=3.0, stall_decay=0.9))]
os.makedirs("results", exist_ok=True); res = {}
for cn, kw in CONF:
    res[cn] = {}
    for sn, sc in CASES.items():
        v = []
        for s in range(20):
            with np.errstate(all="ignore"):
                r = run(make_problem(seed=s, **sc), method="cg", schedule="residual", lam=1.8, maxit=300, target_db=40, **kw)
            v.append(r.pairs_to(40))
        v = np.array(v); ok = np.isfinite(v)
        res[cn][sn] = (float(ok.mean()), float(np.median(v[ok])) if ok.any() else None)
    print(cn, res[cn], flush=True)
json.dump(res, open("results/stall_guard.json", "w"), indent=1)
def cell(a, b):
    if b is None: return "fail"
    return f"{b:.1f}" + ("" if a >= 0.995 else f"\\,{{\\scriptsize({a:.0%})}}".replace("%", "\\%"))
L = ["\\begin{tabular}{l" + "r" * len(CASES) + "}\\toprule", "Configuration & " + " & ".join(CASES) + "\\\\\\midrule"]
for cn, d in res.items(): L.append(cn + " & " + " & ".join(cell(a, b) for a, b in d.values()) + "\\\\")
L.append("\\bottomrule\\end{tabular}")
open("results/stall_guard_table.tex", "w").write("\n".join(L))
