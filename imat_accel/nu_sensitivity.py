"""Sensitivity of the T2 safety factor nu (Sec. 11.11): success and median cost vs nu for several (N, p, K).
Test seeds 0-19, noise-free, T2 + CG (lam = 1.8), target 40 dB.  Writes results/nu_sens.json, results/nu_sens_table.tex.
    python nu_sensitivity.py"""
import json, os, numpy as np
from imat_accel import *
NUS = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5]
CASES = {"N{=}1024, p{=}0.3, K{=}30": dict(N=1024, K=30, p=0.3),
         "N{=}4096, p{=}0.3, K{=}30": dict(N=4096, K=30, p=0.3),
         "N{=}4096, p{=}0.3, K{=}120": dict(N=4096, K=120, p=0.3),
         "N{=}1024, p{=}0.2, K{=}20": dict(N=1024, K=20, p=0.2),
         "N{=}1024, p{=}0.5, K{=}40": dict(N=1024, K=40, p=0.5),
         "N{=}1024, p{=}0.7, K{=}40": dict(N=1024, K=40, p=0.7),
         "burst 4, p{=}0.4, K{=}30": dict(N=1024, K=30, p=0.4, amp="flat", mask_kind="burst", burst=4),
         "burst 8 (S3b), p{=}0.4, K{=}30": dict(N=1024, K=30, p=0.4, amp="flat", mask_kind="burst"),
         "burst 16, p{=}0.4, K{=}30": dict(N=1024, K=30, p=0.4, amp="flat", mask_kind="burst", burst=16)}
os.makedirs("results", exist_ok=True); res = {}
for name, sc in CASES.items():
    res[name] = {}
    for nu in NUS:
        v = []
        for s in range(20):
            with np.errstate(all="ignore"):
                r = run(make_problem(seed=s, **sc), method="cg", schedule="residual", lam=1.8, nu=nu, maxit=300, target_db=40)
            v.append(r.pairs_to(40))
        v = np.array(v); ok = np.isfinite(v)
        res[name][nu] = (float(ok.mean()), float(np.median(v[ok])) if ok.any() else None)
    print(name, " ".join(f"{nu}:{a:.0%}/{b}" for nu, (a, b) in res[name].items()), flush=True)
json.dump({k: {str(n): v for n, v in d.items()} for k, d in res.items()}, open("results/nu_sens.json", "w"), indent=1)
def cell(a, b, best):
    if b is None: return "--"
    t = f"{b:.1f}" + ("" if a >= 0.995 else f"\\,{{\\scriptsize({a:.0%})}}".replace("%", "\\%"))
    return f"\\textbf{{{t}}}" if best else t
L = ["\\begin{tabular}{l" + "r" * len(NUS) + "}\\toprule", "Case & " + " & ".join(f"$\\nu{{=}}{n}$" for n in NUS) + "\\\\\\midrule"]
for name, d in res.items():
    okmed = [b for a, b in d.values() if b is not None and a >= 0.9]
    best = min(okmed) if okmed else None
    L.append(name + " & " + " & ".join(cell(a, b, best is not None and b == best and a >= 0.9) for a, b in d.values()) + "\\\\")
L.append("\\bottomrule\\end{tabular}")
open("results/nu_sens_table.tex", "w").write("\n".join(L))
