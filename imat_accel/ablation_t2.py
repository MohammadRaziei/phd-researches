"""Ablation: is the gain from the threshold (T2) or from CG (M2)?  Same protocol as bench.py."""
import json, numpy as np
from imat_accel import *
from config import SCEN, TUNE, TEST, ALPHAS, NU_GRID
from bench import tune, evaluate
NU = NU_GRID
V = {
 "T1+plain (M0s)":      [("run", dict(method="plain", lam=1.8, alpha=a)) for a in ALPHAS],
 "T1+plain (Richardson)":   [("run", dict(method="plain", lam="richardson", alpha=a)) for a in ALPHAS],
 "T1+CG (M2)":              [("run", dict(method="cg", lam=1.8, alpha=a)) for a in ALPHAS],
 "T2+plain (site lam)":     [("run", dict(method="plain", schedule="residual", lam=1.8, nu=v)) for v in NU],
 "T2+plain (Richardson)":   [("run", dict(method="plain", schedule="residual", lam="richardson", nu=v)) for v in NU],
 "T2+CG (T2+M2)":           [("run", dict(method="cg", schedule="residual", lam=1.8, nu=v)) for v in NU],
 "T2+CG (Richardson)":      [("run", dict(method="cg", schedule="residual", lam="richardson", nu=v)) for v in NU],
}
out = {}
print(f"{'scenario':26s}" + "".join(f"{n[:13]:>15s}" for n in V))
for sn, (scen, tgt) in SCEN.items():
    row = []; out[sn] = {}
    for vn, g in V.items():
        k, kw = tune(g, scen, tgt); v = evaluate(k, kw, scen, TEST, tgt); ok = np.isfinite(v)
        med = float(np.median(v[ok])) if ok.any() else None; out[sn][vn] = (med, float(ok.mean()), kw)
        row.append(f"{med:5.1f}({ok.mean():3.0%})" if med is not None else "  fail")
    print(f"{sn:26s}" + "".join(f"{r:>15s}" for r in row), flush=True)
json.dump(out, open("results/ablation_t2.json", "w"), indent=1)
