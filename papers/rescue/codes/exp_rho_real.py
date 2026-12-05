"""RESCUE with nu chosen from a sparsity ceiling rho = 5%  (nu = sqrt(ln(1/rho)/ln N) = 0.657 at N = 1024)  against nu = 1,
on the six scenarios of the nu study (same scenarios, noise levels and seeds TEST[:20] as `nu_scan`).  Pruning on, a = 5 for both.
Not part of RESCUE.  python exp_rho_real.py  ->  results/rho_real.json"""
import json, os, numpy as np
from scenarios import SCEN
from exp_rescue import SC6, LEVELS, TEST, run_method
from core import make_problem, oracle_snr

RHO = 0.05; OUT = "results"; os.makedirs(OUT, exist_ok=True)
rows = []
for sn in SC6:
    kw = SCEN[sn][0]
    for L in LEVELS:
        for s in TEST[:20]:
            pr = make_problem(noise_snr_db=L, seed=s, **kw); orc = oracle_snr(pr)
            nu_rho = float(np.sqrt(np.log(1 / RHO) / np.log(pr.N)))
            a = run_method("RESCUE", pr, orc, nu=1.0); b = run_method("RESCUE", pr, orc, nu=nu_rho)
            rows.append(dict(sc=sn, L=L, seed=s, nu_rho=nu_rho, ok1=a["ok"], okr=b["ok"], pairs1=a["pairs"], pairsr=b["pairs"]))
out = dict(rho=RHO, nu_rho=rows[0]["nu_rho"], n=len(rows), rows=rows)
out["pooled"] = dict(nu1=100 * float(np.mean([r["ok1"] for r in rows])), rho=100 * float(np.mean([r["okr"] for r in rows])),
                     only_nu1=int(sum(r["ok1"] and not r["okr"] for r in rows)), only_rho=int(sum(r["okr"] and not r["ok1"] for r in rows)))
out["by_level"] = {str(L): dict(nu1=100 * float(np.mean([r["ok1"] for r in rows if r["L"] == L])), rho=100 * float(np.mean([r["okr"] for r in rows if r["L"] == L]))) for L in LEVELS}
out["by_scenario"] = {sn: dict(nu1=100 * float(np.mean([r["ok1"] for r in rows if r["sc"] == sn])), rho=100 * float(np.mean([r["okr"] for r in rows if r["sc"] == sn]))) for sn in SC6}
json.dump(out, open(f"{OUT}/rho_real.json", "w"), indent=1)
print("nu_rho = %.3f   n = %d" % (out["nu_rho"], out["n"])); print("pooled", out["pooled"]); print("by level", out["by_level"])
for sn, v in out["by_scenario"].items(): print("  %-26s nu=1: %5.1f   rho=5%%: %5.1f" % (sn, v["nu1"], v["rho"]))
