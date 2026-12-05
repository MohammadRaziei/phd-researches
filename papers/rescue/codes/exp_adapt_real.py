"""nu chosen from the observed sampling density p = m/N and a sparsity ceiling rho = 5%:
      nu(p) = min(1, sqrt(p / ((1-p) rho)) / sqrt(2 ln N)).
The rule was fixed before this run (it comes from the peak-to-leakage estimate of Sec. VI-H) and is not tuned on these seeds.
Compared with nu = 1 on the six scenarios of the nu study, pruning on, a = 5, FRESH seeds 50000..50019 (not used anywhere else in this repo).
python exp_adapt_real.py  ->  results/adapt_real.json"""
import json, os, numpy as np
from scenarios import SCEN
from exp_rescue import SC6, LEVELS, run_method
from core import make_problem, oracle_snr

RHO = 0.05; SEEDS = list(range(50000, 50020)); OUT = "results"; os.makedirs(OUT, exist_ok=True)
def nu_adapt(p, N, rho=RHO): return float(min(1.0, np.sqrt(p / ((1 - p) * rho)) / np.sqrt(2 * np.log(N))))
rows = []
for sn in SC6:
    kw = SCEN[sn][0]
    for L in LEVELS:
        for s in SEEDS:
            pr = make_problem(noise_snr_db=L, seed=s, **kw); orc = oracle_snr(pr); nu = nu_adapt(pr.p, pr.N)
            a = run_method("RESCUE", pr, orc, nu=1.0); b = run_method("RESCUE", pr, orc, nu=nu)
            rows.append(dict(sc=sn, L=L, seed=s, p=float(pr.p), nu=nu, ok1=a["ok"], oka=b["ok"], pairs1=a["pairs"], pairsa=b["pairs"]))
pool = lambda key, sel=lambda r: True: 100 * float(np.mean([r[key] for r in rows if sel(r)]))
out = dict(rho=RHO, seeds=[SEEDS[0], SEEDS[-1]], n=len(rows), nu_by_scenario={sn: float(np.mean([r["nu"] for r in rows if r["sc"] == sn])) for sn in SC6},
           pooled=dict(nu1=pool("ok1"), adapt=pool("oka"), only_nu1=int(sum(r["ok1"] and not r["oka"] for r in rows)), only_adapt=int(sum(r["oka"] and not r["ok1"] for r in rows))),
           by_level={str(L): dict(nu1=pool("ok1", lambda r: r["L"] == L), adapt=pool("oka", lambda r: r["L"] == L)) for L in LEVELS},
           by_scenario={sn: dict(nu1=pool("ok1", lambda r: r["sc"] == sn), adapt=pool("oka", lambda r: r["sc"] == sn)) for sn in SC6}, rows=rows)
json.dump(out, open(f"{OUT}/adapt_real.json", "w"), indent=1)
print("nu by scenario", {k: round(v, 3) for k, v in out["nu_by_scenario"].items()}); print("pooled", out["pooled"]); print("by level", out["by_level"])
for sn, v in out["by_scenario"].items(): print("  %-26s nu=1: %5.1f   adaptive: %5.1f" % (sn, v["nu1"], v["adapt"]))
