"""Idea 2 on the six scenarios of the nu study: keep only the m/2 largest entries of the iterate before pruning (only matters when the support exceeds m/2).
Variants (all with pruning, a = 5): nu = 1 | nu(p) | nu(p) + cap.  FRESH seeds 80000..80019.  The change was fixed before the run.   python exp_cap_real.py -> results/cap_real.json"""
import json, os, numpy as np
from scenarios import SCEN, GAP_OK
from exp_rescue import SC6, LEVELS, gap
from core import make_problem, oracle_snr
from rescue import rescue_core, prune

RHO = 0.05; SEEDS = list(range(80000, 80020)); OUT = "results"; os.makedirs(OUT, exist_ok=True)
def nu_adapt(p, N, rho=RHO): return float(min(1.0, np.sqrt(p / ((1 - p) * rho)) / np.sqrt(2 * np.log(N))))

def run(pr, orc, nu, cap):
    with np.errstate(all="ignore"):
        R = rescue_core(pr, nu=nu, track=False); st = R.info["stopped"]; c = R.c; capped = False
        if cap and np.count_nonzero(c) > pr.m // 2:
            keep = np.argsort(-np.abs(c))[: pr.m // 2]; c2 = np.zeros_like(c); c2[keep] = c[keep]; c = c2; capped = True
        if st is not None and np.count_nonzero(c) >= 2: c = prune(pr, c, a=5.0)[0]
    return dict(ok=bool(bool(st) and gap(pr, c, orc) <= GAP_OK), capped=capped)

rows = []
for sn in SC6:
    kw = SCEN[sn][0]
    for L in LEVELS:
        for s in SEEDS:
            pr = make_problem(noise_snr_db=L, seed=s, **kw); orc = oracle_snr(pr); nu = nu_adapt(pr.p, pr.N)
            a = run(pr, orc, 1.0, False); b = run(pr, orc, nu, False); c = run(pr, orc, nu, True)
            rows.append(dict(sc=sn, L=L, seed=s, ok1=a["ok"], oka=b["ok"], okc=c["ok"], capped=c["capped"]))
P = lambda key, sel=lambda r: True: 100 * float(np.mean([r[key] for r in rows if sel(r)]))
out = dict(n=len(rows), seeds=[SEEDS[0], SEEDS[-1]], n_capped=int(sum(r["capped"] for r in rows)),
           pooled=dict(nu1=P("ok1"), adapt=P("oka"), adapt_cap=P("okc"), only_adapt=int(sum(r["oka"] and not r["okc"] for r in rows)), only_cap=int(sum(r["okc"] and not r["oka"] for r in rows))),
           by_level={str(L): dict(nu1=P("ok1", lambda r: r["L"] == L), adapt=P("oka", lambda r: r["L"] == L), adapt_cap=P("okc", lambda r: r["L"] == L)) for L in LEVELS},
           by_scenario={sn: dict(nu1=P("ok1", lambda r: r["sc"] == sn), adapt=P("oka", lambda r: r["sc"] == sn), adapt_cap=P("okc", lambda r: r["sc"] == sn)) for sn in SC6}, rows=rows)
json.dump(out, open(f"{OUT}/cap_real.json", "w"), indent=1)
print("runs", out["n"], "| cap triggered in", out["n_capped"]); print("pooled", out["pooled"]); print("by level", out["by_level"])
for sn, v in out["by_scenario"].items(): print("  %-26s nu=1 %5.1f | nu(p) %5.1f | nu(p)+cap %5.1f" % (sn, v["nu1"], v["adapt"], v["adapt_cap"]))
