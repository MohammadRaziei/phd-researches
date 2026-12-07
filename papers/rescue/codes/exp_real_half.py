"""The complex-coefficient constants (nu = 1/sqrt2, a = 2.5) applied to the REAL scenarios of this paper, to check that they must not be used there.
Six scenarios of the nu study, three noise levels, 20 NEW seeds (94000..94019), pruning on.  Variants: nu in {1, 1/sqrt2} x a in {5, 2.5}.
python exp_real_half.py -> results/real_half.json  (about 4 minutes)"""
import json, os, numpy as np
from scenarios import SCEN, GAP_OK
from exp_rescue import SC6, LEVELS, gap
from core import make_problem, oracle_snr
from rescue import rescue_core, prune

SEEDS = list(range(94000, 94020)); OUT = "results"; os.makedirs(OUT, exist_ok=True)
V = {"nu1_a5": (1.0, 5.0), "nu1_a2.5": (1.0, 2.5), "nu0.71_a5": (2 ** -0.5, 5.0), "nu0.71_a2.5": (2 ** -0.5, 2.5)}
rows = []
for sn in SC6:
    kw = SCEN[sn][0]
    for L in LEVELS:
        for s in SEEDS:
            pr = make_problem(noise_snr_db=L, seed=s, **kw); orc = oracle_snr(pr); r = dict(sc=sn, L=L, seed=s)
            for k, (nu, a) in V.items():
                with np.errstate(all="ignore"):
                    R = rescue_core(pr, nu=nu, track=False); st = R.info["stopped"]; c = R.c
                    if st is not None and np.count_nonzero(c) >= 2: c = prune(pr, c, a=a)[0]
                r[k] = bool(bool(st) and gap(pr, c, orc) <= GAP_OK)
            rows.append(r)
P = lambda k, sel=lambda r: True: 100 * float(np.mean([r[k] for r in rows if sel(r)]))
out = dict(n=len(rows), seeds=[SEEDS[0], SEEDS[-1]], pooled={k: P(k) for k in V},
           by_level={str(L): {k: P(k, lambda r: r["L"] == L) for k in V} for L in LEVELS},
           by_scenario={sn: {k: P(k, lambda r: r["sc"] == sn) for k in V} for sn in SC6}, rows=rows)
json.dump(out, open(f"{OUT}/real_half.json", "w"), indent=1)
print("pooled", {k: round(v, 1) for k, v in out["pooled"].items()})
for sn, v in out["by_scenario"].items(): print("  %-26s" % sn, {k: round(x, 1) for k, x in v.items()})
