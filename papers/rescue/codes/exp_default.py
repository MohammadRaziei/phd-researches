"""Check of the shipped defaults of rescue() (prune_tol=1e-3, nu_rule="auto") against the first version rescue(prob, prune_tol=1e-9, nu_rule=False), on fresh seeds 106000..106029.
  main : the six scenarios of the main table, noisy 40/20/10 dB (success as in the paper) and noise-free (our 'sup' / 'snr40')
  bern : Bernoulli mask, N=1024, K=30, p in {0.3, 0.5, 0.6, 0.8}, noisy 40/20/10 dB
Usage: python3 exp_default.py -> results/default.json"""
import json, os, numpy as np
from scenarios import SCEN, GAP_OK
from core import make_problem, oracle_snr
from rescue import rescue
from exp_rescue import gap

SC6 = [s for s in SCEN if "compressible" not in s]; S0, NS = 106000, 30
VERS = {"legacy": dict(prune_tol=1e-9, nu_rule=False), "default": {}}


def one(kw, L, seed):
    out = {}
    for name, o in VERS.items():
        pr = make_problem(noise_snr_db=L, seed=seed, **kw); T = set(np.flatnonzero(pr.c_true).tolist())
        with np.errstate(all="ignore"):
            R = rescue(pr, **o); S = set(np.flatnonzero(R.c).tolist()); st = R.info["stopped"] is not None; f = pr.snr(R.c); f = f if np.isfinite(f) else 400.0
            d = dict(pairs=float(R.info["pairs"]), false=len(S - T), missed=len(T - S), sup=bool(S == T), snr40=bool(f >= 40.0))
            if L is not None: d["ok"] = bool(st and gap(pr, R.c, oracle_snr(pr)) <= GAP_OK)
        out[name] = d
    return out


if __name__ == "__main__":
    res = {"main": {sn: {str(L): [one(SCEN[sn][0], L, S0 + i) for i in range(NS)] for L in (40, 20, 10, None)} for sn in SC6},
           "bern": {f"p={p}": {str(L): [one(dict(K=30, p=p), L, S0 + i) for i in range(NS)] for L in (40, 20, 10)} for p in (0.3, 0.5, 0.6, 0.8)}}
    os.makedirs("results", exist_ok=True); json.dump(res, open("results/default.json", "w")); print("done")
