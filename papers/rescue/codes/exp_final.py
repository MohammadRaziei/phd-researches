"""Evaluation (not part of the paper) of the two options now available in rescue(): nu_rule=True and prune_tol=1e-3, on the six scenarios of the main table.
Compared on the same problems (fresh seeds 104000..104039): 'paper' = rescue(pr) with its fixed defaults | 'new' = rescue(pr, nu_rule=True, prune_tol=1e-3).
Noisy: 40/30/20/10 dB, success as in the paper (stopped and within 3 dB of LS on the true support).  Noise-free: no such reference, so 'sup' (support equals the true support) and 'snr40' (SNR >= 40 dB), our own measures.
Usage: python3 exp_final.py -> results/final.json"""
import json, os, numpy as np
from scenarios import SCEN, GAP_OK
from core import make_problem, oracle_snr
from rescue import rescue
from exp_rescue import gap

SC6 = [s for s in SCEN if "compressible" not in s]; S0, NS = 104000, 40
OPTS = {"paper": {}, "new": dict(nu_rule=True, prune_tol=1e-3)}


def one(kw, L, seed):
    out = {}
    for name, o in OPTS.items():
        pr = make_problem(noise_snr_db=L, seed=seed, **kw); T = set(np.flatnonzero(pr.c_true).tolist())
        with np.errstate(all="ignore"):
            R = rescue(pr, **o); S = set(np.flatnonzero(R.c).tolist()); st = R.info["stopped"] is not None
            f = pr.snr(R.c); f = f if np.isfinite(f) else 400.0
            d = dict(pairs=float(R.info["pairs"]), s=len(S), false=len(S - T), missed=len(T - S), sup=bool(S == T), snr40=bool(f >= 40.0))
            if L is not None: d["ok"] = bool(st and gap(pr, R.c, oracle_snr(pr)) <= GAP_OK)
        out[name] = d
    return out


if __name__ == "__main__":
    res = {sn: {str(L): [one(SCEN[sn][0], L, S0 + i) for i in range(NS)] for L in (40, 30, 20, 10, None)} for sn in SC6}
    os.makedirs("results", exist_ok=True); json.dump(res, open("results/final.json", "w")); print("done")
