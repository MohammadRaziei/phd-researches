"""Ablation (not part of the paper) of the two options of rescue(): nu_rule and prune_tol=1e-3, on the six scenarios of the main table.
Four configurations on the same problems (fresh seeds 105000..105079): paper | rule (nu_rule=True) | tol (prune_tol=1e-3) | both.
Noisy 40/30/20/10 dB (success as in the paper) and noise-free (our 'sup' = support equals the true support, 'snr40' = SNR >= 40 dB).
Usage: python3 exp_ablate.py -> results/ablate.json"""
import json, os, numpy as np
from scenarios import SCEN, GAP_OK
from core import make_problem, oracle_snr
from rescue import rescue
from exp_rescue import gap

SC6 = [s for s in SCEN if "compressible" not in s]; S0, NS = 105000, 80
CFG = {"paper": {}, "rule": dict(nu_rule=True), "tol": dict(prune_tol=1e-3), "both": dict(nu_rule=True, prune_tol=1e-3)}


def one(kw, L, seed):
    out = {}
    for name, o in CFG.items():
        pr = make_problem(noise_snr_db=L, seed=seed, **kw); T = set(np.flatnonzero(pr.c_true).tolist())
        with np.errstate(all="ignore"):
            R = rescue(pr, **o); S = set(np.flatnonzero(R.c).tolist()); st = R.info["stopped"] is not None; f = pr.snr(R.c); f = f if np.isfinite(f) else 400.0
            d = dict(pairs=float(R.info["pairs"]), s=len(S), false=len(S - T), missed=len(T - S), sup=bool(S == T), snr40=bool(f >= 40.0))
            if L is not None: d["ok"] = bool(st and gap(pr, R.c, oracle_snr(pr)) <= GAP_OK)
        out[name] = d
    return out


if __name__ == "__main__":
    res = {sn: {str(L): [one(SCEN[sn][0], L, S0 + i) for i in range(NS)] for L in (40, 30, 20, 10, None)} for sn in SC6}
    os.makedirs("results", exist_ok=True); json.dump(res, open("results/ablate.json", "w")); print("done")
