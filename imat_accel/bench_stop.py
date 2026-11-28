"""Non-oracle stop: every method stops by the rule of IMAT.m (relative change of the iterate < eps), no target SNR.
Parameters = the ones tuned in bench.py for the oracle stop (not re-tuned).  Reports per scenario: median pairs at the stop, success
(= SNR at the stop >= target), and the median 'detection cost' = pairs at stop - pairs the run needed to first reach the target.
python bench_stop.py  -> results/bench_stop.json"""
import json, numpy as np
from imat_accel import *
from config import SCEN, TEST
B = json.load(open("results/bench.json"))["res"]
METH = ["M0s (lam=1.8)", "M0", "M2 CG", "T2 residual+M2"]; EPS = (1e-3, 1e-4, 1e-5)
def main():
    out = {}
    for sn, (scen, target) in SCEN.items():
        out[sn] = {}
        for m in METH:
            e = B[sn][m]
            for eps in EPS:
                P, F, D = [], [], []
                for sd in TEST:
                    pr = make_problem(seed=sd, **scen)
                    with np.errstate(all="ignore"): r = run(pr, maxit=300, stop_rel=eps, **e["kw"])
                    fin = r.hist[-1][1] if r.hist else -np.inf; ok = fin >= target - 1e-9
                    first = r.pairs_to(target)
                    P.append(r.info["stop_pairs"]); F.append(fin); D.append(r.info["stop_pairs"] - first if np.isfinite(first) else np.nan)
                P, F, D = map(np.array, (P, F, D)); ok = F >= target - 1e-9
                out[sn][f"{m}|{eps:g}"] = dict(pairs=P.tolist(), final=F.tolist(), succ=float(ok.mean()),
                                              med_pairs=float(np.median(P[ok])) if ok.any() else None, med_detect=float(np.nanmedian(D[ok])) if ok.any() else None)
                o = out[sn][f"{m}|{eps:g}"]
                print(f"{sn[:24]:24s} {m:15s} eps={eps:g}: success {o['succ']:4.0%}  median pairs at stop {o['med_pairs'] if o['med_pairs'] is None else round(o['med_pairs'],1)}  detection cost {o['med_detect'] if o['med_detect'] is None else round(o['med_detect'],1)}", flush=True)
    json.dump(out, open("results/bench_stop.json", "w"), indent=1)
if __name__ == "__main__": main()
