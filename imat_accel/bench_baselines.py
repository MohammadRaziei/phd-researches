"""Literature baselines on the benchmark protocol of bench.py: parameters tuned on the TUNE seeds, evaluated on the 20 TEST seeds, metric = transform pairs
to reach the target SNR (oracle stop), median over successes, success rate.   Writes results/bench_baselines.json.   python bench_baselines.py

NIHT, HTP, CGIHT, CGIHT restarted get the true sparsity K in the exactly K-sparse scenarios (an advantage IMAT / T2 do not have); in the compressible
scenario S1d (no K) K is tuned over KGRID.  AMP has one parameter theta, tuned over THETAS.  Compare with results/bench.json (same seeds)."""
import json, os
import numpy as np
from config import SCEN, TUNE, TEST
from imat_accel import make_problem
from baselines import run_baseline

KGRID = (10, 20, 40, 80, 160)
THETAS = (0.8, 1.0, 1.2, 1.5, 1.8, 2.2, 2.8)
MAXIT = 300


def grid(name, scen):
    if name == "amp": return [dict(theta=t) for t in THETAS]
    Ks = (scen["K"],) if scen.get("amp") != "powerlaw" else KGRID
    return [dict(K=K) for K in Ks]


def evaluate(name, kw, scen, seeds, target):
    return np.array([run_baseline(name, make_problem(seed=s, **scen), target_db=target, maxit=MAXIT, **kw).pairs_to(target) for s in seeds])


def score(v):
    ok = np.isfinite(v); return (-ok.mean(), np.median(v[ok]) if ok.any() else np.inf)


def main(path="results/bench_baselines.json"):
    os.makedirs("results", exist_ok=True); out = {}
    for sn, (scen, target) in SCEN.items():
        out[sn] = {}
        for label, name in [("CGIHT", "cgiht"), ("CGIHT restarted", "cgiht_r"), ("NIHT", "niht"), ("HTP", "htp"), ("AMP", "amp")]:
            kw = min(grid(name, scen), key=lambda k: score(evaluate(name, k, scen, TUNE, target)))
            v = evaluate(name, kw, scen, TEST, target); ok = np.isfinite(v)
            out[sn][label] = dict(kind=name, kw=kw, pairs=[None if not np.isfinite(x) else float(x) for x in v])
            print(f"{sn:26s} {label:16s} median {np.median(v[ok]) if ok.any() else float('nan'):6.1f}  success {ok.mean():4.0%}  {kw}", flush=True)
    json.dump(dict(target={k: v[1] for k, v in SCEN.items()}, res=out), open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
