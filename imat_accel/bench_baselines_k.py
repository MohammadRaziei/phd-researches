"""Sensitivity of the sparsity-aware baselines to a wrong K: K_hat = round(f K) for f in FACTORS, no tuning, 20 TEST seeds, same target / stop as bench.py.
The IMAT / T2 methods of bench.json need no K.   Writes results/bench_baselines_k.json.   python bench_baselines_k.py"""
import json
import numpy as np
from config import SCEN, TEST
from imat_accel import make_problem
from baselines import run_baseline

FACTORS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
METHODS = [("CGIHT restarted", "cgiht_r"), ("CGIHT", "cgiht"), ("NIHT", "niht"), ("HTP", "htp")]


def main(path="results/bench_baselines_k.json"):
    out = {}
    for sn, (scen, target) in SCEN.items():
        if scen.get("amp") == "powerlaw": continue            # no true K
        out[sn] = {}
        for label, name in METHODS:
            row = {}
            for f in FACTORS:
                K = max(1, int(round(f * scen["K"])))
                v = np.array([run_baseline(name, make_problem(seed=s, **scen), target_db=target, maxit=300, K=K).pairs_to(target) for s in TEST])
                ok = np.isfinite(v); row[str(f)] = dict(K=K, succ=float(ok.mean()), med=float(np.median(v[ok])) if ok.any() else None)
            out[sn][label] = row
            print(f"{sn[:22]:22s} {label:16s} " + "  ".join(f"{f}x:{(row[str(f)]['med'] if row[str(f)]['med'] is not None else float('nan')):5.1f}({row[str(f)]['succ']:.0%})" for f in FACTORS), flush=True)
    json.dump(out, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
