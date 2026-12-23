"""Phase diagram: success rate (reach 40 dB within 200 pairs) on a grid of p and rho = K/m, m = pN.
IMAT, FISTA-C, AMP and SL0 are tuned in every cell on 8 tune seeds (the same grids as run_baselines.py); SA-IMAT is not tuned.
python run_phase.py 0.2 0.3 ...   adds the given p values to phase_results.json (cells already there are skipped).
"""
import json, os, sys
import numpy as np
import scenarios
import run_baselines as R

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "phase_results.json")
P_GRID = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
RHO_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
R.TEST_SEEDS = list(range(300000, 300020))     # 20 fresh seeds per cell
R.REPEATS = 1                                  # only success is used here, not time

if __name__ == "__main__":
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for p in map(float, sys.argv[1:]):
        for rho in RHO_GRID:
            key = f"{p}|{rho}"
            if key in res: continue
            K = int(round(rho * p * scenarios.N)); name = f"P{key}"
            scenarios.SCENARIOS[name] = (dict(K=K, p=p), 40)
            cell = dict(K=K)
            for m in R.GRIDS:
                prm = R.tune(m, name); e = R.evaluate(m, name, prm)
                cell[m] = dict(succ=e["succ"], pairs=e["pairs"])
            res[key] = cell
            print(f"p={p} rho={rho} K={K}: " + "  ".join(f"{m}={cell[m]['succ']:.0f}%" for m in R.GRIDS), flush=True)
            json.dump(res, open(OUT, "w"), indent=1)
