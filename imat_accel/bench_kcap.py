"""Does knowing the sparsity K help the IMAT family?  `run(..., kcap=K)` keeps at most K entries after the threshold rule; if K is not known, kcap is simply not given.
Same protocol as bench.py (tune on TUNE, evaluate on TEST, oracle stop), exactly sparse scenarios only.  The capped variants may use smaller nu (the cap controls
false inclusions), so their nu grid is NU_GRID extended downwards.  Part 2: the parameters tuned with the exact K are used with a wrong K_hat = round(f K).
Writes results/bench_kcap.json.   python bench_kcap.py"""
import json
import numpy as np
from config import SCEN, TUNE, TEST, NU_GRID
from imat_accel import make_problem
from bench import evaluate, score, run_cfg

NU_EXT = (0.3, 0.4, 0.5, 0.6) + tuple(NU_GRID)
FACTORS = (0.75, 1.0, 1.25, 1.5, 2.0)
BASE = {"T2+M2 + cap": dict(method="cg", schedule="residual", lam=1.8), "T2 Rich. + cap": dict(method="plain", schedule="residual", lam="richardson"),
        "T2+M2 Rich. + cap": dict(method="cg", schedule="residual", lam="richardson")}


def main(path="results/bench_kcap.json"):
    out = {}
    for sn, (scen, target) in SCEN.items():
        if scen.get("amp") == "powerlaw": continue
        K = scen["K"]; out[sn] = {}
        for name, base in BASE.items():
            grid = [("run", dict(base, nu=v, kcap=K)) for v in NU_EXT]
            kind, kw = min(grid, key=lambda e: score(evaluate(e[0], e[1], scen, TUNE, target)))
            v = evaluate(kind, kw, scen, TEST, target); ok = np.isfinite(v)
            tv = evaluate(kind, kw, scen, TUNE, target); tok = np.isfinite(tv)       # score on the TUNE seeds: used to pick the variant without looking at the test seeds
            rob = {}
            for f in FACTORS:
                w = evaluate(kind, dict(kw, kcap=max(1, int(round(f * K)))), scen, TEST, target); o = np.isfinite(w)
                rob[str(f)] = dict(succ=float(o.mean()), med=float(np.median(w[o])) if o.any() else None)
            out[sn][name] = dict(kw=kw, tune=dict(med=float(np.median(tv[tok])) if tok.any() else None, succ=float(tok.mean())), pairs=[None if not np.isfinite(x) else float(x) for x in v], robust=rob)
            print(f"{sn[:22]:22s} {name:18s} nu={kw['nu']:<4} median {np.median(v[ok]) if ok.any() else float('nan'):5.1f} ({ok.mean():.0%})   wrong K: " +
                  "  ".join(f"{f}x:{(rob[str(f)]['med'] if rob[str(f)]['med'] is not None else float('nan')):5.1f}({rob[str(f)]['succ']:.0%})" for f in FACTORS), flush=True)
    json.dump(out, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
