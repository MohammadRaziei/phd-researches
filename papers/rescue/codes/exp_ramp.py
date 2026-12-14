"""Ablation of the iteration-index ramp in the second pass of RESCUE (rescue2._core: beta_k = max(beta*, exp(-ramp (k-1)))).
    SEED0=181000 python exp_ramp.py     # nine scenarios x {40,30,20,10,free} dB x 40 fresh seeds -> results/ramp_main_<SEED0>.json
Methods: R2 = rescue2 as in the paper (ramp .1); R0 = ramp=None (beta_k = beta* from the first iteration, no clock); R.05 / R.2 = other rates (sensitivity to the constant 0.1).
The ramp only acts when the second pass runs (rho > 0.3 after pass 1); in all other runs the four methods are identical, so the paired counts and the 'second-pass runs' lines
are the informative ones.  Success = as in exp_rescue3_full.py (noisy: stopped and within GAP_OK dB of LS on the true support; noise-free: exact support).
SEED0 = 181000 has not been used by any other experiment of this folder (check before reuse)."""
import os, json, numpy as np
from scenarios import SCEN, GAP_OK
from core import make_problem, oracle_snr
from rescue2 import rescue2

M = {"R2": lambda p: rescue2(p), "R0": lambda p: rescue2(p, ramp=None), "R.05": lambda p: rescue2(p, ramp=0.05), "R.2": lambda p: rescue2(p, ramp=0.2)}
S0 = int(os.environ.get("SEED0", "181000"))
LEVELS = (40, 30, 20, 10, None)


def one(kw, L, seed):
    proto = make_problem(N=1024, noise_snr_db=L, seed=seed, basis="dct", **kw)
    tsup = set(np.flatnonzero(proto.c_true).tolist()); orc = oracle_snr(proto) if L is not None else None
    out = {}
    for m, f in M.items():
        pr = make_problem(N=1024, noise_snr_db=L, seed=seed, basis="dct", **kw)
        with np.errstate(all="ignore"): c, info = f(pr)
        g = pr.snr(c); g = g if np.isfinite(g) else -50.0
        ok = bool(info["stopped"]) and ((orc - g) <= GAP_OK if L is not None else set(np.flatnonzero(c).tolist()) == tsup)
        out[m] = dict(ok=bool(ok), pairs=float(info["pairs"]), second=bool(info["second_pass"]))
    return out


def agg(rows):
    sec = [r for r in rows if r["R2"]["second"]]
    res = {}
    for m in M:
        res[m] = dict(ok=float(np.mean([r[m]["ok"] for r in rows])), pairs=float(np.mean([r[m]["pairs"] for r in rows])),
                      better=int(sum(r[m]["ok"] and not r["R2"]["ok"] for r in rows)), worse=int(sum(r["R2"]["ok"] and not r[m]["ok"] for r in rows)),
                      n_second=len(sec), ok_second=float(np.mean([r[m]["ok"] for r in sec])) if sec else None)
    return res


def main():
    cells = {n: SCEN[n][0] for n in SCEN if "compressible" not in n}
    cells.update({"p.15 K30": dict(K=30, p=0.15, amp="flat"), "p.3 K70": dict(K=70, p=0.3, amp="flat"), "p.7 K30": dict(K=30, p=0.7, amp="flat")})
    allrows, saved = [], {}
    for n, kw in cells.items():
        for L in LEVELS:
            rows = [one(kw, L, s) for s in range(S0, S0 + 40)]; allrows += rows
            saved[f"{n}|{'free' if L is None else L}"] = agg(rows)
        print(n, flush=True)
    pooled = agg(allrows)
    print(f"\nPOOLED, {len(allrows)} runs ({pooled['R2']['n_second']} with a second pass): all runs | second-pass runs only | mean pairs | paired vs R2 better/worse")
    for m, v in pooled.items():
        s2 = "n/a" if v["ok_second"] is None else f"{100 * v['ok_second']:5.1f}%"
        print(f"  {m:5s} {100 * v['ok']:5.1f}% | {s2} | {v['pairs']:6.1f} | +{v['better']}/-{v['worse']}")
    json.dump(dict(seed0=S0, pooled=pooled, cells=saved), open(f"results/ramp_main_{S0}.json", "w"))


if __name__ == "__main__":
    main()
