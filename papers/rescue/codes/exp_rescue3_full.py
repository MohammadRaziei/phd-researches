"""Full-protocol check of the single-pass alternatives of Appendix app:alt against RESCUE (= rescue2).
    SEED0=173000 python exp_rescue3_full.py main     # nine scenarios x {40,30,20,10,free} dB x 40 seeds   -> results/rescue3_full_main_<SEED0>.json
    SEED0=176000 python exp_rescue3_full.py gen      # DCT/DHT/Hadamard/random N=1024 (K=30) and DCT N=4096 (K=120) -> results/rescue3_full_gen_<SEED0>.json
Methods: R2 = rescue2; F = f(x)=x/(x+a), a=.02, beta_min=0; H.02/H.1 = F gated by rho in [0.3,0.6] with a=.02/.1; H2.02/H2.1 = same with gate [0.1,0.3].
Seed sets reported in the appendix: main 173000, 175000, 178000; gen 174000, 176000, 179000.
Success: noisy = stopped and within GAP_OK dB of LS on the true support; noise-free = exact support (as in the paper)."""
import sys, json, numpy as np
from scenarios import SCEN, GAP_OK
from core import make_problem, oracle_snr
from rescue2 import rescue2
import os
from rescue3 import rescue_f, rescue_h
M = {"R2": lambda p: rescue2(p),
     "F": lambda p: rescue_f(p, "hypfloor", beta_min=0.0, fa=0.02, fb=0.0),
     "H.02": lambda p: rescue_h(p, fa=0.02), "H.1": lambda p: rescue_h(p, fa=0.1),
     "H2.02": lambda p: rescue_h(p, fa=0.02, lo=0.1, hi=0.3), "H2.1": lambda p: rescue_h(p, fa=0.1, lo=0.1, hi=0.3)}
S0 = int(os.environ.get("SEED0", "173000"))

def one(kw, L, seed, basis="dct", N=1024):
    out = {}; proto = make_problem(N=N, noise_snr_db=L, seed=seed, basis=basis, **kw); tsup = set(np.flatnonzero(proto.c_true).tolist()); orc = oracle_snr(proto) if L is not None else None
    for m, f in M.items():
        pr = make_problem(N=N, noise_snr_db=L, seed=seed, basis=basis, **kw)
        with np.errstate(all="ignore"): c, info = f(pr)
        S = set(np.flatnonzero(c).tolist()); g = pr.snr(c); g = g if np.isfinite(g) else -50.0
        ok = bool(info["stopped"]) and ((orc - g) <= GAP_OK if L is not None else S == tsup); out[m] = (bool(ok), float(info["pairs"]))
    return out

def agg(rows):
    return {m: (np.mean([r[m][0] for r in rows]), np.mean([r[m][1] for r in rows])) for m in M}, {m: (int(sum(r[m][0] and not r["R2"][0] for r in rows)), int(sum(r["R2"][0] and not r[m][0] for r in rows))) for m in M}

def main():
    cells = {n: SCEN[n][0] for n in SCEN if "compressible" not in n}
    cells.update({"p.15 K30": dict(K=30, p=0.15, amp="flat"), "p.3 K70": dict(K=70, p=0.3, amp="flat"), "p.7 K30": dict(K=30, p=0.7, amp="flat")})
    seeds = range(S0, S0 + 40); tot = {m: [0.0, 0.0, 0] for m in M}; pw = {m: [0, 0] for m in M}; lev = {}; saved = {}
    for n, kw in cells.items():
        line = []
        for L in (40, 30, 20, 10, None):
            rows = [one(kw, L, s) for s in seeds]; a, pr = agg(rows); lev.setdefault(L, {m: [0.0, 0.0, 0] for m in M}); saved[f"{n}|{'free' if L is None else L}"] = {m: dict(ok=float(a[m][0]), pairs=float(a[m][1]), better=pr[m][0], worse=pr[m][1]) for m in M}
            for m in M:
                tot[m][0] += a[m][0] * len(rows); tot[m][1] += a[m][1] * len(rows); tot[m][2] += len(rows); pw[m][0] += pr[m][0]; pw[m][1] += pr[m][1]
                lev[L][m][0] += a[m][0] * len(rows); lev[L][m][1] += a[m][1] * len(rows); lev[L][m][2] += len(rows)
            if n.startswith("p.15") or n.startswith("p.3") or n.startswith("S1c"): line.append(f"{'free' if L is None else L}: " + " ".join(f"{m} {100*a[m][0]:3.0f}" for m in M))
        if line: print(f"{n[:12]:12s}", " | ".join(line), flush=True)
    print("\nPOOLED, 9 scenarios x 5 levels x 40 fresh seeds (success | mean pairs | paired vs R2 better/worse):")
    for m, t in tot.items(): print(f"  {m:5s} {100*t[0]/t[2]:5.1f}% | {t[1]/t[2]:6.1f} | +{pw[m][0]}/-{pw[m][1]}")
    json.dump(dict(seed0=S0, pooled={m: dict(ok=t[0] / t[2], pairs=t[1] / t[2], better=pw[m][0], worse=pw[m][1]) for m, t in tot.items()}, cells=saved), open(f"results/rescue3_full_main_{S0}.json", "w"))
    for L, d in lev.items(): print(f"  level {'free' if L is None else L}:", "  ".join(f"{m} {100*v[0]/v[2]:.1f}%/{v[1]/v[2]:.0f}" for m, v in d.items()))

def gen():
    saved = {}
    spec = [("dct", 1024, 30, 30), ("dht", 1024, 30, 30), ("hadamard", 1024, 30, 30), ("rand", 1024, 30, 30), ("dct", 4096, 120, 10)]
    for basis, N, K, ns in spec:
        tot = {m: [0.0, 0.0, 0] for m in M}
        for name, p in (("easy", 0.3), ("hard", 0.15)):
            for L in (40, 20, 10, None):
                rows = [one(dict(K=K, p=p, amp="flat"), L, S0 + s, basis=basis, N=N) for s in range(ns)]; a, _ = agg(rows)
                for m in M: tot[m][0] += a[m][0] * ns; tot[m][1] += a[m][1] * ns; tot[m][2] += ns
        saved[f"{basis}|{N}"] = {m: dict(ok=t[0] / t[2], pairs=t[1] / t[2]) for m, t in tot.items()}
        print(f"{basis:8s} N={N}: " + "  ".join(f"{m} {100*t[0]/t[2]:5.1f}% ({t[1]/t[2]:4.0f})" for m, t in tot.items()), flush=True)
    json.dump(dict(seed0=S0, cells=saved), open(f"results/rescue3_full_gen_{S0}.json", "w"))

if __name__ == "__main__": {"main": main, "gen": gen}[sys.argv[1]]()
