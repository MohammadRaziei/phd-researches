"""Smoothed step.  rho_A = RSS(A)/||y||^2 (estimated unexplained fraction).  beta*(rho) = 1 - (1-btop) * S(clip((rho-lo)/(hi-lo),0,1)),  S(x)=3x^2-2x^3  (lo=.3, hi=.6)
   hard : btop for rho>0.5 else 1 (the 'if')   sm : the smooth step.   btop in {0.5, 0.8}.  Second pass only when 1-beta* >= 1e-3 (beta*=1 reproduces A exactly).
Usage: python3 exp_smooth.py <first scen> <last scen> <first seed> <n seeds> <tag>"""
import sys, json, os, numpy as np
import exp_inloop as E
from exp_cont import core
from exp_ideas import chain, kappa_of, SCN, NAMES
from scenarios import GAP_OK
from core import make_problem, oracle_snr
E.TOL = 1e-3
LO, HI = 0.3, 0.6
def sm(rho, btop):
    x = min(max((rho - LO) / (HI - LO), 0.0), 1.0); return 1.0 - (1.0 - btop) * (3 * x * x - 2 * x ** 3)
VARS = {"hard05": lambda r: 0.5 if r > 0.5 else 1.0, "hard08": lambda r: 0.8 if r > 0.5 else 1.0, "sm05": lambda r: sm(r, 0.5), "sm08": lambda r: sm(r, 0.8)}

def one(kw, L, seed):
    pr = make_problem(noise_snr_db=L, seed=seed, **kw); tsup = set(np.flatnonzero(pr.c_true).tolist()); orc = oracle_snr(pr) if L is not None else None; yy = float(pr.y @ pr.y); cache = {}
    with np.errstate(all="ignore"):
        def run(b):
            key = round(b, 6)
            if key in cache: return cache[key]
            c0, st, p0 = core(pr, b)
            if np.count_nonzero(c0) >= 2: pr.pairs = p0; c = chain(pr, c0, 1, "gate", True, kappa_of(pr) * b)
            else: c = c0
            pairs = pr.pairs; g, r = pr.grad(c); rss = float(r @ r); S = set(np.flatnonzero(c).tolist()); f = pr.snr(c); f = f if np.isfinite(f) else -50.0
            d = dict(pairs=float(pairs), exact=bool(S == tsup), rss=rss, s=len(S), missed=len(tsup - S), false=len(S - tsup), snr=float(f)); d["ok"] = bool(st and (orc - f <= GAP_OK if L is not None else S == tsup)); cache[key] = d; return d
        A = run(1.0); rho = A["rss"] / yy; out = dict(rho=float(rho), A=A)
        for nm, f in VARS.items():
            b = f(rho); out[nm] = dict(A, bstar=1.0, second=False) if 1 - b < 1e-3 else dict(run(b), bstar=float(b), second=True)
    return out

if __name__ == "__main__":
    a, b, s0, ns, tag = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    for si in range(a, b + 1):
        res = {str(L): [one(SCN[si], L, s) for s in range(s0, s0 + ns)] for L in [40, 20, 10, None]}
        os.makedirs("results", exist_ok=True); json.dump(dict(scenario=NAMES[si], res=res), open(f"results/smooth_{tag}_{si}.json", "w")); print(tag, NAMES[si], "done", flush=True)
