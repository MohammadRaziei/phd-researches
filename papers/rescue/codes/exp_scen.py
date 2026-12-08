"""Evaluation (not part of the paper) of the chosen variant -- rescue_core + prune(a=5, tol=1e-3, ncg=80) -- on scenarios that no earlier experiment used.
Compared on the same problems: core (no pruning) | base (prune as in the paper, tol 1e-9) | t3 (the chosen variant) | HTP and CGIHT-R given the exact K and the true sigma.
Success as in the paper: stopped and within 3 dB of least squares on the true support.  Seeds 100000..100039 (fresh).  N=1024 unless stated.
Families (kwargs of make_problem; noise 40/20/10 dB unless stated):
  density : p in {0.15,0.2,0.5,0.7}, K=30             sparsity : K in {10,20,45,70}, p=0.3
  burst   : burst length {4,16,32}, K=30, p=0.4       geom     : geometric magnitudes, (K=20,p=0.3) and (K=40,p=0.5)
  basis   : dht, hadamard, haar, rand (dense random orthonormal), K=30, p=0.4
  noise   : K=30, p=0.3, input SNR in {35,30,25,15,5} dB
Usage: python3 exp_scen.py <family> -> results/scen_<family>.json"""
import sys, json, os, numpy as np
from core import make_problem, oracle_snr
from rescue import rescue_core, prune
from exp_rescue import run_method, gap, GAP_OK, LEVELS

FAM = {
    "density": {f"p={p}": (dict(K=30, p=p), LEVELS) for p in (0.15, 0.2, 0.5, 0.7)},
    "sparsity": {f"K={K}": (dict(K=K, p=0.3), LEVELS) for K in (10, 20, 45, 70)},
    "burst": {f"burst={b}": (dict(K=30, p=0.4, mask_kind="burst", burst=b), LEVELS) for b in (4, 16, 32)},
    "geom": {"geom K=20 p=0.3": (dict(K=20, p=0.3, amp="geom"), LEVELS), "geom K=40 p=0.5": (dict(K=40, p=0.5, amp="geom"), LEVELS)},
    "basis": {f"basis={b}": (dict(K=30, p=0.4, basis=b), LEVELS) for b in ("dht", "hadamard", "haar", "rand")},
    "noise": {"K=30 p=0.3": (dict(K=30, p=0.3), [35, 30, 25, 15, 5])},
}
S0, NS = 100000, 40


def one(kw, L, seed):
    pr = make_problem(noise_snr_db=L, seed=seed, **kw); K = int(np.count_nonzero(pr.c_true)); out = {}
    try: orc = oracle_snr(pr)
    except np.linalg.LinAlgError: return None          # LS on the true support is undefined (e.g. a Haar column whose samples are all masked): no reference, run skipped and counted
    with np.errstate(all="ignore"):
        R = rescue_core(pr, nu=1.0, tol=0.01, maxit=150, track=False); st = bool(R.info["stopped"]); p0 = R.info["stop_pairs"]; c0 = R.c.copy()
        out["core"] = dict(ok=bool(st and gap(pr, c0, orc) <= GAP_OK), pairs=float(p0))
        for name, kws in (("base", {}), ("t3", dict(tol=1e-3, ncg=80))):
            pr.pairs = p0; c1 = prune(pr, c0, a=5.0, **kws)[0] if np.count_nonzero(c0) >= 2 else c0
            out[name] = dict(ok=bool(st and gap(pr, c1, orc) <= GAP_OK), pairs=float(pr.pairs), false=int(len(set(np.flatnonzero(c1)) - set(np.flatnonzero(pr.c_true)))))
    for name in ("HTP", "CGIHT-R"):
        out[name] = run_method(name, make_problem(noise_snr_db=L, seed=seed, **kw), orc, K=K)
    return out


if __name__ == "__main__":
    fam = sys.argv[1]; res = {}
    for cell, (kw, levels) in FAM[fam].items():
        res[cell] = {str(L): [one(kw, L, S0 + i) for i in range(NS)] for L in levels}
        print(fam, cell, "done", flush=True)
    os.makedirs("results", exist_ok=True); json.dump(res, open(f"results/scen_{fam}.json", "w"))
