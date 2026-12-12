"""Computational cost of rescue2 (serial, one process, data generation excluded): wall-clock and pairs (one pair = one A and one A^T application) for
A-only (beta_min=1), rescue2 and HTP (oracle K, sigma; noisy only).   Usage: python3 exp_cost.py <n seeds> <tag>"""
import sys, json, time, numpy as np
from core import make_problem
from exp_ideas import SCN, NAMES
from rescue2 import rescue2
from baselines import run_htp

def timed(f):
    t0 = time.perf_counter(); r = f(); return time.perf_counter() - t0, r

def one(kw, L, seed, basis="dct", N=1024):
    pr = make_problem(N=N, noise_snr_db=L, seed=seed, basis=basis, **kw); K = int(np.count_nonzero(pr.c_true)); out = {}
    with np.errstate(all="ignore"):
        t, (c, i) = timed(lambda: rescue2(pr, beta_min=1.0)); out["A"] = dict(t=t, pairs=float(i["pairs"]))
        t, (c, i) = timed(lambda: rescue2(pr)); out["R2"] = dict(t=t, pairs=float(i["pairs"]), second=bool(i["second_pass"]))
        if L is not None: t, R = timed(lambda: run_htp(pr, K, maxit=150, stop_sigma=pr.sigma)); out["HTP"] = dict(t=t, pairs=float(R.info.get("stop_pairs", pr.pairs)))
    return out

def scaling():
    """cost against N and basis (noise 40 dB, 20 dB and noise-free pooled); writes results/cost_scaling.json"""
    one(dict(K=30, p=0.3, amp="flat"), 20, 999999); out = []
    for name, basis, N, K, p, ns in (("dct", "dct", 1024, 30, 0.3, 12), ("dct", "dct", 1024, 30, 0.15, 12), ("dct", "dct", 4096, 120, 0.3, 8), ("dct", "dct", 4096, 120, 0.15, 8),
                                      ("dct", "dct", 16384, 480, 0.3, 3), ("dct", "dct", 16384, 480, 0.15, 3), ("dense", "rand", 1024, 30, 0.3, 8), ("dense", "rand", 1024, 30, 0.15, 8)):
        R = [one(dict(K=K, p=p, amp="flat"), L, 151000 + s, basis=basis, N=N) for L in [40, 20, None] for s in range(ns)]; h = [d for d in R if "HTP" in d]
        out.append(dict(basis=name, N=N, K=K, p=p, n=len(R), A_ms=1000 * np.mean([d["A"]["t"] for d in R]), R2_ms=1000 * np.mean([d["R2"]["t"] for d in R]), HTP_ms=1000 * np.mean([d["HTP"]["t"] for d in h]),
                        A_pairs=np.mean([d["A"]["pairs"] for d in R]), R2_pairs=np.mean([d["R2"]["pairs"] for d in R]), HTP_pairs=np.mean([d["HTP"]["pairs"] for d in h])))
    json.dump(out, open("results/cost_scaling.json", "w")); print("scaling done")

if __name__ == "__main__" and sys.argv[1] == "scaling": scaling(); sys.exit()
if __name__ == "__main__":
    ns, tag = int(sys.argv[1]), sys.argv[2]; one(SCN[0], 20, 999999)                    # warm-up
    res = {}
    for si, kw in enumerate(SCN):
        for L in [40, 20, 10, None]: res[f"{NAMES[si]}|{L}"] = [one(kw, L, 150000 + s) for s in range(ns)]
    json.dump(res, open(f"results/cost_{tag}.json", "w")); print("done")
