"""Third confirmation (not part of the paper) of nu_rule(p) = sqrt(0.7/(1-p)) against nu = 1, on settings not used by exp_nu.py or exp_nu_val.py.  Fixed before running; nothing is tuned.
Seeds 103000..103029; rescue_core then prune(a=5, tol=1e-3, ncg=80); DCT; Bernoulli mask.  Noise level = input SNR 40/20/10 dB (same definition as make_problem).
  gridA : Gaussian noise;  (N,K) in {(512,12),(512,30),(4096,40),(4096,100)};  p in {0.35, 0.55, 0.65, 0.75, 0.9}
  gridB : non-Gaussian noise of the same variance (laplace, student-t with 5 d.o.f., uniform);  N=1024, K=30;  p in {0.3, 0.5, 0.7}
Methods: nu1 (paper) | rule | nu15 (a control: constant nu = 1.5, no dependence on p) | HTP with exact K and the true sigma (reference).
Usage: python3 exp_nu_val2.py -> results/nu_val2.json"""
import json, os, numpy as np
from core import make_problem, oracle_snr
from rescue import rescue_core, prune
from exp_rescue import gap, GAP_OK, LEVELS, run_method

S0, NS = 103000, 30


def make(kw, L, seed, noise):
    if noise == "gauss": return make_problem(noise_snr_db=L, seed=seed, **kw)
    pr = make_problem(noise_snr_db=None, seed=seed, **kw); rng = np.random.default_rng(seed + 777)
    pr.sigma = float(np.linalg.norm(pr.y) / np.sqrt(pr.m) * 10 ** (-L / 20)); n = pr.N
    z = {"laplace": lambda: rng.laplace(0, 1 / np.sqrt(2), n), "t5": lambda: rng.standard_t(5, n) / np.sqrt(5 / 3), "uniform": lambda: rng.uniform(-np.sqrt(3), np.sqrt(3), n)}[noise]()
    pr.y = pr.y + pr.mask * pr.sigma * z; return pr


def one(kw, L, seed, noise):
    out = {}
    for name in ("nu1", "rule", "nu15"):
        pr = make(kw, L, seed, noise); orc = oracle_snr(pr); T = set(np.flatnonzero(pr.c_true).tolist())
        nu = {"nu1": 1.0, "rule": float(np.sqrt(0.7 / (1 - pr.p))), "nu15": 1.5}[name]
        with np.errstate(all="ignore"):
            R = rescue_core(pr, nu=nu, tol=0.01, maxit=150, track=False); st = bool(R.info["stopped"]); p0 = R.info["stop_pairs"]; c0 = R.c.copy(); S_ = set(np.flatnonzero(c0).tolist())
            pr.pairs = p0; c1 = prune(pr, c0, a=5.0, tol=1e-3, ncg=80)[0] if len(S_) >= 2 else c0
        out[name] = dict(ok=bool(st and gap(pr, c1, orc) <= GAP_OK), pairs=float(pr.pairs), s_core=len(S_), false_core=len(S_ - T), nu=nu)
    pr = make(kw, L, seed, noise); out["HTP"] = run_method("HTP", pr, oracle_snr(pr), K=kw["K"])
    return out


if __name__ == "__main__":
    cells = [(f"A gauss N={N} K={K} p={p}", dict(N=N, K=K, p=p), "gauss") for N, K in ((512, 12), (512, 30), (4096, 40), (4096, 100)) for p in (0.35, 0.55, 0.65, 0.75, 0.9)]
    cells += [(f"B {nz} N=1024 K=30 p={p}", dict(N=1024, K=30, p=p), nz) for nz in ("laplace", "t5", "uniform") for p in (0.3, 0.5, 0.7)]
    res = {c: {str(L): [one(kw, L, S0 + i, nz) for i in range(NS)] for L in LEVELS} for c, kw, nz in cells}
    os.makedirs("results", exist_ok=True); json.dump(res, open("results/nu_val2.json", "w")); print("done")
