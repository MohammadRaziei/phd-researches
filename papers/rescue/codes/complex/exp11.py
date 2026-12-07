"""Checks left open for the complex correction (nu = 1/sqrt2, a = 2.5), fixed before the run:  (i) p = 0.15 at N = 1024, (ii) N = 2048 (K = 102, K/N = 5%).
Variants: A = nu 1, a 5 (unchanged constants) | D = nu 1/sqrt2, a 2.5 | OMP with the exact K.  NEW seeds 93000..93039.
python3 exp11.py i j  (cells i..j-1)  ->  results/exp11.json"""
import sys, os, json, numpy as np, cx
CELLS = [("pdft", 2048, 102, 20, .3), ("pdft", 2048, 102, 10, .3), ("pdft", 2048, 102, 20, .2), ("pdft", 2048, 102, 10, .2),
         ("pdft", 1024, 51, 20, .15), ("pdft", 1024, 51, 10, .15), ("phase", 1024, 51, 20, .15), ("phase", 1024, 51, 10, .15)]
_U = {}
def make(kind, N, K, snr, seed, p):
    rng = np.random.default_rng(seed)
    if N not in _U: _U[N] = np.fft.fft(np.eye(N)) / np.sqrt(N)
    U = _U[N]
    if kind == "pdft": A = U[rng.random(N) < p, :]
    else: m = int(round(p * N)); A = (np.exp(2j * np.pi * rng.random((m, N))) / np.sqrt(N)) @ U
    c = np.zeros(N, complex); idx = rng.choice(N, K, replace=False); c[idx] = rng.uniform(1, 2, K) * np.exp(2j * np.pi * rng.random(K))
    return cx.P(A, c, snr, rng)
def cell(kind, N, K, snr, p, seeds):
    V = {"A nu1,a5": (1.0, 5.0), "D nu.71,a2.5": (2 ** -0.5, 2.5)}; ok = {k: [] for k in list(V) + ["OMP-K"]}; sup = {k: [] for k in ok}
    for sd in seeds:
        pr = make(kind, N, K, snr, sd, p); orc = cx.oracle_snr(pr)
        for k, (nu, a) in V.items():
            c0, info = cx.rescue_core(pr, nu=nu); c = c0 if (info["diverged"] or np.count_nonzero(c0) < 2) else cx.prune(pr, c0.copy(), a=a)
            s = pr.snr(c); ok[k].append(bool(info["stopped"] and np.isfinite(s) and s >= orc - 3)); sup[k].append(int(np.count_nonzero(c)))
        c = cx.omp(pr, K=K); s = pr.snr(c); ok["OMP-K"].append(bool(np.isfinite(s) and s >= orc - 3)); sup["OMP-K"].append(int(np.count_nonzero(c)))
    return {k: dict(succ=100 * float(np.mean(v)), med_support=float(np.median(sup[k]))) for k, v in ok.items()}
if __name__ == "__main__":
    lo, hi = int(sys.argv[1]), int(sys.argv[2]); path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "exp11.json")
    db = json.load(open(path)) if os.path.exists(path) else {}
    for i in range(lo, hi):
        kind, N, K, snr, p = CELLS[i]; r = cell(kind, N, K, snr, p, range(93_000, 93_040)); db[str(i)] = dict(cell=[kind, N, K, snr, p], res=r)
        print(i, CELLS[i], {k: round(v["succ"], 1) for k, v in r.items()}, flush=True); json.dump(db, open(path, "w"), indent=1)
