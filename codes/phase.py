"""Phase-transition study: sampling schemes x graphs x p x K, many trials, paired masks.
Run: python3 phase.py TRIALS OFFSET OUTFILE"""
import numpy as np, networkx as nx, json, sys, time
from multiprocessing import Pool

N, NIT, DEC = 500, 300, 0.05
SCHEMES = ["uniform", "degree", "coh0.5", "coh1.0"]
GRAPHS = {
    "RGG": lambda s: nx.random_geometric_graph(N, 0.09, seed=s),
    "BA": lambda s: nx.barabasi_albert_graph(N, 2, seed=s),
    "ER": lambda s: nx.erdos_renyi_graph(N, 0.03, seed=s),
    "WS": lambda s: nx.watts_strogatz_graph(N, 6, 0.1, seed=s),
}
# configs: (support model, K, p)
CFG = [("all", 30, p) for p in (0.15, 0.2, 0.3, 0.4, 0.5, 0.6)]
CFG += [("all", K, 0.4) for K in (10, 20, 40, 50)] + [("low", 30, 0.4)]

def make_graph(name, rng):
    while True:
        G = GRAPHS[name](int(rng.integers(1 << 30)))
        if nx.is_connected(G): return G

def basis(G):
    A = nx.to_numpy_array(G); d = A.sum(1)
    Dm = np.diag(d ** -0.5)
    return np.linalg.eigh(np.eye(N) - Dm @ A @ Dm)[1], d

def probs(U, deg, scheme, m):
    if scheme == "uniform": s = np.ones(N) / N
    elif scheme == "degree": s = deg / deg.sum()
    else:
        eta = float(scheme[3:]); mu2 = (U ** 2).max(1)
        s = (1 - eta) / N + eta * mu2 / mu2.sum()
    lo, hi = 0.0, 1e7
    for _ in range(60):
        a = (lo + hi) / 2
        if np.minimum(1, a * s).sum() < m: lo = a
        else: hi = a
    return np.minimum(1, a * s)

def snr(x, f): return 10 * np.log10((x @ x) / max((x - f) @ (x - f), 1e-30))

def imat(U, x, m, p):
    y = m * x; f = y.copy(); T0 = np.abs(U.T @ y).max() / p
    for k in range(NIT):
        c = U.T @ f
        c[np.abs(c) <= T0 * np.exp(-DEC * k)] = 0
        f = (1 - m) * (U @ c) + y
    return f

def omp(U, x, m, K):
    A = U[m > 0]; y = x[m > 0]; nrm = np.linalg.norm(A, axis=0) + 1e-12
    S, r = [], y.copy()
    for _ in range(K):
        j = int(np.argmax(np.abs(A.T @ r) / nrm)); S.append(j)
        z = np.linalg.lstsq(A[:, S], y, rcond=None)[0]; r = y - A[:, S] @ z
    c = np.zeros(N); c[S] = z; return U @ c

def iht(U, x, m, K, it=300):
    y = m * x; c = np.zeros(N)
    for _ in range(it):
        c = c + U.T @ (m * (y - m * (U @ c)))
        idx = np.argsort(np.abs(c))[:-K]; c[idx] = 0
    return U @ c

def task(args):
    gname, seed = args
    rng = np.random.default_rng(seed)
    U, deg = basis(make_graph(gname, rng)); out = []
    for supp, K, p in CFG:
        pool = N if supp == "all" else int(0.2 * N)
        S = rng.choice(pool, K, replace=False)
        c = np.zeros(N); c[S] = rng.uniform(0.5, 1.5, K) * rng.choice([-1, 1], K)
        x = U @ c; u = rng.random(N)
        for sc in SCHEMES:
            m = (u < probs(U, deg, sc, p * N)).astype(float)
            r = dict(g=gname, supp=supp, K=K, p=p, sc=sc,
                     smin=float(np.linalg.svd(U[:, S][m > 0], compute_uv=False).min()),
                     imat=float(snr(x, imat(U, x, m, p))), ns=int(m.sum()))
            if supp == "all" and K == 30 and p == 0.4:
                r["omp"] = float(snr(x, omp(U, x, m, K))); r["iht"] = float(snr(x, iht(U, x, m, K)))
            out.append(r)
    return out

if __name__ == "__main__":
    T = int(sys.argv[1]); off = int(sys.argv[2]); out = sys.argv[3]
    jobs = [(g, 1000 * (i + off) + 7 * list(GRAPHS).index(g)) for g in GRAPHS for i in range(T)]
    t0 = time.time(); res = []
    with Pool() as pool:
        for i, o in enumerate(pool.imap_unordered(task, jobs)):
            res += o
            if i % 20 == 0: print(i, len(jobs), round(time.time() - t0), flush=True)
    json.dump(res, open(out, "w")); print("done", round(time.time() - t0))
