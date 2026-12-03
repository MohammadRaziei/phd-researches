"""theory.py: empirical check of the sample-complexity statement (Theorem 1 in fastcluster.tex).
Population second moments are exact: Sigma_k = pinv(L_k) + sigma^2 I.  Population graphs M*_k = L/trL of GL(Sigma_k).
For n i.i.d. correctly-labelled signals per cluster we learn M^_k = GL(S^_k), and measure
  eps = max_k ||S^_k - Sigma_k||_2,  delta = max_k ||M^_k - M*_k||_2,  D = P_x[ argmin_k x'M^_k x != argmin_k x'M*_k x ],
  F(2 delta) = P_x[ g(x) <= 2 delta ||x||^2 ]  with g the population assignment margin  (D <= F(2 delta) is deterministic).
Usage: python3 theory.py SEED_START SEED_END [M SNR_dB] > theory.log   (defaults: M=30, SNR=15)"""
import numpy as np, json, sys
from scipy.optimize import linear_sum_assignment
from kg import make_graph, lap, lap_from, GL, assign_costs, gen_data
m, K, SNR, ALPHA, BETA = 30, 5, 15, 5.0, 5.0
if len(sys.argv) > 4: m, SNR = int(sys.argv[3]), float(sys.argv[4])
ITER, POP_IT = {30: (600, 4000), 60: (1500, 6000), 120: (3000, 12000), 240: (6000, 20000)}.get(m, (600, 4000))   # solver iterations grow with m (checked: solver error << delta)
NS = [100, 200, 400, 800, 1600, 3200, 6400, 12800, 25600] if m <= 30 else ([100, 200, 400, 800, 1600, 3200, 6400, 12800] if m <= 120 else [1600, 3200, 6400, 12800])
R = 5 if m <= 30 else (3 if m <= 120 else 2); NTEST = 50000 if m <= 60 else 20000

def pop_cov(Ws):
    trp, Ps = 0.0, []
    for W in Ws:
        lam, V = np.linalg.eigh(lap(W)); inv = np.where(lam > 1e-8, 1 / np.maximum(lam, 1e-8), 0.0)
        trp += inv.sum(); Ps.append((V * inv) @ V.T)
    s2 = trp / (K * m * 10 ** (SNR / 10)); return [P + s2 * np.eye(m) for P in Ps]
def Mnorm(W): L = lap_from(W); return L / np.trace(L)
def car(y, a):
    C = np.zeros((K, K)); np.add.at(C, (y, a), 1); r, c = linear_sum_assignment(-C); return C[r, c].sum() / len(y)

for seed in range(int(sys.argv[1]), int(sys.argv[2])):
    rng = np.random.default_rng(seed); Ws = [make_graph(m, rng) for _ in range(K)]; Sig = pop_cov(Ws); gl = GL(m, ALPHA, BETA)
    Wp, Sp = [], []
    for k in range(K): W, st = gl.solve(Sig[k], None, POP_IT); Wp.append(W); Sp.append(st)
    Mp = [Mnorm(W) for W in Wp]; trL = [float(np.trace(lap_from(W))) for W in Wp]
    Xt, yt = gen_data(Ws, NTEST, SNR, rng); one = [1.0] * K
    Cs = assign_costs(Xt, [M.astype(np.float32) for M in Mp], one); astar = Cs.argmin(1)
    ps = np.partition(Cs, 1, axis=1); ratio = (ps[:, 1] - ps[:, 0]) / np.einsum('ij,ij->i', Xt, Xt)
    out = dict(seed=seed, m=m, snr=SNR, trL=trL, car_star=car(yt, astar), ratio_q=[float(np.quantile(ratio, q)) for q in (0.001, 0.01, 0.05, 0.1, 0.25, 0.5)], runs=[])
    ts = np.array([1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 1e-1, 2e-1]); out["F_t"] = ts.tolist(); out["F"] = [float((ratio <= t).mean()) for t in ts]
    for n in NS:
        for r in range(R):
            Xs, ys = gen_data(Ws, n * K, SNR, rng); dl, ep, nk = [], [], []; Mh = []
            for k in range(K):
                Xk = Xs[ys == k].astype(np.float64); Sh = Xk.T @ Xk / len(Xk); nk.append(len(Xk))
                W, _ = gl.solve(Sh, Sp[k], ITER); M = Mnorm(W); Mh.append(M)
                dl.append(np.linalg.norm(M - Mp[k], 2)); ep.append(np.linalg.norm(Sh - Sig[k], 2))
            ah = assign_costs(Xt, [M.astype(np.float32) for M in Mh], one).argmin(1)
            delta = float(max(dl)); D = float((ah != astar).mean()); Fb = float((ratio <= 2 * delta + 1e-5).mean())
            out["runs"].append(dict(n=n, nmin=int(min(nk)), eps=float(max(ep)), delta=delta, lam=float(max(d / e for d, e in zip(dl, ep))), D=D, bound=Fb, car=car(yt, ah)))
    print(json.dumps(out), flush=True)
