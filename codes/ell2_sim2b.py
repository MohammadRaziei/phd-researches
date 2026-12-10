"""Count-type statistics: number (fraction) of poorly observed eigenvectors. python3 ell2_sim2b.py START END OUT"""
import sys, json, time, numpy as np
from ell2_common import *
p, K, B = 0.4, 30, 8; m_fix = int(p * N); TAUS = (0.05, 0.1, 0.15, 0.2, 0.3)
a, b, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
res = []; t0 = time.time()
def est_count(mom, Md, cosm, g, mask, cw=2.0):
    """no eigenvectors: non-overlapping theta-windows; count of eigenvalues in windows whose mean observed energy nu/c < tau"""
    th = np.linspace(0, np.pi, 4 * Md + 1); dth = th[1] - th[0]; w = max(1, int(round(cw * np.pi / Md / dth)))
    f = g * np.where(np.arange(Md + 1) == 0, 1, 2)
    ra = cosm @ (f * mom.sum(1)) / np.pi; ro = cosm @ (f * (mom @ mask)) / np.pi
    ca = np.concatenate([[0], np.cumsum(ra) * dth]); co = np.concatenate([[0], np.cumsum(ro) * dth])
    idx = np.arange(0, len(th) - w, w); cnt = ca[idx + w] - ca[idx]; nu = co[idx + w] - co[idx]
    ok = cnt > 0.3; ratio = np.where(ok, nu / np.maximum(cnt, 1e-9), np.inf)
    return {tau: -float((cnt * (ratio < tau))[ok].sum()) for tau in TAUS}
for i in range(a, b):
    rng = np.random.default_rng(70_000 + i); prng = np.random.default_rng(80_000 + i)     # same graphs/supports/masks as sim2
    G = make_rgg(rng); U, lam, Lt, A, d = basis(G); lt = lam - 1; U2 = U ** 2
    S = rng.choice(N, K, replace=False); c = np.zeros(N); c[S] = rng.uniform(.5, 1.5, K) * rng.choice([-1, 1], K); x = U @ c
    est = {}
    for Md in (300, 600):
        mom = hutch(Lt, Md, 50, prng); thg = np.linspace(0, np.pi, 4 * Md + 1)
        est[Md] = (mom, np.cos(np.outer(thg, np.arange(Md + 1))), jackson(Md))
    masks = [np.zeros(N) for _ in range(B)]
    for mk in masks: mk[rng.choice(N, m_fix, replace=False)] = 1
    rows = []
    for mk in masks:
        o = U2.T @ mk; r = dict(ok=bool(success(U, x, mk, p)), smin=float(np.linalg.svd(U[:, S][mk > 0], compute_uv=False).min()))
        for tau in TAUS: r[f"cnt_ex{tau}"] = -float((o < tau).sum())
        for q in (0.02, 0.05, 0.1): r[f"quant{q}"] = float(np.quantile(o, q))
        r["mean_lowest10pct"] = float(np.sort(o)[:N // 10].mean())
        for Md, (mom, cosm, g) in est.items():
            for tau, v in est_count(mom, Md, cosm, g, mk).items(): r[f"cnt_est{Md}_{tau}"] = v
        rows.append(r)
    res.append(rows)
    if i % 10 == 0: print(i, round(time.time() - t0), flush=True)
json.dump(res, open(out, "w")); print("done", round(time.time() - t0))
