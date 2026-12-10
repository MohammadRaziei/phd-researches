"""Sharpness (power gamma, eta) and resolution (M) for the O(N)-memory l2 score. python3 ell2_sim1b.py START END OUT"""
import sys, json, time, numpy as np
from ell2_common import *
p, K = 0.4, 30
a, b, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
res = []; t0 = time.time()
for i in range(a, b):
    rng = np.random.default_rng(10_000 + i); prng = np.random.default_rng(30_000 + i)   # same graphs/supports/u as sim1 (i<120)
    G = make_rgg(rng); U, lam, Lt, A, d = basis(G)
    S = rng.choice(N, K, replace=False); c = np.zeros(N); c[S] = rng.uniform(.5, 1.5, K) * rng.choice([-1, 1], K)
    x = U @ c; u = rng.random(N)
    E = {"exact mu2": (U ** 2).max(1), "exact sumU4": (U ** 4).sum(1)}
    for M in (300, 600, 1200):
        g = jackson(M); m1 = hutch(Lt, M, 50, prng); m2 = hutch(Lt, M, 50, prng)
        E[f"l2 M={M} S=100"] = np.maximum((g[1:, None] ** 2 * m1[1:] * m2[1:]).sum(0), 0)
    r = {"uniform": bool(success(U, x, (u < p).astype(float), p))}
    for nm, w in E.items():
        for gam in (1, 2):
            for eta in (0.5, 1.0):
                m = (u < probs_from(w ** gam, eta, p * N)).astype(float)
                r[f"{nm} | g={gam} eta={eta}"] = bool(success(U, x, m, p))
    res.append(r)
    if i % 10 == 0: print(i, round(time.time() - t0), flush=True)
json.dump(res, open(out, "w")); print("done", round(time.time() - t0))
