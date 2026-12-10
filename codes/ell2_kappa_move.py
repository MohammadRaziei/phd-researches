"""Does the success cliff stay at kappa~3 when K and p change?  python3 ell2_kappa_move.py K P NGRAPHS OUT   (uniform Bernoulli masks, IMATGI)"""
import sys, json, numpy as np
from ell2_common import *
K, p, G_, out = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; B = 4; res = []
for i in range(G_):
    rng = np.random.default_rng(95_000 + i); G = make_rgg(rng); U, lam, Lt, A, d = basis(G)
    S = rng.choice(N, K, replace=False); c = np.zeros(N); c[S] = rng.uniform(.5, 1.5, K) * rng.choice([-1, 1], K); x = U @ c
    for _ in range(B):
        m = (rng.random(N) < p).astype(float); idx = m > 0
        sv = np.linalg.svd(U[idx][:, S], compute_uv=False)
        res.append(dict(kappa=float(sv[0] / sv[-1]), smin=float(sv[-1]), smax=float(sv[0]), snr=float(P.snr(x, P.imat(U, x, m, p)))))
json.dump(res, open(out, "w"))
