import numpy as np
from ell2_common import *
p = 0.4; T = 60; rows = {k: [] for k in ("uniform", "coh exact mu2 eta=.5", "coh sumU4 eta=1")}
for i in range(T):
    rng = np.random.default_rng(70_000 + i); G = make_rgg(rng); U, lam, Lt, A, d = basis(G); U2 = U ** 2; mu2 = U2.max(1)
    for nm, pt in (("uniform", np.full(N, p)), ("coh exact mu2 eta=.5", probs_from(mu2, .5, p * N)), ("coh sumU4 eta=1", probs_from((U ** 4).sum(1), 1.0, p * N))):
        cnt = {t: [] for t in (0.05, 0.1, 0.2)}; mn = []
        for _ in range(20):
            o = U2.T @ (rng.random(N) < pt)
            for t in cnt: cnt[t].append((o < t).sum())
            mn.append(o.min())
        rows[nm].append([np.mean(cnt[0.05]), np.mean(cnt[0.1]), np.mean(cnt[0.2]), np.mean(mn), (U2.T @ pt).min()])
print(f"{T} graphs x 20 masks, p=0.4 (mean of o_j over j is 0.40 for every scheme)")
print(f"{'scheme':24s} {'#j: o<.05':>10s} {'#j: o<.1':>9s} {'#j: o<.2':>9s} {'min_j o':>8s} {'min_j E[o]':>10s}")
for nm, v in rows.items():
    v = np.array(v).mean(0); print(f"{nm:24s} {v[0]:10.2f} {v[1]:9.2f} {v[2]:9.2f} {v[3]:8.3f} {v[4]:10.3f}")
