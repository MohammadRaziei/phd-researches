"""(a) K=50 check of eta/gamma for l2 M=600; (b) long Lanczos. python3 ell2_sim1c.py START END"""
import sys, time, numpy as np
from scipy.stats import spearmanr
from ell2_common import *
p = 0.4; a, b = int(sys.argv[1]), int(sys.argv[2]); t0 = time.time()
ok = {}; sp_ = {}; tm = {}
def rec(k, v): ok.setdefault(k, []).append(bool(v))
for i in range(a, b):
    rng = np.random.default_rng(50_000 + i); prng = np.random.default_rng(60_000 + i)
    G = make_rgg(rng); U, lam, Lt, A, d = basis(G); lt = lam - 1; mu2 = (U ** 2).max(1)
    K = 50; S = rng.choice(N, K, replace=False); c = np.zeros(N); c[S] = rng.uniform(.5, 1.5, K) * rng.choice([-1, 1], K)
    x = U @ c; u = rng.random(N)
    M = 600; g = jackson(M); m1 = hutch(Lt, M, 50, prng); m2 = hutch(Lt, M, 50, prng)
    l2 = np.maximum((g[1:, None] ** 2 * m1[1:] * m2[1:]).sum(0), 0)
    W = {"uniform": None, "exact mu2": mu2, "exact sumU4": (U ** 4).sum(1), "l2 M=600": l2}
    for nm, w in W.items():
        for gam, eta in ((1, .5), (1, 1.0), (2, .5), (2, 1.0)):
            if w is None and (gam, eta) != (1, .5): continue
            pt = np.full(N, p) if w is None else probs_from(w ** gam, eta, p * N)
            rec(f"K=50 {nm} g={gam} eta={eta}", success(U, x, (u < pt).astype(float), p))
    # (b) long Lanczos, K=30 protocol
    K = 30; S = rng.choice(N, K, replace=False); c = np.zeros(N); c[S] = rng.uniform(.5, 1.5, K) * rng.choice([-1, 1], K)
    x = U @ c; u = rng.random(N)
    for k_ in (150, 250):
        t1 = time.time(); al, be = lanczos_batch(Lt, k_)
        for dl in (0.0, 0.01):
            w = lanczos_weights(al, be, dl); tm.setdefault(f"lanczos k={k_}", []).append(time.time() - t1)
            sp_.setdefault(f"lanczos k={k_} d={dl}", []).append(spearmanr(w, mu2)[0])
            rec(f"K=30 lanczos k={k_} d={dl}", success(U, x, (u < probs_from(w, .5, p * N)).astype(float), p))
    rec("K=30 exact mu2", success(U, x, (u < probs_from(mu2, .5, p * N)).astype(float), p))
    rec("K=30 uniform", success(U, x, (u < p).astype(float), p))
n = b - a; print(n, "graphs")
for k, v in ok.items(): print(f"{k:34s} {np.mean(v):.2f}" + (f"   spearman {np.mean(sp_[k.replace('K=30 ','')]):.2f}" if k.replace('K=30 ','') in sp_ else ""))
print({k: round(np.mean(v), 2) for k, v in tm.items()}, "s per graph (batched, 1 core)")
