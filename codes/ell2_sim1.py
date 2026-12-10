"""Design-estimator comparison. python3 ell2_sim1.py START END OUT  (graph indices). Paired: same graph/support/uniform numbers u."""
import sys, json, time, numpy as np
from scipy.stats import spearmanr
from ell2_common import *
p, K, ETA, M = 0.4, 30, 0.5, 300
a, b, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
g = jackson(M); n_ = np.arange(M + 1)
Pw = None
res = []
t0 = time.time()
for i in range(a, b):
    rng = np.random.default_rng(10_000 + i); prng = np.random.default_rng(20_000 + i)
    G = make_rgg(rng); U, lam, Lt, A, d = basis(G); lt = lam - 1; mu2 = (U ** 2).max(1)
    S = rng.choice(N, K, replace=False); c = np.zeros(N); c[S] = rng.uniform(.5, 1.5, K) * rng.choice([-1, 1], K)
    x = U @ c; u = rng.random(N); ref = set(np.argsort(mu2)[-N // 20:])
    W = {}                                                    # name -> weight vector (None = uniform)
    W["uniform"] = None
    W["exact mu2"] = mu2
    W["exact sqrt(sum U^4)"] = np.sqrt((U ** 4).sum(1))
    W["exact sum U^4"] = (U ** 4).sum(1)
    W["exact window .02"] = exact_window(U, lt, 0.02)
    W["exact window .05"] = exact_window(U, lt, 0.05)
    mom50 = hutch(Lt, M, 50, prng); w50 = window_peak(mom50, M); W["hutch S=50 (paper)"] = w50
    mom10 = hutch(Lt, M, 10, prng); w10 = window_peak(mom10, M); W["hutch S=10 (paper)"] = w10
    Dn = sp.diags(1 / d) @ A; Ps = (sp.eye(N) + Dn) / 2
    for s_ in (1, 2, 4):
        for nm, w0 in (("50", w50), ("10", w10)):
            w = w0.copy()
            for _ in range(s_): w = Ps @ w
            W[f"hutch S={nm} + smooth{s_}"] = w
    for S2 in (50, 100):                                      # l2 score, two independent probe sets
        m1 = hutch(Lt, M, S2 // 2, prng); m2 = hutch(Lt, M, S2 // 2, prng)
        sc = (g[1:, None] ** 2 * m1[1:] * m2[1:]).sum(0)
        W[f"l2 sqrt S={S2}"] = np.sqrt(np.maximum(sc, 0)); W[f"l2 S={S2}"] = np.maximum(sc, 0)
    for k_ in (20, 40, 80):
        al, be = lanczos_batch(Lt, k_)
        W[f"lanczos k={k_} d=.02"] = lanczos_weights(al, be, 0.02)
        if k_ == 40: W["lanczos k=40 d=0"] = lanczos_weights(al, be, 0.0); W["lanczos k=40 d=.05"] = lanczos_weights(al, be, 0.05)
    r = {}
    for nm, w in W.items():
        pt = np.full(N, p) if w is None else probs_from(w, ETA, p * N)
        m = (u < pt).astype(float)
        r[nm] = dict(ok=bool(success(U, x, m, p)), ns=int(m.sum()),
                     sp=None if w is None else float(spearmanr(w, mu2)[0]),
                     top=None if w is None else len(ref & set(np.argsort(w)[-N // 20:])) / len(ref),
                     smin=float(np.linalg.svd(U[:, S][m > 0], compute_uv=False).min()))
    res.append(r)
    if i % 10 == 0: print(i, round(time.time() - t0), flush=True)
json.dump(res, open(out, "w")); print("done", round(time.time() - t0))
