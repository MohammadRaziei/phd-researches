"""Twin-stratified sampling: from every class of vertices with identical closed neighbourhoods (size s), force 1 random member (scheme "twin")
or s-1 random members (scheme "twin_full": a class of size s has s-1 localized eigenvectors, all visible only if s-1 members are sampled) into the mask;
the rest of the budget is spread uniformly over the other vertices.  Eigen-free (hashing of neighbourhoods).
Compared with uniform and coherence-weighted (exact mu^2, eta=.5) at the same expected number of samples. python3 ell2_twin.py START END OUT"""
import sys, json, time, numpy as np
from ell2_common import *
p, K, B = 0.4, 30, 4
a, b, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; res = []; t0 = time.time()
for i in range(a, b):
    rng = np.random.default_rng(90_000 + i); G = make_rgg(rng); U, lam, Lt, A, d = basis(G); mu2 = (U ** 2).max(1); U2 = U ** 2
    S = rng.choice(N, K, replace=False); c = np.zeros(N); c[S] = rng.uniform(.5, 1.5, K) * rng.choice([-1, 1], K); x = U @ c
    Ad = A.toarray() + np.eye(N); cl = {}
    for v in range(N): cl.setdefault(tuple(np.nonzero(Ad[v])[0]), []).append(v)
    classes = [c_ for c_ in cl.values() if len(c_) > 1]; F = len(classes)
    Vtw = sum(len(c_) for c_ in classes); pw = probs_from(mu2, .5, p * N); q = (p * N - F) / (N - Vtw)   # twin-class vertices are handled separately: F forced + Bernoulli(q) on the others -> ~pN samples
    F2 = sum(len(c_) - 1 for c_ in classes); q2 = (p * N - F2) / (N - Vtw)
    for _ in range(B):
        u = rng.random(N); mu_ = (u < p).astype(float); mc = (u < pw).astype(float)           # paired random numbers
        mt = (rng.random(N) < q).astype(float)
        for c_ in classes: mt[c_] = 0; mt[c_[rng.integers(len(c_))]] = 1                       # exactly one member of every twin class (members of classes are never sampled otherwise)
        mf = (rng.random(N) < q2).astype(float)
        for c_ in classes: mf[c_] = 0; mf[rng.permutation(c_)[:len(c_) - 1]] = 1
        for nm, m in (("uniform", mu_), ("coherence", mc), ("twin", mt), ("twin_full", mf)):
            idx = m > 0; sv = np.linalg.svd(U[idx][:, S], compute_uv=False); o = U2.T @ m
            res.append(dict(g=i, sc=nm, kappa=float(sv[0] / sv[-1]), snr=float(P.snr(x, P.imat(U, x, m, p))), n=int(m.sum()), F=F, b07=int((o < 0.07).sum()), b02=int((o < 0.2).sum())))
    if i % 20 == 0: print(i, round(time.time() - t0), flush=True)
json.dump(res, open(out, "w")); print("done", round(time.time() - t0))
