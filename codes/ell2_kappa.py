"""Recovery vs condition number of the sampled support. python3 ell2_kappa.py START END OUT
RGG N=500, K=30, p=0.4, IMATGI. Per graph: one support, 4 uniform + 4 coherence-weighted (exact mu^2, eta=.5) Bernoulli masks.
Per trial: kappa = cond(M U_S), smin, and amb = min over off-support j of sigma_min(M [U_S u_j]) (needs S)."""
import sys, json, time, numpy as np
from ell2_common import *
p, K, B = 0.4, 30, 4
a, b, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
res = []; t0 = time.time()
for i in range(a, b):
    rng = np.random.default_rng(90_000 + i); G = make_rgg(rng); U, lam, Lt, A, d = basis(G); mu2 = (U ** 2).max(1)
    S = rng.choice(N, K, replace=False); c = np.zeros(N); c[S] = rng.uniform(.5, 1.5, K) * rng.choice([-1, 1], K); x = U @ c
    off = np.setdiff1d(np.arange(N), S); pw = probs_from(mu2, .5, p * N)
    for scheme, pt in (("uniform", np.full(N, p)), ("coherence", pw)):
        for _ in range(B):
            m = (rng.random(N) < pt).astype(float); idx = m > 0
            sv = np.linalg.svd(U[idx][:, S], compute_uv=False)
            As = U[idx][:, S]; Q, _ = np.linalg.qr(As); Ao = U[idx][:, off]
            en = (Ao ** 2).sum(0); R = Ao - Q @ (Q.T @ Ao)                      # observed energy o_j and residual of every off-support column
            cors = {}
            for thr in (0.02, 0.1):                                              # max cosine with span(A_S) over columns that are actually seen
                keep = en > thr; cors[thr] = float(np.sqrt(np.clip(1 - (R ** 2).sum(0)[keep] / en[keep], 0, 1)).max())
            amb = min(np.linalg.svd(np.column_stack([As, Ao[:, j]]), compute_uv=False)[-1] for j in range(len(off)))
            snr = float(P.snr(x, P.imat(U, x, m, p)))
            res.append(dict(g=i, sc=scheme, kappa=float(sv[0] / sv[-1]), smin=float(sv[-1]), smax=float(sv[0]), amb=float(amb),
                            cos02=cors[0.02], cos10=cors[0.1], nerased=int((en < 0.05).sum()), snr=snr, n=int(m.sum())))
    if i % 10 == 0: print(i, round(time.time() - t0), flush=True)
json.dump(res, open(out, "w")); print("done", round(time.time() - t0))
