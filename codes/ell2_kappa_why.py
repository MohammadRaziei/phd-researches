"""Why does recovery break near kappa~3? Same seeds/graphs/supports as ell2_kappa.py (uniform masks only).
Per trial: kappa, SNR of IMATGI(300 it, DEC 0.05) / IMATGI(1500 it, DEC 0.01) / OMP(K) / IHT(K) / oracle LS on the true support,
and where the IMATGI error lives (off-support share; share of the on-support error in the weakest 1/3 right-singular directions of M U_S).
python3 ell2_kappa_why.py START END OUT"""
import sys, json, time, numpy as np
from ell2_common import *
p, K, B = 0.4, 30, 4
a, b, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
def imat_p(U, x, m, p, nit, dec):
    y = m * x; f = y.copy(); T0 = np.abs(U.T @ y).max() / p
    for k in range(nit):
        c = U.T @ f; c[np.abs(c) <= T0 * np.exp(-dec * k)] = 0; f = (1 - m) * (U @ c) + y
    return f
res = []; t0 = time.time()
for i in range(a, b):
    rng = np.random.default_rng(90_000 + i); G = make_rgg(rng); U, lam, Lt, A, d = basis(G); mu2 = (U ** 2).max(1)
    S = rng.choice(N, K, replace=False); c = np.zeros(N); c[S] = rng.uniform(.5, 1.5, K) * rng.choice([-1, 1], K); x = U @ c
    off = np.setdiff1d(np.arange(N), S); pw = probs_from(mu2, .5, p * N)
    for scheme, pt in (("uniform", np.full(N, p)), ("coherence", pw)):          # same random-number stream as ell2_kappa.py
        for _ in range(B):
            m = (rng.random(N) < pt).astype(float)
            if scheme != "uniform": continue
            idx = m > 0; As = U[idx][:, S]; Uu, sv, Vt = np.linalg.svd(As, full_matrices=False)
            f1 = P.imat(U, x, m, p); f2 = imat_p(U, x, m, p, 1500, 0.01)
            z = np.linalg.lstsq(As, x[idx], rcond=None)[0]; cl = np.zeros(N); cl[S] = z
            ch = U.T @ f1; e = c - ch; eS = e[S]; eoff = np.linalg.norm(e[off]) ** 2; et = np.linalg.norm(e) ** 2 + 1e-300
            coef = Vt @ eS                                                       # error along right-singular directions (descending sigma)
            r = dict(g=i, kappa=float(sv[0] / sv[-1]), smin=float(sv[-1]),
                     snr_imat=float(P.snr(x, f1)), snr_imat_long=float(P.snr(x, f2)), snr_omp=float(P.snr(x, P.omp(U, x, m, K))),
                     snr_iht=float(P.snr(x, P.iht(U, x, m, K))), snr_ls=float(P.snr(x, U @ cl)),
                     off_share=float(eoff / et), weak1=float(coef[-1] ** 2 / et), weak10=float((coef[-10:] ** 2).sum() / et),
                     e_weak1=float((Vt[-1] @ c[S]) ** 2 / (c[S] @ c[S])), sweak=float(sv[-1] * abs(Vt[-1] @ c[S])), leak=float(np.abs(U[:, off].T @ (m * x)).max()), onmax=float(np.abs((U.T @ (m * x))[S]).max()), nlost=int(((np.abs(ch[S]) < 0.1 * np.abs(c[S]))).sum()))
            Asn = As / np.linalg.norm(As, axis=0); Ao = U[idx][:, off]; en = np.linalg.norm(Ao, axis=0); seen = en > 0.15   # columns seen with >2% energy
            Pinv = np.linalg.pinv(Asn) if sv[-1] > 1e-8 else None
            r['erc'] = float(np.abs(Pinv @ (Ao[:, seen] / en[seen])).sum(0).max()) if Pinv is not None else float('inf')
            r['coh'] = float(np.abs(Asn.T @ (Ao[:, seen] / en[seen])).max())                                                    # mutual coherence support vs seen off-support
            res.append(r)
    if i % 10 == 0: print(i, round(time.time() - t0), flush=True)
json.dump(res, open(out, "w")); print("done", round(time.time() - t0))
