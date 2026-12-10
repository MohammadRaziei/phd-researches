"""Mask-level spectral observability statistic. python3 ell2_sim2.py START END OUT
Per graph: 1 support (K=30), B=8 uniform fixed-size masks (m=200). Statistics per mask:
 smin_S  : sigma_min(M U_S)                      (oracle: needs U and S)
 omin    : min_j ||M u_j||^2                     (needs U, not S)
 wex(d)  : min over sliding theta-windows (width d) of mean_j in window ||M u_j||^2   (needs U)
 west(M) : same ratio nu_w/c_w from Hutchinson Chebyshev moments, no eigenvectors (S=50 probes)"""
import sys, json, time, numpy as np
from ell2_common import *
p, K, B = 0.4, 30, 8; m_fix = int(p * N)
a, b, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
res = []; t0 = time.time()
def win_stat_est(mom, Mdeg, cosm, g, mask, cw=2.0, cmin=1.0):
    th = np.linspace(0, np.pi, 4 * Mdeg + 1); dth = th[1] - th[0]; w = max(1, int(round(cw * np.pi / Mdeg / dth)))
    f = (g * np.where(np.arange(Mdeg + 1) == 0, 1, 2))
    rho_all = cosm @ (f * mom.sum(1)) / np.pi; rho_om = cosm @ (f * (mom @ mask)) / np.pi
    ca = np.concatenate([[0], np.cumsum(rho_all) * dth]); co = np.concatenate([[0], np.cumsum(rho_om) * dth])
    cnt = ca[w:] - ca[:-w]; nu = co[w:] - co[:-w]; ok = cnt >= cmin
    return (nu[ok] / cnt[ok]).min()
for i in range(a, b):
    rng = np.random.default_rng(70_000 + i); prng = np.random.default_rng(80_000 + i)
    G = make_rgg(rng); U, lam, Lt, A, d = basis(G); lt = lam - 1; U2 = U ** 2
    th = np.arccos(np.clip(lt, -1, 1)); o_ = np.argsort(th); ths = th[o_]; U2s = U2[:, o_]
    S = rng.choice(N, K, replace=False); c = np.zeros(N); c[S] = rng.uniform(.5, 1.5, K) * rng.choice([-1, 1], K)
    x = U @ c
    est = {}
    for Md in (300, 600):
        mom = hutch(Lt, Md, 50, prng); thg = np.linspace(0, np.pi, 4 * Md + 1)
        est[Md] = (mom, np.cos(np.outer(thg, np.arange(Md + 1))), jackson(Md))
    masks = [np.zeros(N) for _ in range(B)]
    for mk in masks: mk[rng.choice(N, m_fix, replace=False)] = 1
    Dm = {dl: ((ths[None, :] - ths[:, None] >= -1e-12) & (ths[None, :] - ths[:, None] <= dl)).astype(float) for dl in (2 * np.pi / 300, 0.05)}
    rows = []
    for mk in masks:
        o = U2.T @ mk; os_ = U2s.T @ mk                      # observed energy per eigenvector (index-ordered / theta-ordered)
        r = dict(ok=bool(success(U, x, mk, p)), smin=float(np.linalg.svd(U[:, S][mk > 0], compute_uv=False).min()), omin=float(o.min()))
        for dl, Mk in Dm.items():
            cnt = Mk.sum(1); r[f"wex{dl:.3f}"] = float((Mk @ os_ / cnt).min())
        for Md, (mom, cosm, g) in est.items(): r[f"west{Md}"] = float(win_stat_est(mom, Md, cosm, g, mk))
        rows.append(r)
    # references on same graph/support: weighted Bernoulli with exact mu2 and with l2 M=600 estimate
    u = rng.random(N); mu2 = U2.max(1)
    Mm = 600; gg = jackson(Mm); m1 = hutch(Lt, Mm, 50, prng); m2 = hutch(Lt, Mm, 50, prng)
    l2 = np.maximum((gg[1:, None] ** 2 * m1[1:] * m2[1:]).sum(0), 0)
    ref = dict(coh_exact=bool(success(U, x, (u < probs_from(mu2, .5, p * N)).astype(float), p)),
               coh_l2=bool(success(U, x, (u < probs_from(l2, .5, p * N)).astype(float), p)),
               coh_l2_eta1=bool(success(U, x, (u < probs_from(l2, 1.0, p * N)).astype(float), p)))
    res.append(dict(rows=rows, ref=ref))
    if i % 10 == 0: print(i, round(time.time() - t0), flush=True)
json.dump(res, open(out, "w")); print("done", round(time.time() - t0))
